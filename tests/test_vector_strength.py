"""Tests for dynagain.vector_strength module."""

from __future__ import annotations

import numpy as np
import pytest

from dynagain._types import BootstrapVSResult, VectorStrengthResult
from dynagain.vector_strength import (
    amplitude_normalized_bootstrap_vs,
    bootstrap_vector_strength,
    compute_spike_phases,
    vector_strength_from_phases,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_sine_current(freq: float, dt: float, duration: float, amplitude: float = 1.0):
    """Generate a pure sine-wave current trace."""
    n_samples = int(duration / dt)
    t = np.arange(n_samples) * dt
    current = amplitude * np.sin(2 * np.pi * freq * t)
    return current, t


def _spikes_at_phase(freq: float, phase: float, duration: float, start: float = 0.0):
    """Return spike times locked to a specific phase of a sine at *freq*.

    Phase 0 corresponds to sin(2*pi*f*t) = 0 (ascending zero-crossing).
    The returned spike times satisfy: 2*pi*freq*t = phase  (mod 2*pi).
    """
    period = 1.0 / freq
    # First spike time satisfying 2*pi*f*t = phase
    t0 = phase / (2 * np.pi * freq)
    if t0 < start:
        # advance by full periods until we're past start
        t0 += np.ceil((start - t0) / period) * period
    times = np.arange(t0, duration, period)
    return times


# ---------------------------------------------------------------------------
# Tests for compute_spike_phases
# ---------------------------------------------------------------------------

class TestComputeSpikePhases:
    """Tests for compute_spike_phases."""

    def test_spikes_at_peak_return_half_pi(self):
        """Spikes at the positive peak of sin(2*pi*f*t) should have phase ~pi/2."""
        freq = 10.0
        dt = 1e-4
        duration = 2.0
        current, t = _make_sine_current(freq, dt, duration, amplitude=5.0)

        # Spikes at phase pi/2 (positive peak of sine)
        spike_times = _spikes_at_phase(freq, np.pi / 2, duration)

        phases, detected_freq, sine_amp = compute_spike_phases(
            spike_times, current, dt
        )

        assert detected_freq == pytest.approx(freq, abs=1.0)
        assert sine_amp > 0
        assert len(phases) == len(spike_times)
        # All phases should be close to pi/2
        np.testing.assert_allclose(phases, np.pi / 2, atol=1e-4)

    def test_spikes_at_trough_return_neg_half_pi(self):
        """Spikes at the negative trough should have phase ~ -pi/2."""
        freq = 5.0
        dt = 1e-4
        duration = 4.0
        current, _ = _make_sine_current(freq, dt, duration, amplitude=3.0)

        spike_times = _spikes_at_phase(freq, -np.pi / 2, duration)

        phases, detected_freq, sine_amp = compute_spike_phases(
            spike_times, current, dt
        )

        assert detected_freq == pytest.approx(freq, abs=1.0)
        np.testing.assert_allclose(phases, -np.pi / 2, atol=1e-4)

    def test_spikes_at_zero_crossing_return_zero_phase(self):
        """Spikes at ascending zero-crossing should have phase ~0."""
        freq = 8.0
        dt = 1e-4
        duration = 3.0
        current, _ = _make_sine_current(freq, dt, duration, amplitude=4.0)

        spike_times = _spikes_at_phase(freq, 0.0, duration, start=0.01)

        phases, detected_freq, sine_amp = compute_spike_phases(
            spike_times, current, dt
        )

        assert detected_freq == pytest.approx(freq, abs=1.0)
        np.testing.assert_allclose(phases, 0.0, atol=1e-4)

    def test_returns_nan_for_flat_current(self):
        """A flat (DC) current has no sine peak; phases should be NaN."""
        dt = 1e-4
        duration = 1.0
        current = np.ones(int(duration / dt)) * 5.0
        spike_times = np.array([0.1, 0.3, 0.5])

        phases, freq, amp = compute_spike_phases(spike_times, current, dt)

        assert freq == 0.0
        assert amp == 0.0
        assert np.all(np.isnan(phases))

    @pytest.mark.parametrize("n", [8192, 10_000, 12_000, 20_001, 30_000])
    @pytest.mark.parametrize("level", [5.0, -2.5e-10, 0.0])
    def test_flat_current_any_length_and_level(self, n, level):
        """FFT round-off of a flat current must never be taken for a sine.

        Where the round-off lands depends on the FFT backend and on n, so
        check several lengths and offsets (including amperes-scale values
        and an all-zero trace).
        """
        dt = 1e-4
        current = np.full(n, level)
        spike_times = np.array([0.1, 0.3, 0.5])

        phases, freq, amp = compute_spike_phases(spike_times, current, dt)

        assert freq == 0.0
        assert amp == 0.0
        assert np.all(np.isnan(phases))

    def test_detected_frequency_matches_input(self):
        """The detected frequency should match the dominant input frequency."""
        for freq in [2.0, 15.0, 50.0]:
            dt = 1e-4
            duration = 2.0
            current, _ = _make_sine_current(freq, dt, duration, amplitude=5.0)
            spike_times = _spikes_at_phase(freq, 0.0, duration, start=0.01)

            _, detected_freq, _ = compute_spike_phases(spike_times, current, dt)

            assert detected_freq == pytest.approx(freq, abs=1.0), (
                f"Expected ~{freq} Hz, got {detected_freq} Hz"
            )


# ---------------------------------------------------------------------------
# Tests for vector_strength_from_phases
# ---------------------------------------------------------------------------

class TestVectorStrengthFromPhases:
    """Tests for vector_strength_from_phases."""

    def test_perfectly_aligned_phases_give_vs_one(self):
        """All spikes at the same phase -> VS = 1.0."""
        phases = np.full(100, np.pi / 4)
        result = vector_strength_from_phases(phases)

        assert isinstance(result, VectorStrengthResult)
        assert result.vs == pytest.approx(1.0, abs=1e-10)
        assert result.mean_phase == pytest.approx(np.pi / 4, abs=1e-10)
        assert result.n_spikes == 100

    def test_uniformly_distributed_phases_give_vs_near_zero(self):
        """Uniformly distributed phases -> VS close to 0."""
        rng = np.random.default_rng(42)
        phases = rng.uniform(-np.pi, np.pi, size=10_000)
        result = vector_strength_from_phases(phases)

        assert result.vs < 0.05  # should be very close to 0

    def test_known_two_phase_case(self):
        """Two spikes at symmetric phases: VS = cos(delta/2)."""
        # Two spikes at +delta and -delta from 0
        delta = np.pi / 3  # 60 degrees
        phases = np.array([delta, -delta])
        result = vector_strength_from_phases(phases)

        expected_vs = np.cos(delta)  # mean of cos(+d) and cos(-d) = cos(d); sin cancels
        assert result.vs == pytest.approx(expected_vs, abs=1e-10)
        assert result.mean_phase == pytest.approx(0.0, abs=1e-10)

    def test_opposite_phases_give_vs_zero(self):
        """Two spikes at exactly opposite phases -> VS = 0."""
        phases = np.array([0.0, np.pi])
        result = vector_strength_from_phases(phases)

        assert result.vs == pytest.approx(0.0, abs=1e-10)

    def test_single_spike_gives_vs_one(self):
        """A single spike always has VS = 1.0."""
        phases = np.array([2.1])
        result = vector_strength_from_phases(phases)

        assert result.vs == pytest.approx(1.0, abs=1e-10)
        assert result.mean_phase == pytest.approx(2.1, abs=1e-10)
        assert result.n_spikes == 1

    def test_result_contains_phases(self):
        """The returned result should carry the input phases array."""
        phases = np.array([0.1, 0.2, 0.3])
        result = vector_strength_from_phases(phases)

        np.testing.assert_array_equal(result.phases, phases)

    def test_vs_bounded_zero_to_one(self):
        """VS should always be in [0, 1]."""
        rng = np.random.default_rng(99)
        for _ in range(20):
            phases = rng.uniform(-np.pi, np.pi, size=rng.integers(2, 200))
            result = vector_strength_from_phases(phases)
            assert 0.0 <= result.vs <= 1.0 + 1e-12


# ---------------------------------------------------------------------------
# Tests for bootstrap_vector_strength
# ---------------------------------------------------------------------------

class TestBootstrapVectorStrength:
    """Smoke and correctness tests for bootstrap_vector_strength."""

    def test_returns_bootstrap_vs_result(self):
        """Should return a BootstrapVSResult dataclass."""
        phases = np.full(50, 0.5)
        result = bootstrap_vector_strength(phases, n_boots=100, seed=0)

        assert isinstance(result, BootstrapVSResult)
        assert result.n_spikes == 50

    def test_perfectly_aligned_high_vs(self):
        """Perfectly phase-locked spikes should yield high bootstrap VS."""
        phases = np.full(200, np.pi / 3)
        result = bootstrap_vector_strength(phases, n_boots=100, seed=42)

        # All resamples should give VS ~1.0
        assert result.vs_lower > 0.95
        assert result.vs_median == pytest.approx(1.0, abs=0.05)
        assert result.vs_upper == pytest.approx(1.0, abs=0.05)

    def test_random_phases_low_vs(self):
        """Uniformly random phases should yield bootstrap VS near 0."""
        rng = np.random.default_rng(7)
        phases = rng.uniform(-np.pi, np.pi, size=500)
        result = bootstrap_vector_strength(phases, n_boots=200, seed=7)

        # The lower CI should include 0 or be near it
        assert result.vs_lower < 0.1
        assert result.vs_median < 0.15

    def test_confidence_interval_ordering(self):
        """Lower <= median <= upper."""
        rng = np.random.default_rng(3)
        phases = rng.uniform(-np.pi, np.pi, size=100)
        result = bootstrap_vector_strength(phases, n_boots=500, seed=3)

        assert result.vs_lower <= result.vs_median <= result.vs_upper

    def test_seed_reproducibility(self):
        """Same seed should produce identical results."""
        phases = np.array([0.1, 0.2, 0.3, 0.5, 1.0, 2.0])
        r1 = bootstrap_vector_strength(phases, n_boots=200, seed=12)
        r2 = bootstrap_vector_strength(phases, n_boots=200, seed=12)

        assert r1.vs_lower == r2.vs_lower
        assert r1.vs_median == r2.vs_median
        assert r1.vs_upper == r2.vs_upper


# ---------------------------------------------------------------------------
# Tests for amplitude_normalized_bootstrap_vs
# ---------------------------------------------------------------------------

class TestAmplitudeNormalizedBootstrapVS:
    """Smoke tests for amplitude_normalized_bootstrap_vs."""

    def test_returns_bootstrap_vs_result(self):
        """Should return a BootstrapVSResult."""
        phases = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        amplitudes = np.array([1.0, 2.0, 1.5, 3.0, 2.5])
        result = amplitude_normalized_bootstrap_vs(
            phases, amplitudes, n_boots=100, seed=0
        )

        assert isinstance(result, BootstrapVSResult)
        assert result.n_spikes == 5

    def test_uniform_amplitudes_matches_standard_bootstrap(self):
        """With equal amplitudes, result should be close to standard bootstrap."""
        rng = np.random.default_rng(55)
        phases = rng.vonmises(mu=1.0, kappa=3.0, size=200)
        amplitudes = np.ones(200)

        result_norm = amplitude_normalized_bootstrap_vs(
            phases, amplitudes, n_boots=500, seed=0
        )
        result_std = bootstrap_vector_strength(phases, n_boots=500, seed=0)

        # Medians should be similar (not identical due to different code paths)
        assert result_norm.vs_median == pytest.approx(result_std.vs_median, abs=0.1)

    def test_confidence_interval_ordering(self):
        """Lower <= median <= upper."""
        rng = np.random.default_rng(11)
        phases = rng.uniform(-np.pi, np.pi, size=80)
        amplitudes = rng.uniform(0.5, 5.0, size=80)
        result = amplitude_normalized_bootstrap_vs(
            phases, amplitudes, n_boots=300, seed=11
        )

        assert result.vs_lower <= result.vs_median <= result.vs_upper

    def test_seed_reproducibility(self):
        """Same seed should produce identical results."""
        phases = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
        amplitudes = np.array([1.0, 2.0, 3.0, 1.0, 2.0, 3.0])

        r1 = amplitude_normalized_bootstrap_vs(phases, amplitudes, n_boots=200, seed=99)
        r2 = amplitude_normalized_bootstrap_vs(phases, amplitudes, n_boots=200, seed=99)

        assert r1.vs_lower == r2.vs_lower
        assert r1.vs_median == r2.vs_median
        assert r1.vs_upper == r2.vs_upper

    def test_high_amplitude_spikes_downweighted(self):
        """Spikes with large amplitude should contribute less to VS.

        If high-amplitude spikes are at a different phase than low-amplitude
        spikes, the amplitude-normalized VS should lean toward the
        low-amplitude phase (since 1/amp is larger for small amp).
        """
        # 50 spikes at phase 0 with amplitude 1 (weight = 1.0 each)
        # 50 spikes at phase pi with amplitude 10 (weight = 0.1 each)
        phases = np.concatenate([np.zeros(50), np.full(50, np.pi)])
        amplitudes = np.concatenate([np.ones(50), np.full(50, 10.0)])

        result = amplitude_normalized_bootstrap_vs(
            phases, amplitudes, n_boots=500, seed=0
        )

        # The mean phase should be closer to 0 than to pi because
        # the low-amplitude (high-weight) spikes dominate.
        assert abs(result.mean_phase) < np.pi / 2


# ---------------------------------------------------------------------------
# Integration: compute_spike_phases -> vector_strength_from_phases
# ---------------------------------------------------------------------------

class TestIntegration:
    """End-to-end tests combining phase computation and vector strength."""

    def test_phase_locked_spikes_yield_high_vs(self):
        """Spikes locked to sine peak should produce VS close to 1."""
        freq = 10.0
        dt = 1e-4
        duration = 5.0
        current, _ = _make_sine_current(freq, dt, duration, amplitude=5.0)
        spike_times = _spikes_at_phase(freq, np.pi / 2, duration)

        phases, detected_freq, _ = compute_spike_phases(spike_times, current, dt)
        result = vector_strength_from_phases(phases)

        assert detected_freq == pytest.approx(freq, abs=1.0)
        assert result.vs > 0.99

    def test_jittered_spikes_yield_moderate_vs(self):
        """Spikes with phase jitter should produce VS < 1 but > 0."""
        freq = 10.0
        dt = 1e-4
        duration = 10.0
        current, _ = _make_sine_current(freq, dt, duration, amplitude=5.0)

        # Spikes at peak with some jitter
        base_times = _spikes_at_phase(freq, np.pi / 2, duration)
        rng = np.random.default_rng(123)
        jitter = rng.normal(0, 0.005, size=len(base_times))  # 5 ms std jitter
        spike_times = base_times + jitter
        spike_times = spike_times[(spike_times > 0) & (spike_times < duration)]

        phases, detected_freq, _ = compute_spike_phases(spike_times, current, dt)
        result = vector_strength_from_phases(phases)

        assert detected_freq == pytest.approx(freq, abs=1.0)
        assert 0.3 < result.vs < 1.0
