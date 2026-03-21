"""Tests for dynagain.sta -- spike-triggered average computation."""

import numpy as np
import pytest

from dynagain._types import STAResult
from dynagain.sta import average_stas, compute_sta


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sinusoidal_current_with_regular_spikes(
    freq: float = 5.0,
    spike_rate: float = 50.0,
    duration: float = 20.0,
    dt: float = 1e-4,
    amplitude: float = 1.0,
    rng: np.random.Generator | None = None,
):
    """Return a sinusoidal current and regular spike times phased to peaks."""
    t = np.arange(0, duration, dt)
    current = amplitude * np.sin(2 * np.pi * freq * t)
    # Spikes at every peak of the sinusoid (period = 1/freq)
    spike_interval = 1.0 / spike_rate
    spike_times = np.arange(spike_interval, duration - spike_interval, spike_interval)
    return current, spike_times, dt


# ---------------------------------------------------------------------------
# compute_sta
# ---------------------------------------------------------------------------


class TestComputeSta:
    """Tests for compute_sta."""

    def test_window_size_is_odd(self):
        """pRange must always be odd."""
        dt = 1e-4
        for range_s in [0.1, 0.25, 0.5, 1.0, 1.5]:
            current = np.zeros(int(5.0 / dt))
            spikes = np.array([2.5])
            result = compute_sta(current, spikes, dt, range_s=range_s)
            assert len(result.sta) % 2 == 1

    def test_sinusoid_recovery(self):
        """STA of a sinusoidal current with regular spikes recovers the shape.

        When spikes arrive at a fixed rate independent of the stimulus, the
        STA should approximate the stimulus autocorrelation shape -- but more
        simply, averaging many windows of a sinusoid should yield a sinusoid.
        """
        freq = 5.0
        dt = 1e-4
        duration = 40.0
        t = np.arange(0, duration, dt)
        amplitude = 1.0
        current = amplitude * np.sin(2 * np.pi * freq * t)

        # Spikes at the sinusoid peaks
        period = 1.0 / freq
        spike_times = np.arange(period, duration - period, period)

        result = compute_sta(current, spike_times, dt, range_s=0.5)

        # The STA should look like a sinusoid centred at the peak
        expected = amplitude * np.sin(2 * np.pi * freq * (result.t_axis))
        # Allow some edge effects -- check correlation is very high
        corr = np.corrcoef(result.sta, expected)[0, 1]
        assert corr > 0.99, f"Correlation with expected sinusoid: {corr:.4f}"

    def test_spike_count_and_rate(self):
        """Metadata should reflect valid spike count and rate."""
        dt = 1e-4
        duration = 10.0
        n = int(duration / dt)
        current = np.random.default_rng(0).standard_normal(n)
        spike_times = np.arange(1.0, 9.0, 0.1)  # 80 spikes, all valid

        result = compute_sta(current, spike_times, dt, range_s=0.5)

        assert result.n_spikes == len(spike_times)
        assert result.spike_rate == pytest.approx(
            len(spike_times) / duration, rel=1e-6
        )
        assert result.duration == pytest.approx(duration, rel=1e-6)

    def test_edge_spikes_excluded(self):
        """Spikes too close to trace edges must be excluded."""
        dt = 1e-4
        duration = 2.0
        n = int(duration / dt)
        current = np.ones(n)
        # Spikes right at the edges
        spike_times = np.array([0.01, 1.0, 1.99])
        result = compute_sta(current, spike_times, dt, range_s=1.0)
        # Only the middle spike should survive (edges need 0.5 s on each side)
        assert result.n_spikes == 1

    def test_no_valid_spikes_raises(self):
        """If all spikes are too close to edges, raise ValueError."""
        dt = 1e-4
        current = np.zeros(1000)
        spike_times = np.array([0.001])
        with pytest.raises(ValueError, match="No valid spikes"):
            compute_sta(current, spike_times, dt, range_s=1.0)

    def test_t_axis_symmetry(self):
        """Time axis should be symmetric around zero."""
        dt = 1e-4
        current = np.zeros(int(5.0 / dt))
        spike_times = np.array([2.5])
        result = compute_sta(current, spike_times, dt, range_s=0.5)
        assert result.t_axis[0] == pytest.approx(-result.t_axis[-1], abs=dt / 2)
        assert result.t_axis[len(result.t_axis) // 2] == pytest.approx(0.0)

    def test_t_offset(self):
        """t_offset shifts the interpretation of spike times correctly."""
        dt = 1e-4
        duration = 5.0
        n = int(duration / dt)
        rng = np.random.default_rng(7)
        current = rng.standard_normal(n)

        spike_times_no_offset = np.array([2.0, 3.0])
        result_no_offset = compute_sta(
            current, spike_times_no_offset, dt, t_offset=0.0, range_s=0.2
        )

        spike_times_with_offset = spike_times_no_offset + 1.0
        result_with_offset = compute_sta(
            current, spike_times_with_offset, dt, t_offset=1.0, range_s=0.2
        )

        np.testing.assert_allclose(result_no_offset.sta, result_with_offset.sta)

    def test_constant_input_sta_is_constant(self):
        """STA of a constant current should be constant."""
        dt = 1e-4
        duration = 10.0
        n = int(duration / dt)
        current = 3.0 * np.ones(n)
        spike_times = np.arange(1.0, 9.0, 0.2)

        result = compute_sta(current, spike_times, dt, range_s=0.5)
        np.testing.assert_allclose(result.sta, 3.0, atol=1e-12)


# ---------------------------------------------------------------------------
# average_stas
# ---------------------------------------------------------------------------


class TestAverageStas:
    """Tests for average_stas."""

    def test_single_sta_roundtrip(self):
        """Averaging a single STA should recover the original (up to scaling)."""
        dt = 1e-4
        duration = 10.0
        n = int(duration / dt)
        rng = np.random.default_rng(1)
        current = rng.standard_normal(n)
        spike_times = np.arange(1.0, 9.0, 0.1)

        sta = compute_sta(current, spike_times, dt, range_s=0.5, norm_exponent=1)
        avg = average_stas([sta], norm_exponent=1)

        # scaled = (sta / sd * dur) / dur * sd = sta
        np.testing.assert_allclose(avg.sta, sta.sta, rtol=1e-10)

    def test_two_identical_stas(self):
        """Averaging two identical STAs should return the same STA."""
        dt = 1e-4
        duration = 10.0
        n = int(duration / dt)
        rng = np.random.default_rng(2)
        current = rng.standard_normal(n)
        spike_times = np.arange(1.0, 9.0, 0.1)

        sta = compute_sta(current, spike_times, dt, range_s=0.5)
        avg = average_stas([sta, sta])

        np.testing.assert_allclose(avg.sta, sta.sta, rtol=1e-10)

    def test_duration_weighting(self):
        """Longer trials should have proportionally more weight."""
        dt = 1e-4
        t_axis = np.arange(101) * dt - 50 * dt

        sta_short = STAResult(
            sta=np.ones(101),
            t_axis=t_axis,
            dt=dt,
            n_spikes=10,
            spike_rate=10.0,
            duration=1.0,
            input_mean=0.0,
            input_sd=1.0,
            norm_exponent=1,
        )
        sta_long = STAResult(
            sta=3.0 * np.ones(101),
            t_axis=t_axis,
            dt=dt,
            n_spikes=90,
            spike_rate=10.0,
            duration=9.0,
            input_mean=0.0,
            input_sd=1.0,
            norm_exponent=1,
        )

        avg = average_stas([sta_short, sta_long], norm_exponent=1)

        # weighted avg = (1*1 + 3*9) / 10 = 2.8, then *avg_sd=1 => 2.8
        expected_val = (1.0 * 1.0 + 3.0 * 9.0) / 10.0
        np.testing.assert_allclose(avg.sta, expected_val, atol=1e-12)

    def test_empty_list_raises(self):
        with pytest.raises(ValueError, match="must not be empty"):
            average_stas([])

    def test_total_spikes_and_duration(self):
        """Averaged result should accumulate spike counts and durations."""
        dt = 1e-4
        t_axis = np.arange(51) * dt - 25 * dt

        stas = [
            STAResult(
                sta=np.zeros(51),
                t_axis=t_axis,
                dt=dt,
                n_spikes=n,
                spike_rate=10.0,
                duration=d,
                input_mean=0.0,
                input_sd=1.0,
            )
            for n, d in [(10, 1.0), (20, 2.0), (30, 3.0)]
        ]

        avg = average_stas(stas)
        assert avg.n_spikes == 60
        assert avg.duration == pytest.approx(6.0)
