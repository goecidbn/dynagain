"""Tests for dynagain.pipeline -- high-level orchestration functions."""

import numpy as np
import pytest

from dynagain._types import PipelineResult
from dynagain.pipeline import compute_dynamic_gain, compute_gain_with_bootstrap


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_synthetic_traces(
    n_trials: int = 2,
    duration: float = 0.5,
    dt: float = 1e-4,
    rest_v: float = -0.065,
    spike_v: float = 0.02,
    spike_interval: float = 0.05,
    seed: int = 42,
):
    """Create synthetic voltage and current traces.

    Voltage traces sit at *rest_v* with brief 3-sample spikes to *spike_v*
    at regular intervals so that threshold crossings at 0 V are guaranteed.
    Current traces are white noise.

    Returns (voltage_traces, current_traces, dt).
    """
    rng = np.random.default_rng(seed)
    n_samples = int(duration / dt)
    voltage_traces: list[np.ndarray] = []
    current_traces: list[np.ndarray] = []

    for trial in range(n_trials):
        v = np.full(n_samples, rest_v)
        # Insert spikes at regular intervals
        spike_indices = np.arange(
            int(spike_interval / dt),
            n_samples - 1,
            int(spike_interval / dt),
        )
        for idx in spike_indices:
            # 3-sample spike waveform: rise, peak, fall
            if idx + 2 < n_samples:
                v[idx] = -0.01
                v[idx + 1] = spike_v
                v[idx + 2] = -0.01
        voltage_traces.append(v)
        current_traces.append(rng.normal(0, 1e-9, size=n_samples))

    return voltage_traces, current_traces, dt


# ---------------------------------------------------------------------------
# compute_dynamic_gain
# ---------------------------------------------------------------------------


class TestComputeDynamicGain:
    """Tests for compute_dynamic_gain."""

    def test_smoke_returns_pipeline_result(self):
        """Smoke test: synthetic data produces a valid PipelineResult."""
        voltage_traces, current_traces, dt = _make_synthetic_traces(duration=2.0)
        result = compute_dynamic_gain(
            voltage_traces,
            current_traces,
            dt,
            v_threshold=0.0,
            min_isi=0.002,
            range_s=0.1,
        )

        assert isinstance(result, PipelineResult)
        assert result.gain is not None
        assert result.sta is not None
        assert result.ac is not None
        assert result.spikes is not None
        assert result.spikes.n_spikes > 0
        assert result.gain.freq_points.size > 0
        assert result.gain.magnitude.size == result.gain.freq_points.size
        # bootstrap should not be populated by the basic function
        assert result.bootstrap is None
        assert result.noise_floor is None

    def test_mismatched_trace_counts_raises(self):
        """Mismatched number of voltage and current traces raises ValueError."""
        voltage_traces, current_traces, dt = _make_synthetic_traces(n_trials=2)
        with pytest.raises(ValueError, match="must match"):
            compute_dynamic_gain(
                voltage_traces,
                current_traces[:1],  # only 1 current trace vs 2 voltage
                dt,
            )

    def test_no_spikes_detected_raises(self):
        """Flat voltage traces with no threshold crossings raise ValueError."""
        dt = 1e-4
        n_samples = int(0.5 / dt)
        # Voltage well below threshold everywhere
        voltage_traces = [np.full(n_samples, -0.080)]
        current_traces = [np.zeros(n_samples)]

        with pytest.raises(ValueError, match="No spikes"):
            compute_dynamic_gain(
                voltage_traces,
                current_traces,
                dt,
                v_threshold=0.0,
            )


# ---------------------------------------------------------------------------
# compute_gain_with_bootstrap
# ---------------------------------------------------------------------------


class TestComputeGainWithBootstrap:
    """Tests for compute_gain_with_bootstrap."""

    def test_smoke_bootstrap_populated(self):
        """Bootstrap result fields are populated when n_rounds > 0."""
        voltage_traces, current_traces, dt = _make_synthetic_traces(
            n_trials=2, duration=2.0, seed=123,
        )
        result = compute_gain_with_bootstrap(
            voltage_traces,
            current_traces,
            dt,
            n_rounds=3,
            compute_noise_floor=True,
            v_threshold=0.0,
            min_isi=0.002,
            range_s=0.1,
            seed=0,
            n_jobs=1,
        )

        assert isinstance(result, PipelineResult)
        # bootstrap CI should be present
        assert result.bootstrap is not None
        assert result.bootstrap.n_rounds == 3
        assert result.bootstrap.mag_lower.size > 0
        assert result.bootstrap.mag_upper.size > 0
        assert result.bootstrap.is_noise_floor is False

        # noise floor should also be present
        assert result.noise_floor is not None
        assert result.noise_floor.is_noise_floor is True
        assert result.noise_floor.n_rounds == 3
