"""Tests for dynagain.spikes module."""

from __future__ import annotations

import numpy as np
import pytest

from dynagain.spikes import (
    coefficient_of_variation,
    detect_spikes,
    local_cv,
    spike_stats,
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _make_spike_trace(
    spike_times: list[float],
    dt: float = 1e-4,
    duration: float = 1.0,
    rest: float = -0.065,
    peak: float = 0.020,
    spike_width: float = 0.002,
) -> tuple[np.ndarray, float]:
    """Build a synthetic voltage trace with triangular spikes.

    Returns ``(voltage, dt)``.
    """
    n = int(duration / dt)
    v = np.full(n, rest)
    spike_len = int(spike_width / dt)
    for st in spike_times:
        idx = int(st / dt)
        for j in range(spike_len):
            if idx + j >= n:
                break
            frac = j / spike_len
            if frac < 0.3:
                v[idx + j] = rest + (peak - rest) * (frac / 0.3)
            else:
                v[idx + j] = peak - (peak - rest) * ((frac - 0.3) / 0.7)
    return v, dt


# ===========================================================================
# detect_spikes
# ===========================================================================

class TestDetectSpikes:
    """Tests for detect_spikes."""

    def test_finds_known_spikes(self):
        """Spikes at known times should be detected."""
        times = [0.1, 0.3, 0.5, 0.7, 0.9]
        v, dt = _make_spike_trace(times, dt=1e-4)
        result = detect_spikes(v, dt, v_threshold=0.0, min_isi=0.002)

        assert result.n_spikes == len(times)
        np.testing.assert_allclose(result.spike_times, times, atol=5e-4)

    def test_no_spikes_below_threshold(self):
        """Trace that never exceeds threshold gives zero spikes."""
        v = np.full(10000, -0.065)
        result = detect_spikes(v, 1e-4, v_threshold=0.0)
        assert result.n_spikes == 0
        assert len(result.spike_times) == 0

    def test_min_isi_filtering(self):
        """Two spikes closer than min_isi should be merged to one."""
        times = [0.1, 0.1005]  # 0.5 ms apart
        v, dt = _make_spike_trace(times, dt=1e-4, spike_width=0.0004)
        result = detect_spikes(v, dt, v_threshold=0.0, min_isi=0.002)
        assert result.n_spikes == 1

    def test_artefact_rejection(self):
        """Huge dV/dt should trigger artefact warning and return no spikes."""
        v, dt = _make_spike_trace([0.1], dt=1e-4)
        # Inject a discontinuity that causes >4000 V/s
        idx = int(0.5 / dt)
        v[idx] = -0.065
        v[idx + 1] = 0.5  # jump of 0.565 V in 0.1 ms = 5650 V/s
        with pytest.warns(RuntimeWarning, match="artefact"):
            result = detect_spikes(v, dt, v_threshold=0.0)
        assert result.n_spikes == 0

    def test_rate_positive_filter(self):
        """rate_positive=True should keep genuine upward crossings."""
        times = [0.1, 0.3, 0.5]
        v, dt = _make_spike_trace(times, dt=1e-4)
        result = detect_spikes(v, dt, v_threshold=0.0, min_isi=0.002, rate_positive=True)
        assert result.n_spikes == len(times)

    def test_t_offset(self):
        """Spike times should respect t_offset."""
        times = [0.1, 0.3]
        v, dt = _make_spike_trace(times, dt=1e-4)
        offset = 5.0
        result = detect_spikes(v, dt, t_offset=offset, v_threshold=0.0, min_isi=0.002)
        expected = np.array(times) + offset
        np.testing.assert_allclose(result.spike_times, expected, atol=5e-4)

    def test_result_fields(self):
        """Result dataclass should carry through parameters."""
        v, dt = _make_spike_trace([0.2], dt=1e-4)
        result = detect_spikes(v, dt, v_threshold=-0.01, min_isi=0.005)
        assert result.v_threshold == -0.01
        assert result.min_isi == 0.005


# ===========================================================================
# local_cv
# ===========================================================================

class TestLocalCV:
    """Tests for local_cv (Shinomoto LV)."""

    def test_regular_train(self):
        """Perfectly regular spike train -> LV = 0."""
        st = np.arange(0.0, 1.0, 0.1)
        assert local_cv(st) == pytest.approx(0.0, abs=1e-12)

    def test_two_spikes(self):
        """Fewer than 3 spikes -> NaN."""
        assert np.isnan(local_cv(np.array([0.0, 0.1])))

    def test_known_value(self):
        """Hand-computed LV for a short sequence."""
        # spikes at 0, 1, 3, 6  -> ISIs: 1, 2, 3
        # term0: ((1-2)/(1+2))^2 = 1/9
        # term1: ((2-3)/(2+3))^2 = 1/25
        # LV = 3/2 * (1/9 + 1/25) = 3/2 * 34/225 = 102/450 = 17/75
        st = np.array([0.0, 1.0, 3.0, 6.0])
        expected = 17.0 / 75.0
        assert local_cv(st) == pytest.approx(expected, rel=1e-10)

    def test_single_spike(self):
        """One spike -> NaN."""
        assert np.isnan(local_cv(np.array([0.5])))


# ===========================================================================
# coefficient_of_variation
# ===========================================================================

class TestCoefficientOfVariation:
    """Tests for coefficient_of_variation."""

    def test_regular_train(self):
        """Regular spike train -> CV = 0."""
        st = np.arange(0.0, 1.0, 0.1)
        assert coefficient_of_variation(st) == pytest.approx(0.0, abs=1e-12)

    def test_one_spike(self):
        """Fewer than 2 spikes -> 0."""
        assert coefficient_of_variation(np.array([0.5])) == 0.0

    def test_known_value(self):
        """Hand-computed CV for a short sequence."""
        # ISIs: 1, 2, 3 -> mean=2, std(ddof=0)=sqrt(2/3)
        st = np.array([0.0, 1.0, 3.0, 6.0])
        isi = np.array([1.0, 2.0, 3.0])
        expected = float(np.std(isi, ddof=0) / np.mean(isi))
        assert coefficient_of_variation(st) == pytest.approx(expected, rel=1e-10)


# ===========================================================================
# spike_stats
# ===========================================================================

class TestSpikeStats:
    """Tests for spike_stats."""

    def test_basic_shape(self):
        """Output arrays should have one entry per spike."""
        times = [0.1, 0.3, 0.5]
        v, dt = _make_spike_trace(times, dt=1e-4)
        result = spike_stats(v, np.array(times), dt, rate_thresh=30.0)

        assert result.threshold_voltage.shape == (3,)
        assert result.peak_voltage.shape == (3,)
        assert result.isi.shape == (3,)
        assert result.max_rate_of_rise.shape == (3,)
        assert result.fwhm.shape == (3,)

    def test_isi_first_nan(self):
        """First ISI entry should be NaN, rest should be positive."""
        times = [0.1, 0.3, 0.5]
        v, dt = _make_spike_trace(times, dt=1e-4)
        result = spike_stats(v, np.array(times), dt)

        assert np.isnan(result.isi[0])
        np.testing.assert_allclose(result.isi[1:], [0.2, 0.2], atol=1e-10)

    def test_peak_voltage_reasonable(self):
        """Peak voltages should be close to the injected spike peak."""
        times = [0.1, 0.3]
        v, dt = _make_spike_trace(times, dt=1e-4, peak=0.020)
        result = spike_stats(v, np.array(times), dt)

        # Sinc interpolation may overshoot slightly but should be near 20 mV
        for pv in result.peak_voltage:
            assert 0.015 < pv < 0.030

    def test_max_rate_positive(self):
        """Max rate of rise should be positive for every spike."""
        times = [0.1, 0.5, 0.9]
        v, dt = _make_spike_trace(times, dt=1e-4)
        result = spike_stats(v, np.array(times), dt)

        for mr in result.max_rate_of_rise:
            assert mr > 0

    def test_summary_stats(self):
        """Summary scalars should be finite."""
        times = [0.1, 0.3, 0.5]
        v, dt = _make_spike_trace(times, dt=1e-4)
        result = spike_stats(v, np.array(times), dt)

        assert result.mean_rate > 0
        assert np.isfinite(result.mean_peak_voltage)
        assert np.isfinite(result.cv)

    def test_single_spike(self):
        """Should work with just one spike."""
        v, dt = _make_spike_trace([0.5], dt=1e-4)
        result = spike_stats(v, np.array([0.5]), dt)
        assert result.threshold_voltage.shape == (1,)
        assert np.isnan(result.isi[0])

    def test_local_cv_in_result(self):
        """local_cv and cv should be computed and stored."""
        times = [0.1, 0.3, 0.5, 0.7]
        v, dt = _make_spike_trace(times, dt=1e-4)
        result = spike_stats(v, np.array(times), dt)

        # Regular spacing -> LV and CV near 0
        assert result.local_cv == pytest.approx(0.0, abs=1e-6)
        assert result.cv == pytest.approx(0.0, abs=1e-6)
