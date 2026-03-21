"""Tests for dynagain.gain -- split_before_fft, gauss_filter, compute_gain."""

from __future__ import annotations

import numpy as np
import pytest

from dynagain._types import ACResult, GainResult, GaussFilterResult, STAResult
from dynagain.gain import compute_gain, gauss_filter, split_before_fft


# ---------------------------------------------------------------------------
# split_before_fft
# ---------------------------------------------------------------------------


class TestSplitBeforeFFT:
    """Verify the cyclic-shift helper."""

    def test_even_length_identity_shift(self):
        """Splitting at the start should return the (truncated) input."""
        data = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        dt = 1.0
        t_offset = 0.0
        result = split_before_fft(data, 0.0, dt, t_offset)
        np.testing.assert_array_equal(result, data)

    def test_odd_length_truncation(self):
        """An odd-length input should be truncated to even length."""
        data = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
        dt = 1.0
        result = split_before_fft(data, 0.0, dt, 0.0)
        assert len(result) == 4
        np.testing.assert_array_equal(result, [10.0, 20.0, 30.0, 40.0])

    def test_cyclic_shift_known(self):
        """Splitting at the midpoint should cyclically shift."""
        data = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        dt = 1.0
        t_offset = 0.0
        # split_time=3.0 => split_p = round((3.0 + 0.001 - 0.0)/1.0) = 3
        result = split_before_fft(data, 3.0, dt, t_offset)
        expected = np.array([4.0, 5.0, 6.0, 1.0, 2.0, 3.0])
        np.testing.assert_array_equal(result, expected)

    def test_cyclic_shift_with_offset(self):
        """Non-zero t_offset should be accounted for."""
        data = np.array([10.0, 20.0, 30.0, 40.0])
        dt = 0.5
        t_offset = 1.0
        # split_time=2.0 => split_p = round((2.0 + 0.0005 - 1.0)/0.5) = 2
        result = split_before_fft(data, 2.0, dt, t_offset)
        expected = np.array([30.0, 40.0, 10.0, 20.0])
        np.testing.assert_array_equal(result, expected)

    def test_preserves_dtype(self):
        data = np.array([1, 2, 3, 4], dtype=np.float32)
        result = split_before_fft(data, 0.0, 1.0, 0.0)
        assert result.dtype == np.float32


# ---------------------------------------------------------------------------
# gauss_filter
# ---------------------------------------------------------------------------


class TestGaussFilter:
    """Verify Gaussian smoothing of complex spectra."""

    def test_flat_spectrum_preserved(self):
        """A flat spectrum should yield roughly constant magnitude."""
        df = 1.0
        n_fft = 501
        spectrum = 5.0 * np.ones(n_fft, dtype=complex)

        result = gauss_filter(spectrum, df, width_fac=1.0, max_freq_points=50)

        assert isinstance(result, GaussFilterResult)
        assert len(result.freq_points) == 50
        # For a flat spectrum, Gaussian averaging should preserve the magnitude.
        np.testing.assert_allclose(result.magnitude, 5.0, rtol=0.05)

    def test_output_shapes(self):
        """Output arrays should all have the same length."""
        spectrum = np.ones(100, dtype=complex)
        result = gauss_filter(spectrum, df=1.0, max_freq_points=30)
        assert len(result.freq_points) == 30
        assert len(result.magnitude) == 30
        assert len(result.phase) == 30

    def test_max_freq_points_cap(self):
        """n_points should not exceed floor((n_fft-1)/2)."""
        spectrum = np.ones(11, dtype=complex)
        result = gauss_filter(spectrum, df=1.0, max_freq_points=100)
        # floor((11-1)/2) = 5
        assert len(result.freq_points) == 5

    def test_freq_points_ascending(self):
        """Frequency points should be strictly increasing."""
        spectrum = np.ones(200, dtype=complex)
        result = gauss_filter(spectrum, df=0.5, max_freq_points=40)
        assert np.all(np.diff(result.freq_points) > 0)


# ---------------------------------------------------------------------------
# compute_gain  (smoke test)
# ---------------------------------------------------------------------------


class TestComputeGain:
    """Basic smoke tests for the full gain computation."""

    @staticmethod
    def _make_synthetic(
        duration: float = 1.0,
        dt: float = 1e-3,
        sta_half_width: float = 0.02,
        spike_rate: float = 10.0,
    ) -> tuple[STAResult, ACResult]:
        """Create minimal synthetic STA and AC for testing."""
        n_half = int(0.1 / dt)  # +/- 100 ms window
        n = 2 * n_half + 1
        t_axis = np.arange(-n_half, n_half + 1) * dt

        # STA: Gaussian bump peaking at t=0.
        sta_wave = np.exp(-0.5 * (t_axis / sta_half_width) ** 2)

        # AC: narrower Gaussian (approximation of white-noise AC).
        ac_width = 0.005
        ac_wave = np.exp(-0.5 * (t_axis / ac_width) ** 2)

        sta = STAResult(
            sta=sta_wave,
            t_axis=t_axis,
            dt=dt,
            n_spikes=int(spike_rate * duration),
            spike_rate=spike_rate,
            duration=duration,
            input_mean=0.0,
            input_sd=1.0,
        )
        ac = ACResult(
            ac=ac_wave,
            t_axis=t_axis,
            dt=dt,
            variance=1.0,
            duration=duration,
        )
        return sta, ac

    def test_returns_gain_result(self):
        sta, ac = self._make_synthetic()
        result = compute_gain(sta, ac)
        assert isinstance(result, GainResult)

    def test_output_shapes_consistent(self):
        sta, ac = self._make_synthetic()
        result = compute_gain(sta, ac, max_freq_points=25)
        assert len(result.freq_points) == len(result.magnitude)
        assert len(result.freq_points) == len(result.phase)

    def test_spike_rate_stored(self):
        sta, ac = self._make_synthetic(spike_rate=15.0)
        result = compute_gain(sta, ac)
        assert result.spike_rate == 15.0

    def test_sta_peak_time_near_zero(self):
        """Synthetic STA peaks at t=0, so sta_peak_time should be ~0."""
        sta, ac = self._make_synthetic()
        result = compute_gain(sta, ac)
        assert abs(result.sta_peak_time) < sta.dt

    def test_magnitude_nonnegative(self):
        sta, ac = self._make_synthetic()
        result = compute_gain(sta, ac)
        # Magnitude should be non-negative where it's finite (NaN at DC is expected)
        finite_mask = np.isfinite(result.magnitude)
        assert np.all(result.magnitude[finite_mask] >= 0)

    def test_raw_gain_length(self):
        """Raw complex gain should have rfft length."""
        sta, ac = self._make_synthetic()
        result = compute_gain(sta, ac)
        trunc_len = 2 * (len(sta.sta) // 2)
        expected_rfft_len = trunc_len // 2 + 1
        assert len(result.complex_gain_raw) == expected_rfft_len
        assert len(result.freq_axis_raw) == expected_rfft_len
