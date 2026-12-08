"""Tests for dynagain.autocorrelation -- autocorrelation computation and averaging."""

import numpy as np
import pytest

from dynagain._types import ACResult, STAResult
from dynagain.autocorrelation import average_acs, compute_ac
from dynagain.sta import compute_sta


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_sta_result(p_range: int, dt: float, duration: float = 10.0) -> STAResult:
    """Create a minimal STAResult with the given window size."""
    half = (p_range - 1) // 2
    t_axis = np.arange(p_range, dtype=np.float64) * dt - half * dt
    return STAResult(
        sta=np.zeros(p_range),
        t_axis=t_axis,
        dt=dt,
        n_spikes=100,
        spike_rate=10.0,
        duration=duration,
        input_mean=0.0,
        input_sd=1.0,
    )


# ---------------------------------------------------------------------------
# compute_ac
# ---------------------------------------------------------------------------


class TestComputeAc:
    """Tests for compute_ac."""

    def test_white_noise_delta(self):
        """AC of white noise should approximate a delta function.

        For uncorrelated samples the autocorrelation at non-zero lags should
        be near zero while the zero-lag value equals the variance.
        """
        rng = np.random.default_rng(42)
        dt = 1e-4
        duration = 10.0
        n = int(duration / dt)
        current = rng.standard_normal(n)

        sta_res = _make_sta_result(p_range=1001, dt=dt, duration=duration)
        ac_res = compute_ac(current, sta_res, dt)

        # Zero-lag (centre point) should be close to the variance
        center = len(ac_res.ac) // 2
        expected_var = np.var(current, ddof=0)
        assert ac_res.ac[center] == pytest.approx(expected_var, rel=1e-3)

        # Non-zero lags should be much smaller than zero-lag
        off_diag = np.delete(ac_res.ac, center)
        assert np.max(np.abs(off_diag)) < 0.05 * ac_res.ac[center]

    def test_output_length_matches_sta(self):
        """AC output must have the same number of points as the STA."""
        dt = 1e-4
        n = 100_000
        current = np.random.default_rng(0).standard_normal(n)

        for p_range in [101, 501, 1001]:
            sta_res = _make_sta_result(p_range=p_range, dt=dt)
            ac_res = compute_ac(current, sta_res, dt)
            assert len(ac_res.ac) == p_range

    def test_t_axis_matches_sta(self):
        """AC time axis should be identical to the STA time axis."""
        dt = 1e-4
        n = 100_000
        current = np.zeros(n)
        sta_res = _make_sta_result(p_range=201, dt=dt)
        ac_res = compute_ac(current, sta_res, dt)
        np.testing.assert_array_equal(ac_res.t_axis, sta_res.t_axis)

    def test_constant_signal_dc_removed(self):
        """Igor's Correlate/NODC removes the mean, so a constant gives AC = 0.

        ``/NODC`` means "no DC": the mean is subtracted before correlating
        (the result is the autocovariance), so a constant signal c has
        AC(tau) = 0 at every lag, not c^2.
        """
        dt = 1e-4
        n = 50_000
        c = 3.0
        current = c * np.ones(n)
        sta_res = _make_sta_result(p_range=101, dt=dt)
        ac_res = compute_ac(current, sta_res, dt)

        np.testing.assert_allclose(ac_res.ac, 0.0, atol=1e-12)

    def test_dc_offset_does_not_change_ac(self):
        """Adding a constant offset to the current must leave the AC unchanged."""
        dt = 1e-4
        n = 50_000
        noise = np.random.default_rng(7).standard_normal(n)
        sta_res = _make_sta_result(p_range=101, dt=dt)

        ac_plain = compute_ac(noise, sta_res, dt).ac
        ac_offset = compute_ac(noise + 3.0, sta_res, dt).ac

        np.testing.assert_allclose(ac_offset, ac_plain, rtol=1e-9, atol=1e-12)
        # Zero lag equals the population variance (autocovariance at lag 0).
        center = len(ac_offset) // 2
        assert ac_offset[center] == pytest.approx(np.var(noise, ddof=0), rel=1e-9)

    def test_variance_and_duration_metadata(self):
        """Metadata should correctly report variance and duration."""
        dt = 1e-4
        n = 100_000
        rng = np.random.default_rng(5)
        current = 2.0 * rng.standard_normal(n) + 1.0

        sta_res = _make_sta_result(p_range=101, dt=dt)
        ac_res = compute_ac(current, sta_res, dt)

        assert ac_res.variance == pytest.approx(np.var(current, ddof=0), rel=1e-10)
        assert ac_res.duration == pytest.approx(n * dt, rel=1e-10)

    def test_sinusoidal_ac_shape(self):
        """AC of a sinusoid should be a cosine."""
        freq = 10.0
        dt = 1e-4
        duration = 20.0
        n = int(duration / dt)
        t = np.arange(n) * dt
        current = np.sin(2 * np.pi * freq * t)

        sta_res = _make_sta_result(p_range=2001, dt=dt, duration=duration)
        ac_res = compute_ac(current, sta_res, dt)

        # Expected: 0.5 * cos(2*pi*f*tau) for a full-period sinusoid
        expected = 0.5 * np.cos(2 * np.pi * freq * ac_res.t_axis)
        corr = np.corrcoef(ac_res.ac, expected)[0, 1]
        assert corr > 0.99, f"Correlation with expected cosine: {corr:.4f}"

    def test_integration_with_compute_sta(self):
        """compute_ac should work directly with a real STAResult."""
        dt = 1e-4
        duration = 10.0
        n = int(duration / dt)
        rng = np.random.default_rng(99)
        current = rng.standard_normal(n)
        spike_times = np.arange(1.0, 9.0, 0.1)

        sta_res = compute_sta(current, spike_times, dt, range_s=0.5)
        ac_res = compute_ac(current, sta_res, dt)

        assert len(ac_res.ac) == len(sta_res.sta)
        np.testing.assert_array_equal(ac_res.t_axis, sta_res.t_axis)


# ---------------------------------------------------------------------------
# average_acs
# ---------------------------------------------------------------------------


class TestAverageAcs:
    """Tests for average_acs."""

    def test_single_ac_roundtrip(self):
        """Averaging a single AC should recover the original."""
        dt = 1e-4
        n = 100_000
        rng = np.random.default_rng(10)
        current = rng.standard_normal(n)

        sta_res = _make_sta_result(p_range=201, dt=dt)
        ac_res = compute_ac(current, sta_res, dt)
        avg = average_acs([ac_res])

        # scaled = (ac / var * dur) / dur * var = ac
        np.testing.assert_allclose(avg.ac, ac_res.ac, rtol=1e-10)

    def test_two_identical_acs(self):
        """Averaging two identical ACs should return the same AC."""
        dt = 1e-4
        n = 100_000
        rng = np.random.default_rng(11)
        current = rng.standard_normal(n)

        sta_res = _make_sta_result(p_range=201, dt=dt)
        ac_res = compute_ac(current, sta_res, dt)
        avg = average_acs([ac_res, ac_res])

        np.testing.assert_allclose(avg.ac, ac_res.ac, rtol=1e-10)

    def test_duration_weighting(self):
        """Longer trials should contribute proportionally more."""
        dt = 1e-4
        t_axis = np.arange(101) * dt - 50 * dt

        ac_short = ACResult(
            ac=np.ones(101),
            t_axis=t_axis,
            dt=dt,
            variance=1.0,
            duration=1.0,
        )
        ac_long = ACResult(
            ac=3.0 * np.ones(101),
            t_axis=t_axis,
            dt=dt,
            variance=1.0,
            duration=9.0,
        )

        avg = average_acs([ac_short, ac_long])

        # weighted avg = (1*1 + 3*9)/10 = 2.8, then * avg_var=1 => 2.8
        expected_val = (1.0 * 1.0 + 3.0 * 9.0) / 10.0
        np.testing.assert_allclose(avg.ac, expected_val, atol=1e-12)

    def test_variance_weighting(self):
        """Trials with different variances should be normalised correctly."""
        dt = 1e-4
        t_axis = np.arange(51) * dt - 25 * dt

        # Two ACs with same duration but different variance
        ac1 = ACResult(
            ac=2.0 * np.ones(51),  # already has units of variance
            t_axis=t_axis,
            dt=dt,
            variance=2.0,
            duration=5.0,
        )
        ac2 = ACResult(
            ac=4.0 * np.ones(51),
            t_axis=t_axis,
            dt=dt,
            variance=4.0,
            duration=5.0,
        )

        avg = average_acs([ac1, ac2])

        # normalised: ac1/var1 = 1.0, ac2/var2 = 1.0  => avg_normalised = 1.0
        # avg_variance = (2*5 + 4*5)/10 = 3.0
        # scaled = 1.0 * 3.0 = 3.0
        np.testing.assert_allclose(avg.ac, 3.0, atol=1e-12)
        assert avg.variance == pytest.approx(3.0)

    def test_empty_list_raises(self):
        with pytest.raises(ValueError, match="must not be empty"):
            average_acs([])

    def test_total_duration(self):
        """Averaged AC should accumulate total duration."""
        dt = 1e-4
        t_axis = np.arange(51) * dt - 25 * dt
        acs = [
            ACResult(
                ac=np.zeros(51), t_axis=t_axis, dt=dt, variance=1.0, duration=d
            )
            for d in [1.0, 2.0, 3.0]
        ]
        avg = average_acs(acs)
        assert avg.duration == pytest.approx(6.0)
