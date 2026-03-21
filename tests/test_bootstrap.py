"""Tests for dynagain.bootstrap -- prepare_spike_list, balanced_shuffle,
cyclic_shift, bootstrap_sta_derived_gain."""

from __future__ import annotations

import numpy as np
import pytest

from dynagain._types import ACResult, BootstrapResult, GainResult, STAResult
from dynagain.bootstrap import (
    balanced_shuffle,
    bootstrap_sta_derived_gain,
    cyclic_shift,
    prepare_spike_list,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_synthetic(
    duration: float = 1.0,
    dt: float = 1e-3,
    sta_half_width: float = 0.02,
    spike_rate: float = 10.0,
) -> tuple[STAResult, ACResult]:
    """Minimal synthetic STA and AC, matching the pattern in test_gain.py."""
    n_half = int(0.1 / dt)  # +/- 100 ms window
    n = 2 * n_half + 1
    t_axis = np.arange(-n_half, n_half + 1) * dt

    sta_wave = np.exp(-0.5 * (t_axis / sta_half_width) ** 2)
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


def _make_gain_result(sta: STAResult, ac: ACResult) -> GainResult:
    """Build a real GainResult via compute_gain for use in bootstrap tests."""
    from dynagain.gain import compute_gain

    return compute_gain(sta, ac, max_freq_points=20)


# ---------------------------------------------------------------------------
# prepare_spike_list
# ---------------------------------------------------------------------------


class TestPrepareSpikeList:
    """Verify filtering of spikes close to trace edges."""

    def test_all_spikes_in_range(self):
        """All spikes well within the trace should be kept."""
        dt = 0.001
        n_pts = 2000  # 2-second trace
        current = np.zeros(n_pts)
        spike_times = np.array([0.6, 0.8, 1.0, 1.2])

        idx, counts = prepare_spike_list([spike_times], [current], dt, range_s=1.0)

        assert counts[0] == 4
        np.testing.assert_array_equal(idx, np.arange(4))

    def test_edge_spikes_removed(self):
        """Spikes within range_s/2 of either edge should be excluded."""
        dt = 0.001
        n_pts = 2000  # 2 s
        current = np.zeros(n_pts)
        # range_s=1.0 → half_range=0.5
        # duration = 2.0 → valid window [0.5, 1.5]
        spike_times = np.array([0.1, 0.5, 1.0, 1.5, 1.9])

        idx, counts = prepare_spike_list([spike_times], [current], dt, range_s=1.0)

        # 0.1 < 0.5 → excluded; 1.9 > 1.5 → excluded
        assert counts[0] == 3
        np.testing.assert_array_equal(idx, np.array([1, 2, 3]))

    def test_no_spikes_valid(self):
        """If all spikes are near edges, counts should be zero."""
        dt = 0.001
        current = np.zeros(1000)  # 1 s
        spike_times = np.array([0.1, 0.9])  # both within half_range of edges

        idx, counts = prepare_spike_list([spike_times], [current], dt, range_s=1.0)

        assert counts[0] == 0
        assert len(idx) == 0

    def test_multiple_trials(self):
        """Counts and indices are concatenated across trials."""
        dt = 0.001
        c1 = np.zeros(2000)  # 2 s
        c2 = np.zeros(3000)  # 3 s
        st1 = np.array([0.6, 1.0])  # both valid
        st2 = np.array([0.1, 1.5, 2.0])  # only 1.5 and 2.0 valid

        idx, counts = prepare_spike_list([st1, st2], [c1, c2], dt, range_s=1.0)

        assert list(counts) == [2, 2]
        assert len(idx) == 4

    def test_boundary_inclusive(self):
        """Spikes exactly at half_range and duration - half_range are kept."""
        dt = 0.001
        current = np.zeros(2000)  # 2 s
        spike_times = np.array([0.5, 1.5])

        idx, counts = prepare_spike_list([spike_times], [current], dt, range_s=1.0)

        assert counts[0] == 2

    def test_custom_range_s(self):
        """Smaller range_s means tighter valid window expands."""
        dt = 0.001
        current = np.zeros(1000)  # 1 s
        spike_times = np.array([0.15, 0.5, 0.85])

        # range_s=0.2 → half_range=0.1 → valid [0.1, 0.9]
        idx, counts = prepare_spike_list(
            [spike_times], [current], dt, range_s=0.2
        )
        assert counts[0] == 3


# ---------------------------------------------------------------------------
# balanced_shuffle
# ---------------------------------------------------------------------------


class TestBalancedShuffle:
    """Verify the balanced bootstrap index matrix."""

    def test_each_spike_appears_n_rounds_times(self):
        """Every spike index must appear exactly n_rounds times overall."""
        index_wave = np.array([0, 1, 2, 3, 4])
        count_wave = np.array([5])
        n_rounds = 7
        rng = np.random.default_rng(42)

        matrix = balanced_shuffle(index_wave, count_wave, n_rounds, rng)

        for spike_idx in index_wave:
            assert np.sum(matrix == spike_idx) == n_rounds

    def test_output_shape(self):
        """Shape should be (n_total_spikes, n_rounds)."""
        index_wave = np.array([0, 1, 2])
        count_wave = np.array([3])
        n_rounds = 10
        rng = np.random.default_rng(0)

        matrix = balanced_shuffle(index_wave, count_wave, n_rounds, rng)

        assert matrix.shape == (3, 10)

    def test_multi_trial_balance(self):
        """Balance is maintained per trial block."""
        # Trial 1: indices [0,1], Trial 2: indices [0,1,2]
        index_wave = np.array([0, 1, 0, 1, 2])
        count_wave = np.array([2, 3])
        n_rounds = 4
        rng = np.random.default_rng(99)

        matrix = balanced_shuffle(index_wave, count_wave, n_rounds, rng)

        assert matrix.shape == (5, 4)

        # Trial 1 block (rows 0-1): each of [0,1] appears n_rounds times
        trial1_block = matrix[:2, :]
        for idx in [0, 1]:
            assert np.sum(trial1_block == idx) == n_rounds

        # Trial 2 block (rows 2-4): each of [0,1,2] appears n_rounds times
        trial2_block = matrix[2:, :]
        for idx in [0, 1, 2]:
            assert np.sum(trial2_block == idx) == n_rounds

    def test_values_are_valid_indices(self):
        """All values in the matrix should be valid spike indices."""
        index_wave = np.array([0, 1, 2, 3])
        count_wave = np.array([4])
        n_rounds = 5
        rng = np.random.default_rng(7)

        matrix = balanced_shuffle(index_wave, count_wave, n_rounds, rng)

        # All values should be in the original index set
        for r in range(n_rounds):
            assert set(matrix[:, r]).issubset(set(index_wave))

    def test_reproducibility(self):
        """Same seed produces the same matrix."""
        index_wave = np.array([0, 1, 2])
        count_wave = np.array([3])
        n_rounds = 6

        m1 = balanced_shuffle(index_wave, count_wave, n_rounds, np.random.default_rng(42))
        m2 = balanced_shuffle(index_wave, count_wave, n_rounds, np.random.default_rng(42))

        np.testing.assert_array_equal(m1, m2)


# ---------------------------------------------------------------------------
# cyclic_shift
# ---------------------------------------------------------------------------


class TestCyclicShift:
    """Verify cyclic-shift wrapping of spike times."""

    def test_no_wrap(self):
        """A small shift that doesn't push any spike past end_time."""
        st = np.array([1.0, 2.0, 3.0])
        result = cyclic_shift(st, delta=0.5, start_time=0.0, end_time=5.0)
        np.testing.assert_allclose(result, [1.5, 2.5, 3.5])

    def test_wrap_around(self):
        """Spikes shifted past end_time should wrap to the beginning."""
        st = np.array([1.0, 4.0])
        result = cyclic_shift(st, delta=2.0, start_time=0.0, end_time=5.0)
        # 1.0+2.0=3.0 (ok), 4.0+2.0=6.0 > 5.0 → 6.0-5.0=1.0
        np.testing.assert_allclose(sorted(result), [1.0, 3.0])

    def test_output_sorted(self):
        """Result should always be sorted."""
        st = np.array([0.5, 1.0, 4.5])
        result = cyclic_shift(st, delta=1.0, start_time=0.0, end_time=5.0)
        assert np.all(np.diff(result) >= 0)

    def test_preserves_count(self):
        """Number of spikes should not change."""
        st = np.array([1.0, 2.0, 3.0, 4.0])
        result = cyclic_shift(st, delta=3.5, start_time=0.0, end_time=5.0)
        assert len(result) == len(st)

    def test_default_boundaries(self):
        """When no boundaries given, defaults to min/max of spike_times."""
        st = np.array([2.0, 5.0, 8.0])
        # span = 8.0 - 2.0 = 6.0, delta=7.0 > span → delta = 7.0 - 6.0 = 1.0
        result = cyclic_shift(st, delta=7.0)
        # 2+1=3, 5+1=6, 8+1=9 > 8 → 9-6=3
        np.testing.assert_allclose(sorted(result), [3.0, 3.0, 6.0])

    def test_zero_shift(self):
        """A zero-delta shift should preserve spike times."""
        st = np.array([1.0, 3.0, 5.0])
        result = cyclic_shift(st, delta=0.0, start_time=0.0, end_time=6.0)
        np.testing.assert_allclose(result, st)

    def test_single_spike(self):
        """Zero span (single spike) should just return the spike."""
        st = np.array([3.0])
        result = cyclic_shift(st, delta=1.0)
        # span = 0, so the function returns early
        assert len(result) == 1

    def test_large_delta_modulo(self):
        """Delta larger than span wraps via modulo."""
        st = np.array([1.0, 2.0])
        # span=4, delta=9 → 9 - floor(9/4)*4 = 9-8 = 1
        result = cyclic_shift(st, delta=9.0, start_time=0.0, end_time=4.0)
        np.testing.assert_allclose(sorted(result), [2.0, 3.0])


# ---------------------------------------------------------------------------
# bootstrap_sta_derived_gain (smoke test)
# ---------------------------------------------------------------------------


class TestBootstrapStaDerivedGain:
    """Smoke tests with synthetic data -- keep n_rounds small for speed."""

    @staticmethod
    def _make_trial_data(
        duration: float = 2.0,
        dt: float = 1e-3,
        spike_rate: float = 20.0,
        seed: int = 0,
    ) -> tuple[list[np.ndarray], list[np.ndarray], float]:
        """Generate synthetic current traces and Poisson spike times."""
        rng = np.random.default_rng(seed)
        n_pts = int(duration / dt)
        current = rng.standard_normal(n_pts) * 0.5
        n_expected = int(spike_rate * duration)
        spike_times = np.sort(rng.uniform(0.0, duration, size=n_expected))
        return [spike_times], [current], dt

    def _build_inputs(self):
        """Create all required inputs for bootstrap_sta_derived_gain."""
        from dynagain.autocorrelation import compute_ac
        from dynagain.gain import compute_gain
        from dynagain.sta import average_stas, compute_sta

        spike_times_list, current_list, dt = self._make_trial_data()

        stas = []
        for st, cur in zip(spike_times_list, current_list):
            sta = compute_sta(cur, st, dt, range_s=0.5)
            stas.append(sta)
        avg_sta = average_stas(stas)

        ac = compute_ac(current_list[0], avg_sta, dt)
        gain = compute_gain(avg_sta, ac, max_freq_points=15)

        return spike_times_list, current_list, dt, gain, avg_sta, ac

    def test_returns_bootstrap_result(self):
        """Should return a BootstrapResult dataclass."""
        st_list, cur_list, dt, gain, avg_sta, ac = self._build_inputs()
        result = bootstrap_sta_derived_gain(
            st_list, cur_list, dt, gain, avg_sta, ac,
            n_rounds=5, range_s=0.5, n_jobs=1, seed=42,
        )
        assert isinstance(result, BootstrapResult)

    def test_freq_points_match(self):
        """freq_points in result should match those from the gain input."""
        st_list, cur_list, dt, gain, avg_sta, ac = self._build_inputs()
        result = bootstrap_sta_derived_gain(
            st_list, cur_list, dt, gain, avg_sta, ac,
            n_rounds=5, range_s=0.5, n_jobs=1, seed=42,
        )
        np.testing.assert_array_equal(result.freq_points, gain.freq_points)

    def test_ci_bounds_shape(self):
        """mag_lower/median/upper should all match freq_points length."""
        st_list, cur_list, dt, gain, avg_sta, ac = self._build_inputs()
        result = bootstrap_sta_derived_gain(
            st_list, cur_list, dt, gain, avg_sta, ac,
            n_rounds=5, range_s=0.5, n_jobs=1, seed=42,
        )
        n_freq = len(gain.freq_points)
        assert result.mag_lower.shape == (n_freq,)
        assert result.mag_median.shape == (n_freq,)
        assert result.mag_upper.shape == (n_freq,)

    def test_ci_ordering(self):
        """Lower CI should generally be <= upper CI (checked per freq)."""
        st_list, cur_list, dt, gain, avg_sta, ac = self._build_inputs()
        result = bootstrap_sta_derived_gain(
            st_list, cur_list, dt, gain, avg_sta, ac,
            n_rounds=5, range_s=0.5, n_jobs=1, seed=42,
        )
        finite = np.isfinite(result.mag_lower) & np.isfinite(result.mag_upper)
        assert np.all(result.mag_lower[finite] <= result.mag_upper[finite])

    def test_phase_ci_present(self):
        """In non-noise-floor mode, phase CIs should be present."""
        st_list, cur_list, dt, gain, avg_sta, ac = self._build_inputs()
        result = bootstrap_sta_derived_gain(
            st_list, cur_list, dt, gain, avg_sta, ac,
            n_rounds=5, range_s=0.5, n_jobs=1, seed=42,
            do_noise_floor=False,
        )
        assert result.phase_lower is not None
        assert result.phase_median is not None
        assert result.phase_upper is not None
        assert len(result.phase_lower) == len(gain.freq_points)

    def test_noise_floor_no_phase(self):
        """In noise-floor mode, phase CIs should be None."""
        st_list, cur_list, dt, gain, avg_sta, ac = self._build_inputs()
        result = bootstrap_sta_derived_gain(
            st_list, cur_list, dt, gain, avg_sta, ac,
            n_rounds=5, range_s=0.5, n_jobs=1, seed=42,
            do_noise_floor=True,
        )
        assert result.is_noise_floor is True
        assert result.phase_lower is None
        assert result.phase_median is None
        assert result.phase_upper is None

    def test_metadata_fields(self):
        """n_rounds, total_spikes, total_duration should be populated."""
        st_list, cur_list, dt, gain, avg_sta, ac = self._build_inputs()
        result = bootstrap_sta_derived_gain(
            st_list, cur_list, dt, gain, avg_sta, ac,
            n_rounds=5, range_s=0.5, n_jobs=1, seed=42,
        )
        assert result.n_rounds == 5
        assert result.total_spikes > 0
        assert result.total_duration > 0.0

    def test_empty_spikes_returns_nan(self):
        """If no spikes survive filtering, result should be all NaN."""
        dt = 0.001
        current = np.zeros(500)  # 0.5 s trace
        # All spikes at edges with range_s=1.0 → half_range=0.5 → nothing valid
        spike_times = np.array([0.1, 0.4])
        sta, ac = _make_synthetic()
        gain = _make_gain_result(sta, ac)

        result = bootstrap_sta_derived_gain(
            [spike_times], [current], dt, gain, sta, ac,
            n_rounds=3, range_s=1.0, n_jobs=1, seed=0,
        )
        assert isinstance(result, BootstrapResult)
        assert np.all(np.isnan(result.mag_median))
        assert result.total_spikes == 0  # all filtered out by edge check
