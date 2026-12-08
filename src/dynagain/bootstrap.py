"""Bootstrap confidence intervals for dynamic gain.

Reproduces Bootstrap_STA_DerivedGain, Shuffle_BST, CyclicShift,
and CreateFilteredGain from DynamicGainBootstrap_aNNe.ipf.
"""

from __future__ import annotations

import numpy as np
import scipy.fft
from joblib import Parallel, delayed

from dynagain._types import ACResult, BootstrapResult, GainResult, STAResult


def prepare_spike_list(
    spike_times_list: list[np.ndarray],
    current_list: list[np.ndarray],
    dt: float,
    range_s: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Identify usable spikes per trial and build index arrays.

    Spikes within range_s/2 of the trace edges are excluded.

    Args:
        spike_times_list: Spike times for each trial.
        current_list: Current traces for each trial.
        dt: Time step.
        range_s: STA window duration in seconds.

    Returns:
        A tuple of (index_wave, count_wave) where index_wave contains
        concatenated indices of usable spikes within each trial, and
        count_wave contains the number of usable spikes per trial.
    """
    all_indices = []
    counts = []
    half_range = range_s / 2.0

    for st, cur in zip(spike_times_list, current_list):
        duration = len(cur) * dt
        # Usable spikes: not too close to edges
        mask = (st >= half_range) & (st <= duration - half_range)
        usable_idx = np.where(mask)[0]
        all_indices.append(usable_idx)
        counts.append(len(usable_idx))

    index_wave = np.concatenate(all_indices) if all_indices else np.array([], dtype=int)
    count_wave = np.array(counts, dtype=int)
    return index_wave, count_wave


def balanced_shuffle(
    index_wave: np.ndarray,
    count_wave: np.ndarray,
    n_rounds: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Create balanced bootstrap index matrix.

    Each spike appears exactly n_rounds times across all rounds.

    Args:
        index_wave: Concatenated spike indices.
        count_wave: Number of usable spikes per trial.
        n_rounds: Number of bootstrap rounds.
        rng: Random number generator.

    Returns:
        Shape (n_total_spikes, n_rounds) array of indices into each trial's
        spike times.
    """
    n_total = len(index_wave)
    idx_matrix = np.empty((n_total, n_rounds), dtype=np.intp)

    previous = 0
    for length in count_wave:
        if length == 0:
            continue
        # Replicate indices n_rounds times, then shuffle
        trial_indices = index_wave[previous : previous + length]
        dummy = np.tile(trial_indices, n_rounds)
        rand_order = rng.permutation(len(dummy))
        shuffled = dummy[rand_order]
        # Fill matrix
        for r in range(n_rounds):
            idx_matrix[previous : previous + length, r] = shuffled[
                r * length : (r + 1) * length
            ]
        previous += length

    return idx_matrix


def cyclic_shift(
    spike_times: np.ndarray,
    delta: float,
    start_time: float | None = None,
    end_time: float | None = None,
) -> np.ndarray:
    """Cyclically shift spike times by delta.

    Args:
        spike_times: Sorted spike times.
        delta: Shift amount in seconds.
        start_time: Boundary for wrapping. Defaults to min of spike_times.
        end_time: Boundary for wrapping. Defaults to max of spike_times.

    Returns:
        Shifted and re-sorted spike times.
    """
    st = np.sort(spike_times.copy())
    if start_time is None:
        start_time = st[0]
    if end_time is None:
        end_time = st[-1]

    span = end_time - start_time
    if span <= 0:
        return st

    # Reduce delta to less than one full cycle
    if delta > span:
        delta -= np.floor(delta / span) * span

    st += delta

    # Wrap spikes beyond end_time
    over_mask = st > end_time
    st[over_mask] -= span

    return np.sort(st)


def _single_bootstrap_round(
    round_idx: int,
    idx_matrix: np.ndarray,
    count_wave: np.ndarray,
    spike_times_list: list[np.ndarray],
    current_list: list[np.ndarray],
    dt: float,
    range_s: float,
    norm_exponent: int,
    do_noise_floor: bool,
    earliest_st: float,
    latest_st: float,
    ac_fft: np.ndarray,
    freq_points: np.ndarray,
    width_fac: float,
    seed: int,
) -> np.ndarray:
    """Compute one bootstrap round: resample → STA → gain → filter.

    Uses the same ``split_before_fft`` and ``gauss_filter`` functions as the
    point-estimate pipeline in :mod:`dynagain.gain`, guaranteeing identical
    behaviour.

    Returns complex filtered gain at freq_points.
    """
    from dynagain.gain import gain_from_sta_ac_fft, split_before_fft
    from dynagain.sta import average_stas, compute_sta

    rng = np.random.default_rng(seed + round_idx)

    # --- 1. Build bootstrap STA from resampled spikes -----------------------
    stas = []
    previous = 0
    for trial_idx, (st_full, cur) in enumerate(
        zip(spike_times_list, current_list)
    ):
        length = count_wave[trial_idx]
        if length == 0:
            previous += length
            continue

        # Get resampled spike indices
        resampled_idx = idx_matrix[previous : previous + length, round_idx]
        resampled_st = st_full[resampled_idx]

        # Optionally cyclic shift for noise floor
        if do_noise_floor:
            # Match Igor: range = latestST - earliestST
            # shift = range/2 + enoise(range/2 - 1, 2) => uniform(1, range-1)
            # Igor's enoise(a) is uniform on [-|a|, |a|] for either sign of
            # a, but NumPy's uniform(low, high) raises when high < low.  The
            # half-width is negative when the spikes span less than 2 s, so
            # take its absolute value.  For spans >= 2 s this is the same
            # call as before, so seeded results are unchanged.
            span = latest_st - earliest_st
            half_width = abs(span / 2.0 - 1.0)
            shift = span / 2.0 + rng.uniform(-half_width, half_width)
            resampled_st = cyclic_shift(
                resampled_st, shift, earliest_st, latest_st
            )

        t_offset = 0.0

        # Compute STA for this bootstrap sample
        try:
            sta = compute_sta(
                cur,
                resampled_st,
                dt,
                t_offset=t_offset,
                range_s=range_s,
                norm_exponent=norm_exponent,
            )
            stas.append(sta)
        except ValueError:
            pass

        previous += length

    if not stas:
        return np.zeros(len(freq_points), dtype=complex)

    avg_sta = average_stas(stas, norm_exponent=norm_exponent)

    # --- 2. Split + FFT + gain + filter + phase correction ------------------
    # Uses the same gain_from_sta_ac_fft as compute_gain, guaranteeing
    # identical behaviour for gain division, Gaussian filtering, and
    # phase correction.
    sta_data = avg_sta.sta
    sta_t = avg_sta.t_axis

    if do_noise_floor:
        split_time = 0.0
    else:
        split_time = sta_t[int(np.argmax(sta_data))]

    sta_split = split_before_fft(sta_data, split_time, dt, sta_t[0])
    sta_fft = scipy.fft.rfft(sta_split)

    gf = gain_from_sta_ac_fft(
        sta_fft, ac_fft,
        spike_rate=avg_sta.spike_rate,
        split_time=split_time,
        dt=dt,
        trunc_len=len(sta_split),
        width_fac=width_fac,
        freq_points=freq_points,
    )

    return gf.complex_values


def bootstrap_sta_derived_gain(
    spike_times_list: list[np.ndarray],
    current_list: list[np.ndarray],
    dt: float,
    gain_result: GainResult,
    avg_sta: STAResult,
    avg_ac: ACResult,
    n_rounds: int = 200,
    do_noise_floor: bool = False,
    range_s: float = 1.0,
    norm_exponent: int = 1,
    width_fac: float = 1.0,
    n_jobs: int = -1,
    seed: int = 0,
) -> BootstrapResult:
    """Bootstrap confidence intervals for dynamic gain.

    Args:
        spike_times_list: Spike times per trial.
        current_list: Current traces per trial.
        dt: Time step.
        gain_result: Reference gain from the full dataset.
        avg_sta: Average STA from the full dataset.
        avg_ac: Average AC from the full dataset.
        n_rounds: Number of bootstrap rounds.
        do_noise_floor: If True, use cyclic shift for noise floor estimation.
        range_s: STA window duration.
        norm_exponent: STA normalization exponent.
        width_fac: Gaussian filter width factor.
        n_jobs: Number of parallel jobs (-1 for all cores minus one).
        seed: Random seed.

    Returns:
        BootstrapResult.
    """
    from dynagain.gain import split_before_fft

    rng = np.random.default_rng(seed)

    # Prepare spike lists
    index_wave, count_wave = prepare_spike_list(
        spike_times_list, current_list, dt, range_s
    )

    if len(index_wave) == 0:
        freq_points = gain_result.freq_points
        nans = np.full(len(freq_points), np.nan)
        return BootstrapResult(
            freq_points=freq_points,
            mag_lower=nans,
            mag_median=nans,
            mag_upper=nans,
            phase_lower=None,
            phase_median=None,
            phase_upper=None,
            n_rounds=n_rounds,
            is_noise_floor=do_noise_floor,
            total_spikes=0,
            total_duration=0.0,
        )

    # Balanced shuffle
    idx_matrix = balanced_shuffle(index_wave, count_wave, n_rounds, rng)

    # Prepare AC FFT for gain computation
    ac_split = split_before_fft(avg_ac.ac, 0.0, avg_ac.dt, avg_ac.t_axis[0])
    ac_fft = scipy.fft.rfft(ac_split)

    freq_points = gain_result.freq_points

    # Determine earliest/latest spike times for noise floor
    all_st = np.concatenate(spike_times_list)
    earliest_st = float(np.min(all_st)) if len(all_st) > 0 else 0.0
    latest_st = float(np.max(all_st)) if len(all_st) > 0 else 1.0

    # Run bootstrap rounds in parallel
    results = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(_single_bootstrap_round)(
            r,
            idx_matrix,
            count_wave,
            spike_times_list,
            current_list,
            dt,
            range_s,
            norm_exponent,
            do_noise_floor,
            earliest_st,
            latest_st,
            ac_fft,
            freq_points,
            width_fac,
            seed,
        )
        for r in range(n_rounds)
    )

    # Collect results: shape (n_freq, n_rounds) complex
    n_freqs = len(freq_points)
    boot_complex = np.array(results)  # (n_rounds, n_freqs)

    magnitudes = np.abs(boot_complex)  # (n_rounds, n_freqs)
    phases = np.angle(boot_complex)  # (n_rounds, n_freqs)

    # Reference gain phase for projection
    ref_phase = gain_result.phase

    if do_noise_floor:
        # Noise floor: sort magnitudes, use 90th/95th percentiles
        # to match Igor (lowerLimit=0.95, upperLimit=0.90).
        # mag_lower = 90th percentile (lower edge of noise band)
        # mag_upper = 95th percentile (upper edge of noise band)
        sorted_mags = np.sort(magnitudes, axis=0)
        mag_lower = sorted_mags[int((n_rounds - 1) * 0.90), :]
        mag_median = sorted_mags[n_rounds // 2, :]
        mag_upper = sorted_mags[int(n_rounds * 0.95), :]
        phase_lower = None
        phase_median = None
        phase_upper = None
    else:
        # CI mode: project onto reference gain direction
        projected = np.empty_like(magnitudes)
        for f in range(n_freqs):
            projected[:, f] = magnitudes[:, f] * np.cos(
                phases[:, f] - ref_phase[f]
            )

        sorted_proj = np.sort(projected, axis=0)
        mag_lower = sorted_proj[int(n_rounds * 0.025), :]
        mag_median = (
            sorted_proj[n_rounds // 2, :] + sorted_proj[max(0, n_rounds // 2 - 1), :]
        ) / 2.0
        mag_upper = sorted_proj[int((n_rounds - 1) * 0.975), :]

        # Phase CIs using Fisher (1993) second-order analysis, matching
        # Igor's StatsCircularMeans(phase, magnitude) with /ALPH=0.05/CI.
        #
        # Igor passes (phase, magnitude) pairs to StatsCircularMeans.
        # The magnitudes serve as "resultant lengths" (R_i) in Fisher's
        # second-order framework.  The CI of the mean direction is:
        #
        #   delta = arccos(1 - (sum_R - C) / C * (alpha^(-1/(q-1)) - 1))
        #
        # where:
        #   q     = number of samples (bootstrap rounds)
        #   R_i   = magnitude of each round
        #   C     = sum(R_i * cos(theta_i - theta_bar))  (projected sum)
        #   sum_R = sum(R_i)
        #   alpha = significance level (0.05)
        #
        # This gives the CI of the MEAN direction, not a prediction
        # interval — it shrinks as ~1/sqrt(q).

        alpha = 0.05

        phase_lower_arr = np.empty(n_freqs)
        phase_median_arr = np.empty(n_freqs)
        phase_upper_arr = np.empty(n_freqs)
        for f in range(n_freqs):
            R_i = magnitudes[:, f]  # "resultant lengths" (Igor col 1)
            ph = phases[:, f]
            q = len(ph)

            sum_R = np.sum(R_i)
            if sum_R > 0:
                # Magnitude-weighted circular mean
                mean_dir = np.angle(np.sum(R_i * np.exp(1j * ph)))
            else:
                mean_dir = 0.0

            phase_median_arr[f] = mean_dir

            # C = sum of magnitudes projected onto mean direction
            C = np.sum(R_i * np.cos(ph - mean_dir))

            if C > 0 and q > 1:
                # Fisher (1993) second-order CI.  The dispersion uses
                # 2*(sum_R - C) because circular variance V = 1-R relates
                # to circular SD² as sigma² = -2*ln(R) ≈ 2*(1-R).
                ratio = 2.0 * (sum_R - C) / C
                exponent = alpha ** (-1.0 / (q - 1)) - 1.0
                arg = 1.0 - ratio * exponent
                if -1.0 < arg < 1.0:
                    delta = np.arccos(arg)
                else:
                    delta = np.pi
            else:
                delta = np.pi

            phase_lower_arr[f] = mean_dir - delta
            phase_upper_arr[f] = mean_dir + delta

        phase_lower = phase_lower_arr
        phase_median = phase_median_arr
        phase_upper = phase_upper_arr

    total_spikes = sum(len(st) for st in spike_times_list)
    total_duration = sum(len(cur) * dt for cur in current_list)

    # Magnitude-weighted mean resultant length R per frequency point.
    # Matches Igor's StatsCircularMeans which uses magnitudes as weights.
    # R_w = |sum(mag_k * exp(j*phase_k))| / sum(mag_k)
    if not do_noise_floor:
        w_vectors = magnitudes * np.exp(1j * phases)  # (n_rounds, n_freqs)
        w_sums = np.sum(magnitudes, axis=0)            # (n_freqs,)
        w_sums = np.maximum(w_sums, 1e-30)
        mean_resultant = np.abs(np.sum(w_vectors, axis=0)) / w_sums
    else:
        mean_resultant = None

    return BootstrapResult(
        freq_points=freq_points,
        mag_lower=mag_lower,
        mag_median=mag_median,
        mag_upper=mag_upper,
        phase_lower=phase_lower,
        phase_median=phase_median,
        phase_upper=phase_upper,
        n_rounds=n_rounds,
        is_noise_floor=do_noise_floor,
        total_spikes=total_spikes,
        total_duration=total_duration,
        mean_resultant_length=mean_resultant,
    )
