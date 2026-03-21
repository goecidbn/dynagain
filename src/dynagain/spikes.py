"""Spike detection and statistics.

Ports of Igor Pro functions from SpikeAnalysis_aNNe.ipf:
- ReturnSpikeTimeWave -> detect_spikes
- SpikeStats          -> spike_stats
- ReturnLocalCV       -> local_cv
- ReturnCV            -> coefficient_of_variation
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy.signal import resample

from dynagain._types import SpikeDetectionResult, SpikeStatsResult


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _find_rising_crossings(
    voltage: np.ndarray,
    dt: float,
    t_offset: float,
    threshold: float,
    min_isi: float,
) -> np.ndarray:
    """Find rising-edge threshold crossings with sub-sample interpolation.

    Equivalent to Igor ``FindLevels /EDGE=1 /M=(MinISI)``.
    Returns crossing times in seconds.
    """
    below = voltage[:-1] <= threshold
    above = voltage[1:] > threshold
    crossings = np.where(below & above)[0]

    if crossings.size == 0:
        return np.empty(0, dtype=np.float64)

    # sub-sample interpolation for each crossing
    fracs = (threshold - voltage[crossings]) / (
        voltage[crossings + 1] - voltage[crossings]
    )
    times = t_offset + (crossings + fracs) * dt

    # enforce MinISI
    if min_isi > 0 and times.size > 1:
        kept = [times[0]]
        for t in times[1:]:
            if t - kept[-1] >= min_isi:
                kept.append(t)
        times = np.array(kept, dtype=np.float64)

    return times


def _rate_positive_filter(
    voltage: np.ndarray,
    spike_times: np.ndarray,
    dt: float,
    t_offset: float,
) -> np.ndarray:
    """Remove spike candidates where the local trend is not upward.

    Igor checks ``InWave[x2pnt(spike)+4] > InWave[x2pnt(spike)-4]``.
    """
    if spike_times.size == 0:
        return spike_times
    n = len(voltage)
    indices = np.round((spike_times - t_offset) / dt).astype(int)
    keep = []
    for i, idx in enumerate(indices):
        hi = min(idx + 4, n - 1)
        lo = max(idx - 4, 0)
        if voltage[hi] > voltage[lo]:
            keep.append(i)
    return spike_times[np.array(keep, dtype=int)] if keep else np.empty(0, dtype=np.float64)


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------

def detect_spikes(
    voltage: np.ndarray,
    dt: float,
    t_offset: float = 0.0,
    v_threshold: float = 0.0,
    min_isi: float = 0.002,
    rate_thresh_onset: float = 30.0,
    rate_positive: bool = False,
) -> SpikeDetectionResult:
    """Detect spikes in a voltage trace.

    Follows Igor ``ReturnSpikeTimeWave``:

    1. Quick check that voltage exceeds *v_threshold*.
    2. Health check: max ``|dV/dt|`` < 4000 V/s.
    3. Find rising-edge crossings of *v_threshold* with sub-sample
       interpolation, enforcing *min_isi*.
    4. Optionally filter by local rate-positive criterion.

    Args:
        voltage: Membrane voltage in **volts**.
        dt: Sampling interval in seconds.
        t_offset: Time of the first sample (seconds).
        v_threshold: Voltage threshold for crossing detection (V).
        min_isi: Minimum inter-spike interval (seconds).
        rate_thresh_onset: Rate threshold for onset detection (V/s), passed
            through to ``spike_stats`` when called downstream.
        rate_positive: If True, reject candidates where the local slope is
            not positive.

    Returns:
        SpikeDetectionResult
    """
    # Quick check: any threshold crossings possible?
    if np.nanmax(voltage) < v_threshold:
        return SpikeDetectionResult(
            spike_times=np.empty(0, dtype=np.float64),
            n_spikes=0,
            v_threshold=v_threshold,
            min_isi=min_isi,
        )

    # Health check: dV/dt should not exceed 4000 V/s in absolute value
    dvdt = np.diff(voltage) / dt
    if np.nanmax(np.abs(dvdt)) > 4000.0:
        warnings.warn(
            "Presumed artefact: max |dV/dt| exceeds 4000 V/s.",
            RuntimeWarning,
            stacklevel=2,
        )
        return SpikeDetectionResult(
            spike_times=np.empty(0, dtype=np.float64),
            n_spikes=0,
            v_threshold=v_threshold,
            min_isi=min_isi,
        )

    spike_times = _find_rising_crossings(voltage, dt, t_offset, v_threshold, min_isi)

    if rate_positive:
        spike_times = _rate_positive_filter(voltage, spike_times, dt, t_offset)

    return SpikeDetectionResult(
        spike_times=spike_times,
        n_spikes=len(spike_times),
        v_threshold=v_threshold,
        min_isi=min_isi,
    )


# ---------------------------------------------------------------------------
# Spike statistics
# ---------------------------------------------------------------------------

def spike_stats(
    voltage: np.ndarray,
    spike_times: np.ndarray,
    dt: float,
    t_offset: float = 0.0,
    rate_thresh: float = 30.0,
) -> SpikeStatsResult:
    """Compute per-spike statistics.

    Follows Igor ``SpikeStats``.  For every spike the function:

    * Extracts a +/-2 ms window (clipped to neighbouring spikes).
    * Upsamples via ``scipy.signal.resample`` (sinc interpolation).
    * Differentiates *before* upsampling (less oscillation).
    * Finds the onset threshold by searching backward from the dV/dt peak
      for the crossing of *rate_thresh*.
    * Computes phase slope, peak voltage, max rate of rise, FWHM, AHP, ISI.

    Args:
        voltage: Membrane voltage in volts.
        spike_times: Spike times in seconds.
        dt: Sampling interval in seconds.
        t_offset: Time of the first sample in seconds.
        rate_thresh: Rate threshold in V/s.

    Returns:
        SpikeStatsResult
    """
    n_spikes = len(spike_times)
    n_pts = len(voltage)
    t_end = t_offset + (n_pts - 1) * dt

    upsample_fac = max(1, round(100_000 * dt))  # Igor: max(1,round(100000*dt))
    slope_max = 3_000_000.0

    # Pre-allocate output arrays
    thresh_v = np.full(n_spikes, np.nan)
    onset_t = np.full(n_spikes, np.nan)
    phase_slope = np.full(n_spikes, np.nan)
    peak_v = np.full(n_spikes, np.nan)
    max_rr = np.full(n_spikes, np.nan)
    v_max_rr = np.full(n_spikes, np.nan)
    min_rr = np.full(n_spikes, np.nan)
    fwhm_arr = np.full(n_spikes, np.nan)
    ahp_arr = np.full(n_spikes, np.nan)
    ahp_del = np.full(n_spikes, np.nan)
    isi_arr = np.full(n_spikes, np.nan)

    def _time_to_idx(t: float) -> int:
        return int(round((t - t_offset) / dt))

    def _findlevel_rising(wave: np.ndarray, level: float, start: int, stop: int):
        """Find rising edge crossing between indices *start* and *stop*.

        Returns interpolated fractional index or None.
        """
        if start <= stop:
            rng = range(start, stop)
            for i in rng:
                if wave[i] <= level < wave[i + 1]:
                    frac = (level - wave[i]) / (wave[i + 1] - wave[i])
                    return i + frac
        else:
            # search backwards
            for i in range(start, stop, -1):
                if i - 1 < 0:
                    break
                if wave[i - 1] <= level < wave[i]:
                    frac = (level - wave[i - 1]) / (wave[i] - wave[i - 1])
                    return (i - 1) + frac
        return None

    def _findlevel_falling(wave: np.ndarray, level: float, start: int, stop: int):
        """Find falling edge crossing between indices *start* and *stop*."""
        for i in range(start, min(stop, len(wave) - 1)):
            if wave[i] >= level > wave[i + 1]:
                frac = (wave[i] - level) / (wave[i] - wave[i + 1])
                return i + frac
        return None

    def _findlevel_rising_time(wave: np.ndarray, t_axis: np.ndarray, level: float,
                               t_start: float, t_end_: float):
        """Rising edge crossing in time domain."""
        i0 = max(0, int(np.searchsorted(t_axis, t_start)))
        i1 = min(len(wave) - 2, int(np.searchsorted(t_axis, t_end_)))
        for i in range(i0, i1 + 1):
            if wave[i] <= level < wave[i + 1]:
                frac = (level - wave[i]) / (wave[i + 1] - wave[i])
                return t_axis[i] + frac * (t_axis[i + 1] - t_axis[i])
        return None

    def _findlevel_falling_time(wave: np.ndarray, t_axis: np.ndarray, level: float,
                                t_start: float, t_end_: float):
        """Falling edge crossing in time domain."""
        i0 = max(0, int(np.searchsorted(t_axis, t_start)))
        i1 = min(len(wave) - 2, int(np.searchsorted(t_axis, t_end_)))
        for i in range(i0, i1 + 1):
            if wave[i] >= level > wave[i + 1]:
                frac = (wave[i] - level) / (wave[i] - wave[i + 1])
                return t_axis[i] + frac * (t_axis[i + 1] - t_axis[i])
        return None

    for sp in range(n_spikes):
        s_pnt = _time_to_idx(spike_times[sp])

        # ---- window: +/- 2 ms clipped to neighbours ----
        if sp > 0:
            n_before = int(min(0.002, spike_times[sp] - spike_times[sp - 1]) / dt)
        else:
            n_before = int(0.002 / dt)
        if sp + 1 < n_spikes:
            n_after = int(min(0.002, spike_times[sp + 1] - spike_times[sp]) / dt)
        else:
            n_after = int(0.002 / dt)

        i_lo = max(s_pnt - n_before, 0)
        i_hi = min(s_pnt - 1 + n_after, n_pts - 1)
        if i_hi <= i_lo:
            continue

        chunk = voltage[i_lo : i_hi + 1].copy()
        n_chunk = len(chunk)

        # Upsample voltage (sinc reconstruction)
        n_up = n_chunk * upsample_fac
        chunk_us = resample(chunk, n_up)

        # Differentiate ORIGINAL then upsample (Igor approach: less oscillation)
        dv_orig = np.diff(chunk) / dt
        n_dv_up = max(len(dv_orig) * upsample_fac, 1)
        dv_us = resample(dv_orig, n_dv_up)

        # Time axes for upsampled arrays
        t_start_chunk = t_offset + i_lo * dt
        dt_us = (n_chunk * dt) / n_up
        dt_dv_us = (len(dv_orig) * dt) / n_dv_up

        # --- max rate of rise and voltage there ---
        i_max_dv = int(np.argmax(dv_us))
        max_rr[sp] = dv_us[i_max_dv]
        # map dv index to voltage index (dv is half-sample shifted in original,
        # but after upsampling both have compatible indexing)
        v_idx = min(i_max_dv, n_up - 1)
        v_max_rr[sp] = chunk_us[v_idx]

        # --- threshold: search backwards from dV/dt peak for rate_thresh crossing ---
        cross = _findlevel_rising(dv_us, rate_thresh, i_max_dv, 0)
        if cross is not None:
            # linear interpolation of voltage at that fractional index
            fl = int(np.floor(cross))
            cl = min(fl + 1, n_up - 1)
            frac = cross - fl
            thresh_v[sp] = chunk_us[fl] + (chunk_us[cl] - chunk_us[fl]) * frac

            # phase slope: d(dV/dt)/dV at the threshold crossing
            # Igor: Differentiate dV/dt w.r.t. upsampled voltage -> gives d(dV/dt)/dV
            if len(dv_us) > 1 and len(chunk_us) > 1:
                # Compute d(dV/dt)/dV ~ (d(dV/dt)/dt) / (dV/dt) at the crossing
                d2v = np.diff(dv_us) / dt_dv_us  # d(dV/dt)/dt
                # dV/dt at crossing point
                dvdt_at_cross = rate_thresh  # by definition, that is the crossing value
                if dvdt_at_cross != 0.0:
                    # d(dV/dt)/dV = d(dV/dt)/dt / (dV/dt)
                    idx_d2v = min(int(round(cross)), len(d2v) - 1)
                    idx_d2v = max(idx_d2v, 0)
                    ps = d2v[idx_d2v] / dvdt_at_cross
                    if ps < 0:
                        ps = np.nan
                    elif ps > slope_max:
                        ps = np.nan
                    phase_slope[sp] = ps

            # onset time
            onset_t[sp] = t_start_chunk + cross * dt_dv_us

        # --- peak voltage ---
        peak_v[sp] = np.max(chunk_us)

        # --- extended window for FWHM, minRate, AHP ---
        if np.isnan(thresh_v[sp]):
            # cannot compute FWHM without threshold
            hm = np.nan
            min_amp = -0.02
        else:
            hm = thresh_v[sp] + 0.5 * (peak_v[sp] - thresh_v[sp])
            min_amp = thresh_v[sp]

        # Determine time after spike for extended window
        if sp + 1 < n_spikes:
            t_after_avail = spike_times[sp + 1] - spike_times[sp]
        else:
            t_after_avail = t_end - spike_times[sp]

        # Find where threshold is re-crossed from above (falling edge)
        t_recross = _findlevel_falling_time(
            voltage,
            t_offset + np.arange(n_pts) * dt,
            thresh_v[sp] if not np.isnan(thresh_v[sp]) else v_threshold if False else np.nan,
            spike_times[sp],
            spike_times[sp] + t_after_avail,
        ) if not np.isnan(thresh_v[sp]) else None

        if t_recross is not None:
            t_after = t_recross - spike_times[sp]
            if sp == n_spikes - 1:
                t_after += min(0.005, t_end - spike_times[sp])
            else:
                t_after += min(0.005, spike_times[sp + 1] - spike_times[sp] - 0.001)
        else:
            if sp + 1 < n_spikes:
                t_after = 0.5 * (spike_times[sp + 1] - spike_times[sp])
            else:
                t_after = t_end - spike_times[sp]

        # Extended chunk for min rate & FWHM
        if sp > 0:
            n_before_ext = int(min(0.002, spike_times[sp] - spike_times[sp - 1]) / dt)
        else:
            n_before_ext = int(0.002 / dt)
        n_after_ext = int(t_after / dt)

        i_lo_ext = max(s_pnt - n_before_ext, 0)
        i_hi_ext = min(s_pnt - 1 + n_after_ext, n_pts - 1)
        if i_hi_ext <= i_lo_ext:
            continue

        chunk_ext = voltage[i_lo_ext : i_hi_ext + 1].copy()
        n_ext = len(chunk_ext)

        # differentiate original then upsample
        dv_ext_orig = np.diff(chunk_ext) / dt
        n_dv_ext_up = max(len(dv_ext_orig) * upsample_fac, 1)
        dv_ext_us = resample(dv_ext_orig, n_dv_ext_up)
        n_ext_up = n_ext * upsample_fac
        chunk_ext_us = resample(chunk_ext, n_ext_up)

        t_start_ext = t_offset + i_lo_ext * dt
        dt_ext_us = (n_ext * dt) / n_ext_up

        # min rate of rise
        min_rr[sp] = np.min(dv_ext_us)

        # FWHM
        if not np.isnan(hm):
            # time axis for upsampled extended chunk
            t_ext_us = t_start_ext + np.arange(n_ext_up) * dt_ext_us
            # rising crossing of HM near spike time
            t_up_cross = _findlevel_rising_time(
                chunk_ext_us, t_ext_us, hm,
                spike_times[sp] - 0.0015, spike_times[sp] + 0.0015,
            )
            if t_up_cross is not None:
                t_down_cross = _findlevel_falling_time(
                    chunk_ext_us, t_ext_us, hm,
                    t_up_cross + 1e-5, t_up_cross + t_after,
                )
                if t_down_cross is not None:
                    fwhm_arr[sp] = t_down_cross - t_up_cross

        # AHP: after threshold re-crossing, find zero crossing of smoothed dV/dt
        if t_recross is not None:
            # Use the original-resolution extended chunk for AHP
            dv_ext_raw = np.diff(chunk_ext) / dt
            # Box smooth with window ~ 0.2 ms
            box_half = max(1, int(round(2e-4 / dt / 2)))
            box_width = 2 * box_half + 1
            if box_width <= len(dv_ext_raw):
                kernel = np.ones(box_width) / box_width
                dv_smoothed = np.convolve(dv_ext_raw, kernel, mode="same")
            else:
                dv_smoothed = dv_ext_raw.copy()

            t_raw = t_start_ext + (np.arange(len(dv_ext_raw)) + 0.5) * dt
            zc = _findlevel_rising_time(dv_smoothed, t_raw, 0.0, t_recross, t_end)
            if zc is not None:
                ahp_del[sp] = zc - t_recross
                # AHP voltage at that time from original data
                ahp_idx = min(int(round((zc - t_start_ext) / dt)), n_ext - 1)
                ahp_idx = max(ahp_idx, 0)
                ahp_arr[sp] = chunk_ext[ahp_idx]

    # ISI: first entry NaN, rest = spike_times[i] - spike_times[i-1]
    if n_spikes > 1:
        isi_arr[1:] = np.diff(spike_times)

    # Summary statistics
    _thresh_clean = thresh_v[~np.isnan(thresh_v)]
    mean_thresh = float(np.mean(_thresh_clean)) if _thresh_clean.size > 0 else np.nan
    _slope_clean = phase_slope[~np.isnan(phase_slope)]
    med_slope = float(np.median(_slope_clean)) if _slope_clean.size > 0 else np.nan
    mean_peak = float(np.nanmean(peak_v))
    mean_rate_val = float(n_spikes / (n_pts * dt)) if n_pts * dt > 0 else 0.0

    lv = local_cv(spike_times)
    cv = coefficient_of_variation(spike_times)

    return SpikeStatsResult(
        threshold_voltage=thresh_v,
        onset_time=onset_t,
        phase_slope=phase_slope,
        peak_voltage=peak_v,
        max_rate_of_rise=max_rr,
        v_at_max_rate=v_max_rr,
        min_rate_of_rise=min_rr,
        fwhm=fwhm_arr,
        ahp=ahp_arr,
        ahp_delay=ahp_del,
        isi=isi_arr,
        local_cv=lv,
        cv=cv,
        mean_threshold=mean_thresh,
        median_phase_slope=med_slope,
        mean_peak_voltage=mean_peak,
        mean_rate=mean_rate_val,
    )


# ---------------------------------------------------------------------------
# ISI variability measures
# ---------------------------------------------------------------------------

def local_cv(spike_times: np.ndarray) -> float:
    """Local variation of inter-spike intervals (Shinomoto 2009).

    LV = (3 / (n-2)) * sum( ((ISI_i - ISI_{i+1}) / (ISI_i + ISI_{i+1}))^2 )

    where *n* is the number of spikes and ISI_i = spike_times[i+1] - spike_times[i].

    Args:
        spike_times: Spike times in seconds.

    Returns:
        LV value.  Returns ``nan`` if fewer than 3 spikes.
    """
    n = len(spike_times)
    if n < 3:
        return float("nan")

    isi = np.diff(spike_times)
    terms = ((isi[:-1] - isi[1:]) / (isi[:-1] + isi[1:])) ** 2
    lv = (3.0 / (n - 2)) * np.sum(terms)
    return float(lv)


def coefficient_of_variation(spike_times: np.ndarray) -> float:
    """Coefficient of variation of inter-spike intervals.

    CV = std(ISI) / mean(ISI)

    Args:
        spike_times: Spike times in seconds.

    Returns:
        CV value.  Returns 0 if fewer than 2 spikes.
    """
    if len(spike_times) < 2:
        return 0.0
    isi = np.diff(spike_times)
    m = np.mean(isi)
    if m == 0:
        return 0.0
    return float(np.std(isi, ddof=0) / m)
