"""Spike-triggered average (STA) computation and averaging.

Ported from Igor Pro ``STAfromAnalogueWORKER`` and ``AvgSTA_ThreadSafe``
in *DynamicGainAnalysis_aNNe.ipf*.
"""

from __future__ import annotations

import numpy as np

from dynagain._types import STAResult


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def compute_sta(
    current: np.ndarray,
    spike_times: np.ndarray,
    dt: float,
    t_offset: float = 0.0,
    range_s: float = 1.0,
    norm_exponent: int = 1,
) -> STAResult:
    """Compute the spike-triggered average of *current* around *spike_times*.

    Args:
        current: The analogue input (current) trace sampled at interval *dt*.
        spike_times: Spike times **in seconds**.  They are converted to sample
            indices via ``(spike_time - t_offset) / dt``.
        dt: Sampling interval in seconds.
        t_offset: Time of the first sample in *current* (default 0).
        range_s: Total temporal extent of the STA window in seconds (default 1).
            The actual window length in points is
            ``pRange = 2 * round(range_s / dt / 2) + 1`` (always odd).
        norm_exponent: Exponent applied to the input standard deviation when
            normalising the STA for later averaging (default 1).  ``1``
            normalises by SD, ``2`` normalises by variance.

    Returns:
        Dataclass with the STA waveform, time axis, and metadata.

    Note:
        Maps to Igor ``STAfromAnalogueWORKER`` (lines 854-998).
    """
    n_points = len(current)

    # Window size (always odd) -- matches Igor: 2*round(range/AT_deltaT/2)+1
    p_range = 2 * round(range_s / dt / 2) + 1
    half = (p_range - 1) // 2

    avg = np.zeros(p_range, dtype=np.float64)
    n_valid = 0

    for st in spike_times:
        # Convert spike time to index in the current array
        center = round((st - t_offset) / dt)
        p1 = center - half
        p2 = p1 + p_range - 1

        if p1 >= 0 and p2 < n_points:
            avg += current[p1 : p1 + p_range]
            n_valid += 1

    if n_valid < 1:
        raise ValueError("No valid spikes found (all too close to trace edges).")

    avg /= n_valid

    # Metadata (matches Igor Wavestats + wavenote)
    total_duration = n_points * dt
    spike_rate = n_valid / total_duration
    input_mean = float(np.mean(current))
    input_sd = float(np.std(current, ddof=0))

    # Time axis: from -(pRange-1)/2*dt to +(pRange-1)/2*dt
    t_axis = np.arange(p_range, dtype=np.float64) * dt - half * dt

    return STAResult(
        sta=avg,
        t_axis=t_axis,
        dt=dt,
        n_spikes=n_valid,
        spike_rate=spike_rate,
        duration=total_duration,
        input_mean=input_mean,
        input_sd=input_sd,
        norm_exponent=norm_exponent,
    )


def average_stas(
    sta_list: list[STAResult],
    norm_exponent: int = 1,
) -> STAResult:
    """Duration-weighted average of multiple STA results.

    Each STA is weighted by ``duration / sd**norm_exponent`` and the result
    is re-scaled so that the final *scaled* STA has physical units again.

    Args:
        sta_list: Individual per-trial STAs to average.
        norm_exponent: Exponent of SD used during normalisation (default 1).

    Returns:
        Averaged (and re-scaled) STA.

    Note:
        Maps to Igor ``AvgSTA_ThreadSafe`` (lines 598-668).
    """
    if not sta_list:
        raise ValueError("sta_list must not be empty.")

    # Use the first STA as a template for shape / time axis
    template = sta_list[0]
    avg = np.zeros_like(template.sta, dtype=np.float64)
    avg_sd = 0.0
    total_duration = 0.0
    total_spikes = 0

    for sta in sta_list:
        sd_term = sta.input_sd ** norm_exponent
        avg += sta.sta / sd_term * sta.duration
        avg_sd += sd_term * sta.duration
        total_spikes += sta.n_spikes
        total_duration += sta.duration

    avg /= total_duration
    avg_sd /= total_duration

    # Re-scale to physical units (Igor: ``scaled *= AvgSD``)
    scaled = avg * avg_sd

    spike_rate = total_spikes / total_duration if total_duration > 0 else 0.0

    return STAResult(
        sta=scaled,
        t_axis=template.t_axis.copy(),
        dt=template.dt,
        n_spikes=total_spikes,
        spike_rate=spike_rate,
        duration=total_duration,
        input_mean=np.nan,  # not meaningful for averaged STA
        input_sd=avg_sd,
        norm_exponent=norm_exponent,
    )
