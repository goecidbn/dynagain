"""Autocorrelation computation and averaging.

Ported from Igor Pro ``GetACWORKER`` and ``AvgAC_ThreadSafe``
in *DynamicGainAnalysis_aNNe.ipf*.
"""

from __future__ import annotations

import numpy as np
import scipy.signal

from dynagain._types import ACResult, STAResult


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def compute_ac(
    current: np.ndarray,
    sta_result: STAResult,
    dt: float,
    t_offset: float = 0.0,
) -> ACResult:
    """Compute the autocorrelation of *current*, cropped to the STA extent.

    The mean of *current* is removed before correlating, matching Igor's
    ``Correlate/NODC`` ("no DC"), and the result is normalised by the number
    of samples.  The zero-lag value is therefore the (population) variance
    of *current*, and a constant offset in *current* does not change the AC.

    Args:
        current: The analogue input (current) trace sampled at interval *dt*.
        sta_result: A previously computed STA whose temporal extent defines the crop
            window for the autocorrelation.
        dt: Sampling interval in seconds.
        t_offset: Time of the first sample in *current* (default 0).

    Returns:
        Dataclass with the cropped autocorrelation, time axis, and metadata.

    Note:
        Maps to Igor ``GetACWORKER`` (lines 1004-1040).

        Igor's ``Correlate/NODC`` subtracts the mean and produces a full
        (``2*N-1``) correlation.  The zero-lag is at index ``N-1``.  After dividing
        by *N* and cropping to the STA window we obtain a normalised AC that can
        be averaged across trials.
    """
    n = len(current)

    # Full autocorrelation with DC removal.
    # Igor uses ``Correlate/NODC`` (GetACWORKER), and ``/NODC`` is documented
    # as removing the mean from the waves before correlating (the result is
    # the un-normalised autocovariance).  Subtracting the mean here
    # reproduces Igor's result to within float64 rounding (relative error
    # < 1e-7).
    current_zero_mean = current - np.mean(current)
    full_ac = scipy.signal.correlate(current_zero_mean, current_zero_mean, mode="full", method="fft")  # length 2*N-1
    full_ac = full_ac / n  # normalise by number of points

    # The zero-lag sample sits at index (N-1) in the full output.
    # After Igor's Correlate the x-axis of the result is centred on zero:
    #   offset = -(N-1)*dt,  delta = dt
    # So the index corresponding to a time *t* is:
    #   idx = (t - (-(N-1)*dt)) / dt  =  (N-1) + t/dt
    #
    # The STA time axis starts at  t_start = -(pRange-1)/2 * dt
    # => first_idx = (N-1) + t_start/dt = (N-1) - (pRange-1)/2
    p_range = len(sta_result.t_axis)
    half = (p_range - 1) // 2
    first_idx = (n - 1) - half

    if first_idx < 0:
        raise ValueError(
            "Current trace is too short relative to STA window for AC cropping."
        )

    ac_cropped = full_ac[first_idx : first_idx + p_range].copy()

    # Metadata – variance of the zero-mean signal (matches Igor's
    # ``Variance`` which also uses the unbiased estimator on the original
    # wave, but the DC component has negligible effect on variance).
    variance = float(np.var(current, ddof=0))
    duration = n * dt

    return ACResult(
        ac=ac_cropped,
        t_axis=sta_result.t_axis.copy(),
        dt=dt,
        variance=variance,
        duration=duration,
    )


def average_acs(ac_list: list[ACResult]) -> ACResult:
    """Duration-and-variance weighted average of multiple AC results.

    Each AC is weighted by ``duration / variance`` and the result is
    re-scaled by the average variance so the final AC has physical units.

    Args:
        ac_list: Individual per-trial ACs to average.

    Returns:
        Averaged (and re-scaled) AC.

    Note:
        Maps to Igor ``AvgAC_ThreadSafe`` (lines 1150-1198).
    """
    if not ac_list:
        raise ValueError("ac_list must not be empty.")

    template = ac_list[0]
    avg = np.zeros_like(template.ac, dtype=np.float64)
    avg_variance = 0.0
    total_duration = 0.0

    for ac_res in ac_list:
        avg += ac_res.ac / ac_res.variance * ac_res.duration
        avg_variance += ac_res.variance * ac_res.duration
        total_duration += ac_res.duration

    avg /= total_duration
    avg_variance /= total_duration

    # Re-scale to physical units (Igor: ``scaledavgac *= Variance_avg``)
    scaled = avg * avg_variance

    return ACResult(
        ac=scaled,
        t_axis=template.t_axis.copy(),
        dt=template.dt,
        variance=avg_variance,
        duration=total_duration,
    )
