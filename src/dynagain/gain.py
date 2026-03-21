"""Dynamic gain computation.

Translates the Igor Pro functions ``GainFromSTAandAC``, ``SplitBeforeFFT``,
and ``GaussFilter`` into NumPy/SciPy equivalents.
"""

from __future__ import annotations

import numpy as np
import scipy.fft

from dynagain._types import ACResult, GainResult, GaussFilterResult, STAResult


# ---------------------------------------------------------------------------
# SplitBeforeFFT
# ---------------------------------------------------------------------------

def split_before_fft(
    wave_data: np.ndarray,
    split_time: float,
    dt: float,
    t_offset: float = 0.0,
) -> np.ndarray:
    """Cyclic-shift *wave_data* so the sample closest to *split_time* becomes
    the first element, after truncating to even length.

    This is the Python equivalent of the Igor ``SplitBeforeFFT`` function
    (ANtools_extended.ipf).

    Args:
        wave_data: Input time-domain signal.
        split_time: X-axis value at which to split (same unit as *dt*).
        dt: Sampling interval (seconds).
        t_offset: X-axis offset of the first sample (``DimOffset`` in Igor).

    Returns:
        Cyclically shifted copy with even length.
    """
    # Ensure even length by truncating the last point if necessary.
    trunc_len = 2 * (len(wave_data) // 2)
    wave = wave_data[:trunc_len].copy()

    # Igor adds dt/1000 to avoid ambiguity when split_time lies exactly
    # between two samples.  x2pnt rounds to nearest integer index.
    split_p = int(round((split_time + dt / 1000.0 - t_offset) / dt))
    split_p = np.clip(split_p, 0, trunc_len)

    out = np.empty(trunc_len, dtype=wave.dtype)
    out[: trunc_len - split_p] = wave[split_p:trunc_len]
    out[trunc_len - split_p :] = wave[:split_p]
    return out


# ---------------------------------------------------------------------------
# GaussFilter
# ---------------------------------------------------------------------------

def gauss_filter(
    complex_gain: np.ndarray,
    df: float,
    width_fac: float = 1.0,
    max_freq_points: int = 50,
    freq_points: np.ndarray | None = None,
) -> GaussFilterResult:
    """Apply a Gaussian smoothing filter to a complex frequency-domain signal.

    Mirrors the Igor ``GaussFilter`` function (DynamicGainAnalysis_aNNe.ipf).

    Args:
        complex_gain: Complex gain (or Fourier transform) with frequency spacing *df*.
        df: Frequency resolution (Hz).
        width_fac: Multiplier for the Gaussian width (default 1.0, matching Higgs &
            Spain's choice of f / (2 pi)).
        max_freq_points: Upper limit on the number of output frequency points.
        freq_points: If provided, use these frequency points instead of computing
            new ones.  This ensures that the bootstrap uses the same frequency grid
            as the reference gain.

    Returns:
        Filtered magnitude, phase, complex values, and the log-spaced
        frequency-point vector.
    """
    n_fft = len(complex_gain)  # number of complex FFT bins (from rfft)

    if freq_points is None:
        # Frequency limits matching Igor's DimOffset / DimDelta logic.
        # Igor's FFT/OUT=1 output has DimOffset=0 (DC), DimDelta=df.
        # minf = DimOffset = 0;  maxf = minf + (N-1)*df
        minf = 0.0
        f_max = minf + (n_fft - 1) * df

        n_points = min(int(np.floor((n_fft - 1) / 2)), max_freq_points)
        n_points = max(n_points, 2)  # need at least 2 points for log spacing

        # Log-spaced frequency factor (Igor line 1256):
        #   freqFac = 10^(log((maxf-minf)/df_in) / (nPoints-1))
        # Frequency points (Igor line 1261):
        #   FreqPoints[] = minf + df_in * freqFac^p
        freq_fac = 10.0 ** (np.log10((f_max - minf) / df) / (n_points - 1))
        freq_points = minf + df * freq_fac ** np.arange(n_points)
    else:
        freq_points = np.asarray(freq_points)

    n_points = len(freq_points)

    # Frequency axis of the FFT bins.
    freqs = np.arange(n_fft) * df

    complex_result = np.empty(n_points, dtype=complex)

    for k in range(n_points):
        width = freq_points[k] / (2.0 * np.pi) * width_fac

        # Gaussian weights centred on freq_points[k].
        weights = np.exp(-0.5 * ((freqs - freq_points[k]) / width) ** 2)

        # Normalise so that sum(weights) == 1.
        weight_sum = np.mean(weights) * len(weights)
        weights /= weight_sum

        # Weighted complex sum.
        complex_result[k] = np.sum(weights * complex_gain)

    # Derive magnitude and phase from the complex values.
    magnitude = np.abs(complex_result)
    phase = np.angle(complex_result)

    return GaussFilterResult(
        freq_points=freq_points,
        magnitude=magnitude,
        phase=phase,
        complex_values=complex_result,
    )


# ---------------------------------------------------------------------------
# Gain from pre-computed FFTs  (shared core used by both point estimate and
# bootstrap)
# ---------------------------------------------------------------------------

def gain_from_sta_ac_fft(
    sta_fft: np.ndarray,
    ac_fft: np.ndarray,
    spike_rate: float,
    split_time: float,
    dt: float,
    trunc_len: int,
    width_fac: float = 1.0,
    max_freq_points: int = 50,
    freq_points: np.ndarray | None = None,
) -> GaussFilterResult:
    """Compute the filtered gain from pre-computed STA and AC FFTs.

    This is the shared core of the gain calculation.  Both :func:`compute_gain`
    (point estimate) and :func:`~dynagain.bootstrap._single_bootstrap_round`
    call this function, guaranteeing identical behaviour.

    Steps:

    1. **Gain = STA_FFT / AC_FFT × spike_rate** — Igor applies ``conj()``
       after division, but its forward FFT uses the positive-exponent
       convention ``exp(+2πift)`` while SciPy uses ``exp(-2πift)``.  The
       two conjugations cancel, so no conjugation is needed here.
    2. **Gaussian filter** — adaptive log-spaced smoothing via
       :func:`gauss_filter`.
    3. **Phase correction** — ``SplitBeforeFFT`` cyclically shifts the STA so
       that the peak becomes sample 0.  This removes the linear phase ramp
       that the peak's latency would introduce in the FFT, keeping the
       Gaussian filter's phase close to zero and avoiding filter artefacts.
       After filtering, the original phase relationship is restored by
       ``phase += 2π × (−1) × split_time × freq``.

    Args:
        sta_fft: One-sided complex FFT of the split STA.
        ac_fft: One-sided complex FFT of the split AC.
        spike_rate: Firing rate (Hz) used to scale the gain.
        split_time: Time at which the STA was split (seconds).  Used for
            the post-filter phase correction.
        dt: Sampling interval (seconds).
        trunc_len: Length of the split (even-length) time-domain wave.
        width_fac: Gaussian filter width factor (default 1.0).
        max_freq_points: Max output frequency points (ignored when
            *freq_points* is given).
        freq_points: If provided, evaluate at these frequencies instead of
            computing new log-spaced points.

    Returns:
        :class:`~dynagain._types.GaussFilterResult` with phase correction
        already applied.
    """
    # --- Gain = STA_FFT / AC_FFT × spike_rate --------------------------------
    complex_gain = sta_fft / ac_fft[: len(sta_fft)] * spike_rate

    # --- Frequency resolution ------------------------------------------------
    df = 1.0 / (trunc_len * dt)

    # --- Gaussian filter -----------------------------------------------------
    gf = gauss_filter(
        complex_gain, df,
        width_fac=width_fac,
        max_freq_points=max_freq_points,
        freq_points=freq_points,
    )

    # --- Phase correction for the cyclic shift at split_time -----------------
    # The SplitBeforeFFT operation moves the STA peak to sample 0, which
    # removes a linear phase ramp of slope  2π × split_time  from the FFT.
    # After smoothing we reintroduce this ramp so that the gain reflects the
    # true phase relationship between stimulus current and firing rate.
    #
    # The correction is applied to both the complex values (for bootstrap
    # projection) and the phase (as unwrapped addition, matching Igor's
    # GPhFlt[] += 2*Pi*-1*V_Maxloc*FreqPoints[p]).
    phase_correction = 2.0 * np.pi * (-1.0) * split_time * gf.freq_points
    gf.complex_values *= np.exp(1j * phase_correction)
    gf.phase += phase_correction  # unwrapped (accumulates, matching Igor)
    # magnitude is unchanged by a phase rotation

    return gf


# ---------------------------------------------------------------------------
# GainFromSTAandAC  (main entry point)
# ---------------------------------------------------------------------------

def compute_gain(
    sta: STAResult,
    ac: ACResult,
    width_fac: float = 1.0,
    max_freq_points: int = 50,
) -> GainResult:
    """Compute the dynamic gain from STA and AC, reproducing Igor's
    ``GainFromSTAandAC``.

    Args:
        sta: Spike-triggered average (time domain).
        ac: Autocorrelation of the stimulus (time domain).
        width_fac: Gaussian filter width factor (default 1.0).
        max_freq_points: Maximum number of output frequency points.

    Returns:
        GainResult.
    """
    # --- Split AC at time 0 ------------------------------------------------
    ac_split = split_before_fft(ac.ac, 0.0, ac.dt, ac.t_axis[0])

    # --- Find STA peak (Igor WAVESTATS V_maxloc) ---------------------------
    sta_peak_idx = int(np.argmax(sta.sta))
    sta_peak_time = sta.t_axis[sta_peak_idx]

    # --- Split STA at its peak ---------------------------------------------
    sta_split = split_before_fft(sta.sta, sta_peak_time, sta.dt, sta.t_axis[0])

    # --- FFT (Igor FFT/OUT=1 produces one-sided complex output) ------------
    ac_fft = scipy.fft.rfft(ac_split)
    sta_fft = scipy.fft.rfft(sta_split)

    # --- Gain + GaussFilter + phase correction (shared core) ---------------
    gf = gain_from_sta_ac_fft(
        sta_fft, ac_fft,
        spike_rate=sta.spike_rate,
        split_time=sta_peak_time,
        dt=sta.dt,
        trunc_len=len(ac_split),
        width_fac=width_fac,
        max_freq_points=max_freq_points,
    )

    # --- Frequency axis for the raw complex gain ----------------------------
    df = 1.0 / (len(ac_split) * sta.dt)
    complex_gain = sta_fft / ac_fft * sta.spike_rate
    freq_axis_raw = np.arange(len(complex_gain)) * df

    return GainResult(
        freq_points=gf.freq_points,
        magnitude=gf.magnitude,
        phase=gf.phase,
        complex_gain_raw=complex_gain,
        freq_axis_raw=freq_axis_raw,
        spike_rate=sta.spike_rate,
        sta_peak_time=sta_peak_time,
        width_fac=width_fac,
    )
