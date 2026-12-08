"""Vector strength analysis and phase computation.

Reproduces CreatePhaseWave, VSandPhasefromPhases, VSfromPhases,
BootstrapVS, and amplitude-normalized VS from the Igor Pro codebase.
"""

from __future__ import annotations

import numpy as np
import scipy.fft

from dynagain._types import BootstrapVSResult, VectorStrengthResult


def compute_spike_phases(
    spike_times: np.ndarray,
    current: np.ndarray,
    dt: float,
    min_freq: float = 0.25,
) -> tuple[np.ndarray, float, float]:
    """Assign phase of injected sine wave to each spike time.

    Args:
        spike_times: Spike times in seconds.
        current: Input current trace.
        dt: Time step in seconds.
        min_freq: Minimum frequency to consider in Hz.

    Returns:
        Phase of each spike relative to the detected sine, in radians.
        Detected sine frequency in Hz.
        Estimated sine amplitude.
    """
    n = len(current)
    n_even = 2 * (n // 2)
    # Power spectrum (real part of FFT magnitude)
    ft = np.abs(scipy.fft.rfft(current[:n_even]))

    freqs = scipy.fft.rfftfreq(n_even, d=dt)

    # Only look above min_freq
    freq_mask = freqs >= min_freq
    if not np.any(freq_mask):
        return np.full_like(spike_times, np.nan), 0.0, 0.0

    ft_masked = ft.copy()
    ft_masked[~freq_mask] = 0.0

    peak_idx = np.argmax(ft_masked)
    freq = np.round(freqs[peak_idx])

    if freq == 0:
        return np.full_like(spike_times, np.nan), 0.0, 0.0

    # Without a sine (e.g. a flat DC current) everything above min_freq is
    # FFT round-off, and whether a round-off spike passes the surround test
    # below depends on where the FFT backend puts its rounding error (this
    # changed between SciPy 1.15 and 1.18).  No |bin| can exceed sum(|x|),
    # and FFT round-off is of order eps * log2(n) times that bound, so a
    # peak at that level is no sine.  Real sines are many orders of
    # magnitude above it, so their results are unaffected.
    roundoff = (
        np.finfo(ft.dtype).eps
        * np.log2(max(n_even, 2))
        * np.sum(np.abs(current[:n_even]))
    )
    if ft[peak_idx] <= roundoff:
        return np.full_like(spike_times, np.nan), 0.0, 0.0

    # Validate: check if peak stands out from surroundings
    n_ft = len(ft)
    surround_lo = max(0, peak_idx - 6)
    surround_hi = min(n_ft - 1, peak_idx + 6)
    surround = np.concatenate([ft[surround_lo:peak_idx], ft[peak_idx + 1 : surround_hi + 1]])
    if len(surround) > 0:
        next_highest = np.max(surround[surround > 0]) if np.any(surround > 0) else 0
        sd_surround = np.std(surround) if len(surround) > 1 else 1e-30
        if (next_highest / ft[peak_idx] > 0.5) or (ft[peak_idx] / sd_surround < 3):
            return np.full_like(spike_times, np.nan), 0.0, 0.0

    # Sine amplitude estimate
    sine_amp = ft[peak_idx] / (n_even // 2)

    # Compute phases
    phases = np.arctan2(
        np.sin(2 * np.pi * freq * spike_times),
        np.cos(2 * np.pi * freq * spike_times),
    )

    return phases, freq, sine_amp


def vector_strength_from_phases(
    phases: np.ndarray,
) -> VectorStrengthResult:
    """Compute vector strength and mean phase from spike phases.

    Args:
        phases: Spike phases in radians.

    Returns:
        VectorStrengthResult
    """
    real_part = np.cos(phases)
    imag_part = np.sin(phases)
    r_avg = np.mean(real_part)
    c_avg = np.mean(imag_part)
    vs = np.sqrt(r_avg**2 + c_avg**2)
    mean_phase = np.arctan2(c_avg, r_avg)

    return VectorStrengthResult(
        vs=vs,
        mean_phase=mean_phase,
        n_spikes=len(phases),
        phases=phases,
    )


def bootstrap_vector_strength(
    phases: np.ndarray,
    n_boots: int = 100_000,
    quantiles: tuple[float, ...] = (0.025, 0.5, 0.975),
    seed: int = 0,
) -> BootstrapVSResult:
    """Bootstrap confidence intervals for vector strength.

    Projects bootstrap samples onto the mean VS direction for proper
    confidence intervals that can go negative (indicating non-significance).

    Args:
        phases: Spike phases in radians.
        n_boots: Number of bootstrap rounds.
        quantiles: Quantile levels (default: 2.5%, 50%, 97.5%).
        seed: Random seed.

    Returns:
        BootstrapVSResult
    """
    rng = np.random.default_rng(seed)
    n = len(phases)

    # Reference VS and phase
    ref = vector_strength_from_phases(phases)

    # Bootstrap resampling
    boot_vs = np.empty(n_boots)
    for i in range(n_boots):
        idx = rng.integers(0, n, size=n)
        sample = phases[idx]
        r_avg = np.mean(np.cos(sample))
        c_avg = np.mean(np.sin(sample))
        # Project onto reference direction
        boot_vs[i] = (
            r_avg * np.cos(ref.mean_phase) + c_avg * np.sin(ref.mean_phase)
        )

    q_vals = np.quantile(boot_vs, quantiles)

    return BootstrapVSResult(
        vs_lower=q_vals[0],
        vs_median=q_vals[1],
        vs_upper=q_vals[2],
        mean_phase=ref.mean_phase,
        n_spikes=n,
    )


def amplitude_normalized_bootstrap_vs(
    phases: np.ndarray,
    amplitudes: np.ndarray,
    n_boots: int = 10_000,
    quantiles: tuple[float, ...] = (0.025, 0.5, 0.975),
    seed: int = 0,
) -> BootstrapVSResult:
    """Amplitude-normalized bootstrap vector strength.

    Weights each spike's contribution by 1/amplitude to account for
    varying stimulus amplitudes across trials.

    Args:
        phases: Spike phases in radians.
        amplitudes: Sine amplitude for each spike.
        n_boots: Number of bootstrap rounds.
        quantiles: Quantile levels.
        seed: Random seed.

    Returns:
        BootstrapVSResult
    """
    rng = np.random.default_rng(seed)
    n = len(phases)
    weights = 1.0 / amplitudes

    # Reference weighted VS
    w_cos = np.mean(weights * np.cos(phases))
    w_sin = np.mean(weights * np.sin(phases))
    ref_phase = np.arctan2(w_sin, w_cos)

    # Bootstrap
    boot_vs = np.empty(n_boots)
    for i in range(n_boots):
        idx = rng.integers(0, n, size=n)
        w = weights[idx]
        p = phases[idx]
        r_avg = np.mean(w * np.cos(p))
        c_avg = np.mean(w * np.sin(p))
        boot_vs[i] = r_avg * np.cos(ref_phase) + c_avg * np.sin(ref_phase)

    q_vals = np.quantile(boot_vs, quantiles)

    return BootstrapVSResult(
        vs_lower=q_vals[0],
        vs_median=q_vals[1],
        vs_upper=q_vals[2],
        mean_phase=ref_phase,
        n_spikes=n,
    )
