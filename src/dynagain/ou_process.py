"""Ornstein-Uhlenbeck process generation.

Reproduces the OU stimulus generation from MakeOU_Process.ipf.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, lfilter


def generate_ou_process(
    t_corr: float,
    dt: float,
    duration: float,
    mean: float,
    sd: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate an Ornstein-Uhlenbeck process.

    Uses a single-pole IIR low-pass filter on scaled Gaussian noise,
    matching Igor Pro's FilterIIR/CASC/ORD=1/LO approach.

    Args:
        t_corr: Correlation time in seconds.
        dt: Sample interval in seconds.
        duration: Total duration in seconds.
        mean: Mean of the OU process.
        sd: Standard deviation of the OU process.
        seed: Random seed for reproducibility.

    Returns:
        The generated OU process values.
        Time axis in seconds.
    """
    rng = np.random.default_rng(seed)
    n = int(np.ceil(duration / dt))
    t_axis = np.arange(n) * dt

    if sd == 0:
        return np.full(n, mean), t_axis

    kappa = np.exp(-dt / t_corr)

    # Generate noise scaled for the IIR filter
    ou = np.empty(n)
    ou[0] = rng.normal() * sd
    ou[1:] = rng.normal(size=n - 1) * sd * np.sqrt((1 + kappa) / (1 - kappa))

    # Remove offset of first point to avoid filter artefact
    offset = ou[0]
    ou -= offset

    # Single-pole IIR low-pass filter with f_c = 1/(2*pi*t_corr)
    f_c = 1.0 / (2.0 * np.pi * t_corr)
    f_s = 1.0 / dt
    # Normalized cutoff for butter: f_c / (f_s / 2)
    wn = f_c / (f_s / 2.0)
    # Clamp to valid range
    wn = min(wn, 0.9999)
    b, a = butter(1, wn, btype="low")
    ou = lfilter(b, a, ou)

    # Add back offset and mean
    ou += mean + offset

    return ou, t_axis
