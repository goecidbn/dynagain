"""Plotting functions for dynamic gain analysis.

Reproduces SummaryGraph-style visualizations using matplotlib.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from dynagain._types import BootstrapResult, GainResult, SpikeStatsResult


def plot_gain_with_ci(
    gain: GainResult,
    bootstrap_ci: BootstrapResult | None = None,
    noise_floor: BootstrapResult | None = None,
    ax: plt.Axes | None = None,
    color: str = "steelblue",
    ci_color: str = "steelblue",
    nf_color: str = "salmon",
) -> plt.Axes:
    """Plot gain magnitude vs frequency with optional CI and noise floor.

    Args:
        gain: The gain computation result.
        bootstrap_ci: Bootstrap confidence intervals.
        noise_floor: Noise floor estimate.
        ax: Axes to plot on. Created if None.
        color: Color for the gain curve.
        ci_color: Color for CI shading.
        nf_color: Color for noise floor shading.

    Returns:
        matplotlib Axes.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 5))

    if noise_floor is not None:
        ax.fill_between(
            noise_floor.freq_points,
            noise_floor.mag_lower,
            noise_floor.mag_upper,
            alpha=0.4,
            color=nf_color,
            label="Noise floor",
        )

    if bootstrap_ci is not None:
        ax.fill_between(
            bootstrap_ci.freq_points,
            bootstrap_ci.mag_lower,
            bootstrap_ci.mag_upper,
            alpha=0.3,
            color=ci_color,
            label="95% CI",
        )

    ax.loglog(gain.freq_points, gain.magnitude, color=color, linewidth=1.5, label="Gain")

    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Gain (Hz/A)")
    ax.legend(frameon=False)

    return ax


def plot_phase_with_ci(
    gain: GainResult,
    bootstrap_ci: BootstrapResult | None = None,
    ax: plt.Axes | None = None,
    color: str = "seagreen",
    ci_color: str = "seagreen",
) -> plt.Axes:
    """Plot gain phase vs frequency.

    Args:
        gain: The gain computation result.
        bootstrap_ci: Bootstrap confidence intervals with phase CIs.
        ax: Axes to plot on. Created if None.
        color: Color for the gain curve.
        ci_color: Color for CI shading.

    Returns:
        matplotlib Axes.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4))

    if bootstrap_ci is not None and bootstrap_ci.phase_lower is not None:
        ax.fill_between(
            bootstrap_ci.freq_points,
            np.degrees(bootstrap_ci.phase_lower),
            np.degrees(bootstrap_ci.phase_upper),
            alpha=0.3,
            color=ci_color,
        )

    ax.semilogx(
        gain.freq_points, np.degrees(gain.phase), color=color, linewidth=1.5
    )
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Phase (degrees)")
    ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")

    return ax


def plot_summary(
    gain: GainResult,
    spike_stats: SpikeStatsResult | None = None,
    avg_spike_v: np.ndarray | None = None,
    avg_spike_dvdt: np.ndarray | None = None,
    spike_t_axis: np.ndarray | None = None,
    spike_waveforms: list[np.ndarray] | None = None,
    spike_dvdt_waveforms: list[np.ndarray] | None = None,
    bootstrap_ci: BootstrapResult | None = None,
    noise_floor: BootstrapResult | None = None,
) -> Figure:
    """Create a multi-panel summary figure.

    Panels:
    - Top-left: Gain magnitude with CI and noise floor
    - Top-right: Average spike waveform (with individual traces)
    - Bottom-left: Gain phase
    - Bottom-right: Phase plot dV/dt vs V (with individual traces)

    Args:
        gain: The gain computation result.
        spike_stats: Spike statistics result.
        avg_spike_v: Average spike voltage waveform.
        avg_spike_dvdt: Average spike dV/dt waveform.
        spike_t_axis: Time axis for spike waveforms.
        spike_waveforms: Individual spike voltage waveforms for overlay.
        spike_dvdt_waveforms: Individual spike dV/dt waveforms for overlay.
        bootstrap_ci: Bootstrap confidence intervals.
        noise_floor: Noise floor estimate.

    Returns:
        matplotlib Figure.
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    # Top-left: Gain magnitude
    plot_gain_with_ci(gain, bootstrap_ci, noise_floor, ax=axes[0, 0])

    # Top-right: Average spike waveform
    ax_spike = axes[0, 1]
    if avg_spike_v is not None and spike_t_axis is not None:
        t_ms = spike_t_axis * 1e3
        if spike_waveforms is not None:
            for wf in spike_waveforms:
                ax_spike.plot(t_ms, wf * 1e3, color="0.7", linewidth=0.3, alpha=0.15)
        ax_spike.plot(t_ms, avg_spike_v * 1e3, "k-", linewidth=1.5)
        ax_spike.set_xlabel("Time (ms)")
        ax_spike.set_ylabel("V (mV)")
    else:
        ax_spike.text(0.5, 0.5, "No spike data", transform=ax_spike.transAxes, ha="center")

    # Add stats annotation to top-right of the spike waveform panel
    if spike_stats is not None:
        stats_text = (
            f"Rate: {spike_stats.mean_rate:.1f} Hz\n"
            f"LV: {spike_stats.local_cv:.2f}\n"
            f"CV: {spike_stats.cv:.2f}\n"
            f"V_thr: {spike_stats.mean_threshold * 1e3:.1f} mV"
        )
        ax_spike.text(
            0.97, 0.97, stats_text, transform=ax_spike.transAxes,
            fontsize=8, ha="right", va="top", family="monospace",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="0.8", alpha=0.9),
        )

    # Bottom-left: Gain phase
    plot_phase_with_ci(gain, bootstrap_ci, ax=axes[1, 0])

    # Bottom-right: Phase plot (dV/dt vs V)
    ax_phase = axes[1, 1]
    if avg_spike_v is not None and avg_spike_dvdt is not None:
        if spike_waveforms is not None and spike_dvdt_waveforms is not None:
            for wf_v, wf_dv in zip(spike_waveforms, spike_dvdt_waveforms):
                ax_phase.plot(wf_v * 1e3, wf_dv, color="0.7", linewidth=0.3, alpha=0.15)
        ax_phase.plot(avg_spike_v * 1e3, avg_spike_dvdt, "k-", linewidth=1.5)
        ax_phase.set_xlabel("V (mV)")
        ax_phase.set_ylabel("dV/dt (V/s)")
    else:
        ax_phase.text(0.5, 0.5, "No spike data", transform=ax_phase.transAxes, ha="center")

    fig.tight_layout()
    return fig
