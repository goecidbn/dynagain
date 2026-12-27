"""High-level orchestration for the dynamic gain analysis pipeline.

Provides convenience functions that chain together spike detection,
STA, autocorrelation, gain computation, and bootstrap analysis.
"""

from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger(__name__)

from dynagain._types import (
    ACResult,
    BootstrapResult,
    GainResult,
    PipelineResult,
    SpikeDetectionResult,
    STAResult,
)
from dynagain.spikes import detect_spikes
from dynagain.sta import compute_sta, average_stas
from dynagain.autocorrelation import compute_ac, average_acs
from dynagain.gain import compute_gain


def compute_dynamic_gain(
    voltage_traces: list[np.ndarray],
    current_traces: list[np.ndarray],
    dt: float,
    v_threshold: float = 0.0,
    min_isi: float = 0.002,
    range_s: float = 1.0,
    norm_exponent: int = 1,
    width_fac: float = 1.0,
    max_freq_points: int = 50,
    verbose: bool = False,
) -> PipelineResult:
    """Compute dynamic gain from voltage and current traces.

    This is the main entry point, equivalent to Igor's GainCalculationFunc.

    Args:
        voltage_traces: Voltage traces (one per trial), in volts.
        current_traces: Current traces (one per trial), in amperes.
        dt: Sampling interval in seconds.
        v_threshold: Spike detection voltage threshold in volts.
        min_isi: Minimum inter-spike interval in seconds.
        range_s: STA window duration in seconds.
        norm_exponent: STA normalization exponent (1 = normalize by SD).
        width_fac: Gaussian filter width factor.
        max_freq_points: Maximum number of frequency points for Gaussian filter.
        verbose: If True, print progress messages to stdout.

    Returns:
        PipelineResult containing gain, STA, AC, and spike detection results.
        ``spike_times_per_trial`` holds the spike times of each trial
        separately; ``spikes.spike_times`` is their concatenation.
    """
    if verbose:
        logging.basicConfig(format="%(message)s")
        log.setLevel(logging.INFO)
    n_trials = len(voltage_traces)
    if n_trials != len(current_traces):
        raise ValueError("Number of voltage and current traces must match")

    log.info("Starting dynamic gain computation for %d trial(s)", n_trials)

    # Step 1: Detect spikes in each trial
    log.info("[1/6] Detecting spikes …")
    all_spike_times = []
    for i, v in enumerate(voltage_traces):
        result = detect_spikes(v, dt, v_threshold=v_threshold, min_isi=min_isi)
        all_spike_times.append(result.spike_times)
        log.info("  Trial %d/%d: %d spikes", i + 1, n_trials, len(result.spike_times))

    # Combined spike detection result for metadata
    total_spikes = sum(len(st) for st in all_spike_times)
    combined_spikes = SpikeDetectionResult(
        spike_times=np.concatenate(all_spike_times) if all_spike_times else np.array([]),
        n_spikes=total_spikes,
        v_threshold=v_threshold,
        min_isi=min_isi,
    )
    log.info("  Total: %d spikes across %d trial(s)", total_spikes, n_trials)

    # Step 2: Compute STA for each trial (track which trials had spikes)
    log.info("[2/6] Computing spike-triggered averages …")
    stas = []
    active_currents = []
    for st, cur in zip(all_spike_times, current_traces):
        if len(st) > 0:
            sta = compute_sta(
                cur, st, dt, range_s=range_s, norm_exponent=norm_exponent
            )
            stas.append(sta)
            active_currents.append(cur)

    if not stas:
        raise ValueError("No spikes detected in any trial")

    log.info("  %d/%d trial(s) contributed to STA", len(stas), n_trials)

    # Step 3: Average STAs
    log.info("[3/6] Averaging STAs …")
    avg_sta = average_stas(stas, norm_exponent=norm_exponent)

    # Step 4: Compute AC for each trial (only trials that had spikes)
    log.info("[4/6] Computing autocorrelations …")
    acs = []
    for cur, sta in zip(active_currents, stas):
        ac = compute_ac(cur, sta, dt)
        acs.append(ac)

    # Step 5: Average ACs
    log.info("[5/6] Averaging autocorrelations …")
    avg_ac = average_acs(acs)

    # Step 6: Compute gain
    log.info("[6/6] Computing gain (FFT + Gaussian filter) …")
    gain = compute_gain(avg_sta, avg_ac, width_fac=width_fac, max_freq_points=max_freq_points)

    log.info(
        "Done — frequency range %.1f–%.0f Hz, %d points",
        gain.freq_points[0],
        gain.freq_points[-1],
        len(gain.freq_points),
    )

    return PipelineResult(
        gain=gain,
        sta=avg_sta,
        ac=avg_ac,
        spikes=combined_spikes,
        spike_times_per_trial=all_spike_times,
    )


def compute_gain_with_bootstrap(
    voltage_traces: list[np.ndarray],
    current_traces: list[np.ndarray],
    dt: float,
    n_rounds: int = 200,
    compute_noise_floor: bool = True,
    v_threshold: float = 0.0,
    min_isi: float = 0.002,
    range_s: float = 1.0,
    norm_exponent: int = 1,
    width_fac: float = 1.0,
    max_freq_points: int = 50,
    n_jobs: int = -1,
    seed: int = 0,
    verbose: bool = False,
) -> PipelineResult:
    """Compute dynamic gain with bootstrap confidence intervals.

    Args:
        voltage_traces: Voltage traces in volts.
        current_traces: Current traces in amperes.
        dt: Sampling interval in seconds.
        n_rounds: Number of bootstrap rounds.
        compute_noise_floor: Whether to also compute noise floor.
        v_threshold: Spike detection threshold.
        min_isi: Minimum ISI.
        range_s: STA window duration.
        norm_exponent: STA normalization exponent.
        width_fac: Gaussian filter width.
        max_freq_points: Max frequency points.
        n_jobs: Parallel jobs.
        seed: Random seed.
        verbose: If True, print progress messages to stdout.

    Returns:
        PipelineResult with bootstrap and optionally noise_floor fields
        populated.
    """
    from dynagain.bootstrap import bootstrap_sta_derived_gain

    # First compute the reference gain
    result = compute_dynamic_gain(
        voltage_traces,
        current_traces,
        dt,
        v_threshold=v_threshold,
        min_isi=min_isi,
        range_s=range_s,
        norm_exponent=norm_exponent,
        width_fac=width_fac,
        max_freq_points=max_freq_points,
        verbose=verbose,
    )

    # The bootstrap resamples spikes within each trial, so it needs them per
    # trial: reuse the ones detected for the reference gain.
    all_spike_times = result.spike_times_per_trial

    # Bootstrap CI
    log.info("Computing bootstrap confidence intervals (%d rounds) …", n_rounds)
    bootstrap = bootstrap_sta_derived_gain(
        spike_times_list=all_spike_times,
        current_list=list(current_traces),
        dt=dt,
        gain_result=result.gain,
        avg_sta=result.sta,
        avg_ac=result.ac,
        n_rounds=n_rounds,
        do_noise_floor=False,
        range_s=range_s,
        norm_exponent=norm_exponent,
        width_fac=width_fac,
        n_jobs=n_jobs,
        seed=seed,
    )
    result.bootstrap = bootstrap
    log.info("  Bootstrap CI done")

    # Noise floor
    if compute_noise_floor:
        log.info("Computing noise floor (%d rounds) …", n_rounds)
        noise_floor = bootstrap_sta_derived_gain(
            spike_times_list=all_spike_times,
            current_list=list(current_traces),
            dt=dt,
            gain_result=result.gain,
            avg_sta=result.sta,
            avg_ac=result.ac,
            n_rounds=n_rounds,
            do_noise_floor=True,
            range_s=range_s,
            norm_exponent=norm_exponent,
            width_fac=width_fac,
            n_jobs=n_jobs,
            seed=seed + 1_000_000,
        )
        result.noise_floor = noise_floor
        log.info("  Noise floor done")

    return result
