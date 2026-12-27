"""Result dataclasses for dynagain analysis pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class SpikeDetectionResult:
    """Result of spike detection from a voltage trace."""

    #: Array of detected spike times in seconds.
    spike_times: np.ndarray
    #: Number of detected spikes.
    n_spikes: int
    #: Voltage threshold used for detection (V).
    v_threshold: float
    #: Minimum inter-spike interval enforced (seconds).
    min_isi: float


@dataclass
class SpikeStatsResult:
    """Per-spike statistics computed from voltage trace and spike times."""

    #: Per-spike threshold voltages (V).
    threshold_voltage: np.ndarray
    #: Per-spike onset times (seconds).
    onset_time: np.ndarray
    #: Per-spike phase slopes (1/V).
    phase_slope: np.ndarray
    #: Per-spike peak voltages (V).
    peak_voltage: np.ndarray
    #: Per-spike maximum dV/dt (V/s).
    max_rate_of_rise: np.ndarray
    #: Voltage at maximum dV/dt for each spike (V).
    v_at_max_rate: np.ndarray
    #: Per-spike minimum dV/dt (V/s).
    min_rate_of_rise: np.ndarray
    #: Per-spike full width at half maximum (seconds).
    fwhm: np.ndarray
    #: Per-spike after-hyperpolarization voltage (V).
    ahp: np.ndarray
    #: Per-spike AHP delay from threshold re-crossing (seconds).
    ahp_delay: np.ndarray
    #: Per-spike inter-spike intervals (seconds); first entry is NaN.
    isi: np.ndarray
    #: Local coefficient of variation (Shinomoto 2009).
    local_cv: float
    #: Coefficient of variation of ISIs.
    cv: float
    #: Mean threshold voltage across spikes (V).
    mean_threshold: float
    #: Median phase slope across spikes (1/V).
    median_phase_slope: float
    #: Mean peak voltage across spikes (V).
    mean_peak_voltage: float
    #: Mean firing rate (Hz).
    mean_rate: float


@dataclass
class STAResult:
    """Spike-triggered average result."""

    #: STA waveform array.
    sta: np.ndarray
    #: Time axis for the STA (seconds).
    t_axis: np.ndarray
    #: Sampling interval (seconds).
    dt: float
    #: Number of spikes used in the average.
    n_spikes: int
    #: Spike rate (Hz).
    spike_rate: float
    #: Total duration of the input trace (seconds).
    duration: float
    #: Mean of the input current.
    input_mean: float
    #: Standard deviation of the input current.
    input_sd: float
    #: Exponent applied to SD during normalisation.
    norm_exponent: int = 1


@dataclass
class ACResult:
    """Autocorrelation result."""

    #: Autocorrelation waveform array.
    ac: np.ndarray
    #: Time axis for the autocorrelation (seconds).
    t_axis: np.ndarray
    #: Sampling interval (seconds).
    dt: float
    #: Variance of the input signal.
    variance: float
    #: Total duration of the input trace (seconds).
    duration: float


@dataclass
class GaussFilterResult:
    """Result of Gaussian filtering in frequency domain."""

    #: Frequency axis (Hz).
    freq_points: np.ndarray
    #: Gain magnitude at each frequency point.
    magnitude: np.ndarray
    #: Phase at each frequency point (radians).
    phase: np.ndarray
    #: Complex filtered values (re + j*im) at each frequency point.
    complex_values: np.ndarray = None


@dataclass
class GainResult:
    """Dynamic gain computation result."""

    #: Frequency axis after Gaussian filtering (Hz).
    freq_points: np.ndarray
    #: Gain magnitude at each frequency point.
    magnitude: np.ndarray
    #: Phase at each frequency point (radians).
    phase: np.ndarray
    #: Raw complex-valued gain before filtering.
    complex_gain_raw: np.ndarray
    #: Raw frequency axis before filtering (Hz).
    freq_axis_raw: np.ndarray
    #: Spike rate used for gain computation (Hz).
    spike_rate: float
    #: Time of the STA peak (seconds).
    sta_peak_time: float
    #: Width factor used for Gaussian smoothing.
    width_fac: float


@dataclass
class BootstrapResult:
    """Bootstrap confidence interval result."""

    #: Frequency axis (Hz).
    freq_points: np.ndarray
    #: Lower bound of magnitude confidence interval.
    mag_lower: np.ndarray
    #: Median magnitude across bootstrap rounds.
    mag_median: np.ndarray
    #: Upper bound of magnitude confidence interval.
    mag_upper: np.ndarray
    #: Lower bound of phase confidence interval, or None.
    phase_lower: np.ndarray | None
    #: Median phase across bootstrap rounds, or None.
    phase_median: np.ndarray | None
    #: Upper bound of phase confidence interval, or None.
    phase_upper: np.ndarray | None
    #: Number of bootstrap rounds performed.
    n_rounds: int
    #: Whether this result represents a noise floor estimate.
    is_noise_floor: bool
    #: Total number of spikes across all trials.
    total_spikes: int
    #: Total duration across all trials (seconds).
    total_duration: float
    #: Mean resultant length R per frequency point (0=uniform, 1=concentrated).
    #: None when not computed (e.g. noise floor).
    mean_resultant_length: np.ndarray | None = None


@dataclass
class VectorStrengthResult:
    """Vector strength analysis result."""

    #: Vector strength value.
    vs: float
    #: Mean phase angle (radians).
    mean_phase: float
    #: Number of spikes used.
    n_spikes: int
    #: Array of individual spike phases (radians).
    phases: np.ndarray


@dataclass
class BootstrapVSResult:
    """Bootstrap vector strength result with confidence intervals."""

    #: Lower bound of vector strength confidence interval.
    vs_lower: float
    #: Median vector strength across bootstrap rounds.
    vs_median: float
    #: Upper bound of vector strength confidence interval.
    vs_upper: float
    #: Mean phase angle (radians).
    mean_phase: float
    #: Number of spikes used.
    n_spikes: int


@dataclass
class GEIFParams:
    """Parameters for the Generalized Exponential Integrate-and-Fire model."""

    #: Threshold voltage (V).
    theta: float = -0.045
    #: Sodium activation sharpness (V).
    delta_na: float = 0.005
    #: Sodium conductance factor (V).
    f_na: float = 0.005
    #: Potassium conductance factor (V).
    f_k: float = 0.005
    #: Potassium activation sharpness (V).
    delta_k: float = 0.005
    #: Potassium threshold shift (V).
    delta_theta_k: float = 0.0
    #: Membrane time constant (seconds).
    tau_m: float = 0.01
    #: Potassium time constant (seconds).
    tau_k: float = 0.0003
    #: Reversal potential (V).
    v_rev: float = -0.067760304
    #: Membrane resistance (Ohm).
    r_m: float = 116417000.0
    #: Spike detection threshold (V).
    th_detect: float = 0.0
    #: Reset voltage after spike (V).
    v_reset: float = -0.065
    #: Refractory dead time (seconds).
    dead_time: float = 0.002


@dataclass
class GEIFResult:
    """Result of GEIF neuron model simulation."""

    #: Simulated membrane voltage trace (V).
    voltage: np.ndarray
    #: Detected spike times (seconds).
    spike_times: np.ndarray
    #: Time axis for the simulation (seconds).
    t_axis: np.ndarray
    #: Sampling interval (seconds).
    dt: float
    #: Number of detected spikes.
    n_spikes: int


@dataclass
class PipelineResult:
    """Full pipeline result from traces to gain."""

    #: Dynamic gain computation result.
    gain: GainResult
    #: Spike-triggered average result.
    sta: STAResult
    #: Autocorrelation result.
    ac: ACResult
    #: Spike detection result.
    spikes: SpikeDetectionResult
    #: Bootstrap confidence intervals, or None.
    bootstrap: BootstrapResult | None = None
    #: Bootstrap noise floor estimate, or None.
    noise_floor: BootstrapResult | None = None
    #: Spike times of each trial (seconds from the start of that trial), one
    #: array per input trace and in the same order; a trial without spikes
    #: has an empty array.  ``spikes.spike_times`` is these arrays
    #: concatenated.  None only if the result was built without them.
    spike_times_per_trial: list[np.ndarray] | None = None
