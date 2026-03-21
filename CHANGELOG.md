# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/).

## [0.1.0] - 2026-03-20

Initial release. Complete Python port of the
[Igor Pro Dynamic Gain Analysis Code](https://github.com/Anneef/AnTools/tree/master/Dynamic_Gain_Code)
by Andreas Neef.

### Added

- **Spike detection** (`spikes.detect_spikes`): rising-edge threshold crossing
  with sub-sample interpolation, minimum ISI enforcement, and optional
  rate-positive filtering. Port of Igor `ReturnSpikeTimeWave`.
- **Spike statistics** (`spikes.spike_stats`): per-spike threshold, onset,
  phase slope, peak voltage, max dV/dt, FWHM, AHP, ISI, local CV, and CV.
  Port of Igor `SpikeStats`.
- **Spike-triggered average** (`sta.compute_sta`, `sta.average_stas`):
  STA computation with SD normalization and multi-trial averaging.
  Port of Igor `ReturnSTAWave`.
- **Autocorrelation** (`autocorrelation.compute_ac`, `autocorrelation.average_acs`):
  full autocorrelation with STA-length cropping and multi-trial averaging.
  Port of Igor `ReturnACWave`.
- **Dynamic gain** (`gain.compute_gain`): FFT-based gain computation with
  cyclic splitting (`SplitBeforeFFT`) and Gaussian frequency-domain smoothing
  (`GaussFilter`). Port of Igor `GainFromSTAandAC`.
- **Bootstrap confidence intervals** (`bootstrap.bootstrap_sta_derived_gain`):
  balanced shuffle and cyclic shift methods for CI and noise floor estimation.
  Port of Igor `BootStrapSTAderivedGain`.
- **Vector strength** (`vector_strength`): spike phase extraction, vector
  strength computation, and bootstrap vector strength with amplitude
  normalization.
- **OU process** (`ou_process.generate_ou_process`): Ornstein-Uhlenbeck
  noise generation for model simulations.
- **GEIF model** (`geif_model.geif_simulate`, `geif_model.staircase_sigma`):
  Generalized Exponential Integrate-and-Fire neuron simulation with binary
  search for target firing rate.
- **I/O** (`io.load_abf`): ABF file loading with automatic unit conversion
  (mV/pA/nA to SI). Requires optional `pyabf` dependency.
- **Plotting** (`plotting`): gain magnitude, phase, and multi-panel summary
  figures with bootstrap CI overlay and individual spike waveform display.
- **Pipeline** (`pipeline.compute_dynamic_gain`,
  `pipeline.compute_gain_with_bootstrap`): high-level functions chaining the
  full analysis with progress logging via `verbose` flag.
- **138 unit tests** covering all modules.
- **Sphinx documentation** with PyData theme and Google-style docstrings
  (napoleon).
