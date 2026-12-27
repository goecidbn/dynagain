# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/).

## [Unreleased]

### Added

- **Per-trial spike times** (`PipelineResult.spike_times_per_trial`): the
  result of `pipeline.compute_dynamic_gain` and
  `pipeline.compute_gain_with_bootstrap` now also holds the spike times of
  each trial separately (one array per input trace, empty for a trial
  without spikes). `spikes.spike_times` is still their concatenation, from
  which the trials cannot be told apart.

### Changed

- **Bootstrap pipeline** (`pipeline.compute_gain_with_bootstrap`): spikes
  are detected once per trace instead of twice. The bootstrap reuses the
  per-trial spike times of the reference gain. Results are bit-identical.
  The artefact warning of `spikes.detect_spikes` is issued once per
  affected trace instead of twice.

## [0.2.0] - 2026-12-09

First version published on PyPI (`pip install dynagain`).

### Added

- **CFS I/O** (`io.load_cfs`, `cfs.read_cfs`): reader for CFS files written by
  CED Signal, implemented in numpy without extra dependencies. `cfs.read_cfs`
  returns all channels and file/data-section variables as stored (supports
  sweeps longer than 65 535 points, interleaved and contiguous channel data);
  `io.load_cfs` picks voltage and current channels by their units (or by
  name/index) and converts them to SI units.
  `load_traces_from_folder(..., extension=".cfs")` uses it.
  - `io.sweeps_from_cfs` does the same on an already-read `cfs.read_cfs`
    result, so a file inspected first is not read twice
    (`load_cfs(path)` is `sweeps_from_cfs(read_cfs(path))`).
  - The result includes the factors applied (`voltage_scale`,
    `current_scale`: SI value = stored value × scale).
  - A channel given explicitly is skipped when the other one is detected by
    its units (an uncalibrated current monitor in "V" stored before the
    voltage channel no longer becomes the voltage as well).
  - `stimulus_window=(t0, t1)` crops every sweep to a known stimulus period
    (returned as `stimulus_p1`/`stimulus_p2`, as in `load_abf`).
  - A `UserWarning` flags voltages beyond ±0.3 V after scaling, e.g. an
    uncalibrated x10 amplifier output stored in "V".
- **CFS walkthrough notebook** (`notebooks/dynamic_gain_workflow_cfs_single.ipynb`):
  inspects a Signal recording with `cfs.read_cfs`, loads it with
  `io.load_cfs` (calibrated channels, or an uncalibrated current monitor
  stored in V), checks units, sampling and ranges, and runs the full
  pipeline. Without a recording it simulates a demo file (GEIF neuron, OU
  current).
- **Loader requests**: a GitHub issue form (`.github/ISSUE_TEMPLATE/loader_request.yml`)
  for asking about file formats dynagain cannot read yet. The README and the
  documentation landing page point to it and to the Neurophysics Laboratory
  as contact.
- **Release workflow** (`.github/workflows/release.yml`): builds and checks
  the package and uploads it to PyPI via trusted publishing when a GitHub
  release is published; a manual run uploads to TestPyPI instead.

### Changed

- **Packaging**: the build now requires setuptools >= 77 (needed for the
  SPDX `license` string). The source distribution also ships the changelog
  and the test helpers and data, so its test suite runs. README links point
  to GitHub, so they also work on the PyPI page.

### Fixed

- **Bootstrap noise floor** (`bootstrap.bootstrap_sta_derived_gain`,
  `pipeline.compute_gain_with_bootstrap`): no longer raises
  `ValueError: high - low < 0` when the spikes span less than 2 s. The
  cyclic shift `range/2 + enoise(range/2 - 1)` now uses `|range/2 - 1|`
  as the half-width, as Igor's `enoise` does. NumPy (all supported
  versions) rejects `uniform(low, high)` with `high < low`. Results for
  spans of 2 s or more are bit-identical to before.
- **Sine detection** (`vector_strength.compute_spike_phases`): a current
  with no sine (e.g. a flat DC trace) could report an FFT round-off spike
  as the sine frequency (40 Hz with SciPy 1.18). A peak at the FFT
  round-off level is now treated as "no sine" (NaN phases, frequency 0).
  Results for currents that contain a real sine are unchanged.
- **Autocorrelation docs and test** (`autocorrelation.compute_ac`): the
  docstring wrongly said the AC is computed *without* DC removal. Igor's
  `Correlate/NODC` removes the mean, and so does the code, which was
  validated against Igor. The docstring, the `docs/details.rst` note and
  the test, which expected `c**2` for a constant signal, now say this. The
  computed values are unchanged.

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
