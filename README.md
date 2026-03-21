# dynagain

Dynamic gain analysis for neuronal spike data.

**dynagain** is a Python port of the
[Igor Pro Dynamic Gain Code](https://github.com/Anneef/AnTools/tree/master/Dynamic_Gain_Code)
originally written by Andreas Neef. It reproduces the full analysis pipeline
(spike detection, spike-triggered average, autocorrelation, FFT-based gain
computation with Gaussian smoothing, and bootstrap confidence intervals) in a
modern, testable Python package.

## Installation

```bash
pip install dynagain
```

With ABF file support:

```bash
pip install dynagain[io]
```

For development:

```bash
pip install -e ".[dev,docs,io]"
```

## Quick start

```python
from dynagain.io import load_abf
from dynagain.pipeline import compute_gain_with_bootstrap
from dynagain.plotting import plot_gain_with_ci, plot_phase_with_ci

# Load an ABF recording
data = load_abf("recording.abf")
voltage_traces = [sw["voltage"] for sw in data["sweeps"]]
current_traces = [sw["current"] for sw in data["sweeps"]]
dt = data["dt"]

# Run the full pipeline with bootstrap CI and noise floor
result = compute_gain_with_bootstrap(
    voltage_traces, current_traces, dt,
    n_rounds=200, verbose=True,
)

# Plot
plot_gain_with_ci(
    result.gain,
    bootstrap_ci=result.bootstrap,
    noise_floor=result.noise_floor,
)
```

Complete walkthrough notebooks are provided in
[`notebooks/dynamic_gain_workflow_abf_single.ipynb`](notebooks/dynamic_gain_workflow_abf_single.ipynb) (single file) and
[`notebooks/dynamic_gain_workflow_abf_multi.ipynb`](notebooks/dynamic_gain_workflow_abf_multi.ipynb) (multiple files).

## Modules

| Module | Description |
|--------|-------------|
| `spikes` | Spike detection and per-spike statistics |
| `sta` | Spike-triggered average |
| `autocorrelation` | Input autocorrelation |
| `gain` | FFT-based gain with Gaussian smoothing |
| `bootstrap` | Bootstrap confidence intervals and noise floor |
| `vector_strength` | Vector strength analysis |
| `ou_process` | Ornstein-Uhlenbeck process generation |
| `geif_model` | Generalized EIF neuron model simulation |
| `io` | ABF file loading (requires `pyabf`) |
| `plotting` | Gain, phase, and summary visualizations |
| `pipeline` | High-level orchestration functions |

## Documentation

Full API documentation is built with Sphinx and hosted on GitHub Pages.

To build locally:

```bash
pip install -e ".[docs]"
cd docs
make html
```

## Testing

```bash
pip install -e ".[dev]"
pytest
```

## Roadmap

- [ ] Add `.dat` file I/O
- [ ] Add References in Introduction
- [ ] Put all the analysis settings in a config file
- [ ] Add an explicit unit handling
- [ ] Rethink analysis steps:
    - [ ] adaptive gaussian filtering
    - [ ] Spike Detection
    - [ ] Phase Bootstrap
    - [ ] Bootstrap ensemble averaging
    - [ ] Rethink shifting steps
    - [ ] Noise floor CI calculations

## License

AGPL-3.0 &mdash; see [LICENSE](LICENSE).

## Acknowledgements

This project is a Python port of the
[Igor Pro Dynamic Gain Analysis Code](https://github.com/Anneef/AnTools/tree/master/Dynamic_Gain_Code)
by Andreas Neef.
