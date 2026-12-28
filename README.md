# dynagain

Dynamic gain analysis for neuronal spike data.

**dynagain** is a Python port of the
[Igor Pro Dynamic Gain Code](https://github.com/Anneef/AnTools/tree/master/Dynamic_Gain_Code)
originally written by Andreas Neef. It reproduces the full analysis pipeline
(spike detection, spike-triggered average, autocorrelation, FFT-based gain
computation with Gaussian smoothing, and bootstrap confidence intervals) in a
modern, testable Python package.


## Dynamic Gain
  
Through its synapses, a *cortical* neuron receives hundreds to thousands of inputs per second, so its membrane potential is constantly fluctuating. These fluctuations drive the cell to fire action potentials. The dynamic gain function captures the relationship between the different frequency components that constitute the input, e.g., slow undulations or more abrupt fluctuations, and the times at which action potentials are initiated. This explanation prescribes a method to measure dynamic gain: 
i) inject a random fluctuating current that drives irregular firing at a pre-decided rate,
ii) superimpose a weak sinusoidal current, and
iii) determine how strongly the action potential generation is phase-locked to the sinusoid (see [Revah et al. 2026 PLoS Biology](https://www.biorxiv.org/content/10.1101/2024.02.15.580451v6) Fig. S1A to S1C).
Thus, frequencies that cause stronger phase-locking are amplified in the neuron’s output. In this sense, the dynamic gain function is essentially a tuning curve, since it captures how the neuronal output reflects the various brain rhythms and conveys them to downstream neurons. 
The dynamic gain not only exposes the neurons to brain rhythms, it also exposes how rapidly the cell can respond with an AP. Thus, a wider bandwidth of the dynamic gain function results in an earlier, stronger, and narrower response. In our study we used the dynamic gain function to reflect encoding by a neuronal population. When several neurons that contact the same downstream neuron, receive a common input, this population’s collective encoding can be captured by averaging the individual neurons’ (complex-valued) dynamic gain functions, weighted by each neuron’s firing rate. 
An alternative method to derive the dynamic gain function does not require an additional sinusoidal input (see Methods: Dynamic gain calculation and Fig. S1D to S1E) because the stochastically fluctuating input is, itself, composed of various frequency components. The results of these two approaches are not only theoretically identical ([Lindner, 2022 PhysRevLett](https://doi.org/10.1103/PhysRevLett.129.198101)) but also identical in our experiments ([Revah et al. 2026 PLoS Biology](https://www.biorxiv.org/content/10.1101/2024.02.15.580451v6) Fig. S1E). 


Raw data have to be represented as pairs of voltage and current waves, which have to be named with a common trial name and the suffixes "_V" and "_I". For automation, all trial names should start with the same prefix. The units of amplitude and time should be Volt and Ampere, and Seconds.  

All parameters, such as voltage thresholds or minimal time intervals for spike detection are expected to be in SI units (Volts, Seconds, Ampere etc.). The outcome of analyses, spike train features (e.g inter-spike intervals), action potential shape features (e.g. width, height, after-hyperpolarization magnitude), and Dynamic Gain Magnitude and Phase are also given in units that are combinations of SI units without prefactors (e.g. Hertz / Ampere for the Dynamic Gain Magnitude).

### Overview of the implemented calculations
The calculations are explained in the publications, in particular in [Merino et al. 2021 PNAS](https://doi.org/10.1073/pnas.2114549118) and [Zhang et al. 2024 J Neurosci](https://doi.org/10.1523/JNEUROSCI.0799-23.2023). A comparison between two different methods is provided in the supporting material in [Revah et al. 2026 PLoS Biology](https://www.biorxiv.org/content/10.1101/2024.02.15.580451v6). There, we show that the linear approach captures the response very well. We also show that the Dynamic Gain measurements based on the noise input alone (spike-triggered average current) or based on an additional sinusoidal input (vector strength) fully agree with each other. 


## Installation

```bash
pip install dynagain
```

With ABF file support:

```bash
pip install "dynagain[io]"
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

CFS files recorded with CED Signal load the same way (no extra dependency):

```python
from dynagain.io import load_cfs

# Channels are picked by their units (V/mV -> voltage, A/nA/pA -> current).
data = load_cfs("recording.cfs")

# If Signal was not calibrated for the amplifier, name the channels and give
# the current-monitor gain in amperes per stored unit:
data = load_cfs("recording.cfs", voltage_channel="Vm",
                current_channel="Im", current_scale=2e-9)

# Keep only the stimulus period when the protocol timing is known
# (seconds from the start of each sweep):
data = load_cfs("recording.cfs", stimulus_window=(0.5, 10.5))
```

Complete walkthrough notebooks are provided in
[`notebooks/dynamic_gain_workflow_abf_single.ipynb`](https://github.com/goecidbn/dynagain/blob/main/notebooks/dynamic_gain_workflow_abf_single.ipynb) (single file),
[`notebooks/dynamic_gain_workflow_abf_multi.ipynb`](https://github.com/goecidbn/dynagain/blob/main/notebooks/dynamic_gain_workflow_abf_multi.ipynb) (multiple files) and
[`notebooks/dynamic_gain_workflow_cfs_single.ipynb`](https://github.com/goecidbn/dynagain/blob/main/notebooks/dynamic_gain_workflow_cfs_single.ipynb)
(single CED Signal `.cfs` file; runs on a simulated demo recording if no file is given).

### Missing a loader for your data?

dynagain currently reads Axon `.abf` and CED Signal `.cfs` files. If your
recordings come in a format that is not supported yet, we are happy to add a
loader: [open a loader request](https://github.com/goecidbn/dynagain/issues/new?template=loader_request.yml)
on GitHub or get in touch via the
[Neurophysics Laboratory](https://www.uni-goettingen.de/en/653379.html) at the
University of Göttingen. A short example recording helps a lot.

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
| `io` | ABF file loading (requires `pyabf`) and CFS (CED Signal) file loading |
| `cfs` | Low-level CFS (CED Signal) file reader, numpy only |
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
- [ ] Fix: a single frequency bin without input power turns the whole gain
  curve into NaN. Where the FFT of the autocorrelation is exactly 0, the raw
  gain is a division by zero (NaN or inf), and `gain.gauss_filter` sums over
  all bins, so every smoothed point becomes NaN. Not seen with noisy
  (simulated) recordings, but it happens with noise-free synthetic input.
    - [ ] `gauss_filter`: leave non-finite bins out, renormalise the weights
      over the remaining bins and warn once; results without such bins must
      stay bit-identical
    - [ ] `tests/test_gain.py`: the `TestComputeGain` fixture has such a bin (at
      500 Hz), so its tests currently run on an all-NaN gain; repair it
    - [ ] Add a test with a single zero-power bin
- [ ] Rethink analysis steps:
    - [ ] adaptive gaussian filtering
    - [ ] Spike Detection
    - [ ] Phase Bootstrap
    - [ ] Bootstrap ensemble averaging
    - [ ] Rethink shifting steps
    - [ ] Noise floor CI calculations

## License

AGPL-3.0 &mdash; see [LICENSE](https://github.com/goecidbn/dynagain/blob/main/LICENSE).

## Acknowledgements

This project is a Python port of the
[Igor Pro Dynamic Gain Analysis Code](https://github.com/Anneef/AnTools/tree/master/Dynamic_Gain_Code)
by Andreas Neef.
