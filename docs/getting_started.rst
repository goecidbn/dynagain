Getting Started
===============

Installation
------------

Install from PyPI::

    pip install dynagain

To include ABF file loading support (CFS files need no extra dependency)::

    pip install "dynagain[io]"

For development, install from a clone of the
`repository <https://github.com/goecidbn/dynagain>`_ in editable mode, with
the test and documentation dependencies::

    pip install -e ".[dev,docs,io]"

Quick Start
-----------

Compute dynamic gain from voltage and current traces:

.. code-block:: python

    import numpy as np
    from dynagain.pipeline import compute_dynamic_gain

    # Load or generate your data
    voltage_traces = [voltage_array_trial1, voltage_array_trial2]
    current_traces = [current_array_trial1, current_array_trial2]
    dt = 1e-4  # sampling interval in seconds

    result = compute_dynamic_gain(
        voltage_traces,
        current_traces,
        dt,
        v_threshold=0.0,     # spike detection threshold (V)
        min_isi=0.002,        # minimum inter-spike interval (s)
        range_s=1.0,          # STA window duration (s)
    )

    # Access results
    print(f"Detected {result.spikes.n_spikes} spikes")
    spike_times = result.spike_times_per_trial  # one array per trace (s)
    freq = result.gain.freq_points
    magnitude = result.gain.magnitude

With bootstrap confidence intervals:

.. code-block:: python

    from dynagain.pipeline import compute_gain_with_bootstrap

    result = compute_gain_with_bootstrap(
        voltage_traces,
        current_traces,
        dt,
        n_rounds=200,
        compute_noise_floor=True,
    )

    # Plot
    from dynagain.plotting import plot_gain_with_ci
    plot_gain_with_ci(result.gain, result.bootstrap, result.noise_floor)

Pipeline Overview
-----------------

The analysis pipeline consists of these stages:

1. **Spike detection** -- threshold crossings with minimum-ISI filtering
2. **Spike-triggered average (STA)** -- average input current around spikes
3. **Autocorrelation (AC)** -- autocorrelation of the input current
4. **Gain computation** -- ``FFT(STA) / FFT(AC) * spike_rate``
5. **Gaussian filtering** -- log-spaced frequency smoothing
6. **Bootstrap CI** -- balanced resampling for confidence intervals

Each stage can be used independently via the corresponding module.

Full Workflow Notebook
----------------------

Complete end-to-end examples — from loading ABF files through spike
detection, gain computation, bootstrap confidence intervals, and
publication-ready figures — are available as Jupyter notebooks:

- Single ABF file: `dynamic_gain_workflow_abf_single.ipynb
  <https://github.com/goecidbn/dynagain/blob/main/notebooks/dynamic_gain_workflow_abf_single.ipynb>`_
- Multiple ABF files (multi-sweep averaging): `dynamic_gain_workflow_abf_multi.ipynb
  <https://github.com/goecidbn/dynagain/blob/main/notebooks/dynamic_gain_workflow_abf_multi.ipynb>`_
- Single CED Signal ``.cfs`` file (inspecting channels and units, calibrated
  and uncalibrated current monitors; runs on a simulated demo recording if no
  file is given): `dynamic_gain_workflow_cfs_single.ipynb
  <https://github.com/goecidbn/dynagain/blob/main/notebooks/dynamic_gain_workflow_cfs_single.ipynb>`_
