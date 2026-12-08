Details
=======

ABF Loading and Stimulus Epoch Cropping
----------------------------------------

ABF files recorded with pClamp/Clampex contain an **epoch table** that
describes the protocol structure: holding periods, test pulses, and the
actual stimulus epoch.  Igor Pro's ABF loader automatically discards the
holding epoch at the beginning (and any trailing post-stimulus segment),
so the voltage and current waves that enter the gain pipeline contain only
the stimulus region.

:func:`~dynagain.io.load_abf` reproduces this behaviour via the
``stimulus_epoch`` parameter.  When set to the 0-based index of the first
stimulus epoch, the returned traces are cropped from that epoch's first
sample to the end of the last epoch:

.. code-block:: python

   from dynagain.io import load_abf

   data = load_abf("recording.abf", stimulus_epoch=1)

   # Inspect the epoch table
   for i, ep in enumerate(data["epochs"]):
       print(f"Epoch {i}: type={ep['type']!r}  "
             f"samples {ep['p1']}-{ep['p2']}  level={ep['level']}")

   # Cropped traces — holding period removed
   voltage = data["sweeps"][0]["voltage"]
   current = data["sweeps"][0]["current"]

A typical OU-noise protocol has the following epoch layout:

.. list-table::
   :widths: 10 15 30 45
   :header-rows: 1

   * - Epoch
     - Type
     - Duration
     - Purpose
   * - 0
     - Step
     - ~0.7 s
     - Holding period (baseline, no stimulus)
   * - 1–2
     - Step
     - ~0.15 s
     - Test pulse / ramp
   * - 3
     - Step
     - ~45 s
     - Stimulus (OU noise injection)

Setting ``stimulus_epoch=1`` discards epoch 0 and keeps everything from
epoch 1 onward (test pulse + stimulus).  Set ``stimulus_epoch=None``
(the default) to load the full sweep without cropping.

Trimming the trailing holding period
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Igor's ABF loader (`HT_ImportAbfFile` XOP) reads the external stimulus
waveform file referenced by the ABF protocol and uses its length to
determine where the stimulus ends.  Samples after the waveform are
discarded at import time.

This trailing holding period is **not encoded in the epoch table** — the
last epoch covers the full remaining sweep, including both stimulus and
trailing silence.  The silence arises because the stimulus waveform file
(e.g., an OU noise ABF) is shorter than the epoch duration.

Including this silent tail has a measurable impact: the flat baseline
dilutes the autocorrelation variance and can cause gain errors of up to
**80 %** at high frequencies and large phase errors.

``load_abf`` trims the trailing silence automatically (controlled by the
``trim_holding`` parameter, enabled by default).  Two strategies are used
in order of priority:

1. **DAC command waveform** — If the external stimulus waveform file is
   available (placed next to the ABF or in a folder specified via the
   ``stimulus_file_folder`` parameter), pyabf reconstructs the full DAC
   command and the exact stimulus end is known with sample-level accuracy.

2. **Variance-based detection** — If the stimulus file is not available,
   :func:`~dynagain.io.detect_stimulus_region` detects the active region
   by computing a rolling variance of the current trace.  This finds the
   stimulus end within ~0.04 s of Igor's result.

.. code-block:: python

   from dynagain.io import load_abf

   # Automatic: leading epoch crop + trailing silence trim
   data = load_abf("recording.abf", stimulus_epoch=1)

   # If stimulus waveform file is available (exact trim):
   data = load_abf("recording.abf", stimulus_epoch=1,
                    stimulus_file_folder="/path/to/protocols/")

   # To disable trailing trim:
   data = load_abf("recording.abf", stimulus_epoch=1,
                    trim_holding=False)


Analysis Workflow
-----------------

``dynagain`` implements the complete analysis pipeline in six stages:

.. code-block:: text

   Voltage + Current traces
           │
           ▼
   ┌─── 1. Spike Detection ───┐
   │   threshold crossings     │
   └───────────┬───────────────┘
               ▼
   ┌─── 2. STA ──────────────┐    ┌─── 3. Autocorrelation ──┐
   │   spike-triggered avg    │    │   input power spectrum   │
   └───────────┬──────────────┘    └──────────┬──────────────┘
               │                              │
               └──────────┬───────────────────┘
                          ▼
              ┌─── 4. FFT + Division ───┐
              │   Gain = STA / AC × r   │
              └───────────┬─────────────┘
                          ▼
              ┌─── 5. Gaussian Filter ──┐
              │   log-spaced smoothing  │
              └───────────┬─────────────┘
                          ▼
              ┌─── 6. Bootstrap CI ─────┐
              │   confidence intervals  │
              │   + noise floor         │
              └─────────────────────────┘

.. list-table::
   :widths: 5 25 70
   :header-rows: 1

   * - Step
     - Module
     - Description
   * - 1
     - :mod:`dynagain.spikes`
     - **Spike detection.** Rising-edge threshold crossings with sub-sample
       interpolation, minimum inter-spike interval enforcement, and optional
       rate-positive filtering.
   * - 2
     - :mod:`dynagain.sta`
     - **Spike-triggered average (STA).** For each spike, extract a window of
       the input current centred on the spike time.  Average across spikes and
       trials, then normalise by the input standard deviation.
   * - 3
     - :mod:`dynagain.autocorrelation`
     - **Autocorrelation (AC).** Compute the full autocorrelation of the input
       current and crop to the same length as the STA.  Average across trials.
   * - 4
     - :mod:`dynagain.gain`
     - **FFT and division.** Cyclic-shift the STA and AC so their reference
       points become the first sample (``SplitBeforeFFT``), compute real FFTs,
       and divide: ``Gain = FFT(STA) / FFT(AC) * spike_rate``.
   * - 5
     - :mod:`dynagain.gain`
     - **Gaussian smoothing.** Smooth the raw complex gain on log-spaced
       frequency points using a Gaussian kernel whose width scales with
       frequency (``GaussFilter``).
   * - 6
     - :mod:`dynagain.bootstrap`
     - **Bootstrap confidence intervals.** Resample spike trains via balanced
       shuffle (CI) or cyclic shift (noise floor), recompute gain for each
       round, and extract percentile-based confidence bands.

The high-level functions :func:`~dynagain.pipeline.compute_dynamic_gain` and
:func:`~dynagain.pipeline.compute_gain_with_bootstrap` chain all six stages
into a single call.


Spike Statistics
----------------

In addition to the gain pipeline, :func:`~dynagain.spikes.spike_stats`
computes per-spike properties that characterise the neuron's firing behaviour:

- **Threshold voltage** -- membrane potential at spike onset
- **Phase slope** -- slope of the dV/dt-vs-V trajectory at threshold
- **Peak voltage** and **maximum dV/dt**
- **FWHM** -- full width at half maximum of the action potential
- **AHP** -- after-hyperpolarisation depth and delay
- **ISI statistics** -- coefficient of variation (CV) and local CV (Shinomoto
  2009)


Multi-Sweep Averaging
---------------------

When recordings contain multiple sweeps (trials), ``dynagain`` computes the
dynamic gain by averaging intermediate quantities across sweeps rather than
concatenating raw data.  This approach — inherited from the original Igor Pro
code — correctly accounts for differences in stimulus statistics between
sweeps.

The pipeline proceeds as follows:

1. **Per-trial spike detection.**
   :func:`~dynagain.spikes.detect_spikes` is applied to each voltage trace
   independently.  Trials that produce no spikes are excluded from subsequent
   steps.

2. **Per-trial STA.**
   For every trial that contained at least one spike,
   :func:`~dynagain.sta.compute_sta` extracts the spike-triggered average of
   the input current.  Each single-trial STA is normalised by the standard
   deviation of that trial's current (raised to ``norm_exponent``).

3. **Weighted STA average.**
   :func:`~dynagain.sta.average_stas` combines the per-trial STAs using
   duration-and-variance weighting:

   .. math::

      w_k = \frac{T_k}{\sigma_k^{\,p}}

   where :math:`T_k` is the trial duration, :math:`\sigma_k` the current
   standard deviation, and :math:`p` the normalisation exponent.  The weighted
   mean STA is then re-scaled so that the result has physical units.

4. **Per-trial autocorrelation.**
   :func:`~dynagain.autocorrelation.compute_ac` computes the full
   autocorrelation of the input current for each active trial and crops it to
   the STA window length.

5. **Weighted AC average.**
   :func:`~dynagain.autocorrelation.average_acs` averages the per-trial ACs
   using duration-and-variance weighting (analogous to the STA averaging) and
   re-scales by the mean variance.

6. **Gain from averaged quantities.**
   :func:`~dynagain.gain.compute_gain` takes the single averaged STA and AC,
   applies the cyclic shift, computes real FFTs, and divides:

   .. math::

      G(f) = \frac{\mathrm{FFT}(\overline{\mathrm{STA}})}
                   {\mathrm{FFT}(\overline{\mathrm{AC}})} \times r

   where :math:`r` is the overall spike rate.  A Gaussian kernel smooths the
   result onto log-spaced frequency points.

.. code-block:: text

   Trial 1:  V₁, I₁  ──▶  spikes₁  ──▶  STA₁, AC₁  ─┐
   Trial 2:  V₂, I₂  ──▶  spikes₂  ──▶  STA₂, AC₂  ─┤
       ⋮                                               │
   Trial N:  Vₙ, Iₙ  ──▶  spikesₙ  ──▶  STAₙ, ACₙ  ─┤
                                                       ▼
                                              weighted average
                                                STA̅ , AC̅
                                                       │
                                                       ▼
                                              FFT(STA̅) / FFT(AC̅) × r
                                                       │
                                                       ▼
                                                  Gain G(f)


Why Average STAs and ACs Instead of Raw Traces?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Concatenating raw sweeps would assume identical stimulus statistics across
trials.  In practice, different sweeps may have different current amplitudes,
noise realisations, or durations.  By computing and normalising intermediates
per trial and then forming a weighted average, each sweep contributes in
proportion to its duration and inverse variance, giving longer and
less-variable sweeps more influence on the final gain estimate.


Bootstrap with Multiple Sweeps
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:func:`~dynagain.pipeline.compute_gain_with_bootstrap` applies the same
multi-sweep logic inside every bootstrap round.  In each round the per-trial
spike trains are resampled (balanced shuffle for confidence intervals, cyclic
shift for the noise floor), then the full STA → AC → gain chain is recomputed
from the resampled data.  This preserves the per-trial weighting structure and
yields confidence bands that correctly reflect inter-trial variability.


Implementation Differences: Igor Pro vs. dynagain
--------------------------------------------------

While ``dynagain`` faithfully reproduces the Igor Pro pipeline, a few
low-level implementation details differ between the two platforms.  These
differences were identified during validation and are handled transparently
by the library.

FFT sign convention
^^^^^^^^^^^^^^^^^^^

Igor Pro's forward FFT uses the **positive-exponent** convention:

.. math::

   X[k] = \sum_{n=0}^{N-1} x[n]\, e^{+2\pi i\, nk / N}

SciPy (and NumPy) use the **negative-exponent** convention:

.. math::

   X[k] = \sum_{n=0}^{N-1} x[n]\, e^{-2\pi i\, nk / N}

The relationship is :math:`X_{\text{Igor}} = \overline{X_{\text{SciPy}}}` (complex conjugate).
Since Igor's gain pipeline applies ``conj()`` after the FFT-based division,
and the FFT convention already introduces one conjugation, the two
cancel out.  In ``dynagain``, the ``conj()`` call is therefore **omitted**
from :func:`~dynagain.gain.compute_gain`.

Autocorrelation DC component
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Igor's ``Correlate/NODC`` ("no DC") removes the mean from the waves before
correlating, so the autocorrelation excludes the DC (mean-squared) component.
``dynagain`` reproduces this by **subtracting the mean** from the current
trace before calling :func:`scipy.signal.correlate`.  Without this step
the autocorrelation carries a constant offset of :math:`\mu^2` (the squared
mean of the current), which propagates through to the gain estimate.

Gaussian filter frequency grid
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Igor's ``GaussFilter`` builds the log-spaced frequency grid starting from
``DimOffset(FFT, 0) = 0``:

.. code-block:: text

   FreqPoints[k] = 0 + df * freqFac^k     (Igor)

The first output frequency is therefore ``df`` (the frequency resolution).
``dynagain`` mirrors this exactly in :func:`~dynagain.gain.gauss_filter`
using ``minf = 0``.

ABF epoch cropping
^^^^^^^^^^^^^^^^^^

Igor's ABF loader discards the initial holding epoch **and** the trailing
post-stimulus holding period before the data enters the gain pipeline.
The trailing trim is not encoded in the ABF epoch table and can cause
gain errors of up to 80 % at high frequencies if left in.

``dynagain`` handles the leading hold via the ``stimulus_epoch`` parameter
of :func:`~dynagain.io.load_abf` and the trailing hold via
:func:`~dynagain.io.detect_stimulus_region` (see the section above).

Validation accuracy
^^^^^^^^^^^^^^^^^^^

With these conventions aligned, the end-to-end comparison on identical
input data yields:

.. list-table::
   :widths: 40 60
   :header-rows: 1

   * - Metric
     - Igor vs. dynagain
   * - Raw data (V, I)
     - Bit-identical (float32 precision)
   * - Spike times
     - Identical count, sub-sample times match
   * - Autocorrelation
     - Relative error < 3 × 10\ :sup:`-7`
   * - Raw complex gain
     - Magnitude ratio 1.000, phase diff 0.00°
   * - Frequency points
     - Difference < 10\ :sup:`-11` Hz
   * - Filtered gain magnitude
     - Ratio 1.000 (range 0.9999–1.003)
   * - Filtered gain phase
     - Max difference 0.07°, mean 0.005°
