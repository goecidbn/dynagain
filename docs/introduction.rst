Introduction
============

What is Dynamic Gain?
---------------------

The **dynamic gain** of a neuron characterises how effectively input current
fluctuations at different frequencies are transmitted into modulations of the
output firing rate.  It is the linear transfer function that relates a
small-amplitude stimulus component at frequency *f* to the corresponding
modulation of the instantaneous spike rate.

Formally, for a neuron driven by a noisy current *I(t)* with spike times
*t_k*, the dynamic gain is defined in the Fourier domain as:

.. math::

   G(f) = \frac{\langle \tilde{S}(f)\, \tilde{I}^*(f) \rangle}
               {\langle |\tilde{I}(f)|^2 \rangle}

where :math:`\tilde{S}(f)` is the Fourier transform of the spike train and
:math:`\tilde{I}(f)` the Fourier transform of the input current.  This is
equivalent to dividing the cross-spectrum (the Fourier transform of the
spike-triggered average) by the power spectrum (the Fourier transform of the
input autocorrelation).

The gain magnitude :math:`|G(f)|` tells us *how strongly* oscillations at
frequency *f* are encoded, while the gain phase :math:`\angle G(f)` tells us
*how much the response leads or lags* the stimulus.

A flat gain curve means that all frequencies are transmitted equally, as in a
simple integrate-and-fire neuron at low frequencies.  Real neurons, however,
often show frequency-dependent amplification or attenuation that depends on
spike initiation dynamics, adaptation currents, and dendritic filtering.


Why Dynamic Gain Matters
------------------------

Dynamic gain analysis is important because:

- It reveals the **bandwidth** of neural coding -- the range of input
  frequencies a neuron can faithfully track.
- It connects **biophysical mechanisms** (e.g. sodium channel kinetics,
  potassium adaptation) to **population-level coding** properties.
- It allows quantitative comparison between cell types, experimental
  conditions, or computational models.
- Together with a noise-floor estimate, it distinguishes genuine signal
  transmission from statistical fluctuations.


References
----------

**TBD**
