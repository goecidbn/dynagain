import numpy as np
import pytest


@pytest.fixture
def rng():
    return np.random.default_rng(42)


@pytest.fixture
def simple_spike_train():
    """Regular spike train at 10 Hz for 10 seconds."""
    return np.arange(0.05, 10.0, 0.1)


@pytest.fixture
def sample_voltage_trace():
    """Synthetic voltage trace with clear spikes at known times."""
    dt = 1e-4  # 10 kHz sampling
    duration = 1.0
    t = np.arange(0, duration, dt)
    v = -0.065 * np.ones_like(t)  # resting at -65 mV
    # Add spikes at known times
    spike_times = [0.1, 0.3, 0.5, 0.7, 0.9]
    for st in spike_times:
        idx = int(st / dt)
        # Simple spike shape: fast rise, fast fall
        spike_len = int(0.002 / dt)  # 2 ms spike
        for j in range(spike_len):
            frac = j / spike_len
            if frac < 0.3:
                v[idx + j] = -0.065 + 0.085 * (frac / 0.3)
            else:
                v[idx + j] = 0.020 - 0.085 * ((frac - 0.3) / 0.7)
    return t, v, dt, np.array(spike_times)
