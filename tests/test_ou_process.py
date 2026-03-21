"""Tests for the Ornstein-Uhlenbeck process generator."""

from __future__ import annotations

import numpy as np
import pytest

from dynagain.ou_process import generate_ou_process


# ---------------------------------------------------------------------------
# 1. Output length matches expected value
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "duration, dt, expected_n",
    [
        (1.0, 0.001, int(np.ceil(1.0 / 0.001))),
        (0.5, 0.01, int(np.ceil(0.5 / 0.01))),
        (2.0, 0.0005, int(np.ceil(2.0 / 0.0005))),
    ],
)
def test_output_length(duration, dt, expected_n):
    """Output arrays must have length int(ceil(duration / dt))."""
    ou, t_axis = generate_ou_process(
        t_corr=0.01, dt=dt, duration=duration, mean=0.0, sd=1.0, seed=42
    )
    assert len(ou) == expected_n
    assert len(t_axis) == expected_n
    np.testing.assert_allclose(t_axis, np.arange(expected_n) * dt)


# ---------------------------------------------------------------------------
# 2. Mean is approximately equal to the specified mean (long duration)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("target_mean", [-5.0, 0.0, 3.7])
def test_mean_convergence(target_mean):
    """For a long realization the sample mean should converge to the target."""
    ou, _ = generate_ou_process(
        t_corr=0.005, dt=0.0001, duration=10.0, mean=target_mean, sd=1.0, seed=123
    )
    assert ou.mean() == pytest.approx(target_mean, abs=0.15)


# ---------------------------------------------------------------------------
# 3. Standard deviation is approximately equal to the specified sigma
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("target_sd", [0.5, 1.0, 3.0])
def test_std_convergence(target_sd):
    """For a long realization the sample std should converge to the target."""
    ou, _ = generate_ou_process(
        t_corr=0.005, dt=0.0001, duration=10.0, mean=0.0, sd=target_sd, seed=456
    )
    assert ou.std() == pytest.approx(target_sd, rel=0.15)


def test_zero_sd_returns_constant():
    """When sd=0, the output should be constant at the mean."""
    ou, _ = generate_ou_process(
        t_corr=0.01, dt=0.001, duration=0.5, mean=2.5, sd=0.0, seed=0
    )
    np.testing.assert_array_equal(ou, 2.5)


# ---------------------------------------------------------------------------
# 4. Autocorrelation time constant matches t_corr
# ---------------------------------------------------------------------------

def test_autocorrelation_time_constant():
    """Autocorrelation should decay as exp(-tau / t_corr)."""
    t_corr = 0.01
    dt = 0.0001
    duration = 20.0  # long to get good statistics

    ou, _ = generate_ou_process(
        t_corr=t_corr, dt=dt, duration=duration, mean=0.0, sd=1.0, seed=789
    )

    # Compute normalised autocorrelation via FFT for efficiency
    ou_centered = ou - ou.mean()
    n = len(ou_centered)
    fft = np.fft.rfft(ou_centered, n=2 * n)
    acf = np.fft.irfft(fft * np.conj(fft))[:n]
    acf /= acf[0]

    # Check at a lag equal to t_corr: should be ~ exp(-1) ~ 0.368
    lag_index = int(round(t_corr / dt))
    expected = np.exp(-1.0)
    assert acf[lag_index] == pytest.approx(expected, abs=0.05)

    # Check at lag = 2 * t_corr: should be ~ exp(-2) ~ 0.135
    lag_index_2 = int(round(2.0 * t_corr / dt))
    expected_2 = np.exp(-2.0)
    assert acf[lag_index_2] == pytest.approx(expected_2, abs=0.05)


# ---------------------------------------------------------------------------
# 5. Reproducibility with same seed
# ---------------------------------------------------------------------------

def test_same_seed_reproduces():
    """Identical seeds must produce identical output."""
    kwargs = dict(t_corr=0.01, dt=0.001, duration=1.0, mean=0.0, sd=1.0, seed=999)
    ou1, t1 = generate_ou_process(**kwargs)
    ou2, t2 = generate_ou_process(**kwargs)
    np.testing.assert_array_equal(ou1, ou2)
    np.testing.assert_array_equal(t1, t2)


# ---------------------------------------------------------------------------
# 6. Different seeds produce different output
# ---------------------------------------------------------------------------

def test_different_seeds_differ():
    """Different seeds must produce different realizations."""
    common = dict(t_corr=0.01, dt=0.001, duration=1.0, mean=0.0, sd=1.0)
    ou1, _ = generate_ou_process(**common, seed=1)
    ou2, _ = generate_ou_process(**common, seed=2)
    assert not np.array_equal(ou1, ou2)
