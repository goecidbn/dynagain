"""Tests for the GEIF neuron model."""

from __future__ import annotations

import numpy as np
import pytest

from dynagain._types import GEIFParams, GEIFResult
from dynagain.geif_model import geif_simulate, staircase_sigma
from dynagain.ou_process import generate_ou_process


# ---------------------------------------------------------------------------
# GEIFParams
# ---------------------------------------------------------------------------

class TestGEIFParams:
    """Tests for the GEIFParams dataclass."""

    def test_default_params_are_valid(self):
        p = GEIFParams()
        assert p.tau_m > 0
        assert p.tau_k > 0
        assert p.delta_na > 0
        assert p.dead_time > 0
        assert p.r_m > 0

    def test_custom_params(self):
        p = GEIFParams(theta=-0.05, tau_m=0.02, v_reset=-0.07)
        assert p.theta == -0.05
        assert p.tau_m == 0.02
        assert p.v_reset == -0.07
        # other fields keep defaults
        assert p.delta_na == 0.005


# ---------------------------------------------------------------------------
# geif_simulate
# ---------------------------------------------------------------------------

class TestGEIFSimulate:
    """Tests for geif_simulate."""

    def test_smoke_constant_current(self):
        """Constant sub-threshold current should return a valid GEIFResult."""
        params = GEIFParams()
        dt = 1e-4
        duration = 0.2  # seconds
        n_points = int(duration / dt)
        # Small constant current (sub-threshold)
        current = np.full(n_points, 0.0)

        result = geif_simulate(params, current, dt)

        assert isinstance(result, GEIFResult)
        assert len(result.voltage) == n_points
        assert len(result.t_axis) == n_points
        assert result.dt == dt
        assert isinstance(result.n_spikes, int)
        assert result.n_spikes >= 0

    def test_ou_noise_produces_spikes(self):
        """OU noise with sufficient sigma should produce spikes."""
        params = GEIFParams()
        dt = 1e-4
        duration = 2.0
        mu = 0.0
        sigma = 500e-12  # 500 pA — strong noise
        t_corr = 5e-3

        current, _ = generate_ou_process(t_corr, dt, duration, mu, sigma, seed=42)
        result = geif_simulate(params, current, dt)

        assert result.n_spikes > 0, "Expected at least one spike with strong OU noise"

    def test_zero_current_no_noise_no_spikes(self):
        """Zero current and no noise should yield zero spikes."""
        params = GEIFParams()
        dt = 1e-4
        duration = 0.3
        n_points = int(duration / dt)
        current = np.zeros(n_points)

        result = geif_simulate(params, current, dt)

        assert result.n_spikes == 0

    def test_spike_times_within_duration(self):
        """All spike times must lie within [0, duration]."""
        params = GEIFParams()
        dt = 1e-4
        duration = 0.5
        mu = 0.0
        sigma = 300e-12
        t_corr = 5e-3

        current, _ = generate_ou_process(t_corr, dt, duration, mu, sigma, seed=99)
        result = geif_simulate(params, current, dt)

        if result.n_spikes > 0:
            assert np.all(result.spike_times >= 0.0)
            assert np.all(result.spike_times <= duration)

    def test_voltage_trace_length_matches_input(self):
        """Voltage trace length must equal input current length."""
        params = GEIFParams()
        dt = 1e-4
        n_points = 2000
        current = np.zeros(n_points)

        result = geif_simulate(params, current, dt)

        assert result.voltage.shape == (n_points,)
        assert result.t_axis.shape == (n_points,)


# ---------------------------------------------------------------------------
# staircase_sigma
# ---------------------------------------------------------------------------

class TestStaircaseSigma:
    """Tests for the staircase_sigma binary search."""

    def test_smoke_finds_sigma(self):
        """staircase_sigma should return a positive sigma value."""
        params = GEIFParams()
        dt = 1e-4
        target_rate = 10.0  # Hz
        mu = 0.0
        t_corr = 5e-3

        sigma = staircase_sigma(
            mu=mu,
            t_corr=t_corr,
            dt=dt,
            target_rate=target_rate,
            rel_prec=0.5,  # wide tolerance for speed
            sigma_lower=50e-12,
            sigma_upper=500e-12,
            params=params,
            max_iterations=8,
            seed=0,
        )

        assert sigma > 0, "Returned sigma must be positive"
        assert 50e-12 <= sigma <= 500e-12, "Sigma should be within search bounds"
