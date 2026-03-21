"""Generalized Exponential Integrate-and-Fire (GEIF) neuron model.

Reproduces the GEIF simulation from FindWorkingPoint.ipf.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

from dynagain._types import GEIFParams, GEIFResult


def _geif_ode(t, y, params: GEIFParams, input_func):
    """GEIF membrane ODE.

    State variables:
        y[0] = V (membrane voltage)
        y[1] = w (potassium activation variable)
    """
    V, w = y
    I = input_func(t)

    dVdt = (
        (params.v_rev - V)
        + params.f_na * np.exp((V - params.theta) / params.delta_na)
        - params.f_k * w
        + params.r_m * I
    ) / params.tau_m

    dwdt = (
        np.exp((V - params.theta - params.delta_theta_k) / params.delta_k) - w
    ) / params.tau_k

    return [dVdt, dwdt]


def _spike_event(t, y, params: GEIFParams, input_func):
    """Event function: fires when V crosses th_detect from below."""
    return y[0] - params.th_detect


_spike_event.terminal = True
_spike_event.direction = 1  # rising edge only


def geif_simulate(
    params: GEIFParams,
    input_current: np.ndarray,
    dt: float,
) -> GEIFResult:
    """Simulate the GEIF neuron model.

    Args:
        params: Model parameters.
        input_current: Input current trace in amperes.
        dt: Time step in seconds.

    Returns:
        Membrane voltage, spike times, and time axis.
    """
    n_points = len(input_current)
    duration = n_points * dt
    t_axis = np.arange(n_points) * dt

    # Interpolation function for input current
    def input_func(t):
        idx = int(t / dt)
        idx = max(0, min(idx, n_points - 1))
        return input_current[idx]

    # Initialize state
    V_init = params.v_rev
    w_init = np.exp(
        (V_init - params.theta - params.delta_theta_k) / params.delta_k
    )

    voltage = np.full(n_points, V_init)
    spike_times = []

    # Integration loop with spike detection
    t_start = 0.0
    y0 = [V_init, w_init]
    dead_points = max(1, int(np.ceil(params.dead_time / dt)))

    while t_start < duration - dt:
        t_span = (t_start, duration)
        t_eval_mask = (t_axis >= t_start) & (t_axis <= duration)
        t_eval = t_axis[t_eval_mask]

        if len(t_eval) == 0:
            break

        sol = solve_ivp(
            _geif_ode,
            t_span,
            y0,
            args=(params, input_func),
            method="RK45",
            t_eval=t_eval,
            events=_spike_event,
            rtol=1e-6,
            atol=1e-9,
            max_step=dt * 10,
        )

        # Fill in voltage trace
        for i, t_val in enumerate(sol.t):
            idx = int(round(t_val / dt))
            if 0 <= idx < n_points:
                voltage[idx] = sol.y[0, i]

        if sol.t_events[0].size > 0:
            # Spike detected
            spike_t = sol.t_events[0][0]
            spike_idx = int(round(spike_t / dt))
            spike_times.append(spike_t)

            # Reset
            V_reset = params.v_reset
            w_reset = np.exp(
                (V_reset - params.theta - params.delta_theta_k) / params.delta_k
            )

            # Fill dead time with reset voltage
            for j in range(1, dead_points + 1):
                idx = spike_idx + j
                if idx < n_points:
                    voltage[idx] = V_reset

            # Resume integration after dead time
            resume_idx = spike_idx + dead_points
            if resume_idx >= n_points - 1:
                break
            t_start = resume_idx * dt
            y0 = [V_reset, w_reset]
        else:
            # No spike, integration finished
            break

    spike_times_arr = np.array(spike_times)

    # Remove last spike if it's at the very end (artifact)
    if len(spike_times_arr) > 0 and spike_times_arr[-1] >= duration - dt:
        spike_times_arr = spike_times_arr[:-1]

    return GEIFResult(
        voltage=voltage,
        spike_times=spike_times_arr,
        t_axis=t_axis,
        dt=dt,
        n_spikes=len(spike_times_arr),
    )


def staircase_sigma(
    mu: float,
    t_corr: float,
    dt: float,
    target_rate: float,
    rel_prec: float,
    sigma_lower: float,
    sigma_upper: float,
    params: GEIFParams,
    max_iterations: int = 50,
    seed: int = 0,
) -> float:
    """Binary search for noise level producing target firing rate.

    Args:
        mu: Mean input current.
        t_corr: Correlation time of OU noise.
        dt: Simulation time step.
        target_rate: Target firing rate in Hz.
        rel_prec: Relative precision for rate estimate.
        sigma_lower: Initial lower bound for sigma search.
        sigma_upper: Initial upper bound for sigma search.
        params: GEIF model parameters.
        max_iterations: Maximum binary search iterations.
        seed: Random seed.

    Returns:
        The sigma value that produces the target firing rate.
    """
    from dynagain.ou_process import generate_ou_process

    for iteration in range(max_iterations):
        sigma_mid = (sigma_lower + sigma_upper) / 2.0

        # Estimate required duration for statistical precision
        sd_factor = 1.5
        n_suff = (sd_factor / rel_prec) ** 2
        t_suff = max(n_suff / max(target_rate, 1e-6), 1.0)

        current, _ = generate_ou_process(
            t_corr, dt, t_suff, mu, sigma_mid, seed + iteration
        )
        result = geif_simulate(params, current, dt)

        if result.n_spikes < 2:
            # Too few spikes, increase sigma
            sigma_lower = sigma_mid
            continue

        rate = result.n_spikes / t_suff

        if abs(rate - target_rate) / target_rate < rel_prec:
            return sigma_mid

        if rate > target_rate:
            sigma_upper = sigma_mid
        else:
            sigma_lower = sigma_mid

    return (sigma_lower + sigma_upper) / 2.0
