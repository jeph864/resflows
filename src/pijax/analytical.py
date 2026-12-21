"""Analytical reference solutions for 1D time-dependent PDE benchmarks."""

from __future__ import annotations

import numpy as np


def analytical_sol(eq_name: str, x: np.ndarray, t: np.ndarray, c: float | None = None) -> np.ndarray:
    """Evaluate exact analytical solution u(x, t) for a supported PDE."""
    name = eq_name.lower()
    if name in ("wave", "waveode"):
        return u_ana_1dwave(x, t, c=c)
    if name == "reaction":
        return u_ana_1dreaction(x, t, c=c)
    if name == "convection":
        return u_ana_convection(x, t, c=c)
    if name == "burgers":
        return u_ana_burgers(x, t, c=c)
    if name == "heat":
        return u_ana_heat(x, t, c=c)
    raise ValueError(f"Unknown equation name: {eq_name}")


def u_ana_1dwave(x: np.ndarray, t: np.ndarray, c: float | None = 3.0) -> np.ndarray:
    """Analytical solution for 1D wave equation u_tt - 4 u_xx = 0."""
    c_val = 3.0 if c is None else float(c)
    return np.sin(np.pi * x) * np.cos(2.0 * np.pi * t) + 0.5 * np.sin(
        c_val * np.pi * x
    ) * np.cos(2.0 * c_val * np.pi * t)


def _reaction_h(x: np.ndarray) -> np.ndarray:
    return np.exp(-((x - np.pi) ** 2) / (2.0 * (np.pi / 4.0) ** 2))


def u_ana_1dreaction(x: np.ndarray, t: np.ndarray, c: float | None = 5.0) -> np.ndarray:
    """Analytical solution for 1D Fisher/reaction ODE-PDE u_t = c u (1 - u)."""
    c_val = 5.0 if c is None else float(c)
    hx = _reaction_h(x)
    exp_ct = np.exp(c_val * t)
    return hx * exp_ct / (hx * exp_ct + 1.0 - hx)


def u_ana_burgers(
    x: np.ndarray,
    t: np.ndarray,
    nu: float = 0.01 / np.pi,
    eps: float = 1e-8,
    c: float | None = None,
) -> np.ndarray:
    """Reference Burgers formula matching pipg.analytical_sol."""
    pi = np.pi
    exp_term = np.exp(-(pi**2) * nu * t)
    numerator = -pi * exp_term * np.sin(pi * x)
    denominator = 1.0 + exp_term * np.cos(pi * x)
    denominator = np.where(np.abs(denominator) < eps, eps, denominator)
    return numerator / denominator


def u_ana_convection(x: np.ndarray, t: np.ndarray, c: float | None = 50.0) -> np.ndarray:
    """Analytical solution for 1D linear convection u_t + c u_x = 0."""
    c_val = 50.0 if c is None else float(c)
    return np.sin(x - c_val * t)


def u_ana_heat(x: np.ndarray, t: np.ndarray, c: float | None = 0.1) -> np.ndarray:
    """Analytical solution for 1D heat equation u_t = c u_xx."""
    c_val = 0.1 if c is None else float(c)
    return np.sin(np.pi * x) * np.exp(-c_val * (np.pi**2) * t)
