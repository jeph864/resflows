"""Collocation and evaluation grid generation for 1D time-dependent PDEs."""

from __future__ import annotations

from typing import Dict, Tuple

import jax
import jax.numpy as jnp
import numpy as np

# Format: [t_range, x_range] matching pipg.data.X_Y_RANGES
X_Y_RANGES: Dict[str, list[list[float]]] = {
    "wave": [[0.0, 1.0], [0.0, 1.0]],
    "reaction": [[0.0, 1.0], [0.0, 2.0 * np.pi]],
    "convection": [[0.0, 1.0], [0.0, 2.0 * np.pi]],
    "burgers": [[0.0, 1.0], [-1.0, 1.0]],
    "heat": [[0.0, 1.0], [0.0, 1.0]],
}


def resolve_dtype(precision: str | jnp.dtype) -> jnp.dtype:
    """Resolve precision string ('float32', 'float64', 'bfloat16') to a JAX dtype."""
    if not isinstance(precision, str):
        return precision
    p = precision.lower()
    if p in ("float32", "fp32"):
        return jnp.float32
    if p in ("float64", "fp64"):
        if not jax.config.jax_enable_x64:
            jax.config.update("jax_enable_x64", True)
        return jnp.float64
    if p in ("bfloat16", "bf16"):
        return jnp.bfloat16
    if p in ("float16", "fp16"):
        return jnp.float16
    raise ValueError(f"Unknown precision: {precision}")


def get_data_flat(
    t_range: list[float],
    x_range: list[float],
    t_num: int,
    x_num: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate flat collocation points and boundary slices matching pipg.data.get_data_flat.

    Returns arrays of shape (N, 2) with columns [x, t]:
      - res:    all (t_num * x_num) interior+boundary points
      - b_left: t = t_min (initial condition)
      - b_right: t = t_max
      - b_upper: x = x_max (upper spatial boundary)
      - b_lower: x = x_min (lower spatial boundary)
    """
    x = np.linspace(x_range[0], x_range[1], x_num)
    t = np.linspace(t_range[0], t_range[1], t_num)
    x_mesh, t_mesh = np.meshgrid(x, t)
    grid = np.stack((x_mesh, t_mesh), axis=-1)  # (t_num, x_num, 2)

    b_left = grid[0, :, :]     # t = t_min, shape (x_num, 2)
    b_right = grid[-1, :, :]   # t = t_max, shape (x_num, 2)
    b_upper = grid[:, -1, :]   # x = x_max, shape (t_num, 2)
    b_lower = grid[:, 0, :]    # x = x_min, shape (t_num, 2)
    res = grid.reshape(-1, 2)  # (t_num * x_num, 2)
    return res, b_left, b_right, b_upper, b_lower


def get_flat_dataset(
    res_points_x: int,
    res_points_t: int,
    test_points_x: int,
    test_points_t: int,
    eq_name: str,
    precision: str | jnp.dtype = "float32",
) -> Dict[str, jax.Array]:
    """Build JAX flat dataset dictionary for a PDE benchmark.

    Each entry is a JAX array of shape (N, 2) with [..., 0] = x and [..., 1] = t,
    plus pre-split 1D coordinate views for clean vmapped autodiff.
    """
    eq = eq_name.lower()
    if eq not in X_Y_RANGES:
        raise ValueError(f"Unknown equation '{eq_name}'. Available: {sorted(X_Y_RANGES)}")
    dtype = resolve_dtype(precision)
    t_range, x_range = X_Y_RANGES[eq]

    res, b_left, b_right, b_upper, b_lower = get_data_flat(
        t_range, x_range, res_points_t, res_points_x
    )
    res_test, _, _, _, _ = get_data_flat(
        t_range, x_range, test_points_t, test_points_x
    )

    to_jnp = lambda arr: jnp.asarray(arr, dtype=dtype)
    return {
        "res": to_jnp(res),
        "b_left": to_jnp(b_left),
        "b_right": to_jnp(b_right),
        "b_upper": to_jnp(b_upper),
        "b_lower": to_jnp(b_lower),
        "res_test": to_jnp(res_test),
    }
