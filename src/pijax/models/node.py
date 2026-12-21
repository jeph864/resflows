"""Weight-tied Neural-ODE PINN architectures (zero normalization, raw coordinates, O(1) params in depth)."""

from __future__ import annotations

from typing import Any

import flax.linen as nn
import jax
import jax.numpy as jnp

from ..activations import make_activation, make_dense

Dtype = Any


def chebyshev_basis(s: jax.Array, order: int) -> jax.Array:
    """Evaluate algebraic Chebyshev polynomials T_1(s) .. T_order(s) on s in [-1, 1] (zero trig)."""
    if order < 1:
        raise ValueError(f"order must be >= 1, got {order}")
    t_prev = jnp.ones_like(s)
    t_curr = s
    terms = [t_curr]
    two = jnp.asarray(2.0, dtype=s.dtype)
    for _ in range(2, order + 1):
        t_next = two * s * t_curr - t_prev
        terms.append(t_next)
        t_prev, t_curr = t_curr, t_next
    return jnp.stack(terms, axis=-1)


class NeuralODE(nn.Module):
    """Weight-tied zero-normalization Neural-ODE PINN with depth-invariant stability.

    Architecture:
      1. Input lift: h_0 = Dense(d)(act(Dense(d)(coords)))
      2. Tied-weight ODE flow over `depth` steps of size dt = horizon / depth via `jax.lax.scan`:
         - `block="coupled"` (default): splits h = [u, v] and applies paired updates with one shared W:
               u <- u + dt * act(v @ W + b_u + delta_u(s_k)) @ W^T
               v <- v - dt * act(u @ W + b_v + delta_v(s_k)) @ W^T
           Preserves |det(dh_K / dh_0)| == 1 identically with purely oscillatory (unit-circle) step eigenvalues.
         - `block="single"`: single-stream update with shared skew-symmetrized weight A = 0.5 * (W - W^T):
               h <- h + dt * act(h @ A + b + delta(s_k))
           Divergence-free continuous vector field with bounded step velocity and O(1) params in depth.
      3. Linear readout: u = Dense(out_dim)(h_K).

    Setting `time_order=0` yields a strictly autonomous ODE; `time_order >= 1` adds a zero-initialized
    Chebyshev polynomial flow-time shift delta(s_k) on s_k in [-1, 1].
    """

    in_dim: int = 2
    out_dim: int = 1
    d_model: int = 64
    depth: int = 12
    horizon: float = 3.0
    block: str = "coupled"
    activation: str = "tanh"
    time_order: int = 4
    dtype: Dtype = jnp.float32

    @nn.compact
    def encode(self, coords: jax.Array) -> jax.Array:
        act = make_activation(self.activation, dtype=self.dtype)
        h_in = act(make_dense(self.d_model, dtype=self.dtype, name="coord_proj0")(coords))
        return make_dense(self.d_model, dtype=self.dtype, name="coord_proj1")(h_in)

    @nn.compact
    def flow(self, h0: jax.Array) -> jax.Array:
        if self.depth < 1:
            raise ValueError(f"NeuralODE requires depth >= 1, got {self.depth}")
        if self.time_order < 0:
            raise ValueError(f"NeuralODE requires time_order >= 0, got {self.time_order}")

        d = self.d_model
        dt = jnp.asarray(self.horizon / float(self.depth), dtype=self.dtype)
        act = make_activation(self.activation, dtype=self.dtype)

        if self.time_order > 0:
            s_grid = jnp.linspace(
                jnp.asarray(-1.0, dtype=self.dtype),
                jnp.asarray(1.0, dtype=self.dtype),
                self.depth,
                dtype=self.dtype,
            )
            basis = chebyshev_basis(s_grid, self.time_order)  # (depth, time_order)
        else:
            basis = None

        if self.block == "coupled":
            if d < 2 or d % 2 != 0:
                raise ValueError(f"NeuralODE(block='coupled') requires even d_model >= 2, got {d}")
            half = d // 2
            W = self.param("W", nn.initializers.glorot_uniform(), (half, d), self.dtype)
            b_u = self.param("b_u", nn.initializers.constant(0.01), (d,), self.dtype)
            b_v = self.param("b_v", nn.initializers.constant(0.01), (d,), self.dtype)

            if basis is not None:
                w_tu = self.param("w_time_u", nn.initializers.zeros, (self.time_order, d), self.dtype)
                w_tv = self.param("w_time_v", nn.initializers.zeros, (self.time_order, d), self.dtype)
                shifts = (basis @ w_tu, basis @ w_tv)
            else:
                z0 = jnp.zeros((self.depth, 1), dtype=self.dtype)
                shifts = (z0, z0)

            if self.is_initializing():
                _ = act(h0[..., half:] @ W + b_u)

            def body(h_curr: jax.Array, shift_uv: tuple[jax.Array, jax.Array]):
                su, sv = shift_uv
                u, v = h_curr[..., :half], h_curr[..., half:]
                zu = v @ W + b_u + (su if basis is not None else jnp.asarray(0.0, dtype=self.dtype))
                u = u + dt * (act(zu) @ W.T)
                zv = u @ W + b_v + (sv if basis is not None else jnp.asarray(0.0, dtype=self.dtype))
                v = v - dt * (act(zv) @ W.T)
                return jnp.concatenate((u, v), axis=-1), None

            h, _ = jax.lax.scan(body, h0, shifts)
            return h

        if self.block == "single":
            W = self.param("W", nn.initializers.glorot_uniform(), (d, d), self.dtype)
            A = jnp.asarray(0.5, dtype=self.dtype) * (W - W.T)
            b = self.param("b", nn.initializers.constant(0.01), (d,), self.dtype)

            if basis is not None:
                w_t = self.param("w_time", nn.initializers.zeros, (self.time_order, d), self.dtype)
                shifts = basis @ w_t
            else:
                shifts = jnp.zeros((self.depth, 1), dtype=self.dtype)

            if self.is_initializing():
                _ = act(h0 @ A + b)

            def body(h_curr: jax.Array, shift_k: jax.Array):
                z = h_curr @ A + b + (shift_k if basis is not None else jnp.asarray(0.0, dtype=self.dtype))
                return h_curr + dt * act(z), None

            h, _ = jax.lax.scan(body, h0, shifts)
            return h

        raise ValueError(f"Unknown NeuralODE block '{self.block}'. Expected 'coupled' or 'single'.")

    @nn.compact
    def decode(self, h: jax.Array) -> jax.Array:
        return make_dense(self.out_dim, dtype=self.dtype, name="out_1")(h)

    @nn.compact
    def __call__(self, x: jax.Array, t: jax.Array | None = None) -> jax.Array:
        coords = x if t is None else jnp.concatenate((x, t), axis=-1)
        h0 = self.encode(coords)
        hK = self.flow(h0)
        return self.decode(hK)
