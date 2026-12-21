"""Norm-preserving rational orthogonal (Cayley) flow PINN architectures."""

from __future__ import annotations

from typing import Any

import flax.linen as nn
import jax
import jax.numpy as jnp

from ..activations import make_dense

Dtype = Any


class CayleyBlock(nn.Module):
    """State- and coordinate-conditioned rational SO(d) Cayley rotation block.

    Constructs an exact skew-symmetric generator A(h, e_x, e_t) in so(d) and applies
    the Cayley transform h_{i+1} = (I - A)^{-1} (I + A) h_i, preserving ||h||_2 identically
    without any normalization layers or trigonometric activations.
    """

    d_model: int
    dtype: Dtype = jnp.float32

    @nn.compact
    def __call__(self, h: jax.Array, e_x: jax.Array, e_t: jax.Array) -> jax.Array:
        z = make_dense(self.d_model, dtype=self.dtype, name="h_proj")(h)
        gx = self.param("gx", nn.initializers.ones, (self.d_model,), self.dtype)
        gt = self.param("gt", nn.initializers.ones, (self.d_model,), self.dtype)
        z = z + gx * e_x + gt * e_t

        u = self.param(
            "U",
            nn.initializers.glorot_uniform(),
            (self.d_model, self.d_model),
            self.dtype,
        )
        v = self.param(
            "V",
            nn.initializers.glorot_uniform(),
            (self.d_model, self.d_model),
            self.dtype,
        )
        m = jnp.einsum("...k,bk,ck->...bc", z, u, v)
        half = jnp.asarray(0.5, dtype=self.dtype)
        a = half * (m - jnp.swapaxes(m, -1, -2))

        eye = jnp.eye(self.d_model, dtype=self.dtype)
        rhs = h + jnp.einsum("...bc,...c->...b", a, h)
        return jnp.linalg.solve(eye - a, rhs[..., None])[..., 0]


class CayleyFlow(nn.Module):
    """Exact norm-preserving rational orthogonal flow PINN.

    Evolves an initial state h_0 through `depth` coordinate-conditioned Cayley rotations
    in SO(d_model), guaranteeing ||h_i(x, t)||_2 == ||h_0||_2 at every point and layer
    with zero normalization layers and zero trigonometric activations.

    When `fixed_unit_h0=True` (CayleyUnitH0), h_0 = [1, 0, ..., 0] so ||h_i||_2 == 1.
    When `fixed_unit_h0=False`, h_0 is a learnable constant vector in R^{d_model}.
    """

    in_dim: int = 2
    out_dim: int = 1
    d_model: int = 8
    depth: int = 4
    fixed_unit_h0: bool = True
    coord_scale: bool = True
    dtype: Dtype = jnp.float32

    @nn.compact
    def __call__(self, x: jax.Array, t: jax.Array | None = None) -> jax.Array:
        coords = x if t is None else jnp.concatenate((x, t), axis=-1)
        coord_dim = coords.shape[-1]

        if self.coord_scale:
            log_s = self.param("in_log_s", nn.initializers.zeros, (coord_dim,), self.dtype)
            mu = self.param("in_mu", nn.initializers.zeros, (coord_dim,), self.dtype)
            c = jnp.exp(log_s) * (coords - mu)
        else:
            c = coords

        x_in, t_in = c[..., :-1], c[..., -1:]
        e_x = make_dense(self.d_model, dtype=self.dtype, name="x_proj")(x_in)
        e_t = make_dense(self.d_model, dtype=self.dtype, name="t_proj")(t_in)

        if self.fixed_unit_h0:
            h0 = jnp.zeros((self.d_model,), dtype=self.dtype).at[0].set(
                jnp.asarray(1.0, dtype=self.dtype)
            )
        else:
            h0 = self.param("h0", nn.initializers.normal(1.0), (self.d_model,), self.dtype)
        h = jnp.broadcast_to(h0, coords.shape[:-1] + (self.d_model,))

        for i in range(self.depth):
            h = CayleyBlock(d_model=self.d_model, dtype=self.dtype, name=f"block_{i}")(
                h, e_x, e_t
            )

        return make_dense(self.out_dim, dtype=self.dtype, name="out_1")(h)
