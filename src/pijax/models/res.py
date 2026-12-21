"""Flax Linen residual PINN architectures (flagship RevRes, RMSNorm baselines, and legacy TimeScaledRes)."""

from __future__ import annotations

from typing import Any

import flax.linen as nn
import jax
import jax.numpy as jnp

from ..activations import make_activation, make_dense

Dtype = Any


# ==================== Legacy TimeScaledRes ====================


class TimeScaledBlock(nn.Module):
    """Legacy residual block combining spatial features e_x with global time embedding e_t."""

    d_model: int
    activation: str = "tanh"
    dtype: Dtype = jnp.float32

    @nn.compact
    def __call__(self, e_x: jax.Array, e_t: jax.Array) -> jax.Array:
        hx = make_dense(self.d_model, dtype=self.dtype, name="x_proj")(e_x)
        hx = make_activation(self.activation, dtype=self.dtype)(e_t * hx)
        out = make_dense(self.d_model, dtype=self.dtype, name="probe")(hx)
        return e_x + out


class TimeScaledRes(nn.Module):
    """Legacy residual network keeping time embedding e_t global across all spatial blocks."""

    in_dim: int = 2
    out_dim: int = 1
    d_model: int = 32
    depth: int = 3
    activation: str = "waveact"
    dtype: Dtype = jnp.float32

    @nn.compact
    def __call__(self, x: jax.Array, t: jax.Array | None = None) -> jax.Array:
        x_in, t_in = (x[..., :-1], x[..., -1:]) if t is None else (x, t)

        e_x = make_dense(self.d_model, dtype=self.dtype, name="x_proj")(x_in)
        e_t = make_dense(self.d_model, dtype=self.dtype, name="t_proj")(t_in)

        for i in range(self.depth):
            e_x = TimeScaledBlock(
                d_model=self.d_model,
                activation=self.activation,
                dtype=self.dtype,
                name=f"block_{i}",
            )(e_x, e_t)

        h_out = jnp.concatenate((e_x, e_t), axis=-1)
        h_out = make_activation(self.activation, dtype=self.dtype)(
            make_dense(self.d_model, dtype=self.dtype, name="out_0")(h_out)
        )
        return make_dense(self.out_dim, dtype=self.dtype, name="out_1")(h_out)


# ==================== RMSNorm Residual Baselines ====================


def scaled_rmsnorm(z: jax.Array, scale: float = 2.0, eps: float = 1e-4) -> jax.Array:
    """Scale-invariant per-point RMS normalization: scale * z / rms(z)."""
    s = jnp.asarray(scale, dtype=z.dtype)
    e = jnp.asarray(eps, dtype=z.dtype)
    return s * z * jax.lax.rsqrt(jnp.mean(z * z, axis=-1, keepdims=True) + e)


class RMSResPINN(nn.Module):
    """Residual PINN with sub-then-scale coordinate conditioning, scaled RMSNorm, and linear head."""

    in_dim: int = 2
    out_dim: int = 1
    d_model: int = 8
    depth: int = 3
    activation: str = "tanh"
    norm_scale: float = 2.0
    norm_eps: float = 1e-4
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

        h = make_dense(self.d_model, dtype=self.dtype, name="proj")(c)
        for i in range(self.depth):
            z = make_dense(self.d_model, dtype=self.dtype, name=f"block_{i}_0")(h)
            a = make_activation(self.activation, dtype=self.dtype)(
                scaled_rmsnorm(z, self.norm_scale, self.norm_eps)
            )
            h = h + make_dense(self.d_model, dtype=self.dtype, name=f"block_{i}_1")(a)

        a_out = make_activation(self.activation, dtype=self.dtype)(
            scaled_rmsnorm(h, self.norm_scale, self.norm_eps)
        )
        return make_dense(self.out_dim, dtype=self.dtype, name="head")(a_out)


class TimeScaledRMSBlock(nn.Module):
    """Additive time-injected residual block with zero-initialized global e_t gate and scaled RMSNorm."""

    d_model: int
    activation: str = "tanh"
    norm_scale: float = 2.0
    norm_eps: float = 1e-4
    dtype: Dtype = jnp.float32

    @nn.compact
    def __call__(self, h: jax.Array, e_t: jax.Array) -> jax.Array:
        hx = make_dense(self.d_model, dtype=self.dtype, name="x_proj")(h)
        gt = self.param("gt", nn.initializers.zeros, (self.d_model,), self.dtype)
        a = make_activation(self.activation, dtype=self.dtype)(
            scaled_rmsnorm(hx + gt * e_t, self.norm_scale, self.norm_eps)
        )
        return h + make_dense(self.d_model, dtype=self.dtype, name="probe")(a)


class TimeScaledRMSRes(nn.Module):
    """TimeScaledRes with symmetric h0 = e_x + e_t, zero-init per-block e_t gate, and scaled RMSNorm."""

    in_dim: int = 2
    out_dim: int = 1
    d_model: int = 8
    depth: int = 3
    activation: str = "tanh"
    norm_scale: float = 2.0
    norm_eps: float = 1e-4
    coord_scale: bool = True
    concat_out: bool = False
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
        h = e_x + e_t

        for i in range(self.depth):
            h = TimeScaledRMSBlock(
                d_model=self.d_model,
                activation=self.activation,
                norm_scale=self.norm_scale,
                norm_eps=self.norm_eps,
                dtype=self.dtype,
                name=f"block_{i}",
            )(h, e_t)

        if self.concat_out:
            h_out = jnp.concatenate((h, e_t), axis=-1)
            z_out = make_dense(self.d_model, dtype=self.dtype, name="out_0")(h_out)
            a_out = make_activation(self.activation, dtype=self.dtype)(
                scaled_rmsnorm(z_out, self.norm_scale, self.norm_eps)
            )
            return make_dense(self.out_dim, dtype=self.dtype, name="out_1")(a_out)

        a_out = make_activation(self.activation, dtype=self.dtype)(
            scaled_rmsnorm(h, self.norm_scale, self.norm_eps)
        )
        return make_dense(self.out_dim, dtype=self.dtype, name="out_1")(a_out)


# ==================== Flagship Zero-Norm RevRes ====================


class RevResBlock(nn.Module):
    """Single-branch volume-preserving (|det J_h| == 1) coupling + cyclic roll residual block.

    Updates the first half u of h = [u, v] conditioned on v and a global coordinate embedding e,
    then rolls channels by a coprime shift (default d_model // 2 - 1) so all channels mix
    without matrix solves, normalization, or two separate coupling branches.
    """

    d_model: int
    activation: str = "tanh"
    shift: int | None = None
    dtype: Dtype = jnp.float32

    @nn.compact
    def __call__(self, h: jax.Array, e: jax.Array) -> jax.Array:
        half = self.d_model // 2
        shift = self.shift if self.shift is not None else max(1, half - 1)
        u, v = h[..., :half], h[..., half:]
        z = make_dense(self.d_model, dtype=self.dtype, name="f0")(v) + e
        a = make_activation(self.activation, dtype=self.dtype)(z)
        u = u + make_dense(half, dtype=self.dtype, name="f1")(a)
        return jnp.roll(jnp.concatenate((u, v), axis=-1), shift=shift, axis=-1)


class RevRes(nn.Module):
    """Flagship zero-normalization reversible / volume-preserving ResPINN.

    Evolves a fixed unit initial state h_0 = [1, 0, ..., 0] through `depth` single-branch
    RevResBlocks driven by a single shared coordinate embedding e = Dense(d_model)(c),
    with sub-then-scale coordinate conditioning and a direct linear readout.
    Each block satisfies |det(dh_{i+1}/dh_i)| == 1 identically with O(d^2) cost and zero
    normalization layers.
    """

    in_dim: int = 2
    out_dim: int = 1
    d_model: int = 32
    depth: int = 6
    activation: str = "tanh"
    shift: int | None = None
    coord_scale: bool = True
    dtype: Dtype = jnp.float32

    @nn.compact
    def __call__(self, x: jax.Array, t: jax.Array | None = None) -> jax.Array:
        if self.d_model < 2 or self.d_model % 2 != 0:
            raise ValueError(f"RevRes requires an even d_model >= 2, got {self.d_model}")

        coords = x if t is None else jnp.concatenate((x, t), axis=-1)
        coord_dim = coords.shape[-1]
        if self.coord_scale:
            log_s = self.param("in_log_s", nn.initializers.zeros, (coord_dim,), self.dtype)
            mu = self.param("in_mu", nn.initializers.zeros, (coord_dim,), self.dtype)
            c = jnp.exp(log_s) * (coords - mu)
        else:
            c = coords

        e = make_dense(self.d_model, dtype=self.dtype, name="coord_proj")(c)
        h0 = jnp.zeros((self.d_model,), dtype=self.dtype).at[0].set(
            jnp.asarray(1.0, dtype=self.dtype)
        )
        h = jnp.broadcast_to(h0, coords.shape[:-1] + (self.d_model,))

        for i in range(self.depth):
            h = RevResBlock(
                d_model=self.d_model,
                activation=self.activation,
                shift=self.shift,
                dtype=self.dtype,
                name=f"block_{i}",
            )(h, e)

        return make_dense(self.out_dim, dtype=self.dtype, name="out_1")(h)
