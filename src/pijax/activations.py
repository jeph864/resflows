"""Flax Linen activation modules matching pipg.models.base."""

from __future__ import annotations

from typing import Any

import flax.linen as nn
import jax
import jax.numpy as jnp

Dtype = Any


def make_dense(features: int, dtype: Dtype = jnp.float32, name: str | None = None) -> nn.Dense:
    """Create a Flax Dense layer with Xavier/Glorot uniform weights and 0.01 bias (matching pipg)."""
    return nn.Dense(
        features=features,
        dtype=dtype,
        param_dtype=dtype,
        kernel_init=nn.initializers.glorot_uniform(),
        bias_init=nn.initializers.constant(0.01),
        name=name,
    )


class WaveAct(nn.Module):
    dtype: Dtype = jnp.float32

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        w1 = self.param("w1", nn.initializers.ones, (1,), self.dtype)
        w2 = self.param("w2", nn.initializers.ones, (1,), self.dtype)
        return w1 * jnp.sin(x) + w2 * jnp.cos(x)


class WaveAct2(nn.Module):
    num_freqs: int = 4
    dtype: Dtype = jnp.float32

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        w1s = self.param("w1s", nn.initializers.ones, (self.num_freqs, 1), self.dtype)
        w2s = self.param("w2s", nn.initializers.ones, (self.num_freqs, 1), self.dtype)
        return jnp.sum(w1s) * jnp.sin(x) + jnp.sum(w2s) * jnp.cos(x)


class PTanh(nn.Module):
    dtype: Dtype = jnp.float32

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        w = self.param("w", nn.initializers.ones, (1,), self.dtype)
        return w * jnp.tanh(x)


class P2Tanh(nn.Module):
    dtype: Dtype = jnp.float32

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        w1 = self.param("w1", nn.initializers.ones, (1,), self.dtype)
        w2 = self.param("w2", nn.initializers.ones, (1,), self.dtype)
        return jnp.tanh(1.0 / (w1 + 1e-12)) + w2 * jnp.tanh(x)


class CausalWaveAct(nn.Module):
    init_freq: float = 1.0
    dtype: Dtype = jnp.float32

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        freq = self.param("freq", nn.initializers.constant(self.init_freq), (1,), self.dtype)
        phase = self.param("phase", nn.initializers.zeros, (1,), self.dtype)
        decay = self.param("decay", nn.initializers.constant(0.1), (1,), self.dtype)
        amp_sin = self.param("amp_sin", nn.initializers.ones, (1,), self.dtype)
        amp_cos = self.param("amp_cos", nn.initializers.ones, (1,), self.dtype)

        time = x[..., -1:]
        mod = jnp.exp(-decay * time)
        fx = freq * x + phase
        wave = amp_sin * jnp.sin(fx) + amp_cos * jnp.cos(fx)
        return wave * mod


_STATELESS_ACTIVATIONS = {
    "relu": jax.nn.relu,
    "selu": jax.nn.selu,
    "gelu": jax.nn.gelu,
    "elu": jax.nn.elu,
    "leakyrelu": jax.nn.leaky_relu,
    "softsign": jax.nn.soft_sign,
    "mish": lambda x: x * jnp.tanh(jax.nn.softplus(x)),
    "silu": jax.nn.silu,
    "swish": jax.nn.silu,
    "sine": jnp.sin,
    "sin": jnp.sin,
    "cosine": jnp.cos,
    "cos": jnp.cos,
    "tanh": jnp.tanh,
    "sigmoid": jax.nn.sigmoid,
    "softmax": jax.nn.softmax,
    "softplus": jax.nn.softplus,
    "identity": lambda x: x,
}

_PARAMETRIC_ACTIVATIONS = {
    "waveact": WaveAct,
    "waveact2": WaveAct2,
    "ptanh": PTanh,
    "p2tanh": P2Tanh,
    "causalwaveact": CausalWaveAct,
}


class Activation(nn.Module):
    """Uniform Flax Linen activation wrapper supporting stateless and parametric activations."""

    name_or_fn: str = "tanh"
    dtype: Dtype = jnp.float32

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        key = self.name_or_fn.lower()
        if key in _STATELESS_ACTIVATIONS:
            return _STATELESS_ACTIVATIONS[key](x)
        if key in _PARAMETRIC_ACTIVATIONS:
            return _PARAMETRIC_ACTIVATIONS[key](dtype=self.dtype)(x)
        raise ValueError(
            f"Unknown activation '{self.name_or_fn}'. "
            f"Supported: {sorted(list(_STATELESS_ACTIVATIONS) + list(_PARAMETRIC_ACTIVATIONS))}"
        )


def make_activation(name: str, dtype: Dtype = jnp.float32) -> Activation:
    return Activation(name_or_fn=name, dtype=dtype)
