"""Flax Linen MLP model matching pipg.models.mlp."""

from __future__ import annotations

from typing import Any, Sequence

import flax.linen as nn
import jax
import jax.numpy as jnp

from ..activations import make_activation, make_dense

Dtype = Any


class MLP(nn.Module):
    """Standard PINN MLP accepting either a single coord tensor (..., D) or (x, t)."""

    in_dim: int = 2
    out_dim: int = 1
    num_layers: int = 4
    hidden_dim: int = 128
    layers: Sequence[int] | None = None
    activation: str = "tanh"
    dtype: Dtype = jnp.float32

    @nn.compact
    def __call__(self, x: jax.Array, t: jax.Array | None = None) -> jax.Array:
        h = x if t is None else jnp.concatenate((x, t), axis=-1)
        if self.layers is not None:
            layer_dims = tuple(self.layers)
            # layer_dims includes [in_dim, h1, ..., out_dim]
            for dim in layer_dims[1:-1]:
                h = make_dense(dim, dtype=self.dtype)(h)
                h = make_activation(self.activation, dtype=self.dtype)(h)
            h = make_dense(layer_dims[-1], dtype=self.dtype)(h)
        else:
            for _ in range(self.num_layers - 1):
                h = make_dense(self.hidden_dim, dtype=self.dtype)(h)
                h = make_activation(self.activation, dtype=self.dtype)(h)
            h = make_dense(self.out_dim, dtype=self.dtype)(h)
        return h
