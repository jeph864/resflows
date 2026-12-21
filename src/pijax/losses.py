"""Exact JAX autodiff PDE loss functions ported from pipg.auto_losses."""

from __future__ import annotations

from typing import Any, Callable, Dict, Mapping, Tuple

import flax.linen as nn
import jax
import jax.numpy as jnp

LossTerms = Tuple[jax.Array, jax.Array, jax.Array]
LossFn = Callable[[Any, Dict[str, jax.Array]], LossTerms]


def init_state_convection(x0: jax.Array) -> jax.Array:
    return jnp.sin(x0)


def init_state_reaction(x0: jax.Array) -> jax.Array:
    sigma = jnp.pi / 4.0
    return jnp.exp(-((x0 - jnp.pi) ** 2) / (2.0 * sigma**2))


def init_state_heat(x0: jax.Array) -> jax.Array:
    return jnp.sin(jnp.pi * x0)


def init_state_1dwave(x0: jax.Array, c: float = 3.0) -> jax.Array:
    return jnp.sin(jnp.pi * x0) + 0.5 * jnp.sin(c * jnp.pi * x0)


def initial_state_fn(eq_name: str) -> Callable[[jax.Array], jax.Array]:
    eq = eq_name.lower()
    table = {
        "convection": init_state_convection,
        "reaction": init_state_reaction,
        "heat": init_state_heat,
        "wave": init_state_1dwave,
    }
    if eq not in table:
        raise ValueError(f"Unknown equation '{eq_name}'. Available: {sorted(table)}")
    return table[eq]


def _make_scalar_u(model: nn.Module) -> Callable[[Any, jax.Array, jax.Array], jax.Array]:
    def u_scalar(params: Any, x: jax.Array, t: jax.Array) -> jax.Array:
        coords = jnp.stack((x, t), axis=-1)
        out = model.apply(params, coords)
        return jnp.squeeze(out, axis=-1)

    return u_scalar


def _parse_weights(config: Mapping[str, Any] | None) -> Tuple[float, float, float]:
    if config is None:
        return (1.0, 1.0, 1.0)
    w = config.get("weights", (1.0, 1.0, 1.0))
    return (float(w[0]), float(w[1]), float(w[2]))


def make_convection_loss(model: nn.Module, config: Mapping[str, Any] | None = None) -> LossFn:
    """1D linear convection: u_t + c u_x = 0, periodic BC, u(x, 0) = sin(x)."""
    c = float(config.get("c", 50.0)) if config is not None else 50.0
    w1, w2, w3 = _parse_weights(config)
    u_scalar = _make_scalar_u(model)
    u_and_grad = jax.vmap(jax.value_and_grad(u_scalar, argnums=(1, 2)), in_axes=(None, 0, 0))

    def loss_fn(params: Any, data: Dict[str, jax.Array]) -> LossTerms:
        res = data["res"]
        b_left = data["b_left"]
        b_upper = data["b_upper"]
        b_lower = data["b_lower"]

        _, (u_x, u_t) = u_and_grad(params, res[:, 0], res[:, 1])
        pred_left = model.apply(params, b_left)[..., 0]
        pred_upper = model.apply(params, b_upper)[..., 0]
        pred_lower = model.apply(params, b_lower)[..., 0]

        loss_res = jnp.mean((u_t + c * u_x) ** 2)
        loss_ic = jnp.mean((pred_left - jnp.sin(b_left[:, 0])) ** 2)
        loss_bc = jnp.mean((pred_upper - pred_lower) ** 2)
        return w1 * loss_res, w2 * loss_ic, w3 * loss_bc

    return loss_fn


def make_reaction_loss(model: nn.Module, config: Mapping[str, Any] | None = None) -> LossFn:
    """1D reaction: u_t - c u (1 - u) = 0, periodic BC, Gaussian bump IC."""
    c = float(config.get("c", 5.0)) if config is not None else 5.0
    w1, w2, w3 = _parse_weights(config)
    u_scalar = _make_scalar_u(model)
    u_and_ut = jax.vmap(jax.value_and_grad(u_scalar, argnums=2), in_axes=(None, 0, 0))

    def loss_fn(params: Any, data: Dict[str, jax.Array]) -> LossTerms:
        res = data["res"]
        b_left = data["b_left"]
        b_upper = data["b_upper"]
        b_lower = data["b_lower"]

        u_res, u_t = u_and_ut(params, res[:, 0], res[:, 1])
        pred_left = model.apply(params, b_left)[..., 0]
        pred_upper = model.apply(params, b_upper)[..., 0]
        pred_lower = model.apply(params, b_lower)[..., 0]

        loss_res = jnp.mean((u_t - c * u_res * (1.0 - u_res)) ** 2)
        loss_ic = jnp.mean((pred_left - init_state_reaction(b_left[:, 0])) ** 2)
        loss_bc = jnp.mean((pred_upper - pred_lower) ** 2)
        return w1 * loss_res, w2 * loss_ic, w3 * loss_bc

    return loss_fn


def make_heat_loss(model: nn.Module, config: Mapping[str, Any] | None = None) -> LossFn:
    """1D heat: u_t - c u_xx = 0, zero Dirichlet BC, u(x, 0) = sin(pi x)."""
    c = float(config.get("c", 0.1)) if config is not None else 0.1
    w1, w2, w3 = _parse_weights(config)
    u_scalar = _make_scalar_u(model)
    grad_x = jax.grad(u_scalar, argnums=1)
    grad_t = jax.grad(u_scalar, argnums=2)

    def _u_xx_and_ut(params: Any, x: jax.Array, t: jax.Array) -> Tuple[jax.Array, jax.Array]:
        _, u_xx = jax.jvp(lambda x_: grad_x(params, x_, t), (x,), (jnp.ones_like(x),))
        u_t = grad_t(params, x, t)
        return u_xx, u_t

    u_xx_and_ut = jax.vmap(_u_xx_and_ut, in_axes=(None, 0, 0))

    def loss_fn(params: Any, data: Dict[str, jax.Array]) -> LossTerms:
        res = data["res"]
        b_left = data["b_left"]
        b_upper = data["b_upper"]
        b_lower = data["b_lower"]

        u_xx, u_t = u_xx_and_ut(params, res[:, 0], res[:, 1])
        pred_left = model.apply(params, b_left)[..., 0]
        pred_upper = model.apply(params, b_upper)[..., 0]
        pred_lower = model.apply(params, b_lower)[..., 0]

        loss_res = jnp.mean((u_t - c * u_xx) ** 2)
        loss_ic = jnp.mean((pred_left - jnp.sin(jnp.pi * b_left[:, 0])) ** 2)
        loss_bc = jnp.mean(pred_upper**2) + jnp.mean(pred_lower**2)
        return w1 * loss_res, w2 * loss_ic, w3 * loss_bc

    return loss_fn


def make_wave_loss(model: nn.Module, config: Mapping[str, Any] | None = None) -> LossFn:
    """1D wave: u_tt - 4 u_xx = 0, zero Dirichlet BC, u(x,0)=sin(pi x)+0.5 sin(c pi x), u_t(x,0)=0."""
    c = float(config.get("c", 3.0)) if config is not None else 3.0
    w1, w2, w3 = _parse_weights(config)
    u_scalar = _make_scalar_u(model)
    grad_x = jax.grad(u_scalar, argnums=1)
    grad_t = jax.grad(u_scalar, argnums=2)

    def _u_xx_and_utt(params: Any, x: jax.Array, t: jax.Array) -> Tuple[jax.Array, jax.Array]:
        _, u_xx = jax.jvp(lambda x_: grad_x(params, x_, t), (x,), (jnp.ones_like(x),))
        _, u_tt = jax.jvp(lambda t_: grad_t(params, x, t_), (t,), (jnp.ones_like(t),))
        return u_xx, u_tt

    u_xx_and_utt = jax.vmap(_u_xx_and_utt, in_axes=(None, 0, 0))
    u_and_ut_ic = jax.vmap(jax.value_and_grad(u_scalar, argnums=2), in_axes=(None, 0, 0))

    def loss_fn(params: Any, data: Dict[str, jax.Array]) -> LossTerms:
        res = data["res"]
        b_left = data["b_left"]
        b_upper = data["b_upper"]
        b_lower = data["b_lower"]

        u_xx, u_tt = u_xx_and_utt(params, res[:, 0], res[:, 1])
        pred_left, ui_t = u_and_ut_ic(params, b_left[:, 0], b_left[:, 1])
        pred_upper = model.apply(params, b_upper)[..., 0]
        pred_lower = model.apply(params, b_lower)[..., 0]

        loss_res = jnp.mean((u_tt - 4.0 * u_xx) ** 2)
        ic_target = jnp.sin(jnp.pi * b_left[:, 0]) + 0.5 * jnp.sin(c * jnp.pi * b_left[:, 0])
        loss_ic = jnp.mean((pred_left - ic_target) ** 2) + jnp.mean(ui_t**2)
        loss_bc = jnp.mean(pred_upper**2) + jnp.mean(pred_lower**2)
        return w1 * loss_res, w2 * loss_ic, w3 * loss_bc

    return loss_fn


def get_loss_fn(eq_name: str, model: nn.Module, config: Mapping[str, Any] | None = None) -> LossFn:
    """Return a compiled-ready PDE loss function `(params, data) -> (loss_res, loss_ic, loss_bc)`."""
    eq = eq_name.lower()
    builders = {
        "convection": make_convection_loss,
        "reaction": make_reaction_loss,
        "heat": make_heat_loss,
        "wave": make_wave_loss,
    }
    if eq not in builders:
        raise ValueError(f"Unknown equation '{eq_name}'. Available: {sorted(builders)}")
    return builders[eq](model, config)
