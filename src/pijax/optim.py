"""Optax optimizer and learning-rate schedule factories, centered on L-BFGS."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import optax


@dataclass(frozen=True)
class OptimizerSpec:
    tx: optax.GradientTransformation | optax.GradientTransformationExtraArgs
    name: str
    is_lbfgs: bool
    uses_linesearch: bool
    schedule: optax.Schedule | float | None


def make_schedule(config: Mapping[str, Any], base_lr: float) -> optax.Schedule | float:
    """Create an Optax learning-rate schedule from config."""
    sched = config.get("scheduler", None)
    if not sched or str(sched).lower() == "none":
        return float(base_lr)

    sched_name = str(sched).lower()
    total_steps = max(1, int(config.get("training_iterations", 1000)))
    eta_min = float(config.get("eta_min", 0.0))

    if sched_name == "cosine":
        alpha = eta_min / base_lr if base_lr > 0 else 0.0
        return optax.cosine_decay_schedule(
            init_value=float(base_lr), decay_steps=total_steps, alpha=alpha
        )
    if sched_name == "exp":
        decay_rate = float(config.get("gamma", 0.99))
        transition_steps = int(config.get("transition_steps", 1))
        return optax.exponential_decay(
            init_value=float(base_lr),
            transition_steps=transition_steps,
            decay_rate=decay_rate,
        )
    if sched_name == "step":
        step_size = int(config.get("lr_step_size", config.get("step_size", 1000)))
        gamma = float(config.get("gamma", 0.1))
        boundaries = {
            step_size * k: gamma for k in range(1, max(2, total_steps // max(1, step_size) + 1))
        }
        return optax.piecewise_constant_schedule(
            init_value=float(base_lr), boundaries_and_scales=boundaries
        )
    raise ValueError(f"Unknown scheduler: '{sched}'")


def _make_linesearch(opt_cfg: Mapping[str, Any], precision: str = "float32"):
    ls_name = str(opt_cfg.get("linesearch", opt_cfg.get("line_search_fn", "zoom"))).lower()
    if ls_name in ("none", "false", "null"):
        return None

    is_low_prec = str(precision).lower() in ("float32", "fp32", "float16", "fp16", "bfloat16", "bf16")

    if ls_name in ("zoom", "strong_wolfe", "wolfe"):
        default_stepsize_prec = 1e-4 if is_low_prec else 1e-5
        default_approx_dec = 1e-4 if is_low_prec else 1e-6
        default_tol = 1e-6 if is_low_prec else 0.0
        kwargs: dict[str, Any] = {
            "max_linesearch_steps": int(opt_cfg.get("max_linesearch_steps", 25)),
            "slope_rtol": float(opt_cfg.get("slope_rtol", 1e-4)),
            "curv_rtol": float(opt_cfg.get("curv_rtol", 0.9)),
            "increase_factor": float(opt_cfg.get("increase_factor", 2.0)),
            "approx_dec_rtol": float(opt_cfg.get("approx_dec_rtol", default_approx_dec)),
            "stepsize_precision": float(opt_cfg.get("stepsize_precision", default_stepsize_prec)),
            "tol": float(opt_cfg.get("tol", default_tol)),
            "initial_guess_strategy": str(opt_cfg.get("initial_guess_strategy", "one")),
        }
        if opt_cfg.get("max_learning_rate", None) is not None:
            kwargs["max_learning_rate"] = float(opt_cfg["max_learning_rate"])
        return optax.scale_by_zoom_linesearch(**kwargs)

    if ls_name in ("backtracking", "armijo"):
        return optax.scale_by_backtracking_linesearch(
            max_backtracking_steps=int(
                opt_cfg.get("max_backtracking_steps", opt_cfg.get("max_linesearch_steps", 25))
            ),
            slope_rtol=float(opt_cfg.get("slope_rtol", 1e-4)),
            decrease_factor=float(opt_cfg.get("decrease_factor", 0.8)),
            increase_factor=float(opt_cfg.get("increase_factor", 1.5)),
            max_learning_rate=float(opt_cfg.get("max_learning_rate", 1.0)),
            atol=float(opt_cfg.get("atol", 0.0)),
            rtol=float(opt_cfg.get("rtol", 1e-5 if is_low_prec else 0.0)),
            store_grad=True,
        )

    raise ValueError(
        f"Unknown linesearch '{ls_name}'. Supported: zoom/strong_wolfe, backtracking, none"
    )


def make_optimizer(config: Mapping[str, Any]) -> OptimizerSpec:
    """Build an Optax optimizer transformation from experiment config."""
    name = str(config.get("optimizer", "lbfgs")).lower()
    opt_cfg = dict(config.get("optimizer_config", {}))

    if name == "lbfgs":
        precision = str(config.get("precision", "float32"))
        linesearch = _make_linesearch(opt_cfg, precision=precision)
        uses_ls = linesearch is not None
        memory_size = int(opt_cfg.get("memory_size", opt_cfg.get("history_size", 100)))
        scale_init_precond = bool(opt_cfg.get("scale_init_precond", True))

        lr_val = opt_cfg.get("lr", opt_cfg.get("learning_rate", None))
        if uses_ls:
            lr_arg = None if (lr_val is None or float(lr_val) == 1.0) else float(lr_val)
        else:
            lr_arg = float(lr_val) if lr_val is not None else 1.0

        tx = optax.lbfgs(
            learning_rate=lr_arg,
            memory_size=memory_size,
            scale_init_precond=scale_init_precond,
            linesearch=linesearch,
        )
        return OptimizerSpec(
            tx=tx,
            name="lbfgs",
            is_lbfgs=True,
            uses_linesearch=uses_ls,
            schedule=lr_arg,
        )

    base_lr = float(opt_cfg.get("lr", opt_cfg.get("learning_rate", 1e-3)))
    schedule = make_schedule(config, base_lr)
    clip_grad = bool(config.get("clip_grad", False))
    max_norm = float(config.get("max_grad_norm", 1.0))

    if name == "adam":
        tx = optax.adam(
            learning_rate=schedule,
            b1=float(opt_cfg.get("b1", 0.9)),
            b2=float(opt_cfg.get("b2", 0.999)),
            eps=float(opt_cfg.get("eps", 1e-8)),
        )
    elif name == "adamw":
        tx = optax.adamw(
            learning_rate=schedule,
            b1=float(opt_cfg.get("b1", 0.9)),
            b2=float(opt_cfg.get("b2", 0.999)),
            eps=float(opt_cfg.get("eps", 1e-8)),
            weight_decay=float(opt_cfg.get("weight_decay", 0.0)),
        )
    else:
        raise ValueError(f"Unknown optimizer '{name}'. Supported: lbfgs, adam, adamw")

    if clip_grad:
        tx = optax.chain(optax.clip_by_global_norm(max_norm), tx)

    return OptimizerSpec(
        tx=tx,
        name=name,
        is_lbfgs=False,
        uses_linesearch=False,
        schedule=schedule,
    )
