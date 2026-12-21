"""Model registry and factory for pijax Flax Linen models."""

from __future__ import annotations

import copy
import inspect
from typing import Any, Dict, Iterable, Mapping

import flax.linen as nn

from ..data import resolve_dtype
from .cayley import CayleyBlock, CayleyFlow
from .mlp import MLP
from .node import NeuralODE
from .res import (
    RMSResPINN,
    RevRes,
    RevResBlock,
    TimeScaledBlock,
    TimeScaledRMSBlock,
    TimeScaledRMSRes,
    TimeScaledRes,
)

_MODEL_REGISTRY: Dict[str, tuple[type[nn.Module], Dict[str, Any]]] = {}


def _freeze_value(v: Any) -> Any:
    """Recursively convert lists/dicts into hashable tuples for Flax dataclass fields."""
    if isinstance(v, list):
        return tuple(_freeze_value(x) for x in v)
    if isinstance(v, dict):
        return tuple(sorted((k, _freeze_value(val)) for k, val in v.items()))
    return v


def register_model(
    name: str,
    cls: type[nn.Module],
    *,
    defaults: Dict[str, Any] | None = None,
    aliases: Iterable[str] = (),
) -> None:
    entry = (cls, copy.deepcopy(defaults or {}))
    _MODEL_REGISTRY[name.lower()] = entry
    for alias in aliases:
        _MODEL_REGISTRY[alias.lower()] = entry


register_model(
    "mlp",
    MLP,
    defaults={
        "in_dim": 2,
        "out_dim": 1,
        "num_layers": 4,
        "hidden_dim": 128,
        "activation": "tanh",
    },
)

register_model(
    "revres",
    RevRes,
    defaults={
        "in_dim": 2,
        "out_dim": 1,
        "d_model": 32,
        "depth": 6,
        "activation": "tanh",
        "coord_scale": True,
    },
    aliases=["rev_res", "respinn"],
)

register_model(
    "node",
    NeuralODE,
    defaults={
        "in_dim": 2,
        "out_dim": 1,
        "d_model": 64,
        "depth": 12,
        "horizon": 3.0,
        "block": "coupled",
        "activation": "tanh",
        "time_order": 4,
    },
    aliases=["neural_ode", "node_coupled"],
)

register_model(
    "node_single",
    NeuralODE,
    defaults={
        "in_dim": 2,
        "out_dim": 1,
        "d_model": 64,
        "depth": 24,
        "horizon": 3.0,
        "block": "single",
        "activation": "tanh",
        "time_order": 4,
    },
)

register_model(
    "cayley",
    CayleyFlow,
    defaults={
        "in_dim": 2,
        "out_dim": 1,
        "d_model": 8,
        "depth": 4,
        "fixed_unit_h0": True,
        "coord_scale": True,
    },
    aliases=["cayley_unit", "cayley_unit_h0"],
)

register_model(
    "cayley_flow",
    CayleyFlow,
    defaults={
        "in_dim": 2,
        "out_dim": 1,
        "d_model": 8,
        "depth": 4,
        "fixed_unit_h0": False,
        "coord_scale": True,
    },
    aliases=["cayleyflow"],
)

register_model(
    "res_rms",
    RMSResPINN,
    defaults={
        "in_dim": 2,
        "out_dim": 1,
        "depth": 3,
        "d_model": 8,
        "activation": "tanh",
        "norm_scale": 2.0,
        "norm_eps": 1e-4,
        "coord_scale": True,
    },
    aliases=["res_lin", "resrms", "rmsres"],
)

register_model(
    "tsres_rms",
    TimeScaledRMSRes,
    defaults={
        "in_dim": 2,
        "out_dim": 1,
        "depth": 3,
        "d_model": 8,
        "activation": "tanh",
        "norm_scale": 2.0,
        "norm_eps": 1e-4,
        "coord_scale": True,
        "concat_out": False,
    },
    aliases=["tsres_add", "tsresrms"],
)

register_model(
    "tsres",
    TimeScaledRes,
    defaults={
        "in_dim": 2,
        "out_dim": 1,
        "depth": 3,
        "d_model": 32,
        "activation": "waveact",
    },
    aliases=["timescaledres", "timescaled", "tscale"],
)


def list_models() -> list[str]:
    return sorted(_MODEL_REGISTRY.keys())


def get_model(config: Mapping[str, Any]) -> nn.Module:
    """Instantiate a Flax Linen model from an experiment config dict."""
    name = str(config["model"]).lower()
    if name not in _MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{config['model']}'. Available: {list_models()}")

    cls, defaults = _MODEL_REGISTRY[name]
    merged = copy.deepcopy(defaults)
    user_cfg = copy.deepcopy(dict(config.get("model_config", {})))

    # Deep-merge kernel_config if both default and user specify it
    if isinstance(merged.get("kernel_config"), dict) and isinstance(user_cfg.get("kernel_config"), dict):
        kc = {**merged["kernel_config"], **user_cfg.pop("kernel_config")}
        merged["kernel_config"] = kc
    merged.update(user_cfg)

    dtype = resolve_dtype(config.get("precision", "float32"))
    merged["dtype"] = dtype

    # Filter to valid dataclass fields of cls and freeze nested lists/dicts
    valid_fields = set(inspect.signature(cls).parameters.keys())
    kwargs = {}
    for k, v in merged.items():
        if k in valid_fields:
            kwargs[k] = _freeze_value(v) if k != "dtype" else v

    return cls(**kwargs)


__all__ = [
    "CayleyBlock",
    "CayleyFlow",
    "MLP",
    "NeuralODE",
    "RMSResPINN",
    "RevRes",
    "RevResBlock",
    "TimeScaledBlock",
    "TimeScaledRMSBlock",
    "TimeScaledRMSRes",
    "TimeScaledRes",
    "get_model",
    "list_models",
    "register_model",
]
