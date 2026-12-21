"""YAML sweep expansion utilities compatible with resflows/experiments/sweep_train.py."""

from __future__ import annotations

import copy
import itertools
from typing import Any, Dict, List, Tuple

Path = Tuple[str, ...]
_LITERAL_KEY = "_literal"


def _is_literal_dict(d: Any) -> bool:
    return isinstance(d, dict) and set(d.keys()) == {_LITERAL_KEY}


def _unwrap_literals(x: Any) -> Any:
    if isinstance(x, dict):
        if _is_literal_dict(x):
            return _unwrap_literals(x[_LITERAL_KEY])
        return {k: _unwrap_literals(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_unwrap_literals(v) for v in x]
    return x


def _find_list_fields(cfg: Any, prefix: Path = ()) -> List[Tuple[Path, list]]:
    out: List[Tuple[Path, list]] = []
    if isinstance(cfg, dict):
        if _is_literal_dict(cfg):
            return out
        for k, v in cfg.items():
            out += _find_list_fields(v, prefix + (k,))
    elif isinstance(cfg, list):
        out.append((prefix, cfg))
    return out


def _set_in(d: Dict[str, Any], path: Path, value: Any) -> None:
    for k in path[:-1]:
        d = d.setdefault(k, {})
    d[path[-1]] = value


def _expand_dict(d: Dict[str, Any]) -> List[Dict[str, Any]]:
    fields = _find_list_fields(d)
    if not fields:
        return [copy.deepcopy(_unwrap_literals(d))]
    paths = [p for p, _ in fields]
    grids = [vals for _, vals in fields]
    out: List[Dict[str, Any]] = []
    for combo in itertools.product(*grids):
        inst = copy.deepcopy(d)
        for p, v in zip(paths, combo):
            _set_in(inst, p, v)
        out.append(_unwrap_literals(inst))
    return out


def _expand_named_entry(
    entry: Dict[str, Any], *, config_key: str = "config"
) -> List[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
    names_val = entry.get("name")
    names = names_val if isinstance(names_val, list) else [names_val]
    cfg_base = entry.get(config_key, {}) or {}
    cfg_variants = _expand_dict(cfg_base)
    meta = {k: v for k, v in entry.items() if k not in ("name", config_key)}
    return [(n, meta, cfg) for n, cfg in itertools.product(names, cfg_variants)]


def assemble_runs(base: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Expand a YAML config into a list of single-run config dicts."""
    models = [m for m in base.get("models", []) if m.get("active", True)]
    opts = [o for o in base.get("optimizers", []) if o.get("active", True)]
    if not models:
        raise ValueError("Config must contain at least one active entry in 'models'")
    if not opts:
        raise ValueError("Config must contain at least one active entry in 'optimizers'")

    top_base = {k: v for k, v in base.items() if k not in ("models", "optimizers")}
    top_variants = _expand_dict(top_base)

    runs: List[Dict[str, Any]] = []
    for top_cfg in top_variants:
        eq = top_cfg.get("equation", "eq")

        model_variants = []
        for m_entry in models:
            model_variants.extend(_expand_named_entry(m_entry, config_key="config"))

        opt_variants = []
        for o_entry in opts:
            opt_variants.extend(_expand_named_entry(o_entry, config_key="config"))

        for m_name, m_meta, m_cfg in model_variants:
            tag = m_meta.get("tag", "")
            exp_tag = f"-{tag}" if tag else ""
            exp_name = f"{m_name}-{eq}{exp_tag}"

            for o_name, o_meta, o_cfg in opt_variants:
                sweep_params: Dict[str, Any] = {
                    **top_cfg,
                    "model": m_name,
                    "model_config": m_cfg,
                    "optimizer": o_name,
                    "optimizer_config": o_cfg,
                    "exp_name": exp_name,
                }
                if "activation" in m_cfg and "activation" not in sweep_params:
                    sweep_params["activation"] = m_cfg["activation"]
                if "scheduler" in o_meta or "scheduler" in m_meta:
                    sweep_params["scheduler"] = o_meta.get("scheduler") or m_meta.get("scheduler")
                    if "eta_min" in o_meta:
                        sweep_params["eta_min"] = o_meta["eta_min"]
                    elif "eta_min" in m_meta:
                        sweep_params["eta_min"] = m_meta["eta_min"]
                if "training_iterations" in o_meta and isinstance(o_meta["training_iterations"], int):
                    sweep_params["training_iterations"] = o_meta["training_iterations"]
                if "tolerance_grad" in o_meta:
                    sweep_params["tolerance_grad"] = o_meta["tolerance_grad"]
                if "tolerance_change" in o_meta:
                    sweep_params["tolerance_change"] = o_meta["tolerance_change"]
                runs.append(sweep_params)
    return runs
