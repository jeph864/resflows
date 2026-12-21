"""Tests for pijax models, exact JAX PDE autodiff losses, Optax L-BFGS training, and sweeps."""

from __future__ import annotations

import os
import tempfile

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
import yaml

from pijax.data import get_flat_dataset
from pijax.losses import get_loss_fn
from pijax.models import get_model
from pijax.optim import make_optimizer
from pijax.sweep import assemble_runs
from pijax.trainer import count_parameters, evaluate_model, train_model

jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize(
    "model_name,model_cfg,precision",
    [
        ("mlp", {"layers": [2, 32, 32, 1], "activation": "tanh"}, "float32"),
        ("mlp", {"layers": [2, 32, 32, 1], "activation": "waveact"}, "float64"),
        ("tsres", {"depth": 3, "d_model": 16, "activation": "waveact"}, "float64"),
        ("tsres", {"depth": 2, "d_model": 16, "activation": "tanh"}, "float32"),
        ("cayley", {"depth": 4, "d_model": 8}, "float32"),
        ("cayley_flow", {"depth": 4, "d_model": 8, "coord_scale": False}, "float64"),
        ("res_rms", {"depth": 3, "d_model": 8, "activation": "tanh"}, "float32"),
        ("tsres_rms", {"depth": 3, "d_model": 8, "activation": "tanh"}, "float32"),
        ("tsres_rms", {"depth": 3, "d_model": 8, "activation": "tanh", "concat_out": True}, "float64"),
        ("revres", {"depth": 6, "d_model": 16, "activation": "tanh"}, "float32"),
        ("revres", {"depth": 12, "d_model": 8, "activation": "tanh", "coord_scale": False}, "float64"),
        ("node", {"depth": 12, "d_model": 16, "time_order": 4}, "float32"),
        ("node", {"depth": 8, "d_model": 16, "time_order": 0}, "float64"),
        ("node_single", {"depth": 12, "d_model": 16, "time_order": 4}, "float32"),
        ("node_single", {"depth": 8, "d_model": 16, "time_order": 0}, "float64"),
    ],
)
def test_models_init_forward_and_dtype(model_name, model_cfg, precision):
    expected_dtype = jnp.float64 if precision == "float64" else jnp.float32
    cfg = {"model": model_name, "model_config": model_cfg, "precision": precision}
    model = get_model(cfg)
    x = jnp.ones((5, 2), dtype=expected_dtype)
    params = model.init(jax.random.PRNGKey(0), x)
    out = model.apply(params, x)
    assert out.shape == (5, 1)
    assert out.dtype == expected_dtype
    for leaf in jax.tree_util.tree_leaves(params):
        assert leaf.dtype == expected_dtype


class _AnalyticalModel(nn.Module):
    """Mock Flax module returning exact analytical solutions to verify PDE loss operators."""

    eq: str
    c: float

    @nn.compact
    def __call__(self, coords: jax.Array) -> jax.Array:
        x = coords[..., 0]
        t = coords[..., 1]
        if self.eq == "convection":
            u = jnp.sin(x - self.c * t)
        elif self.eq == "heat":
            u = jnp.sin(jnp.pi * x) * jnp.exp(-self.c * (jnp.pi**2) * t)
        elif self.eq == "wave":
            u = jnp.sin(jnp.pi * x) * jnp.cos(2.0 * jnp.pi * t) + 0.5 * jnp.sin(
                self.c * jnp.pi * x
            ) * jnp.cos(2.0 * self.c * jnp.pi * t)
        elif self.eq == "reaction":
            h = jnp.exp(-((x - jnp.pi) ** 2) / (2.0 * (jnp.pi / 4.0) ** 2))
            e = jnp.exp(self.c * t)
            u = (h * e) / (h * e + 1.0 - h)
        else:
            raise ValueError(self.eq)
        return u[..., None]


@pytest.mark.parametrize(
    "eq,c",
    [
        ("convection", 50.0),
        ("heat", 0.1),
        ("wave", 3.0),
        ("reaction", 5.0),
    ],
)
def test_exact_analytical_solutions_zero_pde_loss(eq, c):
    """Exact analytical solution must yield near-zero (res, ic, bc) losses in float64."""
    data = get_flat_dataset(21, 21, 21, 21, eq, precision="float64")
    model = _AnalyticalModel(eq=eq, c=c)
    params = model.init(jax.random.PRNGKey(0), data["res"][:1])
    loss_fn = get_loss_fn(eq, model, {"c": c})
    l_res, l_ic, l_bc = loss_fn(params, data)
    assert float(l_res) < 1e-12, f"{eq} l_res={l_res}"
    assert float(l_ic) < 1e-12, f"{eq} l_ic={l_ic}"
    assert float(l_bc) < 1e-12, f"{eq} l_bc={l_bc}"


def test_optax_lbfgs_converges_on_heat():
    """End-to-end Optax L-BFGS test: flagship RevRes converges rapidly on 1D heat equation in float64."""
    config = {
        "equation": "heat",
        "c": 0.1,
        "model": "revres",
        "precision": "float64",
        "model_config": {
            "depth": 6,
            "d_model": 16,
            "out_dim": 1,
            "activation": "tanh",
        },
        "optimizer": "lbfgs",
        "optimizer_config": {
            "memory_size": 30,
            "linesearch": "zoom",
            "max_linesearch_steps": 20,
            "initial_guess_strategy": "one",
        },
        "training_iterations": 150,
        "log_every": 50,
        "test_points_x": 31,
        "test_points_t": 31,
        "use_wandb": False,
    }
    data = get_flat_dataset(31, 31, 31, 31, "heat", precision="float64")
    model = get_model(config)
    params = model.init(jax.random.PRNGKey(0), jnp.zeros((1, 2), dtype=jnp.float64))
    opt_spec = make_optimizer(config)
    loss_fn = get_loss_fn("heat", model, config)

    with tempfile.TemporaryDirectory() as tmpdir:
        config["exp_path"] = tmpdir
        best_params, _, loss_track, _ = train_model(model, params, data, opt_spec, loss_fn, config)
        assert os.path.exists(os.path.join(tmpdir, "best_params.pkl"))

    init_loss = sum(loss_track[0])
    final_loss = sum(loss_track[-1])
    _, errors = evaluate_model(model, best_params, data, config)
    assert final_loss < init_loss * 1e-4, f"Loss did not converge enough: {init_loss} -> {final_loss}"
    assert errors["rl2"] < 5e-3, f"rl2 too high: {errors['rl2']}"


def test_sweep_assembly_handles_literals_and_cartesian():
    yaml_text = """
equation: [heat, wave]
seed: [0, 1]
models:
  - name: revres
    active: true
    config:
      depth: [4, 6]
      activation: [tanh]
      extra_meta: {_literal: {tag: "flagship", dims: [16, 32]}}
  - name: mlp
    active: false
    config:
      layers: {_literal: [2, 32, 1]}
optimizers:
  - name: lbfgs
    active: true
    training_iterations: 500
    config:
      memory_size: [20, 50]
"""
    base = yaml.safe_load(yaml_text)
    runs = assemble_runs(base)
    # 2 eq * 2 seed * 2 depth * 2 memory_size = 16 runs
    assert len(runs) == 16
    assert all(r["model"] == "revres" for r in runs)
    assert all(r["training_iterations"] == 500 for r in runs)
    assert runs[0]["model_config"]["extra_meta"]["dims"] == [16, 32]


def test_lbfgs_linesearch_precision_defaults():
    """make_optimizer builds standard optax.lbfgs with precision-appropriate zoom defaults."""
    for precision in ("float32", "float64"):
        spec = make_optimizer(
            {
                "optimizer": "lbfgs",
                "precision": precision,
                "optimizer_config": {"memory_size": 10, "linesearch": "zoom"},
            }
        )
        assert spec.is_lbfgs and spec.uses_linesearch
        w = jnp.array([1.0, 2.0], dtype=jnp.float32 if precision == "float32" else jnp.float64)
        state = spec.tx.init(w)
        loss_fn = lambda p: jnp.sum(p**2)
        val, grad = jax.value_and_grad(loss_fn)(w)
        updates, new_state = spec.tx.update(grad, state, w, value=val, grad=grad, value_fn=loss_fn)
        w_next = optax.apply_updates(w, updates)
        assert float(loss_fn(w_next)) < float(val)


def test_timescaledres_space_time_separation_and_pde_grads():
    """TimeScaledRes must match coords vs (x, t) call and yield finite nonzero PDE derivatives."""
    cfg = {
        "model": "tsres",
        "precision": "float64",
        "model_config": {
            "depth": 3,
            "d_model": 16,
            "activation": "waveact",
        },
    }
    model = get_model(cfg)
    data = get_flat_dataset(11, 11, 11, 11, "wave", precision="float64")
    coords = data["res"]
    params = model.init(jax.random.PRNGKey(0), coords[:1])

    out_combined = model.apply(params, coords)
    out_split = model.apply(params, coords[:, :1], coords[:, 1:])
    assert np.allclose(np.asarray(out_combined), np.asarray(out_split), atol=1e-12)

    # Verify single global time layer and 2-layer readout exist, and blocks only have x_proj + probe
    top_keys = set(params["params"].keys())
    assert {"x_proj", "t_proj", "block_0", "out_0", "out_1"}.issubset(top_keys)
    assert "t_proj" not in params["params"]["block_0"]

    # Verify 2nd-order PDE loss (wave: u_xx and u_tt) and parameter gradients are finite & nonzero
    loss_fn = get_loss_fn("wave", model, {"c": 3.0})
    val, grads = jax.value_and_grad(lambda p: sum(loss_fn(p, data)))(params)
    assert np.isfinite(float(val)) and float(val) > 0.0
    grad_norm = float(jnp.sqrt(sum(jnp.sum(g**2) for g in jax.tree_util.tree_leaves(grads))))
    assert np.isfinite(grad_norm) and grad_norm > 0.0


def test_cayleyflow_variants_norm_conservation_and_pde_grads():
    """CayleyFlow (unit & free h0) must preserve ||h||_2 identically, match (x,t) calls, and differentiate cleanly."""
    from pijax.models import CayleyBlock

    # Exact parameter counts for d_model=8, depth=4, coord_scale=True
    unit_model = get_model({"model": "cayley", "precision": "float32"})
    free_model = get_model({"model": "cayley_flow", "precision": "float32"})
    raw_model = get_model(
        {"model": "cayley", "precision": "float32", "model_config": {"coord_scale": False}}
    )
    x0 = jnp.zeros((1, 2), dtype=jnp.float32)
    p_unit = unit_model.init(jax.random.PRNGKey(0), x0)
    p_free = free_model.init(jax.random.PRNGKey(0), x0)
    p_raw = raw_model.init(jax.random.PRNGKey(0), x0)
    assert count_parameters(p_unit) == 909
    assert count_parameters(p_free) == 917
    assert count_parameters(p_raw) == 905

    # Exact SO(d) norm conservation across arbitrary large inputs in CayleyBlock
    blk = CayleyBlock(d_model=8, dtype=jnp.float64)
    key = jax.random.PRNGKey(42)
    h = jax.random.normal(key, (16, 8), dtype=jnp.float64)
    e_x = 100.0 * jax.random.normal(jax.random.PRNGKey(1), (16, 8), dtype=jnp.float64)
    e_t = 100.0 * jax.random.normal(jax.random.PRNGKey(2), (16, 8), dtype=jnp.float64)
    blk_params = blk.init(jax.random.PRNGKey(3), h, e_x, e_t)
    h_next = blk.apply(blk_params, h, e_x, e_t)
    assert np.allclose(
        np.asarray(jnp.linalg.norm(h_next, axis=-1)),
        np.asarray(jnp.linalg.norm(h, axis=-1)),
        atol=1e-12,
    )

    # Combined coords vs split (x, t), single-point unbatched call, and 2nd-order PDE grads (wave)
    data = get_flat_dataset(11, 11, 11, 11, "wave", precision="float64")
    coords = data["res"]
    model64 = get_model({"model": "cayley", "precision": "float64"})
    params64 = model64.init(jax.random.PRNGKey(0), coords[0])
    out_combined = model64.apply(params64, coords)
    out_split = model64.apply(params64, coords[:, :1], coords[:, 1:])
    assert np.allclose(np.asarray(out_combined), np.asarray(out_split), atol=1e-12)

    loss_fn = get_loss_fn("wave", model64, {"c": 3.0})
    val, grads = jax.value_and_grad(lambda p: sum(loss_fn(p, data)))(params64)
    assert np.isfinite(float(val)) and float(val) > 0.0
    grad_norm = float(jnp.sqrt(sum(jnp.sum(g**2) for g in jax.tree_util.tree_leaves(grads))))
    assert np.isfinite(grad_norm) and grad_norm > 0.0


def test_rms_res_variants_param_counts_and_pde_grads():
    """RMSResPINN (res_rms / res_lin) and TimeScaledRMSRes (tsres_rms / tsres_add) match param counts and differentiate cleanly."""
    x0 = jnp.zeros((1, 2), dtype=jnp.float32)
    m_res = get_model({"model": "res_rms", "precision": "float32"})
    m_ts = get_model({"model": "tsres_rms", "precision": "float32"})
    m_tsc = get_model(
        {"model": "tsres_rms", "precision": "float32", "model_config": {"concat_out": True}}
    )
    assert count_parameters(m_res.init(jax.random.PRNGKey(0), x0)) == 469
    assert count_parameters(m_ts.init(jax.random.PRNGKey(0), x0)) == 501
    assert count_parameters(m_tsc.init(jax.random.PRNGKey(0), x0)) == 637

    data = get_flat_dataset(11, 11, 11, 11, "wave", precision="float64")
    coords = data["res"]
    for name in ("res_rms", "tsres_rms"):
        m64 = get_model({"model": name, "precision": "float64"})
        p64 = m64.init(jax.random.PRNGKey(0), coords[0])
        assert np.allclose(
            np.asarray(m64.apply(p64, coords)),
            np.asarray(m64.apply(p64, coords[:, :1], coords[:, 1:])),
            atol=1e-12,
        )
        loss_fn = get_loss_fn("wave", m64, {"c": 3.0})
        val, grads = jax.value_and_grad(lambda p: sum(loss_fn(p, data)))(p64)
        assert np.isfinite(float(val)) and float(val) > 0.0
        grad_norm = float(jnp.sqrt(sum(jnp.sum(g**2) for g in jax.tree_util.tree_leaves(grads))))
        assert np.isfinite(grad_norm) and grad_norm > 0.0


def test_revres_jacobian_det_one_param_counts_and_pde_grads():
    """RevRes must match exact param counts, preserve |det J_h| == 1, and differentiate cleanly."""
    from pijax.models import RevResBlock

    x0 = jnp.zeros((1, 2), dtype=jnp.float32)
    expected = [
        (8, 12, 949),
        (16, 6, 1749),
        (32, 6, 6565),
        (64, 6, 25413),
    ]
    for d_model, depth, n_exp in expected:
        m = get_model(
            {"model": "revres", "precision": "float32", "model_config": {"d_model": d_model, "depth": depth}}
        )
        p = m.init(jax.random.PRNGKey(0), x0)
        assert count_parameters(p) == n_exp

    # Exact volume preservation |det(d h_next / d h)| == 1 in float64
    blk = RevResBlock(d_model=8, activation="tanh", dtype=jnp.float64)
    h = jax.random.normal(jax.random.PRNGKey(1), (8,), dtype=jnp.float64)
    e = 5.0 * jax.random.normal(jax.random.PRNGKey(2), (8,), dtype=jnp.float64)
    blk_params = blk.init(jax.random.PRNGKey(3), h, e)
    J = jax.jacfwd(lambda hh: blk.apply(blk_params, hh, e))(h)
    assert np.isclose(abs(float(jnp.linalg.det(J))), 1.0, atol=1e-12)

    # Combined coords vs split (x, t), single-point call, and 2nd-order wave PDE grads
    data = get_flat_dataset(11, 11, 11, 11, "wave", precision="float64")
    coords = data["res"]
    m64 = get_model({"model": "revres", "precision": "float64", "model_config": {"d_model": 16, "depth": 6}})
    p64 = m64.init(jax.random.PRNGKey(0), coords[0])
    assert np.allclose(
        np.asarray(m64.apply(p64, coords)),
        np.asarray(m64.apply(p64, coords[:, :1], coords[:, 1:])),
        atol=1e-12,
    )
    loss_fn = get_loss_fn("wave", m64, {"c": 3.0})
    val, grads = jax.value_and_grad(lambda p: sum(loss_fn(p, data)))(p64)
    assert np.isfinite(float(val)) and float(val) > 0.0
    grad_norm = float(jnp.sqrt(sum(jnp.sum(g**2) for g in jax.tree_util.tree_leaves(grads))))
    assert np.isfinite(grad_norm) and grad_norm > 0.0


def test_neural_ode_depth_invariance_det_one_and_heat_convergence():
    """NeuralODE (coupled & single) has O(1) params in depth, exact |det J| == 1 (coupled), and converges on heat."""
    from pijax.models import NeuralODE

    x0 = jnp.zeros((1, 2), dtype=jnp.float32)

    # Exact parameter counts & O(1) depth invariance across K = 12 vs K = 24
    for model_name, extra_cfg, expected_p in [
        ("node", {"d_model": 64, "time_order": 4}, 7105),
        ("node", {"d_model": 64, "time_order": 0}, 6593),
        ("node_single", {"d_model": 64, "time_order": 4}, 8833),
        ("node_single", {"d_model": 64, "time_order": 0}, 8577),
    ]:
        p12 = get_model(
            {"model": model_name, "precision": "float32", "model_config": {**extra_cfg, "depth": 12}}
        ).init(jax.random.PRNGKey(0), x0)
        p24 = get_model(
            {"model": model_name, "precision": "float32", "model_config": {**extra_cfg, "depth": 24}}
        ).init(jax.random.PRNGKey(0), x0)
        assert count_parameters(p12) == expected_p
        assert count_parameters(p24) == expected_p

    # Exact |det(d h_K / d h_0)| == 1 for coupled block (both autonomous and time-conditioned) in float64
    for time_order in (0, 4):
        m_flow = NeuralODE(d_model=16, depth=12, horizon=3.0, block="coupled", time_order=time_order, dtype=jnp.float64)
        p_flow = m_flow.init(jax.random.PRNGKey(1), jnp.zeros((2,), dtype=jnp.float64))
        h0 = jax.random.normal(jax.random.PRNGKey(2), (16,), dtype=jnp.float64)
        J = jax.jacrev(lambda hh: m_flow.apply(p_flow, hh, method=NeuralODE.flow))(h0)
        assert np.isclose(abs(float(jnp.linalg.det(J))), 1.0, atol=1e-11)

    # Combined coords vs split (x, t) and 2nd-order wave PDE grads for both blocks
    data_wave = get_flat_dataset(11, 11, 11, 11, "wave", precision="float64")
    coords = data_wave["res"]
    for name in ("node", "node_single"):
        m64 = get_model({"model": name, "precision": "float64", "model_config": {"d_model": 16, "depth": 6}})
        p64 = m64.init(jax.random.PRNGKey(0), coords[0])
        assert np.allclose(
            np.asarray(m64.apply(p64, coords)),
            np.asarray(m64.apply(p64, coords[:, :1], coords[:, 1:])),
            atol=1e-12,
        )
        lf_wave = get_loss_fn("wave", m64, {"c": 3.0})
        val, grads = jax.value_and_grad(lambda p: sum(lf_wave(p, data_wave)))(p64)
        assert np.isfinite(float(val)) and float(val) > 0.0
        grad_norm = float(jnp.sqrt(sum(jnp.sum(g**2) for g in jax.tree_util.tree_leaves(grads))))
        assert np.isfinite(grad_norm) and grad_norm > 0.0

    # End-to-end L-BFGS convergence on 1D heat equation for both blocks
    data_heat = get_flat_dataset(31, 31, 31, 31, "heat", precision="float64")
    for name in ("node", "node_single"):
        cfg = {
            "equation": "heat",
            "c": 0.1,
            "model": name,
            "precision": "float64",
            "model_config": {"d_model": 16, "depth": 8, "horizon": 3.0, "time_order": 4},
            "optimizer": "lbfgs",
            "optimizer_config": {
                "memory_size": 30,
                "linesearch": "zoom",
                "max_linesearch_steps": 20,
                "initial_guess_strategy": "one",
            },
            "training_iterations": 250,
            "log_every": 50,
            "test_points_x": 31,
            "test_points_t": 31,
            "use_wandb": False,
        }
        model = get_model(cfg)
        params = model.init(jax.random.PRNGKey(0), jnp.zeros((1, 2), dtype=jnp.float64))
        opt_spec = make_optimizer(cfg)
        loss_fn = get_loss_fn("heat", model, cfg)
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg["exp_path"] = tmpdir
            best_params, _, loss_track, _ = train_model(model, params, data_heat, opt_spec, loss_fn, cfg)
        _, errors = evaluate_model(model, best_params, data_heat, cfg)
        assert sum(loss_track[-1]) < sum(loss_track[0]) * 1e-4
        assert errors["rl2"] < 5e-3, f"{name} rl2 too high: {errors['rl2']}"





