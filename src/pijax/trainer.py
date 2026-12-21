"""High-speed JIT/scan training loop, evaluation, and plotting for pijax."""

from __future__ import annotations

import os
import pickle
import time
from typing import Any, Callable, Dict, Mapping, Tuple

import flax.linen as nn
import jax
import jax.numpy as jnp
import matplotlib
import numpy as np
import optax

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .analytical import analytical_sol
from .losses import LossFn
from .optim import OptimizerSpec


def _strip_weak_types(tree: Any) -> Any:
    """Ensure all JAX array leaves have strong dtypes (weak_type=False) to avoid a second JIT compile."""
    return jax.tree_util.tree_map(
        lambda x: jnp.asarray(x, dtype=x.dtype) if isinstance(x, jax.Array) else x,
        tree,
    )


def count_parameters(params: Any) -> int:
    return int(sum(x.size for x in jax.tree_util.tree_leaves(params)))


def create_experiment_dir(base_dir: str, exp_name: str, seed: int, sweep_id: str | None = None) -> str:
    parts = exp_name.split("-")
    model_name = parts[0]
    eq_name = parts[1] if len(parts) > 1 else "eq"
    if sweep_id:
        path = os.path.join(base_dir, eq_name, model_name, sweep_id, f"seed_{seed}")
    else:
        path = os.path.join(base_dir, eq_name, model_name, f"seed_{seed}")
    os.makedirs(path, exist_ok=True)
    return path


def _extract_lbfgs_lr(opt_state: Any) -> float | None:
    try:
        lr = optax.tree_utils.tree_get(opt_state, "learning_rate")
        if lr is not None:
            return float(lr)
    except Exception:
        pass
    return None


def _current_lr(opt_spec: OptimizerSpec, opt_state: Any, step: int) -> float:
    if opt_spec.is_lbfgs:
        ls_lr = _extract_lbfgs_lr(opt_state)
        if ls_lr is not None:
            return ls_lr
        return float(opt_spec.schedule) if isinstance(opt_spec.schedule, (int, float)) else 1.0
    if callable(opt_spec.schedule):
        return float(opt_spec.schedule(step))
    return float(opt_spec.schedule or 0.0)


def evaluate_model(
    model: nn.Module,
    params: Any,
    data: Mapping[str, jax.Array],
    config: Mapping[str, Any],
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Evaluate trained model on test grid and compute relative L1 and L2 errors."""
    res_test = data["res_test"]
    u_pred = np.asarray(model.apply(params, res_test)[..., 0])
    x = np.asarray(res_test[:, 0])
    t = np.asarray(res_test[:, 1])

    nt = int(config["test_points_t"])
    nx = int(config["test_points_x"])
    eq_name = str(config["equation"])
    c = config.get("c", None)

    u_true = analytical_sol(eq_name, x, t, c=c).reshape(nt, nx)
    u_grid = u_pred.reshape(nt, nx)

    rl1 = float(np.sum(np.abs(u_grid - u_true)) / np.sum(np.abs(u_true)))
    rl2 = float(np.sqrt(np.sum((u_grid - u_true) ** 2) / np.sum(u_true**2)))
    return u_grid, {"rl1": rl1, "rl2": rl2}


def train_model(
    model: nn.Module,
    params: Any,
    data: Dict[str, jax.Array],
    opt_spec: OptimizerSpec,
    loss_fn: LossFn,
    config: Mapping[str, Any],
    *,
    wandb_module: Any = None,
) -> Tuple[Any, Any, list[list[float]], float]:
    """Train a Flax Linen PINN using chunked JIT+lax.scan with Optax L-BFGS or Adam/AdamW.

    Returns:
        (best_params, final_opt_state, loss_track, run_time_sec)
    """
    total_iters = int(config["training_iterations"])
    log_every = max(1, int(config.get("log_every", 100)))
    use_wandb = bool(config.get("use_wandb", False)) and wandb_module is not None
    exp_path = config.get("exp_path", None)
    tol_grad = config.get("tolerance_grad", None)
    tol_change = config.get("tolerance_change", None)

    def total_loss_fn(p: Any) -> jax.Array:
        l_res, l_ic, l_bc = loss_fn(p, data)
        return l_res + l_ic + l_bc

    @jax.jit
    def eval_components(p: Any) -> Tuple[jax.Array, jax.Array, jax.Array]:
        return loss_fn(p, data)

    opt_state = _strip_weak_types(opt_spec.tx.init(params))
    init_losses = eval_components(params)
    init_total = sum(init_losses)

    best_params = _strip_weak_types(params)
    best_loss = jnp.asarray(init_total, dtype=init_total.dtype)

    if opt_spec.is_lbfgs and opt_spec.uses_linesearch:
        value_and_grad = optax.value_and_grad_from_state(total_loss_fn)

        def step_fn(carry, _):
            p, state, b_p, b_l = carry
            val, grads = value_and_grad(p, state=state)
            updates, new_state = opt_spec.tx.update(
                grads, state, p, value=val, grad=grads, value_fn=total_loss_fn
            )
            new_p = optax.apply_updates(p, updates)
            # Capture best iterate safely (guarding against NaN/Inf)
            improved = jnp.isfinite(val) & (val < b_l)
            b_p = jax.tree_util.tree_map(lambda bp, cur: jnp.where(improved, cur, bp), b_p, p)
            b_l = jnp.where(improved, val, b_l)
            grad_norm = optax.global_norm(grads)
            return (new_p, new_state, b_p, b_l), (val, grad_norm)

    elif opt_spec.is_lbfgs:
        val_and_grad = jax.value_and_grad(total_loss_fn)

        def step_fn(carry, _):
            p, state, b_p, b_l = carry
            val, grads = val_and_grad(p)
            updates, new_state = opt_spec.tx.update(
                grads, state, p, value=val, grad=grads, value_fn=total_loss_fn
            )
            new_p = optax.apply_updates(p, updates)
            improved = jnp.isfinite(val) & (val < b_l)
            b_p = jax.tree_util.tree_map(lambda bp, cur: jnp.where(improved, cur, bp), b_p, p)
            b_l = jnp.where(improved, val, b_l)
            grad_norm = optax.global_norm(grads)
            return (new_p, new_state, b_p, b_l), (val, grad_norm)

    else:
        val_and_grad = jax.value_and_grad(total_loss_fn)

        def step_fn(carry, _):
            p, state, b_p, b_l = carry
            val, grads = val_and_grad(p)
            updates, new_state = opt_spec.tx.update(grads, state, p)
            new_p = optax.apply_updates(p, updates)
            improved = jnp.isfinite(val) & (val < b_l)
            b_p = jax.tree_util.tree_map(lambda bp, cur: jnp.where(improved, cur, bp), b_p, p)
            b_l = jnp.where(improved, val, b_l)
            grad_norm = optax.global_norm(grads)
            return (new_p, new_state, b_p, b_l), (val, grad_norm)

    def make_chunk_runner(n_steps: int) -> Callable:
        @jax.jit
        def run_chunk(carry):
            return jax.lax.scan(step_fn, carry, xs=None, length=n_steps)

        return run_chunk

    # Log iteration 0
    _, init_errors = evaluate_model(model, params, data, config)
    init_comp = [float(x) for x in init_losses]
    err_str = ", ".join(f"{k}: {v:.4e}" for k, v in init_errors.items())
    print(
        f"Iteration 0 | Losses: [{init_comp[0]:.4e}, {init_comp[1]:.4e}, {init_comp[2]:.4e}] "
        f"| Total: {sum(init_comp):.4e} | {err_str}"
    )

    loss_track: list[list[float]] = [init_comp]
    carry = (params, opt_state, best_params, best_loss)
    chunk_cache: Dict[int, Callable] = {}

    # Decouple XLA scan chunk length from log_every so Ctrl+C (SIGINT) stays responsive (~0.5s)
    default_scan_chunk = 50 if opt_spec.is_lbfgs else 200
    scan_chunk = max(1, min(int(config.get("scan_chunk_size", default_scan_chunk)), log_every))

    start_time = time.perf_counter()
    completed = 0
    stop_reason: str | None = None

    while completed < total_iters:
        next_log = min(completed + log_every, total_iters)
        last_gnorm = 0.0
        try:
            while completed < next_log:
                chunk_len = min(scan_chunk, next_log - completed)
                if chunk_len not in chunk_cache:
                    chunk_cache[chunk_len] = make_chunk_runner(chunk_len)
                carry, (chunk_vals, chunk_gnorms) = chunk_cache[chunk_len](carry)
                # Sync once per small scan chunk so Python doesn't queue ahead & handles Ctrl+C promptly
                chunk_vals[-1].block_until_ready()
                last_gnorm = float(chunk_gnorms[-1])
                completed += chunk_len

                if tol_change is not None and chunk_len >= 2:
                    loss_delta = abs(float(chunk_vals[-1]) - float(chunk_vals[0]))
                    if np.isfinite(loss_delta) and loss_delta <= float(tol_change):
                        stop_reason = (
                            f"loss change={loss_delta:.3e} <= tolerance_change={tol_change}"
                        )
                        break
        except KeyboardInterrupt:
            print(f"\nInterrupted by user at iteration {completed}.")
            raise

        p_cur, state_cur, b_p, b_l = carry
        comp = [float(x) for x in eval_components(p_cur)]
        tot = sum(comp)
        # Also check final iterate of chunk against best
        if np.isfinite(tot) and tot < float(b_l):
            b_p = p_cur
            b_l = jnp.asarray(tot, dtype=b_l.dtype)
            carry = (p_cur, state_cur, b_p, b_l)

        loss_track.append(comp)
        lr_val = _current_lr(opt_spec, state_cur, completed)
        _, errors = evaluate_model(model, p_cur, data, config)
        err_str = ", ".join(f"{k}: {v:.4e}" for k, v in errors.items())
        elapsed = time.perf_counter() - start_time
        print(
            f"Iteration {completed:6d} | Losses: [{comp[0]:.4e}, {comp[1]:.4e}, {comp[2]:.4e}] "
            f"| Total: {tot:.4e} | Best: {float(b_l):.4e} | {err_str} "
            f"| gnorm: {last_gnorm:.2e} | lr: {lr_val:.2e} | {elapsed:.1f}s"
        )

        if use_wandb:
            wandb_module.log(
                {
                    "loss_0": comp[0],
                    "loss_1": comp[1],
                    "loss_2": comp[2],
                    "total_loss": tot,
                    "best_loss": float(b_l),
                    "grad_norm": last_gnorm,
                    "learning_rate": lr_val,
                    **errors,
                },
                step=completed,
            )

        if stop_reason is not None:
            print(f"Early stopping at iteration {completed}: {stop_reason}")
            break

        if tol_grad is not None and np.isfinite(last_gnorm) and last_gnorm <= float(tol_grad):
            print(f"Early stopping at iteration {completed}: grad_norm={last_gnorm:.3e} <= {tol_grad}")
            break

    run_time = time.perf_counter() - start_time
    _, final_opt_state, best_params, best_loss = carry

    if exp_path is not None:
        os.makedirs(exp_path, exist_ok=True)
        with open(os.path.join(exp_path, "best_params.pkl"), "wb") as f:
            pickle.dump(jax.device_get(best_params), f)

    return best_params, final_opt_state, loss_track, run_time


def _plot_field(field: np.ndarray, title: str, save_path: str, extent: list[float]) -> None:
    plt.figure(figsize=(4.5, 3.2))
    # Transpose so x is vertical and t is horizontal (matching pipg convention)
    plt.imshow(field.T, extent=extent, aspect="auto", origin="lower")
    plt.colorbar()
    plt.title(title)
    plt.xlabel("t")
    plt.ylabel("x")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def eval_and_plot(
    exp_path: str,
    exp_name: str,
    model: nn.Module,
    params: Any,
    run_time: float,
    data: Mapping[str, jax.Array],
    loss_track: list[list[float]],
    config: Mapping[str, Any],
) -> Dict[str, Any]:
    """Evaluate best model parameters, save plots, metrics, and pickle log."""
    total_params = count_parameters(params)
    u_pred, errors = evaluate_model(model, params, data, config)

    res_test = np.asarray(data["res_test"])
    x = res_test[:, 0]
    t = res_test[:, 1]
    nt = int(config["test_points_t"])
    nx = int(config["test_points_x"])
    u_exact = analytical_sol(str(config["equation"]), x, t, c=config.get("c", None)).reshape(nt, nx)

    rl1 = errors["rl1"]
    rl2 = errors["rl2"]
    print(f"Final Train Loss: {sum(loss_track[-1]):.4e}")
    print(f"Relative L1 error: {rl1:.6e}")
    print(f"Relative L2 error: {rl2:.6e}")
    print(f"Runtime: {run_time:.2f}s | Parameters: {total_params}")

    extent = [float(t.min()), float(t.max()), float(x.min()), float(x.max())]
    _plot_field(u_pred, "Predicted u(x,t)", os.path.join(exp_path, f"{exp_name}_pred.pdf"), extent)
    _plot_field(u_exact, "Exact u(x,t)", os.path.join(exp_path, f"{exp_name}_exact.pdf"), extent)
    _plot_field(
        np.abs(u_pred - u_exact),
        "Absolute Error",
        os.path.join(exp_path, f"{exp_name}_error.pdf"),
        extent,
    )

    log_data = {
        "params": jax.device_get(params),
        "loss": loss_track,
        "runtime": run_time,
        "test_pred": u_pred,
        "test_exact": u_exact,
        "total_model_parameters": total_params,
        "rl1_error": rl1,
        "rl2_error": rl2,
    }
    with open(os.path.join(exp_path, "logging.pkl"), "wb") as f:
        pickle.dump(log_data, f)
    with open(os.path.join(exp_path, "errors.txt"), "w") as f:
        f.write(f"rl1_error:{rl1}\nrl2_error:{rl2}\nruntime_sec:{run_time}\n")

    return log_data
