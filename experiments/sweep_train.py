"""YAML-driven experiment & sweep runner for pijax (JAX + Flax Linen + Optax)."""

from __future__ import annotations

import argparse
import os
import random
import yaml


def _configure_jax_env(device: str | None, precision: str) -> None:
    """Configure CUDA_VISIBLE_DEVICES and memory allocation before importing jax."""
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    if device:
        dev = device.strip().lower()
        if dev == "cpu":
            os.environ["JAX_PLATFORMS"] = "cpu"
        elif dev.startswith("cuda:"):
            gpu_idx = dev.split(":", 1)[1]
            os.environ.setdefault("CUDA_VISIBLE_DEVICES", gpu_idx)
        elif dev.startswith("gpu:"):
            gpu_idx = dev.split(":", 1)[1]
            os.environ.setdefault("CUDA_VISIBLE_DEVICES", gpu_idx)

    if precision.lower() in ("float64", "fp64"):
        os.environ["JAX_ENABLE_X64"] = "true"


def run_one_experiment(base_config: dict, sweep_params: dict, device: str | None = None) -> dict:
    import jax
    import jax.numpy as jnp

    from pijax.data import get_flat_dataset, resolve_dtype
    from pijax.losses import get_loss_fn
    from pijax.models import get_model
    from pijax.optim import make_optimizer
    from pijax.trainer import count_parameters, create_experiment_dir, eval_and_plot, train_model

    config = {**base_config, **sweep_params}
    if device is not None:
        config["device"] = device

    prec_str = str(config.get("precision", "float32"))
    dtype = resolve_dtype(prec_str)

    # Default allow_tf32=False for L-BFGS so A100 uses true 23-bit IEEE float32 instead of 10-bit TF32
    default_tf32 = str(config.get("optimizer", "")).lower() != "lbfgs"
    allow_tf32 = config.get("allow_tf32", default_tf32)
    config["allow_tf32"] = allow_tf32
    if not allow_tf32:
        jax.config.update("jax_default_matmul_precision", "highest")

    act = config.get("activation", config.get("model_config", {}).get("activation", "tanh"))
    config["activation"] = act
    config["exp_name"] = f"{config['model']}-{config['equation']}-{act}"

    opt_cfg = config.get("optimizer_config", {})
    lr_tag = opt_cfg.get("lr", opt_cfg.get("learning_rate", "ls"))
    sweep_id = f"{config['optimizer']}-lr{lr_tag}-iters{config['training_iterations']}-{act}-{prec_str}"

    seed = int(config.get("seed", 0))
    if seed == -1:
        seed = random.randint(1, 10000)
        config["seed"] = seed

    config["exp_path"] = create_experiment_dir(
        config.get("exp_path", "./results"),
        config["exp_name"],
        seed,
        sweep_id=sweep_id,
    )
    with open(os.path.join(config["exp_path"], "config.yml"), "w") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    print(f"JAX devices: {jax.devices()} | precision: {dtype} | exp_path: {config['exp_path']}")

    data = get_flat_dataset(
        res_points_x=int(config.get("res_points_x", 101)),
        res_points_t=int(config.get("res_points_t", 101)),
        test_points_x=int(config.get("test_points_x", 101)),
        test_points_t=int(config.get("test_points_t", 101)),
        eq_name=str(config["equation"]),
        precision=dtype,
    )
    print(f"Res shape: {data['res'].shape} | Test shape: {data['res_test'].shape}")

    model = get_model(config)
    rng = jax.random.PRNGKey(seed)
    dummy_in = jnp.zeros((1, int(config.get("model_config", {}).get("in_dim", 2))), dtype=dtype)
    params = model.init(rng, dummy_in)
    n_params = count_parameters(params)
    print(f"Model: {model.__class__.__name__} ({config['model']}) | Parameters: {n_params}")

    wandb_mod = None
    if config.get("use_wandb", False):
        import wandb

        wandb.init(
            project=config.get("wandb_project", "pijax"),
            name=config["exp_name"],
            config=config,
            mode=config.get("wandb_mode", "online"),
            tags=config.get("tags", []),
        )
        wandb_mod = wandb

    opt_spec = make_optimizer(config)
    loss_fn = get_loss_fn(str(config["equation"]), model, config)

    best_params, _, loss_track, run_time = train_model(
        model=model,
        params=params,
        data=data,
        opt_spec=opt_spec,
        loss_fn=loss_fn,
        config=config,
        wandb_module=wandb_mod,
    )

    metrics = eval_and_plot(
        exp_path=config["exp_path"],
        exp_name=config["exp_name"],
        model=model,
        params=best_params,
        run_time=run_time,
        data=data,
        loss_track=loss_track,
        config=config,
    )

    if wandb_mod is not None:
        wandb_mod.log(
            {
                "runtime_sec": run_time,
                "final_rl1_error": metrics["rl1_error"],
                "final_rl2_error": metrics["rl2_error"],
                "param_count": n_params,
                "class": model.__class__.__name__,
            }
        )
        wandb_mod.finish()

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Run pijax YAML sweeps.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file.")
    parser.add_argument("--device", type=str, default=None, help="Override device (e.g. cuda:1 or cpu).")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        base_config = yaml.safe_load(f)

    device = args.device or base_config.get("device", None)
    precision = str(base_config.get("precision", "float32"))
    _configure_jax_env(device, precision)

    from pijax.sweep import assemble_runs

    all_runs = assemble_runs(base_config)
    print(f"Assembled {len(all_runs)} run(s) from {args.config}")
    for idx, sweep_params in enumerate(all_runs, start=1):
        print(f"\n[{idx}/{len(all_runs)}] Running {sweep_params['exp_name']} ({sweep_params['optimizer']})")
        try:
            run_one_experiment(base_config, sweep_params, device=device)
        except KeyboardInterrupt:
            print("Stopped.")
            raise SystemExit(130)
        print("=" * 80)


if __name__ == "__main__":
    main()
