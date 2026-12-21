"""pijax: JAX + Flax Linen + Optax (L-BFGS) PINNs playground."""

from .analytical import analytical_sol
from .data import X_Y_RANGES, get_flat_dataset
from .losses import get_loss_fn, initial_state_fn
from .models import get_model, list_models
from .optim import make_optimizer, make_schedule
from .trainer import eval_and_plot, evaluate_model, train_model

__all__ = [
    "X_Y_RANGES",
    "analytical_sol",
    "eval_and_plot",
    "evaluate_model",
    "get_flat_dataset",
    "get_loss_fn",
    "get_model",
    "initial_state_fn",
    "list_models",
    "make_optimizer",
    "make_schedule",
    "train_model",
]
