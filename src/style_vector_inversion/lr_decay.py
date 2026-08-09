"""The automatic learning-rate decay scheduler, kept in its own file
separate from optimizer_loop.py so neither file needs its documentation
shortened to satisfy this project's own file-length limit.
"""

import torch
from torch.optim.lr_scheduler import ReduceLROnPlateau

from style_vector_inversion.hyperparameters import Hyperparameters


def build_decay_scheduler(
    optimizer: torch.optim.Optimizer, hyperparameters: Hyperparameters
) -> ReduceLROnPlateau:
    """Construct the automatic learning-rate decay scheduler for one run.

    Reduces the optimizer's own learning rate by lr_decay_factor whenever
    lr_decay_patience consecutive periodic evaluations each fail to
    improve the aggregate loss by lr_decay_threshold's own relative
    amount, never below lr_decay_min_lr. This scheduler is constructed
    and stepped for every optimization run; there is no option to
    disable it.

    Args:
        optimizer: the Adam optimizer whose learning rate is decayed.
        hyperparameters: supplies every decay parameter above.

    Returns:
        The constructed, not-yet-stepped scheduler.
    """
    return ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=hyperparameters.lr_decay_factor,
        patience=hyperparameters.lr_decay_patience,
        threshold=hyperparameters.lr_decay_threshold,
        threshold_mode="rel",
        cooldown=hyperparameters.lr_decay_cooldown,
        min_lr=hyperparameters.lr_decay_min_lr,
    )
