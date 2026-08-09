"""Unit tests for lr_decay.py's build_decay_scheduler."""

import torch

from style_vector_inversion.hyperparameters import Hyperparameters
from style_vector_inversion.lr_decay import build_decay_scheduler


def test_scheduler_is_configured_from_the_supplied_hyperparameters() -> None:
    """The constructed scheduler should reflect every supplied decay parameter."""
    delta = torch.zeros(1, 256, requires_grad=True)
    optimizer = torch.optim.Adam([delta], lr=0.02)
    hyperparameters = Hyperparameters(
        lr_decay_factor=0.25,
        lr_decay_patience=2,
        lr_decay_threshold=0.05,
        lr_decay_cooldown=1,
        lr_decay_min_lr=1e-4,
    )

    scheduler = build_decay_scheduler(optimizer, hyperparameters)

    assert scheduler.factor == 0.25
    assert scheduler.patience == 2
    assert scheduler.threshold == 0.05
    assert scheduler.threshold_mode == "rel"
    assert scheduler.cooldown == 1
    assert scheduler.min_lrs == [1e-4]
    assert scheduler.mode == "min"
