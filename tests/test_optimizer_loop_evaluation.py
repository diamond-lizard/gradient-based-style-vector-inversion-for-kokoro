"""Unit tests for optimizer_loop_evaluation.py's run_periodic_evaluation,
including the automatic learning-rate decay scheduler's own behavior.
"""

import torch

from style_vector_inversion.hyperparameters import Hyperparameters
from style_vector_inversion.lr_decay import build_decay_scheduler
from style_vector_inversion.optimizer_loop_evaluation import run_periodic_evaluation
from tests.fakes_sentence_loss import FakeBackend, FakeFeatureExtractor, fake_phonemize

# An identical, clearly nonzero loss on every evaluation -- a guaranteed,
# unbroken run of non-improving evaluations, letting these tests control
# exactly how many it takes for decay to fire.
_CANNED_HIDDEN_STATES = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
_REFERENCE_STATS = (torch.zeros(2), torch.zeros(2))
_INITIAL_LR = 0.01


def _evaluate_once(
    optimizer: torch.optim.Optimizer, scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau
) -> float:
    """Run one periodic evaluation against the fixed, unchanging canned loss."""
    base_voice = torch.ones(100, 1, 256)
    delta = torch.zeros(1, 256, requires_grad=True)
    backend = FakeBackend()
    feature_extractor = FakeFeatureExtractor(_CANNED_HIDDEN_STATES)
    return run_periodic_evaluation(
        1, ["hello"], backend, base_voice, delta, feature_extractor, "en-us", 16000,
        -23.0, lambda _sentence: _REFERENCE_STATS, optimizer, scheduler, None,
        fake_phonemize,
    )


def _build_optimizer_and_scheduler(
    patience: int,
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.ReduceLROnPlateau]:
    """Build a fresh optimizer and decay scheduler at the given patience."""
    delta = torch.zeros(1, 256, requires_grad=True)
    optimizer = torch.optim.Adam([delta], lr=_INITIAL_LR)
    hyperparameters = Hyperparameters(lr_decay_patience=patience, lr_decay_factor=0.5)
    scheduler = build_decay_scheduler(optimizer, hyperparameters)
    return optimizer, scheduler


def test_learning_rate_drops_once_patience_is_exceeded() -> None:
    """An unbroken run of non-improving evaluations should eventually fire decay.

    The first evaluation always establishes the initial best (nothing
    precedes it to compare against), so patience + 2 total evaluations
    of an identical, non-improving loss are needed before the (patience
    + 1)-th non-improving evaluation in a row fires the reduction.
    """
    optimizer, scheduler = _build_optimizer_and_scheduler(patience=1)

    for _ in range(3):
        _evaluate_once(optimizer, scheduler)

    assert optimizer.param_groups[0]["lr"] == _INITIAL_LR * 0.5


def test_learning_rate_is_unchanged_when_too_few_evaluations_have_elapsed() -> None:
    """Fewer evaluations than patience requires should never trigger a reduction."""
    optimizer, scheduler = _build_optimizer_and_scheduler(patience=1)

    for _ in range(2):
        _evaluate_once(optimizer, scheduler)

    assert optimizer.param_groups[0]["lr"] == _INITIAL_LR
