"""Unit tests for optimizer_loop.py's run_optimization_loop."""

import pytest
import torch

from style_vector_inversion.hyperparameters import Hyperparameters
from style_vector_inversion.loss import perceptual_loss, pool_hidden_states
from style_vector_inversion.optimizer_loop import run_optimization_loop
from tests.fakes_sentence_loss import FakeBackend, FakeFeatureExtractor, fake_phonemize

# A fixed hidden-state response (ignoring the actual waveform) makes every
# evaluation return an identical, clearly nonzero loss -- a guaranteed
# plateau, letting these tests control exactly when it fires.
_CANNED_HIDDEN_STATES = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
_REFERENCE_STATS = (torch.zeros(2), torch.zeros(2))
# Derived from the same pooling and loss functions the production code
# itself uses, rather than hand-derived, so this stays correct even if
# their own exact statistical convention (such as standard deviation's own
# choice of denominator) ever changes.
_EXPECTED_LOSS = perceptual_loss(
    pool_hidden_states(_CANNED_HIDDEN_STATES), _REFERENCE_STATS
).item()


def _run(hyperparameters: Hyperparameters) -> tuple[float, FakeBackend]:
    base_voice = torch.ones(100, 1, 256)
    delta = torch.zeros(1, 256, requires_grad=True)
    backend = FakeBackend()
    feature_extractor = FakeFeatureExtractor(_CANNED_HIDDEN_STATES)
    aggregate = run_optimization_loop(
        ["hello"],
        backend,
        base_voice,
        delta,
        feature_extractor,
        "en-us",
        16000,
        lambda _sentence: _REFERENCE_STATS,
        hyperparameters,
        phonemize=fake_phonemize,
    )
    return aggregate, backend


def test_runs_full_step_count_when_plateau_never_fires() -> None:
    """With patience never satisfiable, the loop should run every step."""
    hyperparameters = Hyperparameters(
        max_optimization_steps=4, eval_interval_steps=2, plateau_patience=10
    )

    aggregate, backend = _run(hyperparameters)

    # 4 steps + 2 evaluations (after steps 2 and 4) x 1 sentence each = 6.
    assert len(backend.synthesize_calls) == 6
    assert aggregate == pytest.approx(_EXPECTED_LOSS)


def test_stops_early_once_plateau_rule_fires() -> None:
    """An identical loss every evaluation should trigger an early stop."""
    hyperparameters = Hyperparameters(
        max_optimization_steps=10, eval_interval_steps=1, plateau_patience=2
    )

    aggregate, backend = _run(hyperparameters)

    # Evaluating every step: history reaches patience + 1 = 3 entries after
    # the 3rd step, at which point 2 consecutive non-improving evaluations
    # fire the rule. 3 steps + 3 evaluations x 1 sentence each = 6.
    assert len(backend.synthesize_calls) == 6
    assert aggregate == pytest.approx(_EXPECTED_LOSS)
