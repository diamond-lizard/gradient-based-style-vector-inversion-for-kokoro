"""Unit tests for convergence.py's aggregate evaluation and plateau rule."""

import pytest
import torch

from style_vector_inversion.convergence import evaluate_aggregate_loss, has_plateaued
from style_vector_inversion.loss import perceptual_loss, pool_hidden_states
from tests.fakes_sentence_loss import FakeBackend, FakeFeatureExtractor


def test_evaluate_aggregate_loss_averages_across_all_sentences() -> None:
    """The aggregate should be the mean of each sentence's own loss."""
    base_voice = torch.ones(50, 1, 256)
    delta = torch.zeros(1, 256)
    backend = FakeBackend()
    hidden_states = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
    feature_extractor = FakeFeatureExtractor(hidden_states)
    sentences = ["one", "two"]
    stats_by_sentence = {
        "one": (torch.tensor([0.0, 0.0]), torch.tensor([0.0, 0.0])),
        "two": (torch.tensor([2.0, 3.0]), torch.tensor([1.0, 1.0])),  # matches exactly
    }

    aggregate = evaluate_aggregate_loss(
        sentences,
        backend,
        base_voice,
        delta,
        feature_extractor,
        "en-us",
        16000,
        -23.0,
        lambda sentence: stats_by_sentence[sentence],
    )

    pooled = pool_hidden_states(hidden_states)
    loss_one = perceptual_loss(pooled, stats_by_sentence["one"]).item()
    loss_two = perceptual_loss(pooled, stats_by_sentence["two"]).item()
    assert aggregate == pytest.approx((loss_one + loss_two) / 2)


def test_has_plateaued_fires_when_improvement_stalls() -> None:
    """Once patience consecutive evaluations fail to improve enough, it fires."""
    history = [10.0, 5.0, 5.0, 5.0]
    assert has_plateaued(history, patience=2, min_relative_improvement=0.01) is True


def test_has_plateaued_does_not_fire_while_improving() -> None:
    """Continuous, meaningful improvement should never fire."""
    history = [10.0, 8.0, 6.0, 4.0, 2.0]
    assert has_plateaued(history, patience=2, min_relative_improvement=0.01) is False


def test_has_plateaued_does_not_fire_with_too_short_history() -> None:
    """Fewer than patience + 1 evaluations should never fire, regardless of values."""
    history = [10.0, 10.0]
    assert has_plateaued(history, patience=2, min_relative_improvement=0.01) is False
