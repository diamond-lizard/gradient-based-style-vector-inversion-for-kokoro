"""Unit tests for known_answer_loss_correctness.py's evaluate_loss_correctness."""

import pytest
import torch

from style_vector_inversion.known_answer_loss_correctness import evaluate_loss_correctness
from style_vector_inversion.known_answer_targets import build_known_answer_targets
from tests.fakes_sentence_loss import FakeBackend, FakeFeatureExtractor, fake_phonemize


def test_reports_exactly_zero_loss_against_its_own_matched_targets() -> None:
    """Re-synthesizing at delta=0 with the same seeds should exactly match the targets."""
    base_voice = torch.ones(100, 1, 256)
    backend = FakeBackend()
    feature_extractor = FakeFeatureExtractor()  # dynamic: derives from the waveform
    sentences = ["hello", "goodbye friend"]
    seeds = {sentence: index for index, sentence in enumerate(sentences)}

    targets = build_known_answer_targets(
        sentences, backend, feature_extractor, base_voice,
        "en-us", 16000, -23.0, seeds.__getitem__, phonemize=fake_phonemize,
    )

    aggregate = evaluate_loss_correctness(
        sentences, targets, backend, feature_extractor, base_voice,
        "en-us", 16000, -23.0, seeds.__getitem__, phonemize=fake_phonemize,
    )

    assert aggregate == pytest.approx(0.0, abs=1e-9)
