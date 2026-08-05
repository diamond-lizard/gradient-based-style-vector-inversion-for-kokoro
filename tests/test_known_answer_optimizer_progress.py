"""Unit tests for known_answer_optimizer_progress.py's evaluate_optimizer_progress."""

import torch

from style_vector_inversion.hyperparameters import Hyperparameters
from style_vector_inversion.known_answer_optimizer_progress import evaluate_optimizer_progress
from style_vector_inversion.known_answer_targets import build_known_answer_targets
from tests.fakes_sentence_loss import FakeBackend, FakeFeatureExtractor, fake_phonemize


def test_reports_a_decreasing_aggregate_loss_over_a_small_fixed_step_count() -> None:
    """Optimizing toward the matched (delta=0) targets from a nonzero start should reduce loss."""
    base_voice = torch.ones(100, 1, 256)
    backend = FakeBackend()
    feature_extractor = FakeFeatureExtractor()  # dynamic: derives from the waveform
    sentences = ["hello"]
    seeds = {sentence: index for index, sentence in enumerate(sentences)}

    targets = build_known_answer_targets(
        sentences, backend, feature_extractor, base_voice,
        "en-us", 16000, -23.0, seeds.__getitem__, phonemize=fake_phonemize,
    )
    # A generous but still small, fixed step count; patience above the number
    # of evaluations this produces means the plateau rule never cuts the run
    # short, so the full step count always runs.
    hyperparameters = Hyperparameters(
        max_optimization_steps=100, eval_interval_steps=10, plateau_patience=100
    )

    initial_loss, final_loss = evaluate_optimizer_progress(
        sentences, targets, backend, feature_extractor, base_voice,
        "en-us", 16000, seeds.__getitem__, hyperparameters, phonemize=fake_phonemize,
    )

    assert initial_loss > 0.0
    assert final_loss < initial_loss
