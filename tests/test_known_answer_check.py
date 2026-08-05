"""Unit tests for known_answer_check.py's run_known_answer_check."""

import pytest
import torch

from style_vector_inversion.hyperparameters import Hyperparameters
from style_vector_inversion.known_answer_check import run_known_answer_check
from tests.fakes_sentence_loss import FakeBackend, FakeFeatureExtractor, fake_phonemize


def test_reports_near_zero_loss_correctness_and_a_decreasing_optimizer_progress() -> None:
    """The full check should wire both phases together correctly, end to end."""
    base_voice = torch.ones(100, 1, 256)
    backend = FakeBackend()
    feature_extractor = FakeFeatureExtractor()  # dynamic: derives from the waveform
    sentences = ["hello"]
    hyperparameters = Hyperparameters(
        max_optimization_steps=100, eval_interval_steps=10, plateau_patience=100
    )

    result = run_known_answer_check(
        sentences, backend, feature_extractor, base_voice, "en-us", 16000,
        hyperparameters, phonemize=fake_phonemize,
    )

    assert result.loss_correctness_aggregate == pytest.approx(0.0, abs=1e-9)
    assert result.loss_correctness_passed
    assert result.optimizer_progress_initial_loss > 0.0
    assert result.optimizer_progress_final_loss < result.optimizer_progress_initial_loss
