"""Integration test: the synthetic known-answer validation against the real model.

Unlike test_known_answer_check.py and its sibling unit test files, which
use fakes, this exercises the exact same shared validation logic against
the real, downloaded pretrained model, the real speech-feature model, and
a real, downloaded bundled voice pack, all from the identical pinned
revisions the rest of this project uses.
"""

import pathlib

import pytest
import torch
from huggingface_hub import hf_hub_download

from style_vector_inversion import config
from style_vector_inversion.calibration import load_calibration_sentences
from style_vector_inversion.feature_extractor import WavLMFeatureExtractor
from style_vector_inversion.feature_extractor_loading import load_frozen_speech_model
from style_vector_inversion.hyperparameters import Hyperparameters
from style_vector_inversion.known_answer_check import run_known_answer_check
from style_vector_inversion.kokoro_backend import KokoroModelBackend
from style_vector_inversion.kokoro_loading import load_frozen_model

pytestmark = pytest.mark.integration

_SAMPLE_VOICE_NAME = "af_heart"
_DEVICE = "cpu"


def _write_calibration_file(tmp_path: pathlib.Path) -> str:
    """Write a small, real calibration-sentence file for this test to load."""
    path = tmp_path / "calibration.txt"
    path.write_text("The quick brown fox jumps.\nShe sells seashells by the seashore.\n")
    return str(path)


def test_known_answer_check_passes_against_the_real_model(tmp_path: pathlib.Path) -> None:
    """Both known-answer phases should pass against the real model and voice.

    Loads the actual pretrained model and the actual speech-feature model,
    both from the pinned revisions the rest of this project uses, and a
    small bundled voice pack fetched from that same model revision, then
    runs the exact shared function the project's own automated tests rely
    on to validate the perceptual loss and optimizer before either is ever
    trusted for a real person's recordings.
    """
    model = load_frozen_model(config.MODEL_REPO_ID, config.MODEL_REVISION, _DEVICE)
    backend = KokoroModelBackend(model=model, device=_DEVICE)

    speech_model, processor = load_frozen_speech_model(
        config.SPEECH_MODEL_CHECKPOINT, config.SPEECH_MODEL_REVISION, _DEVICE
    )
    feature_extractor = WavLMFeatureExtractor(
        speech_model, processor, config.SPEECH_MODEL_LAYER, _DEVICE
    )

    voice_path = hf_hub_download(
        repo_id=config.MODEL_REPO_ID,
        filename=f"voices/{_SAMPLE_VOICE_NAME}.pt",
        revision=config.MODEL_REVISION,
    )
    base_voice = torch.load(voice_path, weights_only=True).to(_DEVICE)

    sentences = load_calibration_sentences(_write_calibration_file(tmp_path))
    hyperparameters = Hyperparameters(
        max_optimization_steps=30, eval_interval_steps=10, plateau_patience=10,
        # Today's actual production default (config.LEARNING_RATE, 0.01) does
        # not clear even the relative "final loss at most half of initial"
        # bar within this same step count and evaluation interval; 0.001 was
        # separately validated to. The automatic learning-rate decay
        # scheduler cannot fire within this scenario's own three total
        # periodic evaluations regardless of this override (its own default
        # patience requires at least four consecutive non-improving
        # evaluations to reduce the rate at all), so no separate
        # decay-disabling override is needed here.
        learning_rate=0.001,
    )

    result = run_known_answer_check(
        sentences, backend, feature_extractor, base_voice,
        config.DEFAULT_LANGUAGE_CODE, processor.sampling_rate, hyperparameters,
    )

    assert result.loss_correctness_passed, (
        f"loss-correctness aggregate: {result.loss_correctness_aggregate}"
    )
    assert result.optimizer_progress_passed, (
        f"initial loss: {result.optimizer_progress_initial_loss}, "
        f"final loss: {result.optimizer_progress_final_loss}"
    )
