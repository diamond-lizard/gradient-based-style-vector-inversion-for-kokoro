"""Integration test: voice_pack_smoke_test.py's smoke_test_voice_pack against
the real model.

Unlike the rest of this project's own unit tests, this deliberately calls
the installed package's own real, unmodified voice-loading and synthesis
mechanism rather than an injectable abstraction, so it is exercised
against a small, real bundled voice rather than a fake.
"""

import pathlib

import pytest
import torch
from kokoro import KModel

from style_vector_inversion import config
from style_vector_inversion.kokoro_loading import load_frozen_model
from style_vector_inversion.voice_pack import load_base_voice
from style_vector_inversion.voice_pack_io import save_voice_pack
from style_vector_inversion.voice_pack_smoke_test import smoke_test_voice_pack

pytestmark = pytest.mark.integration

_SAMPLE_VOICE_NAME = "af_heart"
_SAMPLE_SENTENCE = "The quick brown fox jumps."
_DEVICE = "cpu"


@pytest.fixture(scope="module")
def frozen_model() -> KModel:
    """Load the real, frozen, pinned-revision model once for this module."""
    return load_frozen_model(config.MODEL_REPO_ID, config.MODEL_REVISION, _DEVICE)


def test_passes_for_a_successful_plausible_resynthesis(
    tmp_path: pathlib.Path, frozen_model: KModel
) -> None:
    """A real, valid voice pack should reload and resynthesize without error."""
    base_voice = load_base_voice(
        _SAMPLE_VOICE_NAME, config.MODEL_REPO_ID, config.MODEL_REVISION, _DEVICE
    )
    output_path = tmp_path / "voice.pt"
    save_voice_pack(base_voice, str(output_path))

    smoke_test_voice_pack(
        str(output_path), frozen_model, config.MODEL_REPO_ID,
        config.DEFAULT_LANGUAGE_CODE, _SAMPLE_SENTENCE,
    )


def test_raises_for_a_corrupted_non_finite_voice_pack(
    tmp_path: pathlib.Path, frozen_model: KModel
) -> None:
    """A voice pack of non-finite values should be detected and rejected."""
    base_voice = load_base_voice(
        _SAMPLE_VOICE_NAME, config.MODEL_REPO_ID, config.MODEL_REVISION, _DEVICE
    )
    corrupted = torch.full_like(base_voice, float("nan"))
    output_path = tmp_path / "voice.pt"
    save_voice_pack(corrupted, str(output_path))

    with pytest.raises(RuntimeError):
        smoke_test_voice_pack(
            str(output_path), frozen_model, config.MODEL_REPO_ID,
            config.DEFAULT_LANGUAGE_CODE, _SAMPLE_SENTENCE,
        )
