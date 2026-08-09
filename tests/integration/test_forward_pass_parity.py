"""Integration test: forward-pass parity against the real, pretrained model.

Unlike test_validation_parity.py and test_parity_checks.py, which use a
fake backend, this exercises the exact same shared validation logic
against the real, downloaded pretrained model and a real, downloaded
bundled voice pack, both from the identical pinned revision -- the same
check a real run performs automatically before trusting any optimization.
"""

import pytest
import torch
from huggingface_hub import hf_hub_download

from style_vector_inversion import config
from style_vector_inversion.kokoro_backend import KokoroModelBackend
from style_vector_inversion.kokoro_loading import load_frozen_model
from style_vector_inversion.phonemize import phonemize_sentence
from style_vector_inversion.validation_parity import validate_forward_pass_parity

pytestmark = pytest.mark.integration

_SAMPLE_VOICE_NAME = "af_heart"
_SAMPLE_SENTENCE = "The quick brown fox jumps."

# Always exercised on cpu; the cuda case is skipped automatically on a
# machine with no CUDA device available, rather than failing outright.
_DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device"),
    ),
]


@pytest.mark.parametrize("device", _DEVICES)
def test_differentiable_forward_pass_matches_real_synthesis(device: str) -> None:
    """The real model's differentiable path should match its real path.

    Loads the actual pretrained model and a small bundled voice pack, both
    from the same pinned revision the rest of this project uses, onto the
    given device, and runs the exact shared function an automatic startup
    check relies on. Parametrized over both cpu and cuda (see _DEVICES
    above) since the installed package's own real synthesis path
    unconditionally returns its output on the CPU regardless of which
    device the model itself runs on -- a discrepancy this check must be
    able to catch on any non-CPU device, not only pass trivially on cpu,
    where both sides already agree and the discrepancy has no chance to
    appear.
    """
    model = load_frozen_model(config.MODEL_REPO_ID, config.MODEL_REVISION, device)
    backend = KokoroModelBackend(model=model, device=device)

    voice_path = hf_hub_download(
        repo_id=config.MODEL_REPO_ID,
        filename=f"voices/{_SAMPLE_VOICE_NAME}.pt",
        revision=config.MODEL_REVISION,
    )
    voice_pack = torch.load(voice_path, weights_only=True).to(device)

    phonemes = phonemize_sentence(_SAMPLE_SENTENCE, config.DEFAULT_LANGUAGE_CODE)
    style = voice_pack[len(phonemes) - 1]

    result = validate_forward_pass_parity(
        backend,
        phonemes,
        style,
        seed=config.PARITY_CHECK_SEED,
        atol=config.PARITY_CHECK_ATOL,
        rtol=config.PARITY_CHECK_RTOL,
    )

    assert result.parity_passed, f"max abs difference observed: {result.max_abs_difference}"
    assert result.gradient_passed, result.gradient_diagnostic
