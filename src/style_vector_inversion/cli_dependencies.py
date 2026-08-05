"""Building the real backend, feature extractor, voice-pack source, and
smoke-test callable for one real optimization run, kept separate from
cli.py so cli.py's own module-level imports can stay minimal for a fast
command-line startup.
"""

from collections.abc import Callable

import torch
from kokoro import KModel

from style_vector_inversion.feature_extractor import WavLMFeatureExtractor
from style_vector_inversion.feature_extractor_loading import load_frozen_speech_model
from style_vector_inversion.hyperparameters import Hyperparameters
from style_vector_inversion.kokoro_backend import KokoroModelBackend
from style_vector_inversion.kokoro_loading import load_frozen_model
from style_vector_inversion.run_dependencies import RunDependencies
from style_vector_inversion.voice_pack import HuggingFaceVoicePackSource
from style_vector_inversion.voice_pack_smoke_test import smoke_test_voice_pack


def resolve_device(device_mode: str) -> str:
    """Resolve this run's own compute device exactly once.

    Args:
        device_mode: "auto" to select CUDA if available, else CPU; or an
        explicit device string such as "cpu" or "cuda".

    Returns:
        The resolved device string.
    """
    if device_mode == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device_mode


def _build_smoke_test(model: KModel, repo_id: str) -> Callable[[str, str, str], None]:
    """Bind model and repo_id into a closure matching the orchestrator's own
    (output_path, sentence, language_code) smoke-test call signature --
    a different parameter order and set than voice_pack_smoke_test.py's
    own smoke_test_voice_pack function this closure wraps.
    """

    def run_smoke_test(output_path: str, sentence: str, language_code: str) -> None:
        smoke_test_voice_pack(output_path, model, repo_id, language_code, sentence)

    return run_smoke_test


def build_real_dependencies(hyperparameters: Hyperparameters) -> RunDependencies:
    """Build the real backend, feature extractor, voice-pack source, and smoke test.

    Resolves the compute device exactly once, holding it fixed for every
    tensor and model this run touches; loads the real, frozen,
    pinned-revision Kokoro model and the real, frozen speech-feature
    model onto that same device; and constructs the three concrete
    adapter classes and the smoke-test closure around them, all in this
    one place only.

    Args:
        hyperparameters: this run's own resolved Hyperparameters,
        supplying the model repository id and revision, the device mode,
        and the speech-feature-model checkpoint, revision, and layer.

    Returns:
        The RunDependencies this run's own orchestrator call needs.
    """
    device = resolve_device(hyperparameters.device_mode)
    model = load_frozen_model(
        hyperparameters.model_repo_id, hyperparameters.model_revision, device
    )
    backend = KokoroModelBackend(model=model, device=device)

    speech_model, processor = load_frozen_speech_model(
        hyperparameters.speech_model_checkpoint, hyperparameters.speech_model_revision, device
    )
    feature_extractor = WavLMFeatureExtractor(
        speech_model, processor, hyperparameters.speech_model_layer, device
    )

    voice_pack_source = HuggingFaceVoicePackSource(
        hyperparameters.model_repo_id, hyperparameters.model_revision, device
    )

    return RunDependencies(
        backend=backend,
        feature_extractor=feature_extractor,
        voice_pack_source=voice_pack_source,
        target_sample_rate=processor.sampling_rate,
        run_smoke_test=_build_smoke_test(model, hyperparameters.model_repo_id),
    )
