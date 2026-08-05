"""The top-level composition-root function wiring every previously built
module together into one complete, real optimization run.
"""

from collections.abc import Callable

from style_vector_inversion.calibration import load_calibration_sentences
from style_vector_inversion.delta import create_delta
from style_vector_inversion.hyperparameters import Hyperparameters
from style_vector_inversion.interfaces import (
    KokoroBackend,
    SpeechFeatureExtractor,
    VoicePackSource,
)
from style_vector_inversion.optimizer_loop import run_optimization_loop
from style_vector_inversion.orchestrator_finalize import finalize_voice_pack
from style_vector_inversion.orchestrator_reference_stats import (
    compute_reference_stats,
    constant_reference_stats_lookup,
)
from style_vector_inversion.orchestrator_result import OrchestratorResult
from style_vector_inversion.orchestrator_startup_check import run_startup_check
from style_vector_inversion.phonemize import phonemize_sentence


def run_style_vector_inversion(
    backend: KokoroBackend,
    feature_extractor: SpeechFeatureExtractor,
    voice_pack_source: VoicePackSource,
    hyperparameters: Hyperparameters,
    reference_audio_paths: list[str],
    base_voice: str,
    calibration_text_path: str,
    output_path: str,
    language_code: str,
    target_sample_rate: int,
    run_smoke_test: Callable[[str, str, str], None],
    phonemize: Callable[[str, str], str] = phonemize_sentence,
) -> OrchestratorResult:
    """Run one complete, real style-vector-inversion optimization end to end.

    Loads the calibration sentences and base voice; computes the fixed
    reference statistics from the supplied reference-audio recordings;
    validates this run's own backend against its own specific base voice
    and first calibration sentence before trusting any optimization step;
    creates the adjustment vector and runs the optimization loop against
    the fixed reference statistics; and finally assembles, saves, and
    smoke-tests the resulting voice-pack file.

    Args:
        backend: the already-constructed KokoroBackend to synthesize with.
        feature_extractor: the already-constructed SpeechFeatureExtractor
        for pooled statistics.
        voice_pack_source: the already-constructed VoicePackSource to
        load the base voice with.
        hyperparameters: the resolved Hyperparameters for this run.
        reference_audio_paths: one or more reference-audio file paths.
        base_voice: a bundled voice name, or a local path ending in the
        voice-pack file suffix.
        calibration_text_path: a path to a plain-text calibration-sentence
        file.
        output_path: the path to save the final voice-pack file to.
        language_code: the language code to phonemize with.
        target_sample_rate: the speech-feature model's own expected rate.
        run_smoke_test: reloads the saved output file and runs one real
        synthesis with it, raising if the result is untrustworthy.
        phonemize: converts a sentence and language code to a phoneme
        string; defaults to the real, installed-package-backed
        phonemize_sentence.

    Returns:
        An OrchestratorResult referencing the output path and the
        optimization loop's own final aggregate loss.

    Raises:
        RuntimeError: if the automatic startup check or the
        reload-and-resynthesize smoke test fails.
    """
    sentences = load_calibration_sentences(calibration_text_path)
    base_voice_tensor = voice_pack_source.load(base_voice)

    reference_stats = compute_reference_stats(
        reference_audio_paths, feature_extractor, target_sample_rate, hyperparameters
    )
    run_startup_check(
        backend, sentences[0], base_voice_tensor, language_code, hyperparameters, phonemize
    )

    delta = create_delta(backend.device)
    final_loss = run_optimization_loop(
        sentences, backend, base_voice_tensor, delta, feature_extractor, language_code,
        target_sample_rate, constant_reference_stats_lookup(reference_stats), hyperparameters,
        phonemize=phonemize,
    )

    finalize_voice_pack(
        base_voice_tensor, delta, output_path, sentences[0], language_code, run_smoke_test
    )
    return OrchestratorResult(output_path=output_path, final_loss=final_loss)
