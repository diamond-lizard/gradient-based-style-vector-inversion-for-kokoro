"""The plain composition-root wiring function tying parsed command-line
options to one real optimization run, kept separate from cli.py so
cli.py's own module-level imports can stay minimal for a fast
command-line startup.
"""

from collections.abc import Callable

from style_vector_inversion.cli_dependencies import build_real_dependencies
from style_vector_inversion.hyperparameters import Hyperparameters
from style_vector_inversion.logging_utils import configure_logging
from style_vector_inversion.orchestrator import run_style_vector_inversion
from style_vector_inversion.orchestrator_result import OrchestratorResult
from style_vector_inversion.phonemize import phonemize_sentence
from style_vector_inversion.run_dependencies import RunDependencies


def run_style_vector_inversion_cli(
    reference_audio_paths: list[str],
    base_voice: str,
    calibration_text_path: str,
    output_path: str,
    language_code: str,
    model_revision: str,
    device_mode: str,
    learning_rate: float,
    max_optimization_steps: int,
    eval_interval_steps: int,
    gradient_clip_norm: float,
    delta_norm_cap_ratio: float,
    speech_model_checkpoint: str,
    speech_model_layer: int,
    quiet: bool,
    build_dependencies: Callable[[Hyperparameters], RunDependencies] = build_real_dependencies,
    phonemize: Callable[[str, str], str] = phonemize_sentence,
) -> OrchestratorResult:
    """Build this run's own Hyperparameters and call the orchestrator with it.

    Every tunable value flows from whatever the person running the
    program actually supplied on the command line (or, for options left
    unset, whatever default that option was declared with in
    cli_options_tuning.py) directly into this Hyperparameters instance,
    never imported independently from config.py by this function or by
    anything it calls.

    Args:
        reference_audio_paths: every supplied reference-audio file path.
        base_voice: a bundled voice name, or a local path.
        calibration_text_path: the supplied calibration-text file path.
        output_path: the path to save the final voice-pack file to.
        language_code: the language code to phonemize with.
        model_revision: the pinned Kokoro model-repository revision.
        device_mode: "auto", or an explicit device string.
        learning_rate: the optimizer's own learning rate.
        max_optimization_steps: the maximum optimization step count.
        eval_interval_steps: steps between full-calibration-set evaluations.
        gradient_clip_norm: the maximum allowed gradient norm.
        delta_norm_cap_ratio: the adjustment-vector norm-cap ratio.
        speech_model_checkpoint: the speech-feature-model checkpoint id.
        speech_model_layer: the speech-feature-model hidden-state layer.
        quiet: whether to reduce log verbosity to warnings and above.
        build_dependencies: constructs the backend, feature extractor,
        voice-pack source, target sample rate, and smoke-test callable
        this run needs from a Hyperparameters instance; defaults to the
        real, installed-package-backed build_real_dependencies.
        phonemize: converts a sentence and language code to a phoneme
        string; defaults to the real, installed-package-backed
        phonemize_sentence.

    Returns:
        The OrchestratorResult the underlying orchestrator call returns.
    """
    configure_logging(quiet)
    hyperparameters = Hyperparameters(
        learning_rate=learning_rate,
        max_optimization_steps=max_optimization_steps,
        eval_interval_steps=eval_interval_steps,
        gradient_clip_norm=gradient_clip_norm,
        delta_norm_cap_ratio=delta_norm_cap_ratio,
        speech_model_checkpoint=speech_model_checkpoint,
        speech_model_layer=speech_model_layer,
        default_language_code=language_code,
        device_mode=device_mode,
        model_revision=model_revision,
    )
    dependencies = build_dependencies(hyperparameters)
    return run_style_vector_inversion(
        dependencies.backend,
        dependencies.feature_extractor,
        dependencies.voice_pack_source,
        hyperparameters,
        reference_audio_paths,
        base_voice,
        calibration_text_path,
        output_path,
        language_code,
        dependencies.target_sample_rate,
        dependencies.run_smoke_test,
        phonemize,
    )
