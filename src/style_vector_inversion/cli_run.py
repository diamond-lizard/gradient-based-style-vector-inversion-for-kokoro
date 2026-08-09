"""The plain composition-root wiring function tying parsed command-line
options to one real optimization run, kept separate from cli.py so
cli.py's own module-level imports can stay minimal for a fast
command-line startup.
"""

from collections.abc import Callable

from style_vector_inversion.cli_dependencies import build_real_dependencies
from style_vector_inversion.cli_hyperparameters import build_hyperparameters_from_cli_options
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
    lr_decay_factor: float,
    lr_decay_patience: int,
    lr_decay_threshold: float,
    lr_decay_cooldown: int,
    lr_decay_min_lr: float,
    speech_model_checkpoint: str,
    speech_model_layer: int,
    quiet: bool,
    build_dependencies: Callable[[Hyperparameters], RunDependencies] = build_real_dependencies,
    phonemize: Callable[[str, str], str] = phonemize_sentence,
) -> OrchestratorResult:
    """Build this run's own Hyperparameters and call the orchestrator with it.

    Every tuning-related parameter below is documented in full in
    cli_hyperparameters.py's own build_hyperparameters_from_cli_options,
    which this function delegates their construction to; only the
    non-tuning parameters this function itself uses directly are
    documented individually below.

    Args:
        reference_audio_paths: every supplied reference-audio file path.
        base_voice: a bundled voice name, or a local path.
        calibration_text_path: the supplied calibration-text file path.
        output_path: the path to save the final voice-pack file to.
        language_code: used both to build this run's own Hyperparameters
        and, directly here, to phonemize the run's own calibration text.
        model_revision, device_mode, learning_rate, max_optimization_steps,
        eval_interval_steps, gradient_clip_norm, delta_norm_cap_ratio,
        lr_decay_factor, lr_decay_patience, lr_decay_threshold,
        lr_decay_cooldown, lr_decay_min_lr, speech_model_checkpoint, and
        speech_model_layer: every parsed tuning option this run's own
        Hyperparameters is built from; each is documented individually in
        cli_hyperparameters.py's own build_hyperparameters_from_cli_options,
        which this function delegates their construction to.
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
    hyperparameters = build_hyperparameters_from_cli_options(
        language_code, model_revision, device_mode, learning_rate,
        max_optimization_steps, eval_interval_steps, gradient_clip_norm,
        delta_norm_cap_ratio, lr_decay_factor, lr_decay_patience, lr_decay_threshold,
        lr_decay_cooldown, lr_decay_min_lr, speech_model_checkpoint, speech_model_layer,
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
