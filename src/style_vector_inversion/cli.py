"""The single command-line command for style-vector-inversion.

Only click and this project's own lightweight config, option-decorator,
and validation modules are imported at module level, so --help and usage
errors respond instantly; every heavier module is imported only after
this command's own explicit input validation succeeds.
"""

import click

from style_vector_inversion.cli_options_io import add_io_options
from style_vector_inversion.cli_options_tuning import add_tuning_options
from style_vector_inversion.cli_validation import validate_cli_inputs


@click.command()
@add_io_options
@add_tuning_options
def cli(
    reference_audio_paths: tuple[str, ...],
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
) -> None:
    """Derive a personalized Kokoro voice pack from reference recordings.

    Optimizes a single small conditioning vector against a completely
    frozen, unmodified pretrained Kokoro model, using one or more
    reference-audio recordings of a target speaker, a base voice, and a
    small fixed set of calibration sentences, and saves the result as a
    single voice-pack file directly usable by the standard Kokoro package.
    """
    validate_cli_inputs(output_path, reference_audio_paths, calibration_text_path, base_voice)

    from style_vector_inversion.cli_run import run_style_vector_inversion_cli

    result = run_style_vector_inversion_cli(
        list(reference_audio_paths), base_voice, calibration_text_path, output_path,
        language_code, model_revision, device_mode, learning_rate, max_optimization_steps,
        eval_interval_steps, gradient_clip_norm, delta_norm_cap_ratio, lr_decay_factor,
        lr_decay_patience, lr_decay_threshold, lr_decay_cooldown, lr_decay_min_lr,
        speech_model_checkpoint, speech_model_layer, quiet,
    )
    message = (
        f"Saved voice pack to {result.output_path} "
        f"(final aggregate loss {result.final_loss:.6f})"
    )
    click.echo(message)
