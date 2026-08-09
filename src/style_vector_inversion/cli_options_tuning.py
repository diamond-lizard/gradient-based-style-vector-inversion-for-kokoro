"""The click option-decorator group for every tunable option, each
defaulting to a value from config.py, kept in its own file separate from
cli.py and cli_options_io.py so no file needs its documentation shortened
to satisfy this project's own file-length limit.
"""

from collections.abc import Callable

import click

from style_vector_inversion import config

_Decorated = Callable[..., None]


def add_tuning_options(command: _Decorated) -> _Decorated:
    """Add every tunable option, each defaulting to a value from config.py.

    Args:
        command: the click command function to decorate.

    Returns:
        command, decorated with the language, model-revision, device,
        learning-rate, step-count, evaluation-interval,
        gradient-clip-norm, delta-norm-cap-ratio, five learning-rate
        decay, speech-model-checkpoint, speech-model-layer, and quiet
        options.
    """
    command = click.option(
        "--language-code", default=config.DEFAULT_LANGUAGE_CODE, show_default=True,
        help="Language code to phonemize calibration sentences with.",
    )(command)
    command = click.option(
        "--model-revision", default=config.MODEL_REVISION, show_default=True,
        help="Pinned Kokoro model-repository revision.",
    )(command)
    command = click.option(
        "--device", "device_mode", default=config.DEFAULT_DEVICE_MODE, show_default=True,
        help="Compute device: 'auto', 'cpu', 'cuda', or another device string.",
    )(command)
    command = click.option(
        "--learning-rate", type=float, default=config.LEARNING_RATE, show_default=True,
        help="Optimizer learning rate.",
    )(command)
    command = click.option(
        "--max-steps", "max_optimization_steps", type=int,
        default=config.MAX_OPTIMIZATION_STEPS, show_default=True,
        help="Maximum optimization step count.",
    )(command)
    command = click.option(
        "--eval-interval", "eval_interval_steps", type=int, default=config.EVAL_INTERVAL_STEPS,
        show_default=True, help="Steps between full-calibration-set evaluations.",
    )(command)
    command = click.option(
        "--gradient-clip-norm", type=float, default=config.GRADIENT_CLIP_NORM, show_default=True,
        help="Maximum allowed gradient norm.",
    )(command)
    command = click.option(
        "--delta-norm-cap-ratio", type=float, default=config.DELTA_NORM_CAP_RATIO,
        show_default=True,
        help="Adjustment-vector norm cap, as a ratio of the base voice's typical row norm.",
    )(command)
    command = click.option(
        "--lr-decay-factor", type=float, default=config.LR_DECAY_FACTOR, show_default=True,
        help="Multiplier applied to the learning rate when decay fires.",
    )(command)
    command = click.option(
        "--lr-decay-patience", type=int, default=config.LR_DECAY_PATIENCE, show_default=True,
        help="Evaluations with no sufficient improvement before decay fires.",
    )(command)
    command = click.option(
        "--lr-decay-threshold", type=float, default=config.LR_DECAY_THRESHOLD,
        show_default=True, help="Minimum relative improvement to count as progress.",
    )(command)
    command = click.option(
        "--lr-decay-cooldown", type=int, default=config.LR_DECAY_COOLDOWN, show_default=True,
        help="Evaluations to wait after a decay before resuming improvement checks.",
    )(command)
    command = click.option(
        "--lr-decay-min-lr", type=float, default=config.LR_DECAY_MIN_LR, show_default=True,
        help="Floor below which the learning rate is never reduced further.",
    )(command)
    command = click.option(
        "--speech-model-checkpoint", default=config.SPEECH_MODEL_CHECKPOINT, show_default=True,
        help="Speech self-supervised model checkpoint identifier.",
    )(command)
    command = click.option(
        "--speech-model-layer", type=int, default=config.SPEECH_MODEL_LAYER, show_default=True,
        help="Speech-model hidden-state layer index used by the perceptual loss.",
    )(command)
    command = click.option(
        "--quiet", is_flag=True, default=False,
        help="Reduce log verbosity to warnings and above.",
    )(command)
    return command
