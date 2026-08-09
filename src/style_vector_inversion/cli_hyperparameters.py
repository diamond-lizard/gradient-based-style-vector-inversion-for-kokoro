"""Building a Hyperparameters instance from parsed command-line tuning
options, kept in its own file separate from cli_run.py so neither file
needs its documentation shortened to satisfy this project's own
file-length limit.
"""

from style_vector_inversion.hyperparameters import Hyperparameters


def build_hyperparameters_from_cli_options(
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
) -> Hyperparameters:
    """Build this run's own Hyperparameters from its parsed tuning options.

    Every value here flows from whatever the person running the program
    actually supplied on the command line (or, for options left unset,
    whatever default that option was declared with in
    cli_options_tuning.py), never imported independently from config.py.

    Args:
        language_code: the language code to phonemize with.
        model_revision: the pinned Kokoro model-repository revision.
        device_mode: "auto", or an explicit device string.
        learning_rate: the optimizer's own learning rate.
        max_optimization_steps: the maximum optimization step count.
        eval_interval_steps: steps between full-calibration-set evaluations.
        gradient_clip_norm: the maximum allowed gradient norm.
        delta_norm_cap_ratio: the adjustment-vector norm-cap ratio.
        lr_decay_factor: multiplier applied to the learning rate on decay.
        lr_decay_patience: evaluations with no sufficient improvement
        before decay fires.
        lr_decay_threshold: minimum relative improvement to count as
        progress.
        lr_decay_cooldown: evaluations to wait after a decay before
        resuming improvement checks.
        lr_decay_min_lr: floor below which the learning rate is never
        reduced further.
        speech_model_checkpoint: the speech-feature-model checkpoint id.
        speech_model_layer: the speech-feature-model hidden-state layer.

    Returns:
        The constructed, validated Hyperparameters instance.
    """
    return Hyperparameters(
        learning_rate=learning_rate,
        max_optimization_steps=max_optimization_steps,
        eval_interval_steps=eval_interval_steps,
        gradient_clip_norm=gradient_clip_norm,
        delta_norm_cap_ratio=delta_norm_cap_ratio,
        lr_decay_factor=lr_decay_factor,
        lr_decay_patience=lr_decay_patience,
        lr_decay_threshold=lr_decay_threshold,
        lr_decay_cooldown=lr_decay_cooldown,
        lr_decay_min_lr=lr_decay_min_lr,
        speech_model_checkpoint=speech_model_checkpoint,
        speech_model_layer=speech_model_layer,
        default_language_code=language_code,
        device_mode=device_mode,
        model_revision=model_revision,
    )
