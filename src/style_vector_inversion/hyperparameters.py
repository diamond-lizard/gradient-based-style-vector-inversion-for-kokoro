"""The Hyperparameters dataclass bundling every tunable default into one object."""

from dataclasses import dataclass

from style_vector_inversion import config


def _require_positive(name: str, value: float) -> None:
    """Raise ValueError naming the field if value is not strictly positive."""
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")


@dataclass(frozen=True)
class Hyperparameters:
    """Bundles every tunable default above into one immutable, validated object.

    Every module downstream of the composition root receives its own tunable
    values as parameters extracted from an instance of this class, built
    from a single run's own resolved command-line options, never by
    importing this module's constants directly for itself. Validation runs
    immediately upon construction and rejects a non-positive learning rate,
    a non-positive maximum step count, or a non-positive delta norm-cap
    ratio, since each is used as an update scale, a loop bound, or a
    multiplicative bound, and a non-positive value would be nonsensical or
    unsafe for each respective role. Raises ValueError if any of those three
    checks fails.
    """

    learning_rate: float = config.LEARNING_RATE
    max_optimization_steps: int = config.MAX_OPTIMIZATION_STEPS
    eval_interval_steps: int = config.EVAL_INTERVAL_STEPS
    plateau_patience: int = config.PLATEAU_PATIENCE
    plateau_min_relative_improvement: float = config.PLATEAU_MIN_RELATIVE_IMPROVEMENT
    gradient_clip_norm: float = config.GRADIENT_CLIP_NORM
    delta_norm_cap_ratio: float = config.DELTA_NORM_CAP_RATIO
    speech_model_checkpoint: str = config.SPEECH_MODEL_CHECKPOINT
    speech_model_revision: str = config.SPEECH_MODEL_REVISION
    speech_model_layer: int = config.SPEECH_MODEL_LAYER
    max_chunk_duration_seconds: float = config.MAX_CHUNK_DURATION_SECONDS
    min_trailing_chunk_duration_seconds: float = config.MIN_TRAILING_CHUNK_DURATION_SECONDS
    loudness_target_lkfs: float = config.LOUDNESS_TARGET_LKFS
    default_language_code: str = config.DEFAULT_LANGUAGE_CODE
    device_mode: str = config.DEFAULT_DEVICE_MODE
    parity_check_seed: int = config.PARITY_CHECK_SEED
    parity_check_atol: float = config.PARITY_CHECK_ATOL
    parity_check_rtol: float = config.PARITY_CHECK_RTOL
    model_repo_id: str = config.MODEL_REPO_ID
    model_revision: str = config.MODEL_REVISION

    def __post_init__(self) -> None:
        """Validate fields whose non-positive values would be unsafe."""
        _require_positive("learning_rate", self.learning_rate)
        _require_positive("max_optimization_steps", self.max_optimization_steps)
        _require_positive("delta_norm_cap_ratio", self.delta_norm_cap_ratio)
