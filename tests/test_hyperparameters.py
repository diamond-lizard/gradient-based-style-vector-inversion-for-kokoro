"""Unit tests for the Hyperparameters dataclass."""

import pytest

from style_vector_inversion import config
from style_vector_inversion.hyperparameters import Hyperparameters


def test_defaults_match_documented_values() -> None:
    """Every field's default should equal its documented config.py constant."""
    params = Hyperparameters()
    assert params.learning_rate == config.LEARNING_RATE
    assert params.max_optimization_steps == config.MAX_OPTIMIZATION_STEPS
    assert params.eval_interval_steps == config.EVAL_INTERVAL_STEPS
    assert params.plateau_patience == config.PLATEAU_PATIENCE
    assert (
        params.plateau_min_relative_improvement
        == config.PLATEAU_MIN_RELATIVE_IMPROVEMENT
    )
    assert params.gradient_clip_norm == config.GRADIENT_CLIP_NORM
    assert params.delta_norm_cap_ratio == config.DELTA_NORM_CAP_RATIO
    assert params.lr_decay_factor == config.LR_DECAY_FACTOR
    assert params.lr_decay_patience == config.LR_DECAY_PATIENCE
    assert params.lr_decay_threshold == config.LR_DECAY_THRESHOLD
    assert params.lr_decay_cooldown == config.LR_DECAY_COOLDOWN
    assert params.lr_decay_min_lr == config.LR_DECAY_MIN_LR
    assert params.speech_model_checkpoint == config.SPEECH_MODEL_CHECKPOINT
    assert params.speech_model_revision == config.SPEECH_MODEL_REVISION
    assert params.speech_model_layer == config.SPEECH_MODEL_LAYER
    assert params.max_chunk_duration_seconds == config.MAX_CHUNK_DURATION_SECONDS
    assert (
        params.min_trailing_chunk_duration_seconds
        == config.MIN_TRAILING_CHUNK_DURATION_SECONDS
    )
    assert params.loudness_target_lkfs == config.LOUDNESS_TARGET_LKFS
    assert params.default_language_code == config.DEFAULT_LANGUAGE_CODE
    assert params.device_mode == config.DEFAULT_DEVICE_MODE
    assert params.parity_check_seed == config.PARITY_CHECK_SEED
    assert params.parity_check_atol == config.PARITY_CHECK_ATOL
    assert params.parity_check_rtol == config.PARITY_CHECK_RTOL
    assert params.model_repo_id == config.MODEL_REPO_ID
    assert params.model_revision == config.MODEL_REVISION


@pytest.mark.parametrize("bad_value", [0.0, -1.0])
def test_rejects_non_positive_learning_rate(bad_value: float) -> None:
    """Construction should raise ValueError for a zero or negative rate."""
    with pytest.raises(ValueError, match="learning_rate"):
        Hyperparameters(learning_rate=bad_value)


@pytest.mark.parametrize("bad_value", [0, -1])
def test_rejects_non_positive_max_optimization_steps(bad_value: int) -> None:
    """Construction should raise ValueError for a zero or negative count."""
    with pytest.raises(ValueError, match="max_optimization_steps"):
        Hyperparameters(max_optimization_steps=bad_value)


@pytest.mark.parametrize("bad_value", [0.0, -1.0])
def test_rejects_non_positive_delta_norm_cap_ratio(bad_value: float) -> None:
    """Construction should raise ValueError for a zero or negative ratio."""
    with pytest.raises(ValueError, match="delta_norm_cap_ratio"):
        Hyperparameters(delta_norm_cap_ratio=bad_value)


@pytest.mark.parametrize("bad_value", [0.0, 1.0, 1.5])
def test_rejects_lr_decay_factor_outside_unit_interval(bad_value: float) -> None:
    """Construction should raise ValueError for a factor of 0, 1, or above 1."""
    with pytest.raises(ValueError, match="lr_decay_factor"):
        Hyperparameters(lr_decay_factor=bad_value)


@pytest.mark.parametrize("bad_value", [0.0, -1e-5])
def test_rejects_non_positive_lr_decay_min_lr(bad_value: float) -> None:
    """Construction should raise ValueError for a zero or negative minimum rate."""
    with pytest.raises(ValueError, match="lr_decay_min_lr"):
        Hyperparameters(lr_decay_min_lr=bad_value)
