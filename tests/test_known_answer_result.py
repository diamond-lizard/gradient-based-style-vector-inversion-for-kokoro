"""Unit tests for known_answer_result.py's build_known_answer_result."""

from style_vector_inversion.known_answer_result import build_known_answer_result


def test_passes_both_phases_when_near_zero_and_decreased_near_the_minimum() -> None:
    """A near-zero aggregate and a final loss both reduced and near-minimal should pass."""
    result = build_known_answer_result(
        loss_correctness_aggregate=0.0,
        optimizer_progress_initial_loss=1.0,
        optimizer_progress_final_loss=0.005,
    )

    assert result.loss_correctness_passed
    assert result.optimizer_progress_passed
    assert result.passed


def test_fails_loss_correctness_when_aggregate_is_not_near_zero() -> None:
    """An aggregate well above the near-zero threshold should fail that phase alone."""
    result = build_known_answer_result(
        loss_correctness_aggregate=1.0,
        optimizer_progress_initial_loss=1.0,
        optimizer_progress_final_loss=0.005,
    )

    assert not result.loss_correctness_passed
    assert result.optimizer_progress_passed
    assert not result.passed


def test_fails_optimizer_progress_when_decrease_is_insufficient() -> None:
    """A final loss that barely improved on the initial loss should fail that phase alone."""
    result = build_known_answer_result(
        loss_correctness_aggregate=0.00005,
        optimizer_progress_initial_loss=0.01,
        optimizer_progress_final_loss=0.008,
    )

    assert result.loss_correctness_passed
    assert not result.optimizer_progress_passed
    assert not result.passed


def test_fails_optimizer_progress_when_final_loss_is_far_from_near_minimal() -> None:
    """A final loss that decreased enough but still landed far from near-minimal should fail."""
    result = build_known_answer_result(
        loss_correctness_aggregate=0.0,
        optimizer_progress_initial_loss=10.0,
        optimizer_progress_final_loss=0.1,
    )

    assert result.loss_correctness_passed
    assert not result.optimizer_progress_passed
    assert not result.passed
