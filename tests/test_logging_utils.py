"""Unit tests for logging_utils.py's format_progress_message."""

from style_vector_inversion.logging_utils import format_progress_message


def test_message_includes_step_loss_and_learning_rate() -> None:
    """The formatted message should report the step, loss, and learning rate."""
    message = format_progress_message(50, 0.123456, 0.01)

    assert "50" in message
    assert "0.123456" in message
    assert "0.01" in message
