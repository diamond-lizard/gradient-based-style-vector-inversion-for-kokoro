"""Standard-error logging configuration and progress-message formatting."""

import logging
import sys


def configure_logging(quiet: bool) -> None:
    """Configure the standard logging facility to write to the standard-error stream.

    Periodic progress is reported at informational level by default; the
    quiet flag reduces this to warnings and errors only, for a person who
    wants a run's own output limited to genuine problems.

    Args:
        quiet: if True, only warnings and errors are logged; otherwise
        informational progress messages are logged too.
    """
    level = logging.WARNING if quiet else logging.INFO
    logging.basicConfig(stream=sys.stderr, level=level, format="%(message)s")


def format_progress_message(step: int, aggregate_loss: float, learning_rate: float) -> str:
    """Format one periodic full-calibration-set aggregate-loss progress message.

    Args:
        step: the optimization step number this evaluation was taken at.
        aggregate_loss: the full-calibration-set aggregate loss measured
        at that step.
        learning_rate: the optimizer's own current learning rate at that
        step, so a person watching a run's progress can see it change
        when the automatic decay scheduler reduces it.

    Returns:
        A short, human-readable progress message.
    """
    return (
        f"step {step}: aggregate loss {aggregate_loss:.6f}, "
        f"learning rate {learning_rate:.6g}"
    )
