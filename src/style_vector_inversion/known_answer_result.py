"""The KnownAnswerCheckResult dataclass and the pass/fail decision logic
behind it, kept in its own file separate from known_answer_check.py so
neither file needs its documentation shortened to satisfy this project's
own file-length limit.
"""

from dataclasses import dataclass

_NEAR_ZERO_LOSS_THRESHOLD = 1e-4
_MIN_RELATIVE_DECREASE = 0.5  # final loss must fall to at most half of initial


@dataclass(frozen=True)
class KnownAnswerCheckResult:
    """Outcome of the synthetic known-answer validation's two phases.

    Attributes:
        loss_correctness_passed: whether the loss-correctness phase's
        aggregate loss was at or extremely near its minimum.
        loss_correctness_aggregate: that phase's own aggregate loss value.
        optimizer_progress_passed: whether the optimizer-progress phase's
        aggregate loss decreased meaningfully from a nonzero starting
        point -- to at most half of its own initial value.
        optimizer_progress_initial_loss: that phase's own starting
        aggregate loss, before any optimization step.
        optimizer_progress_final_loss: that phase's own final aggregate
        loss, after optimization.
    """

    loss_correctness_passed: bool
    loss_correctness_aggregate: float
    optimizer_progress_passed: bool
    optimizer_progress_initial_loss: float
    optimizer_progress_final_loss: float

    @property
    def passed(self) -> bool:
        """Whether both the loss-correctness and optimizer-progress phases passed."""
        return self.loss_correctness_passed and self.optimizer_progress_passed


def build_known_answer_result(
    loss_correctness_aggregate: float,
    optimizer_progress_initial_loss: float,
    optimizer_progress_final_loss: float,
) -> KnownAnswerCheckResult:
    """Decide both phases' pass/fail outcome and assemble the combined result.

    The loss-correctness phase passes if its own aggregate loss is at or
    extremely near zero. The optimizer-progress phase passes if its own
    final loss fell far enough below its own initial loss (a genuine,
    nonzero starting point) -- the property this project's own governing
    requirement for this check actually specifies: that the optimizer
    reduces the loss from a nonzero starting point, not that it lands
    within any particular distance of a specific value.

    Args:
        loss_correctness_aggregate: the loss-correctness phase's own
        aggregate loss.
        optimizer_progress_initial_loss: the optimizer-progress phase's
        own aggregate loss before any optimization step.
        optimizer_progress_final_loss: the optimizer-progress phase's own
        aggregate loss after optimization.

    Returns:
        The combined KnownAnswerCheckResult.
    """
    decreased_meaningfully = optimizer_progress_final_loss <= (
        optimizer_progress_initial_loss * (1 - _MIN_RELATIVE_DECREASE)
    )
    return KnownAnswerCheckResult(
        loss_correctness_passed=loss_correctness_aggregate <= _NEAR_ZERO_LOSS_THRESHOLD,
        loss_correctness_aggregate=loss_correctness_aggregate,
        optimizer_progress_passed=decreased_meaningfully,
        optimizer_progress_initial_loss=optimizer_progress_initial_loss,
        optimizer_progress_final_loss=optimizer_progress_final_loss,
    )
