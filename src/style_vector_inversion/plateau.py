"""The plateau-based stopping rule for the outer optimization loop."""


def has_plateaued(history: list[float], patience: int, min_relative_improvement: float) -> bool:
    """Decide whether aggregate-loss improvement has stalled.

    Tracks the best (lowest) aggregate loss seen so far as history is
    walked in order; each subsequent value must improve on that running
    best by at least min_relative_improvement's own fractional amount to
    reset the stall count, or it counts as one more evaluation with no
    sufficient improvement. Fires (returns True) once patience
    consecutive evaluations in a row have each failed to improve enough.

    Args:
        history: the aggregate-loss value from every evaluation so far,
        in chronological order.
        patience: how many consecutive evaluations with insufficient
        improvement must occur in a row before this fires.
        min_relative_improvement: the minimum fractional drop, below the
        running best, a value must achieve to count as still improving.

    Returns:
        True if the trailing patience evaluations each failed to improve
        enough over the running best; False otherwise, including
        whenever fewer than patience + 1 evaluations exist yet.
    """
    if len(history) <= patience:
        return False
    best_so_far = history[0]
    stalled_count = 0
    for value in history[1:]:
        if value < best_so_far * (1 - min_relative_improvement):
            best_so_far = value
            stalled_count = 0
        else:
            stalled_count += 1
        if stalled_count >= patience:
            return True
    return False
