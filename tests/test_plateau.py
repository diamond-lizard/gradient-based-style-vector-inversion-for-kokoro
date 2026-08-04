"""Unit tests for plateau.py's plateau-based stopping rule."""

from style_vector_inversion.plateau import has_plateaued


def test_has_plateaued_fires_when_improvement_stalls() -> None:
    """Once patience consecutive evaluations fail to improve enough, it fires."""
    history = [10.0, 5.0, 5.0, 5.0]
    assert has_plateaued(history, patience=2, min_relative_improvement=0.01) is True


def test_has_plateaued_does_not_fire_while_improving() -> None:
    """Continuous, meaningful improvement should never fire."""
    history = [10.0, 8.0, 6.0, 4.0, 2.0]
    assert has_plateaued(history, patience=2, min_relative_improvement=0.01) is False


def test_has_plateaued_does_not_fire_with_too_short_history() -> None:
    """Fewer than patience + 1 evaluations should never fire, regardless of values."""
    history = [10.0, 10.0]
    assert has_plateaued(history, patience=2, min_relative_improvement=0.01) is False
