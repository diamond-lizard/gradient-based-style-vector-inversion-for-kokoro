"""Unit tests for phonemize.py's context-length validation."""

import pytest

from style_vector_inversion.phonemize import validate_context_length


def test_validate_context_length_accepts_short_phoneme_string() -> None:
    """A phoneme string within the max length should pass without error."""
    validate_context_length("abc", max_length=10, sentence="hello")


def test_validate_context_length_rejects_too_long_phoneme_string() -> None:
    """A too-long phoneme string should raise, naming the offending sentence."""
    with pytest.raises(ValueError, match="hello world"):
        validate_context_length("abcdefghijk", max_length=10, sentence="hello world")
