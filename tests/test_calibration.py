"""Unit tests for calibration.py's sentence loading and cycling iterator."""

import pathlib

import pytest

from style_vector_inversion.calibration import (
    cycle_calibration_sentences,
    load_calibration_sentences,
)


def test_loads_sentences_skipping_blank_lines_and_stripping_whitespace(
    tmp_path: pathlib.Path,
) -> None:
    """Blank lines should be skipped and surrounding whitespace stripped."""
    path = tmp_path / "calibration.txt"
    path.write_text("  Hello there.  \n\n\tGeneral Kenobi.\n\nA third one.\n")

    sentences = load_calibration_sentences(str(path))

    assert sentences == ["Hello there.", "General Kenobi.", "A third one."]


def test_raises_on_file_with_zero_non_blank_lines(tmp_path: pathlib.Path) -> None:
    """A file containing only blank lines should raise a clear error."""
    path = tmp_path / "empty.txt"
    path.write_text("\n\n   \n")

    with pytest.raises(ValueError, match="no non-blank lines"):
        load_calibration_sentences(str(path))


def test_warns_on_file_with_fewer_than_five_sentences(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A file with fewer than five sentences should print a non-fatal warning."""
    path = tmp_path / "few.txt"
    path.write_text("One.\nTwo.\nThree.\n")

    sentences = load_calibration_sentences(str(path))

    assert len(sentences) == 3
    assert "Warning" in capsys.readouterr().err


def test_cycle_wraps_back_to_first_sentence_after_exhausting_set() -> None:
    """After the last sentence, the cycle should wrap back to the first."""
    sentences = ["a", "b", "c"]
    cycler = cycle_calibration_sentences(sentences)

    produced = [next(cycler) for _ in range(5)]

    assert produced == ["a", "b", "c", "a", "b"]
