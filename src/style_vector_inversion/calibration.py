"""Calibration-sentence-file loading and the cycling iterator over the loaded set."""

import itertools
import sys
from collections.abc import Iterator
from pathlib import Path


def load_calibration_sentences(path: str) -> list[str]:
    """Load calibration sentences from a plain text file, one per non-blank line.

    Blank lines are skipped entirely, and surrounding whitespace is
    stripped from every remaining line.

    Args:
        path: a path to a plain text calibration-sentence file.

    Returns:
        The non-blank, whitespace-stripped calibration sentences, in the
        same order they appear in the file.

    Raises:
        ValueError: if the file contains zero non-blank lines.
    """
    lines = Path(path).read_text().splitlines()
    sentences = [line.strip() for line in lines if line.strip()]
    if not sentences:
        raise ValueError(f"Calibration text file {path!r} contains no non-blank lines")
    if len(sentences) < 5:
        print(
            f"Warning: calibration text file {path!r} contains only "
            f"{len(sentences)} sentence(s); five or more is recommended.",
            file=sys.stderr,
        )
    return sentences


def cycle_calibration_sentences(sentences: list[str]) -> Iterator[str]:
    """Build an infinite cycling iterator over calibration sentences.

    The same kind of iterator this returns suits two different uses: call
    next() on one persistent instance repeatedly, across many
    optimization steps, to select each step's own next sentence in a
    fixed, deterministic order that wraps back to the first sentence
    after the last one is reached; or build a fresh instance and take
    exactly len(sentences) items from it (for example with
    itertools.islice) to iterate the entire set exactly once, for a
    full-calibration-set aggregate evaluation.

    Args:
        sentences: the non-empty list of calibration sentences to cycle
        over, in a fixed order.

    Returns:
        An infinite iterator that cycles through sentences in order,
        wrapping back to the first sentence after the last.
    """
    return itertools.cycle(sentences)
