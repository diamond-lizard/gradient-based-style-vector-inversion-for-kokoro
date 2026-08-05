"""The deterministic per-sentence seed-lookup function shared across every
stage of the synthetic known-answer validation, kept in its own file
separate from known_answer_check.py so neither file needs its
documentation shortened to satisfy this project's own file-length limit.
"""

from collections.abc import Callable


def position_seed_lookup(sentences: list[str]) -> Callable[[str], int]:
    """Build a deterministic seed-lookup function from each sentence's own position.

    Each calibration sentence is assigned the index it first appears at
    within sentences as its own fixed seed, so the same sentence always
    maps to the same seed everywhere it is looked up -- when its own
    matched target is built, when that target is later re-verified, and
    when the optimizer-progress phase resynthesizes it again -- during one
    run of this check.

    Args:
        sentences: every calibration sentence, in a fixed order.

    Returns:
        A function mapping a sentence to its own fixed seed.
    """
    seed_by_sentence = {sentence: index for index, sentence in enumerate(sentences)}
    return seed_by_sentence.__getitem__
