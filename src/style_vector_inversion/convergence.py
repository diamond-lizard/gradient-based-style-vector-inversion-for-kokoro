"""The full-calibration-set aggregate evaluation and the plateau-based stopping rule."""

from collections.abc import Callable

import torch
from torch import Tensor

from style_vector_inversion.interfaces import KokoroBackend, SpeechFeatureExtractor
from style_vector_inversion.sentence_loss import compute_sentence_loss


def evaluate_aggregate_loss(
    sentences: list[str],
    backend: KokoroBackend,
    base_voice: Tensor,
    delta: Tensor,
    feature_extractor: SpeechFeatureExtractor,
    language_code: str,
    target_sample_rate: int,
    target_lkfs: float,
    reference_stats_lookup: Callable[[str], tuple[Tensor, Tensor]],
    seed_lookup: Callable[[str], int] | None = None,
) -> float:
    """Evaluate the current adjustment vector's aggregate loss.

    Calls sentence_loss.py's compute_sentence_loss once per calibration
    sentence in the entire set and averages the loss part of each
    result; the synthesized-audio part of each result is unused, since no
    backward pass happens during evaluation. Judging convergence on this
    stable, full-set aggregate, rather than any single step's own noisy
    loss value, is why this function exists: different calibration
    sentences produce different baseline loss magnitudes, so a single
    step's own loss is a noisy signal on its own.

    Args:
        sentences: every calibration sentence to evaluate, in order.
        backend: the KokoroBackend used for synthesis.
        base_voice: the (N, 1, 256) base voice-pack tensor.
        delta: the current adjustment vector.
        feature_extractor: the SpeechFeatureExtractor for pooled statistics.
        language_code: the language code to phonemize with.
        target_sample_rate: the speech-feature model's own expected rate.
        target_lkfs: the target loudness level, in LKFS.
        reference_stats_lookup: given a sentence, returns the (mean, std)
        reference statistics to compare against.
        seed_lookup: given a sentence, returns the random seed to fix
        before synthesis; leave unset for the main run's own unfixed
        randomness.

    Returns:
        The mean loss across every calibration sentence, as a plain
        Python float, detached from any autograd graph.
    """
    with torch.no_grad():
        total = sum(
            compute_sentence_loss(
                sentence, backend, base_voice, delta, feature_extractor, language_code,
                target_sample_rate, target_lkfs, reference_stats_lookup, seed_lookup,
            )[0].item()
            for sentence in sentences
        )
    return total / len(sentences)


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
