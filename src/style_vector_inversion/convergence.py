"""The full-calibration-set aggregate evaluation of the current adjustment vector."""

from collections.abc import Callable

import torch
from torch import Tensor

from style_vector_inversion.interfaces import KokoroBackend, SpeechFeatureExtractor
from style_vector_inversion.phonemize import phonemize_sentence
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
    phonemize: Callable[[str, str], str] = phonemize_sentence,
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
        phonemize: converts a sentence and language code to a phoneme
        string; defaults to the real, installed-package-backed
        phonemize_sentence.

    Returns:
        The mean loss across every calibration sentence, as a plain
        Python float, detached from any autograd graph.
    """
    with torch.no_grad():
        total = sum(
            compute_sentence_loss(
                sentence, backend, base_voice, delta, feature_extractor, language_code,
                target_sample_rate, target_lkfs, reference_stats_lookup, seed_lookup,
                phonemize=phonemize,
            )[0].item()
            for sentence in sentences
        )
    return total / len(sentences)

