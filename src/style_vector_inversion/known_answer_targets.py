"""Building every calibration sentence's own matched, seed-controlled
target -- the shared groundwork behind the synthetic known-answer
validation, kept in its own file separate from known_answer_check.py so
neither file needs its documentation shortened to satisfy this project's
own file-length limit.
"""

from collections.abc import Callable

import torch
from torch import Tensor

from style_vector_inversion.interfaces import KokoroBackend, SpeechFeatureExtractor
from style_vector_inversion.known_answer_synthesis import synthesize_and_pool_matched
from style_vector_inversion.phonemize import phonemize_sentence


def _detached(stats: tuple[Tensor, Tensor]) -> tuple[Tensor, Tensor]:
    """Detach both tensors of a (mean, std) pair from any computation graph."""
    mean, std = stats
    return mean.detach(), std.detach()


def build_known_answer_targets(
    sentences: list[str],
    backend: KokoroBackend,
    feature_extractor: SpeechFeatureExtractor,
    base_voice: Tensor,
    language_code: str,
    target_sample_rate: int,
    target_lkfs: float,
    seed_lookup: Callable[[str], int],
    phonemize: Callable[[str, str], str] = phonemize_sentence,
) -> dict[str, tuple[Tensor, Tensor]]:
    """Build every calibration sentence's own matched target pooled statistics.

    Runs synthesize_and_pool_matched (known_answer_synthesis.py) for each
    sentence with the adjustment vector held at zero, entirely without
    gradient tracking, detaching every resulting statistic from any
    computation graph immediately, since each target is reused as a fixed
    comparison point across many later evaluations and must never itself
    be backpropagated through.

    Args:
        sentences: every calibration sentence to build a target for.
        backend: the KokoroBackend used for synthesis.
        feature_extractor: the SpeechFeatureExtractor for pooled statistics.
        base_voice: the (N, 1, 256) base voice-pack tensor.
        language_code: the language code to phonemize with.
        target_sample_rate: the speech-feature model's own expected rate.
        target_lkfs: the target loudness level, in LKFS.
        seed_lookup: given a sentence, returns the random seed to fix
        before synthesizing it.
        phonemize: converts a sentence and language code to a phoneme
        string; defaults to the real, installed-package-backed
        phonemize_sentence.

    Returns:
        A dict mapping each sentence to its own detached (mean, std)
        matched target.
    """
    zero_delta = torch.zeros(1, 256, device=base_voice.device)
    with torch.no_grad():
        return {
            sentence: _detached(
                synthesize_and_pool_matched(
                    sentence, backend, base_voice, zero_delta, feature_extractor,
                    language_code, target_sample_rate, target_lkfs,
                    seed_lookup(sentence), phonemize,
                )
            )
            for sentence in sentences
        }
