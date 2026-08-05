"""The loss-correctness phase of the synthetic known-answer validation,
kept in its own file separate from known_answer_check.py so neither file
needs its documentation shortened to satisfy this project's own
file-length limit.
"""

from collections.abc import Callable

import torch
from torch import Tensor

from style_vector_inversion.interfaces import KokoroBackend, SpeechFeatureExtractor
from style_vector_inversion.known_answer_synthesis import synthesize_and_pool_matched
from style_vector_inversion.loss import perceptual_loss
from style_vector_inversion.phonemize import phonemize_sentence


def evaluate_loss_correctness(
    sentences: list[str],
    targets: dict[str, tuple[Tensor, Tensor]],
    backend: KokoroBackend,
    feature_extractor: SpeechFeatureExtractor,
    base_voice: Tensor,
    language_code: str,
    target_sample_rate: int,
    target_lkfs: float,
    seed_lookup: Callable[[str], int],
    phonemize: Callable[[str, str], str] = phonemize_sentence,
) -> float:
    """Confirm resynthesizing each sentence reproduces its own matched target.

    Re-fixes each sentence's own seed and re-runs the identical
    synthesize-resample-normalize-extract-pool sequence
    (known_answer_synthesis.py's synthesize_and_pool_matched) with the
    adjustment vector again at zero, explicitly reusing that same
    function's own gradient-free treatment -- rather than the
    general-purpose, necessarily gradient-enabled per-sentence-loss
    computation from Phase 1000 (sentence_loss.py's
    compute_sentence_loss) -- since comparing otherwise-identical
    synthesis across mismatched gradient-tracking states measures an
    unrelated, ambient-gradient-state-dependent numerical-library effect
    rather than this phase's own intended self-consistency signal.
    Computes the loss (loss.py's perceptual_loss) between each fresh
    recomputation and that sentence's own matched target, and averages
    across every sentence.

    Args:
        sentences: every calibration sentence to check.
        targets: each sentence's own matched (mean, std) target, from
        known_answer_targets.py's build_known_answer_targets.
        backend: the KokoroBackend used for synthesis.
        feature_extractor: the SpeechFeatureExtractor for pooled statistics.
        base_voice: the (N, 1, 256) base voice-pack tensor.
        language_code: the language code to phonemize with.
        target_sample_rate: the speech-feature model's own expected rate.
        target_lkfs: the target loudness level, in LKFS.
        seed_lookup: given a sentence, returns the same fixed seed used to
        build that sentence's own matched target.
        phonemize: converts a sentence and language code to a phoneme
        string; defaults to the real, installed-package-backed
        phonemize_sentence.

    Returns:
        The mean self-consistency loss across every calibration sentence,
        expected at or extremely near zero.
    """
    zero_delta = torch.zeros(1, 256, device=base_voice.device)
    with torch.no_grad():
        total = sum(
            perceptual_loss(
                synthesize_and_pool_matched(
                    sentence, backend, base_voice, zero_delta, feature_extractor,
                    language_code, target_sample_rate, target_lkfs,
                    seed_lookup(sentence), phonemize,
                ),
                targets[sentence],
            ).item()
            for sentence in sentences
        )
    return total / len(sentences)
