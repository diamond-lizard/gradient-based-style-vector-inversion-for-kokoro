"""The optimizer-progress phase of the synthetic known-answer validation,
kept in its own file separate from known_answer_check.py so neither file
needs its documentation shortened to satisfy this project's own
file-length limit.
"""

from collections.abc import Callable

import torch
from torch import Tensor

from style_vector_inversion.convergence import evaluate_aggregate_loss
from style_vector_inversion.hyperparameters import Hyperparameters
from style_vector_inversion.interfaces import KokoroBackend, SpeechFeatureExtractor
from style_vector_inversion.optimizer_loop import run_optimization_loop
from style_vector_inversion.phonemize import phonemize_sentence

# A small, fixed, nonzero starting adjustment -- never the zero vector the
# matched targets were themselves built with, since a start already equal
# to the target would trivially report success without exercising the
# optimizer at all.
INITIAL_DELTA_MAGNITUDE = 0.05


def evaluate_optimizer_progress(
    sentences: list[str],
    targets: dict[str, tuple[Tensor, Tensor]],
    backend: KokoroBackend,
    feature_extractor: SpeechFeatureExtractor,
    base_voice: Tensor,
    language_code: str,
    target_sample_rate: int,
    seed_lookup: Callable[[str], int],
    hyperparameters: Hyperparameters,
    phonemize: Callable[[str, str], str] = phonemize_sentence,
) -> tuple[float, float]:
    """Confirm optimizing against matched targets reduces loss from a nonzero start.

    Resets the adjustment vector to a small, fixed, nonzero constant
    (INITIAL_DELTA_MAGNITUDE above), then runs the same functions from
    Phase 1000 used by the main optimization run itself: convergence.py's
    evaluate_aggregate_loss, for the aggregate loss at that nonzero
    starting point, and optimizer_loop.py's run_optimization_loop, for the
    aggregate loss after optimizing -- supplying a reference-statistics
    lookup returning each sentence's own matched target and the identical
    seed-lookup function used to build those targets.

    Args:
        sentences: every calibration sentence to optimize against.
        targets: each sentence's own matched (mean, std) target, from
        known_answer_targets.py's build_known_answer_targets.
        backend: the KokoroBackend used for synthesis.
        feature_extractor: the SpeechFeatureExtractor for pooled statistics.
        base_voice: the (N, 1, 256) base voice-pack tensor.
        language_code: the language code to phonemize with.
        target_sample_rate: the speech-feature model's own expected rate.
        seed_lookup: given a sentence, returns the same fixed seed used to
        build that sentence's own matched target.
        hyperparameters: supplies the loudness target, learning rate, step
        cap, evaluation interval, plateau settings, gradient clip norm,
        and delta norm-cap ratio.
        phonemize: converts a sentence and language code to a phoneme
        string; defaults to the real, installed-package-backed
        phonemize_sentence.

    Returns:
        An (initial_loss, final_loss) tuple: the aggregate loss at the
        nonzero starting point, before any optimization step, and the
        aggregate loss after optimization.
    """
    delta = torch.full(
        (1, 256), INITIAL_DELTA_MAGNITUDE, device=base_voice.device, requires_grad=True
    )
    initial_loss = evaluate_aggregate_loss(
        sentences, backend, base_voice, delta, feature_extractor, language_code,
        target_sample_rate, hyperparameters.loudness_target_lkfs, targets.__getitem__,
        seed_lookup, phonemize=phonemize,
    )
    final_loss = run_optimization_loop(
        sentences, backend, base_voice, delta, feature_extractor, language_code,
        target_sample_rate, targets.__getitem__, hyperparameters, seed_lookup, phonemize,
    )
    return initial_loss, final_loss
