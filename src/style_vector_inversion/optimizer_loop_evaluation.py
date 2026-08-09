"""One periodic full-calibration-set evaluation within the optimization
loop: computing the aggregate loss, logging progress, and stepping the
learning-rate decay scheduler, kept in its own file separate from
optimizer_loop.py so neither file needs its documentation shortened to
satisfy this project's own file-length limit.
"""

import logging
from collections.abc import Callable

import torch
from torch import Tensor

from style_vector_inversion.convergence import evaluate_aggregate_loss
from style_vector_inversion.interfaces import KokoroBackend, SpeechFeatureExtractor
from style_vector_inversion.logging_utils import format_progress_message
from style_vector_inversion.phonemize import phonemize_sentence

_logger = logging.getLogger(__name__)


def run_periodic_evaluation(
    step: int,
    sentences: list[str],
    backend: KokoroBackend,
    base_voice: Tensor,
    delta: Tensor,
    feature_extractor: SpeechFeatureExtractor,
    language_code: str,
    target_sample_rate: int,
    loudness_target_lkfs: float,
    reference_stats_lookup: Callable[[str], tuple[Tensor, Tensor]],
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
    seed_lookup: Callable[[str], int] | None,
    phonemize: Callable[[str, str], str],
) -> float:
    """Evaluate, log, and step the decay scheduler for one periodic checkpoint.

    Computes the full-calibration-set aggregate loss (convergence.py's
    evaluate_aggregate_loss), logs a progress message naming the step,
    the aggregate loss, and the optimizer's current learning rate, then
    steps the learning-rate decay scheduler with that same aggregate so
    a later step's own learning rate reflects whether this checkpoint
    counted as sufficient progress.

    Args:
        step: the 1-indexed optimization step number this evaluation was
        taken at, for the logged progress message.
        sentences: every calibration sentence to evaluate, in order.
        backend: the KokoroBackend used for synthesis.
        base_voice: the (N, 1, 256) base voice-pack tensor.
        delta: the current adjustment vector.
        feature_extractor: the SpeechFeatureExtractor for pooled statistics.
        language_code: the language code to phonemize with.
        target_sample_rate: the speech-feature model's own expected rate.
        loudness_target_lkfs: the target loudness level, in LKFS.
        reference_stats_lookup: given a sentence, returns the (mean, std)
        reference statistics to compare against.
        optimizer: the optimizer whose current learning rate is logged.
        scheduler: the learning-rate decay scheduler to step.
        seed_lookup: given a sentence, returns the random seed to fix
        before synthesis; None for the main run's own unfixed randomness.
        phonemize: converts a sentence and language code to a phoneme string.

    Returns:
        The full-calibration-set aggregate loss just computed.
    """
    aggregate = evaluate_aggregate_loss(
        sentences, backend, base_voice, delta, feature_extractor, language_code,
        target_sample_rate, loudness_target_lkfs, reference_stats_lookup,
        seed_lookup, phonemize=phonemize,
    )
    current_lr = optimizer.param_groups[0]["lr"]
    _logger.info(format_progress_message(step, aggregate, current_lr))
    scheduler.step(aggregate)
    return aggregate
