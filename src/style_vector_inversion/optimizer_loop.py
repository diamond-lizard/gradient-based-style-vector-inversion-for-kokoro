"""The outer optimization loop, constructing the optimizer and driving steps
until convergence or the configured maximum step count."""

import logging
from collections.abc import Callable

import torch
from torch import Tensor

from style_vector_inversion.calibration import cycle_calibration_sentences
from style_vector_inversion.convergence import evaluate_aggregate_loss
from style_vector_inversion.delta import typical_row_norm
from style_vector_inversion.hyperparameters import Hyperparameters
from style_vector_inversion.interfaces import KokoroBackend, SpeechFeatureExtractor
from style_vector_inversion.logging_utils import format_progress_message
from style_vector_inversion.phonemize import phonemize_sentence
from style_vector_inversion.plateau import has_plateaued
from style_vector_inversion.training_step import optimization_step

_logger = logging.getLogger(__name__)


def run_optimization_loop(
    sentences: list[str],
    backend: KokoroBackend,
    base_voice: Tensor,
    delta: Tensor,
    feature_extractor: SpeechFeatureExtractor,
    language_code: str,
    target_sample_rate: int,
    reference_stats_lookup: Callable[[str], tuple[Tensor, Tensor]],
    hyperparameters: Hyperparameters,
    seed_lookup: Callable[[str], int] | None = None,
    phonemize: Callable[[str, str], str] = phonemize_sentence,
) -> float:
    """Run the outer optimization loop until it converges or hits the step cap.

    Constructs a first-order (Adam) optimizer over delta as its only
    parameter, then repeatedly performs a single optimization step
    (training_step.py), periodically evaluating the full-calibration-set
    aggregate loss (convergence.py) and logging it, stopping at
    hyperparameters.max_optimization_steps or as soon as the plateau
    rule fires -- whichever comes first. The final step always triggers
    an evaluation too, so a valid aggregate is always available to
    return, even if it never plateaus.

    Args:
        sentences: every loaded calibration sentence, in a fixed order.
        backend: the KokoroBackend used for synthesis.
        base_voice: the (N, 1, 256) base voice-pack tensor.
        delta: the adjustment vector being optimized, updated in place.
        feature_extractor: the SpeechFeatureExtractor for pooled statistics.
        language_code: the language code to phonemize with.
        target_sample_rate: the speech-feature model's own expected rate.
        reference_stats_lookup: given a sentence, returns the (mean, std)
        reference statistics to compare against.
        hyperparameters: the resolved Hyperparameters for this run,
        supplying the learning rate, step cap, evaluation interval,
        gradient clip norm, delta norm-cap ratio, plateau patience, and
        plateau minimum relative improvement.
        seed_lookup: given a sentence, returns the random seed to fix
        before synthesis; leave unset for the main run's own unfixed
        randomness.
        phonemize: converts a sentence and language code to a phoneme
        string; defaults to the real, installed-package-backed
        phonemize_sentence.

    Returns:
        The final full-calibration-set aggregate loss.
    """
    optimizer = torch.optim.Adam([delta], lr=hyperparameters.learning_rate)
    typical_norm = typical_row_norm(base_voice)
    sentence_cycle = cycle_calibration_sentences(sentences)
    history: list[float] = []
    for step in range(hyperparameters.max_optimization_steps):
        optimization_step(
            sentence_cycle, backend, base_voice, delta, feature_extractor, optimizer,
            language_code, target_sample_rate, hyperparameters.loudness_target_lkfs,
            reference_stats_lookup, typical_norm, hyperparameters.gradient_clip_norm,
            hyperparameters.delta_norm_cap_ratio, step, seed_lookup, phonemize,
        )
        is_last_step = step == hyperparameters.max_optimization_steps - 1
        if (step + 1) % hyperparameters.eval_interval_steps != 0 and not is_last_step:
            continue
        aggregate = evaluate_aggregate_loss(
            sentences, backend, base_voice, delta, feature_extractor, language_code,
            target_sample_rate, hyperparameters.loudness_target_lkfs,
            reference_stats_lookup, seed_lookup, phonemize=phonemize,
        )
        history.append(aggregate)
        _logger.info(format_progress_message(step + 1, aggregate))
        plateaued = has_plateaued(
            history, hyperparameters.plateau_patience,
            hyperparameters.plateau_min_relative_improvement,
        )
        if plateaued or is_last_step:
            return aggregate
    raise RuntimeError("optimization loop exited without any evaluation")  # unreachable
