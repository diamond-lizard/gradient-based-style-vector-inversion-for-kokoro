"""Computing the fixed reference statistics shared by every calibration
sentence throughout one run, kept in its own file separate from
orchestrator.py so neither file needs its documentation shortened to
satisfy this project's own file-length limit.
"""

from collections.abc import Callable

from torch import Tensor

from style_vector_inversion.hyperparameters import Hyperparameters
from style_vector_inversion.interfaces import SpeechFeatureExtractor
from style_vector_inversion.loss import pool_hidden_states
from style_vector_inversion.reference_features import extract_reference_hidden_states


def compute_reference_stats(
    paths: list[str],
    feature_extractor: SpeechFeatureExtractor,
    target_sample_rate: int,
    hyperparameters: Hyperparameters,
) -> tuple[Tensor, Tensor]:
    """Compute the fixed reference statistics shared by every calibration sentence.

    Loads every supplied reference-audio file and obtains its concatenated
    hidden-state sequence (reference_features.py's
    extract_reference_hidden_states, which itself uses feature_extractor
    without any gradient tracking, since reference audio never depends on
    the adjustment vector), then pools that sequence into one fixed
    (mean, std) statistics pair (loss.py's pool_hidden_states), computed
    once, upfront, and reused identically by every calibration sentence
    throughout the run.

    Args:
        paths: one or more reference-audio file paths.
        feature_extractor: the SpeechFeatureExtractor for pooled
        statistics.
        target_sample_rate: the speech-feature model's own expected rate.
        hyperparameters: supplies the loudness target and the
        reference-audio segmentation thresholds.

    Returns:
        The (mean, std) reference statistics shared by every sentence.
    """
    hidden_states = extract_reference_hidden_states(
        paths, feature_extractor, target_sample_rate, hyperparameters.loudness_target_lkfs,
        hyperparameters.max_chunk_duration_seconds,
        hyperparameters.min_trailing_chunk_duration_seconds,
    )
    return pool_hidden_states(hidden_states)


def constant_reference_stats_lookup(
    stats: tuple[Tensor, Tensor],
) -> Callable[[str], tuple[Tensor, Tensor]]:
    """Build a reference-statistics lookup that always returns the same stats.

    Matches the flexible per-sentence reference-statistics lookup
    interface training_step.py's compute_sentence_loss accepts, but always
    returns the same, precomputed statistics regardless of which
    calibration sentence is selected -- the main optimization run's own
    fixed reference target, computed once, upfront by
    compute_reference_stats above.

    Args:
        stats: the fixed (mean, std) reference statistics to always
        return.

    Returns:
        A function ignoring its own sentence argument and always
        returning stats.
    """
    def lookup(_sentence: str) -> tuple[Tensor, Tensor]:
        return stats
    return lookup
