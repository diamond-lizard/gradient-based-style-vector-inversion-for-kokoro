"""The single optimization step: selecting a sentence, computing its loss,
and applying the ordered safeguards checklist. Reusable by any caller that
supplies its own reference-statistics lookup function (and, optionally, its
own seed-lookup and phonemization functions), not tied to one specific
caller.
"""

from collections.abc import Callable, Iterator

from torch import Tensor
from torch.optim import Optimizer

from style_vector_inversion.interfaces import KokoroBackend, SpeechFeatureExtractor
from style_vector_inversion.phonemize import phonemize_sentence
from style_vector_inversion.safeguards import enforce_ordered_safeguards
from style_vector_inversion.sentence_loss import compute_sentence_loss


def optimization_step(
    sentence_cycle: Iterator[str],
    backend: KokoroBackend,
    base_voice: Tensor,
    delta: Tensor,
    feature_extractor: SpeechFeatureExtractor,
    optimizer: Optimizer,
    language_code: str,
    target_sample_rate: int,
    target_lkfs: float,
    reference_stats_lookup: Callable[[str], tuple[Tensor, Tensor]],
    typical_norm: Tensor,
    gradient_clip_norm: float,
    norm_cap_ratio: float,
    step: int,
    seed_lookup: Callable[[str], int] | None = None,
    phonemize: Callable[[str, str], str] = phonemize_sentence,
) -> Tensor:
    """Perform a single optimization step, returning this step's own loss.

    Selects the next calibration sentence, clears any gradient left over
    from the previous step, computes this sentence's loss
    (sentence_loss.py's compute_sentence_loss), and hands the result to
    the ordered safeguards checklist (safeguards.py's
    enforce_ordered_safeguards) -- which itself performs the backward
    pass, clips the gradient, steps the optimizer, and applies delta's
    norm-cap projection -- aborting the whole run if any checkpoint
    fails.

    Args:
        sentence_cycle: the persistent cycling iterator (calibration.py)
        this call advances by exactly one sentence.
        backend: the KokoroBackend used for this step's synthesis.
        base_voice: the (N, 1, 256) base voice-pack tensor.
        delta: the adjustment vector being optimized.
        feature_extractor: the SpeechFeatureExtractor for pooled statistics.
        optimizer: the optimizer stepping delta.
        language_code: the language code to phonemize with.
        target_sample_rate: the speech-feature model's own expected rate.
        target_lkfs: the target loudness level, in LKFS.
        reference_stats_lookup: given a sentence, returns the (mean, std)
        reference statistics to compare against.
        typical_norm: the base voice's typical per-row norm (delta.py's
        typical_row_norm), precomputed once since base_voice is fixed.
        gradient_clip_norm: the maximum allowed gradient norm.
        norm_cap_ratio: the configurable delta norm-cap ratio.
        step: the current optimization step number, for safeguard error
        messages.
        seed_lookup: given a sentence, returns the random seed to fix
        before synthesis; leave unset for the main run's own unfixed
        randomness.
        phonemize: converts a sentence and language code to a phoneme
        string; defaults to the real, installed-package-backed
        phonemize_sentence.

    Returns:
        This step's own scalar loss tensor.
    """
    sentence = next(sentence_cycle)
    optimizer.zero_grad()
    loss, audio = compute_sentence_loss(
        sentence,
        backend,
        base_voice,
        delta,
        feature_extractor,
        language_code,
        target_sample_rate,
        target_lkfs,
        reference_stats_lookup,
        seed_lookup,
        phonemize=phonemize,
    )
    enforce_ordered_safeguards(
        audio, loss, optimizer, delta, typical_norm, gradient_clip_norm, norm_cap_ratio, step
    )
    return loss
