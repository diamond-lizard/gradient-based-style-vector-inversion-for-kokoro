"""The shared synthetic known-answer validation: exercising the perceptual
loss and optimizer against a matched, seed-controlled target rather than
real reference audio. Every possible failure this specific check can catch
is a defect in this program's own code or its own installed environment,
never something dependent on any person's own recordings, which is why it
is exercised only by this project's own automated tests rather than
exposed as anything a person running the finished program would invoke.
"""

from collections.abc import Callable

from torch import Tensor

from style_vector_inversion.hyperparameters import Hyperparameters
from style_vector_inversion.interfaces import KokoroBackend, SpeechFeatureExtractor
from style_vector_inversion.known_answer_loss_correctness import evaluate_loss_correctness
from style_vector_inversion.known_answer_optimizer_progress import evaluate_optimizer_progress
from style_vector_inversion.known_answer_result import (
    KnownAnswerCheckResult,
    build_known_answer_result,
)
from style_vector_inversion.known_answer_seeds import position_seed_lookup
from style_vector_inversion.known_answer_targets import build_known_answer_targets
from style_vector_inversion.phonemize import phonemize_sentence


def run_known_answer_check(
    sentences: list[str],
    backend: KokoroBackend,
    feature_extractor: SpeechFeatureExtractor,
    base_voice: Tensor,
    language_code: str,
    target_sample_rate: int,
    hyperparameters: Hyperparameters,
    phonemize: Callable[[str, str], str] = phonemize_sentence,
) -> KnownAnswerCheckResult:
    """Run the synthetic known-answer validation's two phases.

    First builds every calibration sentence's own matched, seed-controlled
    target (known_answer_targets.py) with the adjustment vector at zero.
    The loss-correctness phase (known_answer_loss_correctness.py)
    re-synthesizes each sentence the identical way and confirms the
    resulting aggregate loss against its own matched target is at or
    extremely near zero. The optimizer-progress phase
    (known_answer_optimizer_progress.py) resets the adjustment vector to a
    small, fixed, nonzero constant and confirms optimizing against those
    same matched targets meaningfully reduces the aggregate loss from that
    nonzero starting point toward the loss-correctness phase's own
    near-minimal value. known_answer_result.py decides both phases'
    pass/fail outcome and assembles the combined result.

    Args:
        sentences: every calibration sentence to validate against.
        backend: the KokoroBackend used for synthesis.
        feature_extractor: the SpeechFeatureExtractor for pooled statistics.
        base_voice: the (N, 1, 256) base voice-pack tensor.
        language_code: the language code to phonemize with.
        target_sample_rate: the speech-feature model's own expected rate.
        hyperparameters: supplies the loudness target and the
        optimizer-progress phase's own learning rate, step cap, evaluation
        interval, plateau settings, gradient clip norm, and delta norm-cap
        ratio.
        phonemize: converts a sentence and language code to a phoneme
        string; defaults to the real, installed-package-backed
        phonemize_sentence.

    Returns:
        A KnownAnswerCheckResult capturing both phases' pass/fail outcome
        and numeric traces for diagnostics.
    """
    seed_lookup = position_seed_lookup(sentences)
    target_lkfs = hyperparameters.loudness_target_lkfs
    targets = build_known_answer_targets(
        sentences, backend, feature_extractor, base_voice, language_code,
        target_sample_rate, target_lkfs, seed_lookup, phonemize,
    )
    aggregate = evaluate_loss_correctness(
        sentences, targets, backend, feature_extractor, base_voice, language_code,
        target_sample_rate, target_lkfs, seed_lookup, phonemize,
    )
    initial_loss, final_loss = evaluate_optimizer_progress(
        sentences, targets, backend, feature_extractor, base_voice, language_code,
        target_sample_rate, seed_lookup, hyperparameters, phonemize,
    )
    return build_known_answer_result(aggregate, initial_loss, final_loss)
