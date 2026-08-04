"""Per-sentence perceptual-loss computation, shared by the optimization step
(training_step.py) and reusable by any other caller needing the same
per-sentence loss value.

Kept separate from training_step.py because it is a self-contained
computation -- turning one calibration sentence into a loss value --
rather than an implementation detail of stepping the optimizer itself.
"""

from collections.abc import Callable

import torch
from torch import Tensor

from style_vector_inversion.audio_io import normalize_loudness, to_mono
from style_vector_inversion.delta import compute_style_vector
from style_vector_inversion.differentiable_resample import differentiable_resample
from style_vector_inversion.interfaces import KokoroBackend, SpeechFeatureExtractor
from style_vector_inversion.loss import perceptual_loss, pool_hidden_states
from style_vector_inversion.phonemize import phonemize_sentence

KOKORO_NATIVE_SAMPLE_RATE_HZ = 24000  # Kokoro's decoder always outputs this rate.


def compute_sentence_loss(
    sentence: str,
    backend: KokoroBackend,
    base_voice: Tensor,
    delta: Tensor,
    feature_extractor: SpeechFeatureExtractor,
    language_code: str,
    target_sample_rate: int,
    target_lkfs: float,
    reference_stats_lookup: Callable[[str], tuple[Tensor, Tensor]],
    seed_lookup: Callable[[str], int] | None = None,
    speed: float = 1.0,
    phonemize: Callable[[str, str], str] = phonemize_sentence,
) -> tuple[Tensor, Tensor]:
    """Compute the perceptual loss for one calibration sentence.

    Converts sentence to a phoneme string, builds this step's style
    vector from the base-voice row that phoneme string's own character
    length selects, plus delta; optionally fixes a matched random seed
    immediately before synthesis, for callers that need reproducible,
    seed-controlled synthesis (randomness is left untouched when no
    seed-lookup function is supplied); runs the differentiable forward
    pass; processes the result with the same mono-conversion and
    loudness-normalization applied to reference audio, so the loss never
    partly measures a processing mismatch instead of a genuine
    voice-identity difference; extracts and pools its hidden states; and
    compares those pooled statistics against whatever
    reference_stats_lookup returns for this sentence -- allowing either
    one fixed statistics set shared by every sentence, or a distinct
    statistics set per sentence, depending on what the caller supplies.

    Args:
        sentence: this step's calibration sentence.
        backend: the KokoroBackend to phonemize-to-ids and synthesize with.
        base_voice: the (N, 1, 256) base voice-pack tensor.
        delta: the current (1, 256) adjustment vector.
        feature_extractor: the SpeechFeatureExtractor for pooled statistics.
        language_code: the language code to phonemize sentence with.
        target_sample_rate: the speech-feature model's own expected rate.
        target_lkfs: the target loudness level, in LKFS.
        reference_stats_lookup: given sentence, returns the (mean, std)
        reference statistics to compare against.
        seed_lookup: given sentence, returns the random seed to fix
        immediately before synthesis; leave unset to not fix a seed.
        speed: a speaking-rate multiplier.
        phonemize: converts a sentence and language code to a phoneme
        string; defaults to the real, installed-package-backed
        phonemize_sentence. Callers that need to avoid its real,
        network-touching dependencies (such as tests) may substitute a
        fast, deterministic stand-in here instead.

    Returns:
        A (loss, audio) tuple: the scalar loss tensor, and the raw
        synthesized-audio tensor straight out of the differentiable
        forward pass, before any resampling or normalization -- the
        caller must check this for finiteness before trusting loss,
        since an unconstrained delta could otherwise push synthesis into
        extreme or non-finite audio.
    """
    phonemes = phonemize(sentence, language_code)
    input_ids = backend.phonemes_to_ids(phonemes)
    style = compute_style_vector(base_voice, len(phonemes), delta)
    if seed_lookup is not None:
        torch.manual_seed(seed_lookup(sentence))
    audio = backend.synthesize_differentiable(input_ids, style, speed)
    processed = differentiable_resample(audio, KOKORO_NATIVE_SAMPLE_RATE_HZ, target_sample_rate)
    processed = normalize_loudness(to_mono(processed), target_sample_rate, target_lkfs)
    hidden_states = feature_extractor.extract_hidden_states(processed, target_sample_rate)
    pooled = pool_hidden_states(hidden_states)
    loss = perceptual_loss(pooled, reference_stats_lookup(sentence))
    return loss, audio
