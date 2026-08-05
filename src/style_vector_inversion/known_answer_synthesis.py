"""The single per-sentence synthesize-resample-normalize-extract-pool
sequence shared by every part of the synthetic known-answer validation,
kept in its own file separate from known_answer_targets.py so neither file
needs its documentation shortened to satisfy this project's own
file-length limit.
"""

from collections.abc import Callable

import torch
from torch import Tensor

from style_vector_inversion.audio_io import normalize_loudness, to_mono
from style_vector_inversion.delta import compute_style_vector
from style_vector_inversion.differentiable_resample import differentiable_resample
from style_vector_inversion.interfaces import KokoroBackend, SpeechFeatureExtractor
from style_vector_inversion.loss import pool_hidden_states
from style_vector_inversion.phonemize import phonemize_sentence
from style_vector_inversion.sentence_loss import KOKORO_NATIVE_SAMPLE_RATE_HZ


def synthesize_and_pool_matched(
    sentence: str,
    backend: KokoroBackend,
    base_voice: Tensor,
    delta: Tensor,
    feature_extractor: SpeechFeatureExtractor,
    language_code: str,
    target_sample_rate: int,
    target_lkfs: float,
    seed: int,
    phonemize: Callable[[str, str], str] = phonemize_sentence,
    speed: float = 1.0,
) -> tuple[Tensor, Tensor]:
    """Synthesize one calibration sentence and pool its hidden statistics.

    Fixes seed immediately before synthesis, builds this sentence's style
    vector from the base-voice row its own phoneme string's character
    length selects (delta.py's compute_style_vector), runs the
    differentiable forward pass, applies the same resampling,
    mono-conversion, and loudness-normalization used on reference audio
    (all from Phase 0600), and extracts and pools its hidden states -- the
    same sequence sentence_loss.py's compute_sentence_loss uses up to its
    own final loss computation. Does not itself disable gradient tracking;
    every caller in this project needs this run without gradient tracking
    and must wrap its own call in torch.no_grad() itself.

    Args:
        sentence: the calibration sentence to synthesize.
        backend: the KokoroBackend to phonemize-to-ids and synthesize with.
        base_voice: the (N, 1, 256) base voice-pack tensor.
        delta: the (1, 256) adjustment vector to add to the selected row.
        feature_extractor: the SpeechFeatureExtractor for pooled statistics.
        language_code: the language code to phonemize sentence with.
        target_sample_rate: the speech-feature model's own expected rate.
        target_lkfs: the target loudness level, in LKFS.
        seed: the random seed fixed immediately before synthesis.
        phonemize: converts a sentence and language code to a phoneme
        string; defaults to the real, installed-package-backed
        phonemize_sentence.
        speed: a speaking-rate multiplier.

    Returns:
        This sentence's own pooled (mean, std) hidden statistics.
    """
    phonemes = phonemize(sentence, language_code)
    input_ids = backend.phonemes_to_ids(phonemes)
    style = compute_style_vector(base_voice, len(phonemes), delta)
    torch.manual_seed(seed)
    audio = backend.synthesize_differentiable(input_ids, style, speed)
    processed = differentiable_resample(audio, KOKORO_NATIVE_SAMPLE_RATE_HZ, target_sample_rate)
    processed = normalize_loudness(to_mono(processed), target_sample_rate, target_lkfs)
    hidden_states = feature_extractor.extract_hidden_states(processed, target_sample_rate)
    return pool_hidden_states(hidden_states)
