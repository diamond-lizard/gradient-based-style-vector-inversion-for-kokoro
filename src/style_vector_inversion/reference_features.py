"""Extracting and concatenating hidden states from one or more reference files."""

import torch
from torch import Tensor

from style_vector_inversion.audio_io import load_reference_audio
from style_vector_inversion.audio_segmentation import segment_long_recording
from style_vector_inversion.interfaces import SpeechFeatureExtractor


def _extract_chunk_sequences(
    chunks: list[Tensor], feature_extractor: SpeechFeatureExtractor, sample_rate: int
) -> list[Tensor]:
    """Run every chunk through the feature extractor, with no gradient needed."""
    with torch.no_grad():
        return [feature_extractor.extract_hidden_states(c, sample_rate) for c in chunks]


def extract_reference_hidden_states(
    paths: list[str],
    feature_extractor: SpeechFeatureExtractor,
    target_sample_rate: int,
    target_lkfs: float,
    max_chunk_duration: float,
    min_trailing_chunk_duration: float,
) -> Tensor:
    """Process one or more reference-audio files through the feature extractor.

    Loads and normalizes each file, splits any file exceeding the duration
    threshold into chunks, and runs every file or chunk separately through
    the feature extractor, concatenating the resulting hidden-state
    sequences afterward. Never concatenates raw audio across files or
    chunks beforehand, since one file's own recording conditions and
    content should never bleed into another's. No gradient is ever needed
    here, since this processes only reference audio.

    Args:
        paths: one or more reference-audio file paths.
        feature_extractor: the speech feature extractor to run each piece
        through.
        target_sample_rate: the sample rate to resample each file to.
        target_lkfs: the target loudness level, in LKFS.
        max_chunk_duration: the maximum chunk duration, in seconds.
        min_trailing_chunk_duration: the minimum duration a final chunk may
        have on its own before being merged into the preceding chunk, in
        seconds.

    Returns:
        The concatenated hidden-state sequence across every file and chunk.
    """
    sequences = []
    for path in paths:
        waveform = load_reference_audio(path, target_sample_rate, target_lkfs)
        chunks = segment_long_recording(
            waveform, target_sample_rate, max_chunk_duration, min_trailing_chunk_duration
        )
        sequences += _extract_chunk_sequences(chunks, feature_extractor, target_sample_rate)
    return torch.cat(sequences, dim=1)
