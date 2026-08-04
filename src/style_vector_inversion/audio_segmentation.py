"""Splitting a long reference recording into fixed-length chunks."""

import torch
from torch import Tensor


def segment_long_recording(
    waveform: Tensor, sample_rate: int, max_duration: float, min_trailing_duration: float
) -> list[Tensor]:
    """Split a recording exceeding a duration threshold into fixed-length chunks.

    Merges a final chunk shorter than the configured minimum duration into
    the chunk preceding it, rather than processing it on its own, so no
    chunk is left too short to yield a statistically meaningful standard
    deviation.

    Args:
        waveform: a 1-D mono waveform tensor.
        sample_rate: the waveform's sample rate, in Hz.
        max_duration: the maximum chunk duration, in seconds.
        min_trailing_duration: the minimum duration a final chunk may have
        on its own before being merged into the preceding chunk, in seconds.

    Returns:
        A list of 1-D waveform chunks, each at most max_duration seconds,
        none shorter than min_trailing_duration seconds unless the entire
        recording itself is shorter than that.
    """
    max_samples = int(max_duration * sample_rate)
    min_trailing_samples = int(min_trailing_duration * sample_rate)
    total_samples = waveform.shape[0]
    if total_samples <= max_samples:
        return [waveform]
    chunks = [waveform[i : i + max_samples] for i in range(0, total_samples, max_samples)]
    if len(chunks) > 1 and chunks[-1].shape[0] < min_trailing_samples:
        chunks = chunks[:-2] + [torch.cat([chunks[-2], chunks[-1]])]
    return chunks
