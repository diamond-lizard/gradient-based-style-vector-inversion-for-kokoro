"""Unit tests for long-recording segmentation."""

import torch

from style_vector_inversion.audio_segmentation import segment_long_recording


def test_splits_into_expected_chunk_count_and_lengths() -> None:
    """A recording divisible into chunks with an adequate remainder should split evenly."""
    waveform = torch.arange(250.0)
    chunks = segment_long_recording(
        waveform, sample_rate=100, max_duration=1.0, min_trailing_duration=0.3
    )
    assert [c.shape[0] for c in chunks] == [100, 100, 50]


def test_merges_undersized_final_chunk_into_preceding_one() -> None:
    """A remainder shorter than the minimum should merge into the prior chunk."""
    waveform = torch.arange(220.0)
    chunks = segment_long_recording(
        waveform, sample_rate=100, max_duration=1.0, min_trailing_duration=0.3
    )
    assert [c.shape[0] for c in chunks] == [100, 120]


def test_short_recording_is_returned_as_a_single_chunk() -> None:
    """A recording at or under the threshold should not be split at all."""
    waveform = torch.arange(80.0)
    chunks = segment_long_recording(
        waveform, sample_rate=100, max_duration=1.0, min_trailing_duration=0.3
    )
    assert len(chunks) == 1
    assert chunks[0].shape[0] == 80
