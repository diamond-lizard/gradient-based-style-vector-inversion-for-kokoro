"""A differentiable resampling function for the synthesized-audio side."""

from typing import cast

import torchaudio
from torch import Tensor


def differentiable_resample(
    waveform: Tensor, orig_sample_rate: int, target_sample_rate: int
) -> Tensor:
    """Resample synthesized audio, preserving its autograd graph end-to-end.

    Built entirely from ordinary differentiable tensor operations. Never
    disable gradient tracking around this call, never convert its input to
    a non-tensor array format, and never round-trip it through a file:
    each of those would silently sever the gradient path from the
    resampled result back to the adjustment vector.

    Args:
        waveform: a 1-D synthesized audio waveform tensor, still attached
        to its own autograd graph.
        orig_sample_rate: the waveform's own native sample rate, in Hz.
        target_sample_rate: the sample rate to resample to.

    Returns:
        The resampled waveform tensor, still attached to the same autograd
        graph as the input.
    """
    resampled = torchaudio.functional.resample(waveform, orig_sample_rate, target_sample_rate)
    return cast(Tensor, resampled)
