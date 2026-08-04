"""Phoneme-to-audio-frame alignment-matrix construction."""

import torch
from torch import Tensor


def build_alignment_matrix(durations: Tensor) -> Tensor:
    """Build a phoneme-to-audio-frame alignment matrix from per-phoneme durations.

    This construction step is not itself differentiable: it depends only on
    integer-valued durations, never on any tensor requiring gradient. It
    does not, however, block gradient from flowing through the matrix
    multiplication that later consumes its result, since that
    multiplication is an ordinary differentiable tensor operation once this
    matrix exists as a plain, non-gradient-requiring constant.

    Args:
        durations: a 1-D tensor of per-phoneme frame counts, one entry
        per phoneme, in phoneme order.

    Returns:
        A (1, num_phonemes, num_frames) tensor where each column has
        exactly one nonzero entry, in the row of the phoneme that produced
        that audio frame.
    """
    num_phonemes = durations.shape[0]
    indices = torch.repeat_interleave(
        torch.arange(num_phonemes, device=durations.device), durations
    )
    matrix = torch.zeros((num_phonemes, indices.shape[0]), device=durations.device)
    matrix[indices, torch.arange(indices.shape[0], device=durations.device)] = 1
    return matrix.unsqueeze(0)
