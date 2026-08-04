"""Unit tests for alignment.py."""

import torch

from style_vector_inversion.alignment import build_alignment_matrix


def test_matrix_shape_matches_phonemes_and_total_frames() -> None:
    """The matrix shape should be (1, num_phonemes, sum(durations))."""
    durations = torch.tensor([2, 3, 1])
    matrix = build_alignment_matrix(durations)
    assert matrix.shape == (1, 3, 6)


def test_each_column_has_exactly_one_nonzero_entry_in_owning_row() -> None:
    """Each audio frame (column) should belong to exactly one phoneme (row)."""
    durations = torch.tensor([2, 3, 1])
    matrix = build_alignment_matrix(durations).squeeze(0)
    expected = torch.tensor(
        [[1, 1, 0, 0, 0, 0], [0, 0, 1, 1, 1, 0], [0, 0, 0, 0, 0, 1]],
        dtype=matrix.dtype,
    )
    assert torch.equal(matrix, expected)
    assert torch.all(matrix.sum(dim=0) == 1)
