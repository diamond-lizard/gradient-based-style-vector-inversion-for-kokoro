"""Unit tests for delta.py."""

import torch

from style_vector_inversion.delta import (
    compute_style_vector,
    create_delta,
    project_delta,
    typical_row_norm,
)


def test_create_delta_is_zero_initialized_with_grad_enabled() -> None:
    """The created adjustment vector should be all zeros with grad tracking on."""
    delta = create_delta(device="cpu")
    assert delta.shape == (1, 256)
    assert torch.equal(delta, torch.zeros(1, 256))
    assert delta.requires_grad


def test_compute_style_vector_sums_selected_row_and_delta() -> None:
    """The style vector should equal the selected base-voice row plus delta."""
    base_voice = torch.tensor([[[1.0, 2.0]], [[3.0, 4.0]], [[5.0, 6.0]]])
    delta = torch.tensor([[0.5, 0.5]])

    style = compute_style_vector(base_voice, phoneme_length=2, delta=delta)

    assert torch.allclose(style, torch.tensor([[3.5, 4.5]]))


def test_typical_row_norm_computes_median_row_norm() -> None:
    """The typical norm should be the median of each row's own L2 norm."""
    base_voice = torch.tensor(
        [[[3.0, 4.0]], [[0.0, 0.0]], [[6.0, 8.0]], [[1.0, 0.0]], [[0.0, 5.0]]]
    )
    assert torch.allclose(typical_row_norm(base_voice), torch.tensor(5.0))


def test_project_delta_leaves_delta_unchanged_when_within_cap() -> None:
    """Delta within the cap radius should be left unchanged."""
    delta = torch.tensor([[3.0, 4.0]])  # norm 5
    typical_norm = torch.tensor(10.0)

    result = project_delta(delta, typical_norm, ratio=1.0)  # cap == 10

    assert torch.allclose(result, torch.tensor([[3.0, 4.0]]))


def test_project_delta_rescales_delta_when_cap_exceeded() -> None:
    """Delta exceeding the cap radius should be rescaled to exactly that radius."""
    delta = torch.tensor([[3.0, 4.0]])  # norm 5
    typical_norm = torch.tensor(2.0)

    result = project_delta(delta, typical_norm, ratio=1.0)  # cap == 2

    assert torch.allclose(result, torch.tensor([[1.2, 1.6]]))  # rescaled by 2/5
    assert torch.allclose(result.norm(), torch.tensor(2.0))
