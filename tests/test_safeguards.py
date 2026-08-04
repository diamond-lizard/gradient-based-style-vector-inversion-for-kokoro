"""Unit tests for safeguards.py's finite-value check and ordered checklist."""

import pytest
import torch

from style_vector_inversion.safeguards import (
    NonFiniteValueError,
    assert_finite,
    enforce_ordered_safeguards,
)


def test_assert_finite_passes_on_finite_tensor() -> None:
    """A fully finite tensor should not raise."""
    assert_finite(torch.tensor([1.0, 2.0, -3.0]), "test quantity", step=3)


def test_assert_finite_raises_naming_quantity_and_step_on_nan() -> None:
    """A tensor containing NaN should raise, naming the quantity and step."""
    with pytest.raises(NonFiniteValueError, match="test quantity.*step 3"):
        assert_finite(torch.tensor([1.0, float("nan")]), "test quantity", step=3)


def test_assert_finite_raises_naming_quantity_and_step_on_infinite() -> None:
    """A tensor containing an infinite value should also raise, naming both."""
    with pytest.raises(NonFiniteValueError, match="another quantity.*step 7"):
        assert_finite(torch.tensor([float("inf")]), "another quantity", step=7)


def _fresh_delta_and_optimizer(lr: float = 0.1) -> tuple[torch.Tensor, torch.optim.Optimizer]:
    """Build a minimal, real (1, 2) delta and SGD optimizer pair for testing."""
    delta = torch.zeros(1, 2, requires_grad=True)
    optimizer = torch.optim.SGD([delta], lr=lr)
    return delta, optimizer


def test_aborts_on_non_finite_audio_before_backward_runs() -> None:
    """A non-finite audio tensor should abort before any backward pass runs."""
    delta, optimizer = _fresh_delta_and_optimizer()
    audio = torch.tensor([float("nan")])
    loss = (delta**2).sum()

    with pytest.raises(NonFiniteValueError, match="audio"):
        enforce_ordered_safeguards(
            audio, loss, optimizer, delta, torch.tensor(10.0), 1.0, 1.0, step=1
        )
    assert delta.grad is None


def test_aborts_on_non_finite_loss_before_gradient_check() -> None:
    """A non-finite loss should abort even though delta's own gradient is finite."""
    delta, optimizer = _fresh_delta_and_optimizer()
    audio = torch.tensor([1.0, 2.0])
    loss = delta.sum() + float("inf")

    with pytest.raises(NonFiniteValueError, match="loss"):
        enforce_ordered_safeguards(
            audio, loss, optimizer, delta, torch.tensor(10.0), 1.0, 1.0, step=2
        )
    assert torch.equal(delta, torch.zeros(1, 2))  # optimizer.step() never ran


def test_aborts_on_non_finite_gradient_before_optimizer_step() -> None:
    """A non-finite gradient should abort before the optimizer step runs."""
    delta, optimizer = _fresh_delta_and_optimizer()
    audio = torch.tensor([1.0, 2.0])
    loss = torch.sqrt(delta).sum()  # loss == 0 (finite); its grad at 0 is +inf

    with pytest.raises(NonFiniteValueError, match="gradient"):
        enforce_ordered_safeguards(
            audio, loss, optimizer, delta, torch.tensor(10.0), 1.0, 1.0, step=3
        )
    assert torch.equal(delta, torch.zeros(1, 2))  # optimizer.step() never ran


def test_aborts_on_non_finite_delta_after_optimizer_step() -> None:
    """An optimizer step that overflows delta to non-finite should abort."""
    # Large enough that doubling it (this loss's gradient has a constant
    # magnitude of 2.0) pushes delta's updated value past float32's own
    # maximum representable magnitude, overflowing it to infinity -- yet
    # still comfortably under that same maximum itself, so the optimizer's
    # internal conversion of the learning rate to float32 does not raise
    # before the update ever runs.
    lr = torch.finfo(torch.float32).max * 0.6
    delta, optimizer = _fresh_delta_and_optimizer(lr=lr)
    audio = torch.tensor([1.0, 2.0])
    loss = (delta - 1.0).pow(2).sum()  # finite loss, finite nonzero gradient

    with pytest.raises(NonFiniteValueError, match="delta"):
        enforce_ordered_safeguards(
            # A gradient-clip norm far above this loss's own actual gradient
            # norm (2 * sqrt(2)) keeps clipping a no-op here, so the huge
            # learning rate above reaches the optimizer step undiminished
            # instead of being scaled down to a magnitude too small to
            # overflow anything.
            audio, loss, optimizer, delta, torch.tensor(10.0), 1_000_000.0, 1.0, step=4
        )
