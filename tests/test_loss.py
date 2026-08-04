"""Unit tests for loss.py."""

import torch

from style_vector_inversion.loss import perceptual_loss, pool_hidden_states


def test_pool_hidden_states_computes_mean_and_std() -> None:
    """Pooling over the time axis should match a hand-computed mean and std."""
    hidden_states = torch.tensor([[[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]]])
    mean, std = pool_hidden_states(hidden_states)
    assert torch.allclose(mean, torch.tensor([2.0, 20.0]))
    assert torch.allclose(std, torch.tensor([1.0, 10.0]))


def test_pool_hidden_states_returns_hidden_dim_shaped_vectors() -> None:
    """Both outputs should be 1-D vectors matching the hidden dimensionality."""
    hidden_states = torch.randn(1, 5, 4)
    mean, std = pool_hidden_states(hidden_states)
    assert mean.shape == (4,)
    assert std.shape == (4,)


def test_perceptual_loss_matches_hand_computed_value() -> None:
    """The loss should equal the sum of the two squared L2 distances."""
    synthesized = (torch.tensor([1.0, 2.0]), torch.tensor([1.0, 1.0]))
    reference = (torch.tensor([4.0, 6.0]), torch.tensor([2.0, 3.0]))
    loss = perceptual_loss(synthesized, reference)
    assert torch.allclose(loss, torch.tensor(30.0))


def test_perceptual_loss_backward_populates_finite_gradient() -> None:
    """A backward pass through the loss should populate finite gradients."""
    synth_mean = torch.tensor([1.0, 2.0], requires_grad=True)
    synth_std = torch.tensor([1.0, 1.0], requires_grad=True)
    reference = (torch.tensor([4.0, 6.0]), torch.tensor([2.0, 3.0]))

    loss = perceptual_loss((synth_mean, synth_std), reference)
    loss.backward()  # type: ignore[no-untyped-call]  # torch's own stub omits annotations here

    assert synth_mean.grad is not None
    assert synth_std.grad is not None
    assert torch.isfinite(synth_mean.grad).all()
    assert torch.isfinite(synth_std.grad).all()
