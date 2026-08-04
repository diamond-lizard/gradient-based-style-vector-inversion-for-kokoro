"""Unit tests for differentiable_forward.py using a minimal fake model."""

import torch

from style_vector_inversion.differentiable_forward import differentiable_forward
from tests.fakes_differentiable_forward import FakeModel


def test_differentiable_forward_shape_and_gradient() -> None:
    """The function should run, return the expected shape, and pass gradient."""
    torch.manual_seed(0)
    model = FakeModel()
    input_ids = torch.tensor([[1, 2, 3, 4, 5]])
    style = torch.randn(1, 256, requires_grad=True)
    audio = differentiable_forward(model, input_ids, style, speed=1.0)
    assert audio.shape == (5,)
    assert torch.isfinite(audio).all()
    audio.sum().backward()  # type: ignore[no-untyped-call]  # torch's own stub omits this
    assert style.grad is not None
    assert torch.isfinite(style.grad).all()
