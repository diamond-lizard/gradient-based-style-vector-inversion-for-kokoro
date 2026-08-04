"""Unit tests for the differentiable resampling function."""

import torch

from style_vector_inversion.differentiable_resample import differentiable_resample


def test_output_sample_count_matches_target_rate() -> None:
    """Resampling should produce a sample count matching the target rate."""
    orig_rate = 8000
    target_rate = 16000
    waveform = torch.randn(orig_rate * 2)
    resampled = differentiable_resample(waveform, orig_rate, target_rate)
    assert abs(resampled.shape[0] - target_rate * 2) < target_rate * 0.05


def test_backward_pass_populates_finite_gradient() -> None:
    """A backward pass through the result should populate a finite input gradient."""
    waveform = torch.randn(8000, requires_grad=True)
    resampled = differentiable_resample(waveform, 8000, 16000)
    resampled.sum().backward()  # type: ignore[no-untyped-call]  # torch's own stub omits this
    assert waveform.grad is not None
    assert torch.isfinite(waveform.grad).all()
