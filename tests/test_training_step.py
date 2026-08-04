"""Unit tests for training_step.py's optimization_step."""

import torch

from style_vector_inversion.training_step import optimization_step
from tests.fakes_sentence_loss import FakeBackend, FakeFeatureExtractor, fake_phonemize


def test_optimization_step_updates_delta_and_populates_gradient() -> None:
    """A step should update delta's value, clip its gradient, and stay finite."""
    base_voice = torch.ones(100, 1, 256)
    delta = torch.zeros(1, 256, requires_grad=True)
    backend = FakeBackend()
    feature_extractor = FakeFeatureExtractor()
    optimizer = torch.optim.Adam([delta], lr=0.1)
    reference_stats = (torch.full((2,), 5.0), torch.full((2,), 2.0))
    sentence_cycle = iter(["hello"])
    typical_norm = torch.tensor(100.0)
    before = delta.detach().clone()

    loss = optimization_step(
        sentence_cycle,
        backend,
        base_voice,
        delta,
        feature_extractor,
        optimizer,
        "en-us",
        16000,
        -23.0,
        lambda _sentence: reference_stats,
        typical_norm,
        1.0,  # gradient_clip_norm
        1.0,  # norm_cap_ratio
        step=0,
        phonemize=fake_phonemize,
    )

    assert torch.isfinite(loss).all()
    assert delta.grad is not None
    assert torch.isfinite(delta.grad).all()
    assert delta.grad.norm() <= 1.0 + 1e-5  # gradient clipping took effect
    assert not torch.equal(delta.detach(), before)  # optimizer.step() took effect
