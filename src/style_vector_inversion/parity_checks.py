"""The two independent, low-level checks behind forward-pass parity
validation, kept separate from validation_parity.py so neither file needs
its documentation shortened to satisfy this project's own file-length
limit.
"""

import torch
from torch import Tensor

from style_vector_inversion.interfaces import KokoroBackend


def run_parity_check(
    backend: KokoroBackend,
    phonemes: str,
    input_ids: Tensor,
    style: Tensor,
    speed: float,
    seed: int,
    atol: float,
    rtol: float,
) -> tuple[bool, float]:
    """Compare real and differentiable synthesis for the same matched seed.

    Args:
        backend: the KokoroBackend to check.
        phonemes: a sample phoneme string, for the real synthesis path.
        input_ids: that same phoneme string's own id tensor, for the
        differentiable path.
        style: a (1, 256) style vector to synthesize with.
        speed: a speaking-rate multiplier.
        seed: the random seed fixed identically before each call.
        atol: the absolute tolerance for the comparison.
        rtol: the relative tolerance for the comparison.

    Returns:
        A (passed, max_abs_difference) tuple; max_abs_difference is
        infinity if the two outputs' shapes did not even match.
    """
    torch.manual_seed(seed)
    real_audio = backend.synthesize(phonemes, style, speed)
    torch.manual_seed(seed)
    diff_audio = backend.synthesize_differentiable(input_ids, style, speed)
    if real_audio.shape != diff_audio.shape:
        return False, float("inf")
    max_abs_difference = (real_audio - diff_audio).detach().abs().max().item()
    passed = bool(torch.allclose(real_audio, diff_audio, atol=atol, rtol=rtol))
    return passed, max_abs_difference


def run_gradient_check(
    backend: KokoroBackend, input_ids: Tensor, style: Tensor, speed: float, seed: int
) -> tuple[bool, str]:
    """Confirm a backward pass populates a finite gradient on style.

    Runs the differentiable path once, with gradient tracking freshly
    enabled on a detached copy of style (never mutating the caller's own
    tensor), computes a simple, non-degenerate loss from its result, and
    backpropagates.

    Args:
        backend: the KokoroBackend to check.
        input_ids: a phoneme-id tensor to synthesize from.
        style: a (1, 256) style vector; never itself mutated.
        speed: a speaking-rate multiplier.
        seed: the random seed fixed immediately before synthesis.

    Returns:
        A (passed, diagnostic) tuple; diagnostic names the specific
        problem when passed is False, or otherwise confirms success.
    """
    grad_style = style.detach().clone().requires_grad_(True)
    torch.manual_seed(seed)
    audio = backend.synthesize_differentiable(input_ids, grad_style, speed)
    if not audio.requires_grad:
        # A tensor with no dependency whatsoever on grad_style has no
        # grad_fn at all; backward() would raise outright rather than
        # simply leaving grad_style.grad unset, so this must be checked
        # before ever calling it.
        return False, "no gradient reached the style vector"
    loss = audio.pow(2).sum()
    loss.backward()  # type: ignore[no-untyped-call]  # torch's own stub omits annotations here
    if grad_style.grad is None:
        return False, "no gradient reached the style vector"
    if not bool(grad_style.grad.isfinite().all()):
        return False, "the style vector's gradient contains non-finite values"
    return True, "gradient populated and finite"
