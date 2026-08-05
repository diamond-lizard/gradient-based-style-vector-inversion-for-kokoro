"""Unit tests for gradient_check.py's finite-gradient check."""

import torch

from style_vector_inversion.gradient_check import run_gradient_check
from tests.fakes_parity_checks import FakeParityBackend, parity_check_ids, parity_check_style


def test_gradient_check_passes_when_gradient_is_finite_and_nonzero() -> None:
    """A style-dependent differentiable output should populate a finite grad."""
    passed, diagnostic = run_gradient_check(
        FakeParityBackend(), parity_check_ids(), parity_check_style(), 1.0, 0
    )
    assert passed
    assert diagnostic == "gradient populated and finite"


def test_gradient_check_fails_when_output_does_not_depend_on_style() -> None:
    """An output detached from style should leave no gradient at all."""
    backend = FakeParityBackend(differentiable=lambda style: torch.ones(8))
    passed, diagnostic = run_gradient_check(
        backend, parity_check_ids(), parity_check_style(), 1.0, 0
    )
    assert not passed
    assert diagnostic == "no gradient reached the style vector"


def test_gradient_check_fails_when_gradient_is_non_finite() -> None:
    """A non-finite gradient should be reported, not silently accepted."""
    backend = FakeParityBackend(
        differentiable=lambda style: (style.mean() * float("inf")).expand(8)
    )
    passed, diagnostic = run_gradient_check(
        backend, parity_check_ids(), parity_check_style(), 1.0, 0
    )
    assert not passed
    assert diagnostic == "the style vector's gradient contains non-finite values"
