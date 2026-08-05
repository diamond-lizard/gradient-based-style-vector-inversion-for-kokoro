"""Unit tests for parity_checks.py's two independent, low-level checks."""

import torch

from style_vector_inversion.parity_checks import run_gradient_check, run_parity_check
from tests.fakes_parity_checks import FakeParityBackend, parity_check_ids, parity_check_style


def test_parity_check_passes_when_outputs_match_within_tolerance() -> None:
    """Identical real and differentiable outputs should pass, with zero diff."""
    passed, max_abs_difference = run_parity_check(
        FakeParityBackend(), "ab", parity_check_ids(), parity_check_style(), 1.0, 0, 1e-4, 1e-3
    )
    assert passed
    assert max_abs_difference == 0.0


def test_parity_check_fails_and_reports_max_difference_when_mismatched() -> None:
    """A deliberately shifted real output should fail, reporting that shift."""
    backend = FakeParityBackend(real_offset=10.0)
    passed, max_abs_difference = run_parity_check(
        backend, "ab", parity_check_ids(), parity_check_style(), 1.0, 0, 1e-4, 1e-3
    )
    assert not passed
    assert max_abs_difference == 10.0


def test_parity_check_fails_with_infinite_difference_on_shape_mismatch() -> None:
    """Mismatched shapes should fail without raising, reporting infinity."""
    backend = FakeParityBackend(real_shape=(3,))
    passed, max_abs_difference = run_parity_check(
        backend, "ab", parity_check_ids(), parity_check_style(), 1.0, 0, 1e-4, 1e-3
    )
    assert not passed
    assert max_abs_difference == float("inf")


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
