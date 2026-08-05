"""Unit tests for validation_parity.py's shared validation function."""

from style_vector_inversion.validation_parity import validate_forward_pass_parity
from tests.fakes_parity_checks import FakeParityBackend, parity_check_style


def test_reports_overall_success_when_both_checks_pass() -> None:
    """Matching outputs and a real gradient path should pass everything."""
    result = validate_forward_pass_parity(
        FakeParityBackend(), "ab", parity_check_style(), seed=0, atol=1e-4, rtol=1e-3
    )
    assert result.parity_passed
    assert result.max_abs_difference == 0.0
    assert result.gradient_passed
    assert result.gradient_diagnostic == "gradient populated and finite"
    assert result.passed


def test_reports_parity_failure_with_diagnostic_difference_on_mismatch() -> None:
    """A deliberately shifted real output should fail parity specifically."""
    backend = FakeParityBackend(real_offset=10.0)
    result = validate_forward_pass_parity(
        backend, "ab", parity_check_style(), seed=0, atol=1e-4, rtol=1e-3
    )
    assert not result.parity_passed
    assert result.max_abs_difference == 10.0
    assert result.gradient_passed  # the gradient check is independent of parity
    assert not result.passed
