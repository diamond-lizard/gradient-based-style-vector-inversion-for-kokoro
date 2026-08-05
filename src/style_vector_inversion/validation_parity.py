"""Forward-pass parity and finite-gradient validation, shared by an
automatic startup check and an automated integration test.

Before any optimization against a given backend is trusted, two things
must hold for that backend's own differentiable reimplementation of
synthesis: its audio must match the installed package's own real,
non-differentiable synthesis path for the same matched-seed input, and a
backward pass through it must populate a finite, non-null gradient on the
style vector. Both checks are exercised here, together, so the automatic
startup check and the integration test that exercises the same logic
against the real model can never silently drift apart from each other.
"""

from dataclasses import dataclass

from torch import Tensor

from style_vector_inversion.gradient_check import run_gradient_check
from style_vector_inversion.interfaces import KokoroBackend
from style_vector_inversion.parity_checks import run_parity_check


@dataclass(frozen=True)
class ParityCheckResult:
    """Outcome of the forward-pass parity and finite-gradient validation.

    Attributes:
        parity_passed: whether real and differentiable synthesis matched
        within the supplied tolerances.
        max_abs_difference: the largest observed elementwise absolute
        difference between the two, or infinity if their shapes did not
        even match.
        gradient_passed: whether a backward pass through the
        differentiable path populated a finite, non-null gradient on the
        style vector.
        gradient_diagnostic: a short message explaining gradient_passed,
        naming the specific problem when it is False.
    """

    parity_passed: bool
    max_abs_difference: float
    gradient_passed: bool
    gradient_diagnostic: str

    @property
    def passed(self) -> bool:
        """Whether both the parity check and the gradient check passed."""
        return self.parity_passed and self.gradient_passed


def validate_forward_pass_parity(
    backend: KokoroBackend,
    phonemes: str,
    style: Tensor,
    seed: int,
    atol: float,
    rtol: float,
    speed: float = 1.0,
) -> ParityCheckResult:
    """Validate a backend's differentiable forward pass before trusting it.

    Runs two independent checks against the same backend, phoneme string,
    and style vector: first, that the differentiable reimplementation's
    audio matches the installed package's own real synthesis path within
    tolerance, for the same seed fixed immediately before each call;
    second, that a backward pass through the differentiable path
    populates a finite, non-null gradient on the style vector. Neither
    check's outcome ever raises; both are always reported back together.

    Args:
        backend: the KokoroBackend to validate.
        phonemes: a sample phoneme string.
        style: a (1, 256) style vector to synthesize with.
        seed: the random seed fixed identically before each synthesis
        call, so both paths draw from the same random state.
        atol: the absolute tolerance for the parity comparison.
        rtol: the relative tolerance for the parity comparison.
        speed: a speaking-rate multiplier.

    Returns:
        A ParityCheckResult capturing both checks' pass/fail outcome and
        diagnostic detail explaining any failure.
    """
    input_ids = backend.phonemes_to_ids(phonemes)
    parity_passed, max_abs_difference = run_parity_check(
        backend, phonemes, input_ids, style, speed, seed, atol, rtol
    )
    gradient_passed, gradient_diagnostic = run_gradient_check(
        backend, input_ids, style, speed, seed
    )
    return ParityCheckResult(
        parity_passed=parity_passed,
        max_abs_difference=max_abs_difference,
        gradient_passed=gradient_passed,
        gradient_diagnostic=gradient_diagnostic,
    )
