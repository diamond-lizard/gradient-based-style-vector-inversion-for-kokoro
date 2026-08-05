"""Running the mandatory forward-pass parity and finite-gradient
validation before any real optimization step is trusted, kept in its own
file separate from orchestrator.py so neither file needs its
documentation shortened to satisfy this project's own file-length limit.
"""

from collections.abc import Callable

from torch import Tensor

from style_vector_inversion.hyperparameters import Hyperparameters
from style_vector_inversion.interfaces import KokoroBackend
from style_vector_inversion.phonemize import phonemize_sentence
from style_vector_inversion.validation_parity import validate_forward_pass_parity


def run_startup_check(
    backend: KokoroBackend,
    first_sentence: str,
    base_voice: Tensor,
    language_code: str,
    hyperparameters: Hyperparameters,
    phonemize: Callable[[str, str], str] = phonemize_sentence,
) -> None:
    """Validate this run's own backend before trusting any optimization step.

    Always runs, for every run, against this run's own specific base
    voice and first calibration sentence; it cannot be bypassed, since a
    check that passed for a different base voice, a different
    calibration sentence's phoneme length, or an earlier invocation in a
    since-changed environment does not establish parity for this run's
    own specific inputs.

    Args:
        backend: the KokoroBackend to validate.
        first_sentence: the first loaded calibration sentence.
        base_voice: the (N, 1, 256) loaded base-voice tensor.
        language_code: the language code to phonemize first_sentence with.
        hyperparameters: supplies the dedicated parity-check seed and
        numerical tolerances.
        phonemize: converts a sentence and language code to a phoneme
        string; defaults to the real, installed-package-backed
        phonemize_sentence.

    Raises:
        RuntimeError: if the parity or finite-gradient check fails.
    """
    phonemes = phonemize(first_sentence, language_code)
    style = base_voice[len(phonemes) - 1]
    result = validate_forward_pass_parity(
        backend, phonemes, style, hyperparameters.parity_check_seed,
        hyperparameters.parity_check_atol, hyperparameters.parity_check_rtol,
    )
    if not result.passed:
        raise RuntimeError(
            "forward-pass parity validation failed: "
            f"parity_passed={result.parity_passed} "
            f"(max abs difference {result.max_abs_difference}), "
            f"gradient_passed={result.gradient_passed} ({result.gradient_diagnostic})"
        )
