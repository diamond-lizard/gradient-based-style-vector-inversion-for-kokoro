"""The forward-pass audio-comparison check behind forward-pass parity
validation, kept in its own file separate from gradient_check.py so
neither file needs its documentation shortened to satisfy this project's
own file-length limit.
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

    The differentiable path is deliberately run here inside torch.no_grad(),
    matching the real path's own internal, unconditional no-gradient mode:
    PyTorch's own CPU kernel selection for at least one LSTM-based
    sub-computation in this architecture depends on whether gradient
    tracking is ambiently enabled, entirely independent of whether any
    tensor involved actually requires gradient, so comparing the two paths
    in mismatched modes measures that kernel-selection difference rather
    than measuring whether this reimplementation's own logic is correct.
    Comparing them in matched no-gradient mode instead isolates exactly
    the thing this check exists to catch: a genuine defect in this
    reimplementation's own logic, which is expected to produce a
    dramatically larger and more structurally distinctive deviation than
    that specific, narrow, single-mechanism kernel-selection effect. This
    intentionally does not, and is not meant to, establish that the
    style vector's actual gradient-enabled use during real optimization
    is bit-identical to this comparison; whether gradient tracking itself
    works correctly is instead the separate, independent concern
    gradient_check.py exists to cover.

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
    with torch.no_grad():
        torch.manual_seed(seed)
        diff_audio = backend.synthesize_differentiable(input_ids, style, speed)
    if real_audio.shape != diff_audio.shape:
        return False, float("inf")
    # The installed package's own real synthesis call unconditionally moves
    # its output to the CPU internally, regardless of which device the
    # model itself runs on, while the differentiable reimplementation
    # above correctly keeps its own output on whichever device its inputs
    # already share. On any run using a non-CPU compute device, comparing
    # the two directly would otherwise fail with a device-mismatch error
    # before ever reaching the comparison this check exists to perform.
    diff_audio = diff_audio.to(device=real_audio.device)
    max_abs_difference = (real_audio - diff_audio).detach().abs().max().item()
    passed = bool(torch.allclose(real_audio, diff_audio, atol=atol, rtol=rtol))
    return passed, max_abs_difference
