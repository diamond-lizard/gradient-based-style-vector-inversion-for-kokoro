"""The trainable style-vector adjustment, its per-step use, and its norm cap."""

from typing import cast

import torch
from torch import Tensor


def create_delta(device: str) -> Tensor:
    """Create the trainable style-vector adjustment, zero-initialized.

    This is the single, length-invariant vector optimized against every
    calibration sentence's own base-voice row, added identically to every
    row rather than learned independently per row, so it generalizes as
    one portable adjustment; no weight of any pretrained module is ever
    updated.

    Args:
        device: the compute device this run is resolved to.

    Returns:
        A (1, 256) all-zero tensor with gradient tracking enabled.
    """
    return torch.zeros(1, 256, device=device, requires_grad=True)


def compute_style_vector(base_voice: Tensor, phoneme_length: int, delta: Tensor) -> Tensor:
    """Compute one optimization step's style vector.

    Selects the base-voice row using the installed Kokoro package's own
    confirmed row-selection convention: the row at index phoneme_length -
    1, where phoneme_length is a phoneme string's own character length --
    never its phoneme count, token count, or any id-tensor length.

    Args:
        base_voice: the (N, 1, 256) base voice-pack tensor.
        phoneme_length: this step's calibration sentence's own phoneme
        string character length.
        delta: the (1, 256) current adjustment vector.

    Returns:
        The (1, 256) style vector: the selected base-voice row plus delta.
    """
    return base_voice[phoneme_length - 1] + delta


def typical_row_norm(base_voice: Tensor) -> Tensor:
    """Compute the base voice's typical per-row vector norm.

    Uses the median across all rows' own L2 norms, rather than the mean,
    for robustness to any outlier rows.

    Args:
        base_voice: the (N, 1, 256) base voice-pack tensor.

    Returns:
        A scalar tensor: the median L2 norm across all N rows.
    """
    row_norms = base_voice.flatten(start_dim=1).norm(dim=1)
    return cast(Tensor, row_norms.median())


def project_delta(delta: Tensor, typical_norm: Tensor, ratio: float) -> Tensor:
    """Project the adjustment vector back inside its hard norm cap, if exceeded.

    The cap radius is the base voice's typical per-row norm (see
    typical_row_norm above) multiplied by a configurable ratio. Delta is
    rescaled, in place, to have exactly that radius as its own norm
    whenever its norm exceeds it; otherwise it is left unchanged. Modifies
    delta in place (under no_grad, since delta is an optimized leaf
    tensor) so the same tensor object the optimizer already tracks stays
    the one actually used going forward.

    Args:
        delta: the (1, 256) adjustment vector to project, modified in
        place if its norm exceeds the cap.
        typical_norm: the base voice's typical per-row norm (a scalar
        tensor), as computed by typical_row_norm above.
        ratio: the configurable norm-cap ratio (Hyperparameters'
        delta_norm_cap_ratio).

    Returns:
        The same delta tensor, projected in place if its norm exceeded
        the cap.
    """
    cap = typical_norm * ratio
    current_norm = delta.norm()
    if current_norm > cap:
        with torch.no_grad():
            delta.mul_(cap / current_norm)
    return delta
