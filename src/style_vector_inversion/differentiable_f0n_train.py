"""The prosody predictor's own pitch/energy prediction step, reimplemented.

Isolates only this step's own internal recurrent call inside a
conditionally cuDNN-disabled context (see cudnn_backward_guard.py), so
the convolutional blocks surrounding it keep full cuDNN acceleration on
every optimization step. Every other step here is an unmodified, direct
call into the installed package's own already-public submodules (the
predictor's own pitch and energy block lists and their projections);
this never reimplements any of their own internal logic, only the
orchestration already present in the installed package's own equivalent
method.
"""

from typing import cast

from kokoro import KModel
from torch import Tensor

from style_vector_inversion.cudnn_backward_guard import cudnn_disabled_for_backward


def differentiable_f0n_train(
    model: KModel, x: Tensor, s: Tensor
) -> tuple[Tensor, Tensor]:
    """Predict pitch and energy from aligned prosody features, gradient intact.

    Args:
        model: an already-loaded KModel instance.
        x: the aligned prosody features to predict pitch and energy from.
        s: the style vector's own second half.

    Returns:
        The predicted pitch and energy tensors, gradient intact.
    """
    x = x.transpose(-1, -2)
    with cudnn_disabled_for_backward(s.requires_grad):
        x, _ = model.predictor.shared(x)
    f0 = x.transpose(-1, -2)
    for block in model.predictor.F0:
        f0 = block(f0, s)
    f0 = model.predictor.F0_proj(f0)
    n = x.transpose(-1, -2)
    for block in model.predictor.N:
        n = block(n, s)
    n = model.predictor.N_proj(n)
    return cast(Tensor, f0.squeeze(1)), cast(Tensor, n.squeeze(1))
