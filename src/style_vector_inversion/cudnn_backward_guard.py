"""A narrow, conditional guard against a CUDA recurrent-kernel backward crash.

The accelerated CUDA kernel a recurrent layer's forward call may dispatch
to does not support a later backward pass while its owning module stays
permanently in evaluation mode, which every pretrained module in this
project always does. This guard disables that acceleration only for the
duration of one wrapped call, and only when a backward pass through it
could actually be attempted, leaving every other call's own kernel
selection, including this same function's own callers when gradient
tracking happens to be off, completely undisturbed.
"""

from contextlib import AbstractContextManager, nullcontext
from typing import cast

import torch


def cudnn_disabled_for_backward(requires_grad: bool) -> AbstractContextManager[None]:
    """Return a context manager disabling cuDNN only when actually needed.

    Disabling cuDNN unconditionally would change kernel selection even for
    calls made without gradient tracking, which a separate,
    already-established comparison elsewhere in this project depends on
    staying undisturbed, so this only activates when a backward pass
    could actually be attempted through the wrapped call.

    Args:
        requires_grad: whether the tensor driving the wrapped call
        currently requires gradient tracking.

    Returns:
        A context manager: cuDNN-disabling when both gradient tracking is
        globally enabled and requires_grad is true, a no-op otherwise.
    """
    if torch.is_grad_enabled() and requires_grad:
        return cast(
            AbstractContextManager[None], torch.backends.cudnn.flags(enabled=False)
        )
    return nullcontext()
