"""The finite-value check, gradient-clipping wrapper, and ordered safeguards checklist."""

import torch
from torch import Tensor
from torch.optim import Optimizer

from style_vector_inversion.delta import project_delta


class NonFiniteValueError(RuntimeError):
    """Raised when a quantity that must stay finite is found not to be."""


def assert_finite(tensor: Tensor, quantity_name: str, step: int) -> None:
    """Raise NonFiniteValueError unless every element of tensor is finite.

    Args:
        tensor: the tensor to check.
        quantity_name: a short name identifying which quantity this is,
        included in the raised error's message.
        step: the current optimization step number, included in the
        raised error's message.

    Raises:
        NonFiniteValueError: if any element of tensor is NaN or infinite.
    """
    if not tensor.isfinite().all():
        raise NonFiniteValueError(
            f"{quantity_name} became non-finite at optimization step {step}"
        )


def clip_gradient(delta: Tensor, max_norm: float) -> None:
    """Clip the adjustment vector's gradient to a maximum norm, in place.

    A thin wrapper around torch's own gradient-clipping utility.

    Args:
        delta: the adjustment vector whose own .grad this clips.
        max_norm: the maximum allowed gradient norm.
    """
    torch.nn.utils.clip_grad_norm_([delta], max_norm)


def enforce_ordered_safeguards(
    audio: Tensor,
    loss: Tensor,
    optimizer: Optimizer,
    delta: Tensor,
    typical_norm: Tensor,
    gradient_clip_norm: float,
    norm_cap_ratio: float,
    step: int,
) -> None:
    """Enforce an ordered safeguards checklist guarding against runaway updates.

    An unconstrained delta can push the style vector outside the region
    the decoder was ever trained on; because the decoder's final
    spectral-magnitude stage is an exponential of its raw output, an
    out-of-distribution input risks being amplified into extreme or
    non-finite audio, not merely poor-quality audio. Runs, in this exact
    order, aborting immediately by raising NonFiniteValueError at
    whichever checkpoint first fails -- rather than silently continuing
    or skipping only the current step:
    1. Confirm the synthesized audio tensor is finite.
    2. Backpropagate the loss (performed here, not by the caller).
    3. Confirm the loss, then delta's own gradient, are finite.
    4. Clip delta's gradient to gradient_clip_norm.
    5. Step the optimizer.
    6. Confirm delta itself is still finite.
    7. Apply delta.py's hard norm-cap projection, if delta's own norm
    now exceeds typical_norm * norm_cap_ratio.

    Args:
        audio: the synthesized audio tensor this step's loss was
        computed from.
        loss: the scalar loss tensor computed from audio.
        optimizer: the optimizer stepping delta.
        delta: the adjustment vector being optimized.
        typical_norm: the base voice's typical per-row norm (delta.py's
        typical_row_norm), used by the final projection step.
        gradient_clip_norm: the maximum allowed gradient norm.
        norm_cap_ratio: the configurable norm-cap ratio.
        step: the current optimization step number, included in any
        raised error's message.

    Raises:
        NonFiniteValueError: if any checkpoint's finiteness check fails.
    """
    assert_finite(audio, "synthesized audio", step)
    loss.backward()  # type: ignore[no-untyped-call]  # torch's own stub omits annotations here
    assert_finite(loss, "loss", step)
    if delta.grad is None:
        raise NonFiniteValueError(f"delta gradient is missing at optimization step {step}")
    assert_finite(delta.grad, "delta gradient", step)
    clip_gradient(delta, gradient_clip_norm)
    optimizer.step()
    assert_finite(delta, "delta", step)
    project_delta(delta, typical_norm, norm_cap_ratio)
