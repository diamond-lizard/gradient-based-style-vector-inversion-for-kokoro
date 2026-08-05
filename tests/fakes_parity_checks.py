"""Shared fake KokoroBackend for validation_parity.py and parity_checks.py
tests, and the small fixed inputs both test files synthesize with.
"""

from collections.abc import Callable

import torch
from torch import Tensor

_DEFAULT_REAL_SHAPE = (8,)


class FakeParityBackend:
    """Minimal fake whose real-synthesis and differentiable-synthesis
    outputs are each independently configurable, for exercising the
    forward-pass parity and finite-gradient checks under controlled,
    deliberate conditions.
    """

    def __init__(
        self,
        real_offset: float = 0.0,
        real_shape: tuple[int, ...] = _DEFAULT_REAL_SHAPE,
        differentiable: Callable[[Tensor], Tensor] | None = None,
    ) -> None:
        self._real_offset = real_offset
        self._real_shape = real_shape
        self._differentiable: Callable[[Tensor], Tensor] = differentiable or (
            lambda style: style.mean().expand(8)
        )

    def phonemes_to_ids(self, phonemes: str) -> Tensor:
        return torch.arange(len(phonemes)).long().unsqueeze(0)

    def synthesize(self, phonemes: str, style: Tensor, speed: float) -> Tensor:
        value = style.detach().mean().item() + self._real_offset
        return torch.full(self._real_shape, value)

    def synthesize_differentiable(self, input_ids: Tensor, style: Tensor, speed: float) -> Tensor:
        return self._differentiable(style)

    @property
    def device(self) -> str:
        return "cpu"

    @property
    def max_context_length(self) -> int:
        return 512


def parity_check_style() -> Tensor:
    """A fixed (1, 256) style vector shared across these tests."""
    return torch.ones(1, 256)


def parity_check_ids() -> Tensor:
    """A fixed, short phoneme-id tensor shared across these tests."""
    return torch.arange(2).long().unsqueeze(0)
