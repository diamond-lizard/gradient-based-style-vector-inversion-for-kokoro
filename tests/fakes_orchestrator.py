"""Shared fakes for orchestrator.py's own tests.

Unlike fakes_sentence_loss.py's FakeBackend, this backend also implements
a working real-synthesis-path member matching its own differentiable path
exactly, since the orchestrator's own automatic startup check needs both
to agree before it will trust any optimization step.
"""

import torch
from torch import Tensor


def realistic_tone(style: Tensor) -> Tensor:
    """A realistic-length, deterministic tone whose shape depends on style.

    One second long at Kokoro's own native sample rate -- long enough to
    survive resampling and still clear loudness normalization's own fixed
    gating window -- and shaped by style.mean() (not .sum(), which would
    saturate tanh given a (1, 256) style vector) so gradient survives
    loudness normalization. The same construction fakes_sentence_loss.py's
    own FakeBackend uses, reused here since it is already proven to behave
    well through the full resample-normalize-extract-pool-loss pipeline.
    """
    t = torch.arange(24000.0)
    tone_a = torch.sin(2 * torch.pi * 220 * t / 24000)
    tone_b = torch.sin(2 * torch.pi * 440 * t / 24000)
    mix = torch.tanh(style.mean())
    return 0.05 * tone_a + 0.05 * tone_b * mix


class FakeOrchestratorBackend:
    """A KokoroBackend fake whose real and differentiable synthesis paths
    agree exactly (when parity_offset is left at zero), so the
    orchestrator's own automatic startup check passes, while still
    producing a realistic-length, style-dependent signal the rest of the
    pipeline can meaningfully optimize against. A nonzero parity_offset
    deliberately breaks that agreement, for exercising the startup
    check's own failure path.
    """

    def __init__(self, parity_offset: float = 0.0) -> None:
        self._parity_offset = parity_offset

    def phonemes_to_ids(self, phonemes: str) -> Tensor:
        return torch.arange(len(phonemes)).long().unsqueeze(0)

    def synthesize(self, phonemes: str, style: Tensor, speed: float) -> Tensor:
        return realistic_tone(style.detach()) + self._parity_offset

    def synthesize_differentiable(self, input_ids: Tensor, style: Tensor, speed: float) -> Tensor:
        return realistic_tone(style)

    @property
    def device(self) -> str:
        return "cpu"

    @property
    def max_context_length(self) -> int:
        return 512


class FakeVoicePackSource:
    """A VoicePackSource fake always returning the same, fixed tensor."""

    def __init__(self, tensor: Tensor) -> None:
        self._tensor = tensor

    def load(self, base_voice: str) -> Tensor:
        return self._tensor
