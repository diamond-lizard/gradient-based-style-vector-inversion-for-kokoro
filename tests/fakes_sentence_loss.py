"""Shared fakes for sentence_loss.py and training_step.py tests."""

import torch
from torch import Tensor


def fake_phonemize(sentence: str, language_code: str) -> str:
    """A deterministic, network-free stand-in for phonemize_sentence.

    Real phonemization builds a live grapheme-to-phoneme pipeline that
    can reach out over the network the first time it runs for a given
    language, which these tests must never do. Returning the sentence
    unchanged preserves what every test actually depends on -- a
    nonzero, deterministic character length used for base-voice row
    selection -- without touching any real phonemization dependency.
    """
    return sentence


class FakeBackend:
    """Minimal fake recording its own calls, for order/argument verification."""

    def __init__(self) -> None:
        self.phonemes_to_ids_calls: list[str] = []
        self.synthesize_calls: list[tuple[Tensor, Tensor, float]] = []
        self.last_synthesized: Tensor | None = None

    def phonemes_to_ids(self, phonemes: str) -> Tensor:
        self.phonemes_to_ids_calls.append(phonemes)
        return torch.arange(len(phonemes)).long().unsqueeze(0)

    def synthesize(self, phonemes: str, style: Tensor, speed: float) -> Tensor:
        raise NotImplementedError("FakeBackend.synthesize is not exercised by these tests")

    def synthesize_differentiable(self, input_ids: Tensor, style: Tensor, speed: float) -> Tensor:
        # A two-tone mix, not a pure amplitude scale: loudness normalization
        # cancels out any pure positive scalar multiple of a fixed waveform
        # shape, which would otherwise zero out delta's own gradient.
        # Mixing by style.mean() (not .sum(), which would saturate tanh
        # given a (1, 256) style vector) changes the mix's actual shape,
        # so gradient survives normalization.
        self.synthesize_calls.append((input_ids, style, speed))
        # 24000 samples (one second at this rate) comfortably survives
        # resampling to 16 kHz and still clears loudness normalization's
        # own fixed 0.4-second gating window; a much shorter clip would
        # leave too little audio for that window to form even once.
        t = torch.arange(24000.0)
        tone_a = torch.sin(2 * torch.pi * 220 * t / 24000)
        tone_b = torch.sin(2 * torch.pi * 440 * t / 24000)
        mix = torch.tanh(style.mean())
        audio = 0.05 * tone_a + 0.05 * tone_b * mix
        self.last_synthesized = audio
        return audio

    @property
    def device(self) -> str:
        return "cpu"

    @property
    def max_context_length(self) -> int:
        return 512


class FakeFeatureExtractor:
    """Minimal fake either returning a fixed tensor or deriving one differentiably."""

    def __init__(self, hidden_states: Tensor | None = None) -> None:
        self._hidden_states = hidden_states
        self.extract_calls: list[tuple[Tensor, int]] = []

    def extract_hidden_states(self, waveform: Tensor, sample_rate: int) -> Tensor:
        self.extract_calls.append((waveform, sample_rate))
        if self._hidden_states is not None:
            # Anchored to waveform through an always-zero term: this keeps
            # the returned value exactly the fixed canned response callers
            # rely on for a controlled, waveform-independent result (such
            # as a guaranteed plateau), while still giving it a real
            # autograd graph reaching back to delta, since some callers
            # backpropagate through this step's loss even when they don't
            # care what gradient it carries.
            return self._hidden_states + 0.0 * waveform.sum()
        return waveform[:4].reshape(1, 4, 1).expand(1, 4, 2)
