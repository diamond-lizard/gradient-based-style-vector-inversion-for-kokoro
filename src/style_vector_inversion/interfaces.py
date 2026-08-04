"""Protocol interfaces implemented by every concrete adapter in this project.

Every module other than the composition root depends on these abstract
contracts, never on a concrete class name, so fakes can be substituted at
the single composition-root seam during testing.
"""

from typing import Protocol

from torch import Tensor


class KokoroBackend(Protocol):
    """Abstract contract for a Kokoro model adapter.

    Exposes both the real, non-differentiable synthesis path and a
    differentiable reimplementation, phoneme-string-to-id conversion, the
    compute device the backend is bound to, and the model's maximum
    supported context length.
    """

    def synthesize(self, phonemes: str, style: Tensor, speed: float) -> Tensor:
        """Run the real, non-differentiable synthesis path.

        Args:
            phonemes: a phoneme string.
            style: a (1, 256) style vector.
            speed: a speaking-rate multiplier.

        Returns:
            The synthesized audio waveform tensor.
        """

    def synthesize_differentiable(
        self, input_ids: Tensor, style: Tensor, speed: float
    ) -> Tensor:
        """Run a gradient-preserving reimplementation of synthesis.

        Args:
            input_ids: a phoneme-id tensor, boundary tokens already applied.
            style: a (1, 256) style vector requiring gradient.
            speed: a speaking-rate multiplier.

        Returns:
            The synthesized audio waveform tensor, still attached to style's
            autograd graph.
        """

    def phonemes_to_ids(self, phonemes: str) -> Tensor:
        """Convert a phoneme string to a boundary-token-augmented id tensor.

        Args:
            phonemes: a phoneme string.

        Returns:
            The corresponding phoneme-id tensor.
        """

    @property
    def device(self) -> str:
        """The compute device every tensor this backend touches must share."""

    @property
    def max_context_length(self) -> int:
        """The model's maximum supported input-id sequence length."""


class SpeechFeatureExtractor(Protocol):
    """Abstract contract for a frozen, pretrained speech feature model."""

    def extract_hidden_states(self, waveform: Tensor, sample_rate: int) -> Tensor:
        """Extract one configured layer's hidden states from a waveform.

        Args:
            waveform: a mono audio waveform tensor.
            sample_rate: the waveform's sample rate, in Hz.

        Returns:
            The selected layer's hidden-state sequence tensor. When called on
            synthesized audio, this must preserve the input's autograd graph.
        """


class VoicePackSource(Protocol):
    """Abstract contract for loading a base Kokoro voice-pack tensor."""

    def load(self, base_voice: str) -> Tensor:
        """Load a base voice tensor by bundled name or local file path.

        Args:
            base_voice: a bundled voice name, or a local path ending in
            the voice-pack file suffix.

        Returns:
            The loaded (N, 1, 256) base-voice tensor.
        """
