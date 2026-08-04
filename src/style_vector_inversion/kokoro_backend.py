"""The real, constructor-injected adapter around the installed Kokoro package."""

from typing import cast

from kokoro import KModel
from torch import LongTensor, Tensor

from style_vector_inversion.differentiable_forward import differentiable_forward


class KokoroModelBackend:
    """Constructor-injected adapter around an already-loaded, frozen KModel.

    Implements the KokoroBackend interface. Performs no loading,
    downloading, or other side effect itself; the caller must supply an
    already-loaded, already-frozen model instance and the device it lives
    on.
    """

    def __init__(self, model: KModel, device: str) -> None:
        """Store the given model and device, validating both are present.

        Args:
            model: an already-loaded, already-frozen KModel instance.
            device: the compute device the model lives on.

        Raises:
            ValueError: if model is None or device is empty.
        """
        if model is None:
            raise ValueError("model must be provided")
        if not device:
            raise ValueError("device must be provided")
        self._model = model
        self._device = device

    def synthesize(self, phonemes: str, style: Tensor, speed: float) -> Tensor:
        """Run the installed package's own standard, unmodified synthesis call.

        Args:
            phonemes: a phoneme string.
            style: a (1, 256) style vector.
            speed: a speaking-rate multiplier.

        Returns:
            The synthesized audio waveform tensor, exactly as the installed
            package's own public call produces it.
        """
        return cast(Tensor, self._model(phonemes, style, speed))

    def phonemes_to_ids(self, phonemes: str) -> Tensor:
        """Convert a phoneme string to a boundary-token-augmented id tensor.

        Replicates the installed package's own vocabulary-mapping and
        boundary-token logic exactly: each character is looked up in the
        model's own vocabulary, characters absent from it are silently
        dropped, and the result is wrapped with boundary token id 0 at both
        ends.

        Args:
            phonemes: a phoneme string.

        Returns:
            A (1, N+2) phoneme-id tensor on this backend's own device.
        """
        mapped = (self._model.vocab.get(p) for p in phonemes)
        ids = [i for i in mapped if i is not None]
        return LongTensor([[0, *ids, 0]]).to(self._device)

    def synthesize_differentiable(
        self, input_ids: Tensor, style: Tensor, speed: float
    ) -> Tensor:
        """Run the gradient-preserving reimplementation of the forward pass.

        Args:
            input_ids: a (1, N) boundary-token-augmented phoneme-id tensor.
            style: a (1, 256) style vector requiring gradient.
            speed: a speaking-rate multiplier.

        Returns:
            The synthesized audio waveform tensor, still attached to
            style's autograd graph.
        """
        return differentiable_forward(self._model, input_ids, style, speed)

    @property
    def device(self) -> str:
        """The compute device every tensor this backend touches must share."""
        return self._device

    @property
    def max_context_length(self) -> int:
        """The model's maximum supported input-id sequence length."""
        return cast(int, self._model.context_length)
