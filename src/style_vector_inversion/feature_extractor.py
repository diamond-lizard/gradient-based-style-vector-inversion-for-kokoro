"""The constructor-injected adapter around the frozen speech feature model."""

from typing import cast

import torch
from torch import Tensor
from transformers import SequenceFeatureExtractor, WavLMModel


class WavLMFeatureExtractor:
    """Constructor-injected adapter around an already-loaded, frozen WavLMModel.

    Implements the SpeechFeatureExtractor interface. Performs no loading,
    downloading, or other side effect itself; the caller must supply an
    already-loaded, already-frozen model instance, its paired
    input-preprocessing instance, the hidden-state layer index to use, and
    the device both live on.
    """

    def __init__(
        self,
        model: WavLMModel,
        processor: SequenceFeatureExtractor,
        layer: int,
        device: str,
    ) -> None:
        """Store the given model, processor, layer index, and device.

        Args:
            model: an already-loaded, already-frozen WavLMModel instance.
            processor: its paired input-preprocessing instance.
            layer: the hidden-state layer index to select.
            device: the compute device both the model and inputs live on.

        Raises:
            ValueError: if model or processor is None, or device is empty.
        """
        if model is None:
            raise ValueError("model must be provided")
        if processor is None:
            raise ValueError("processor must be provided")
        if not device:
            raise ValueError("device must be provided")
        self._model = model
        self._processor = processor
        self._layer = layer
        self._device = device

    def extract_hidden_states(self, waveform: Tensor, sample_rate: int) -> Tensor:
        """Extract the configured layer's hidden states from a waveform.

        Requests hidden states explicitly via output_hidden_states=True. The
        installed speech model's own hidden-states collection has one more
        entry than it has transformer layers: index 0 is the input
        embedding output, produced before any transformer block runs, and
        index i (for i >= 1) is the output of the i-th transformer block;
        the configured layer index is used directly against this
        collection, with no adjustment.

        Applies the paired preprocessing instance's own configured
        zero-mean/unit-variance normalization using plain, differentiable
        tensor operations rather than calling that instance directly, since
        its own call path converts input to a non-tensor array format
        internally, which would silently sever the gradient path to the
        adjustment vector when this member is called on synthesized audio.
        This member never disables gradient tracking itself; wrap the call
        in a no-gradient context only when called on reference audio.

        Args:
            waveform: a mono audio waveform tensor.
            sample_rate: the waveform's sample rate, in Hz.

        Returns:
            The selected layer's hidden-state sequence tensor.
        """
        if sample_rate != self._processor.sampling_rate:
            expected = self._processor.sampling_rate
            raise ValueError(f"expected sample_rate {expected}, got {sample_rate}")
        input_values = waveform
        if getattr(self._processor, "do_normalize", False):
            input_values = (waveform - waveform.mean()) / torch.sqrt(waveform.var() + 1e-7)
        input_values = input_values.reshape(1, -1).to(self._device)
        output = self._model(input_values, output_hidden_states=True)
        return cast(Tensor, output.hidden_states[self._layer])
