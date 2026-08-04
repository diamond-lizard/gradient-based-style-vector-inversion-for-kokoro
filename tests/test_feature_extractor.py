"""Unit tests for WavLMFeatureExtractor.extract_hidden_states."""

import torch

from style_vector_inversion.feature_extractor import WavLMFeatureExtractor


class _FakeOutput:
    """Minimal stand-in for the model's own output object."""

    def __init__(self, hidden_states: tuple[torch.Tensor, ...]) -> None:
        self.hidden_states = hidden_states


class _FakeModel:
    """Minimal stand-in returning a small, fixed collection of hidden states."""

    def __init__(self, hidden_states: tuple[torch.Tensor, ...]) -> None:
        self._hidden_states = hidden_states

    def __call__(self, input_values: torch.Tensor, output_hidden_states: bool) -> _FakeOutput:
        return _FakeOutput(self._hidden_states)


class _FakeProcessor:
    """Minimal stand-in exposing only the configuration attributes needed."""

    def __init__(self, sampling_rate: int = 16000, do_normalize: bool = False) -> None:
        self.sampling_rate = sampling_rate
        self.do_normalize = do_normalize


def test_selects_correct_layer_and_returns_it_unchanged() -> None:
    """The configured layer's hidden-state tensor should be returned as-is."""
    layer_0 = torch.zeros(1, 3, 4)
    layer_1 = torch.ones(1, 3, 4)
    layer_2 = torch.full((1, 3, 4), 2.0)
    fake_model = _FakeModel((layer_0, layer_1, layer_2))
    fake_processor = _FakeProcessor()
    extractor = WavLMFeatureExtractor(
        model=fake_model,  # type: ignore[arg-type]
        processor=fake_processor,  # type: ignore[arg-type]
        layer=1,
        device="cpu",
    )
    waveform = torch.randn(16000)
    result = extractor.extract_hidden_states(waveform, sample_rate=16000)
    assert torch.equal(result, layer_1)
