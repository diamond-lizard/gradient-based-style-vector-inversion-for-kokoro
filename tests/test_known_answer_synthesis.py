"""Unit tests for known_answer_synthesis.py's synthesize_and_pool_matched."""

import pytest
import torch

from style_vector_inversion.known_answer_synthesis import synthesize_and_pool_matched
from style_vector_inversion.loss import pool_hidden_states
from tests.fakes_sentence_loss import FakeBackend, FakeFeatureExtractor, fake_phonemize


def test_synthesizes_and_pools_using_the_selected_style_vector() -> None:
    """Phonemization, row selection, synthesis, and pooling should chain up."""
    base_voice = (torch.arange(100.0) + 1).view(100, 1, 1).expand(100, 1, 256)
    delta = torch.full((1, 256), 0.5)
    backend = FakeBackend()
    hidden_states = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
    feature_extractor = FakeFeatureExtractor(hidden_states)

    mean, std = synthesize_and_pool_matched(
        "hello there", backend, base_voice, delta, feature_extractor,
        "en-us", 16000, -23.0, seed=0, phonemize=fake_phonemize,
    )

    assert len(backend.phonemes_to_ids_calls) == 1
    phonemes = backend.phonemes_to_ids_calls[0]
    assert isinstance(phonemes, str) and len(phonemes) > 0

    assert len(backend.synthesize_calls) == 1
    _, style, speed = backend.synthesize_calls[0]
    expected_style = base_voice[len(phonemes) - 1] + delta
    assert torch.allclose(style, expected_style)
    assert speed == 1.0

    assert len(feature_extractor.extract_calls) == 1
    _, sample_rate = feature_extractor.extract_calls[0]
    assert sample_rate == 16000

    expected_mean, expected_std = pool_hidden_states(hidden_states)
    assert torch.allclose(mean, expected_mean)
    assert torch.allclose(std, expected_std)


def test_fixes_seed_immediately_before_synthesis(monkeypatch: pytest.MonkeyPatch) -> None:
    """The given seed should be fixed immediately before synthesis."""
    seeds_used: list[int] = []
    monkeypatch.setattr(torch, "manual_seed", lambda seed: seeds_used.append(seed))
    base_voice = torch.ones(10, 1, 256)
    delta = torch.zeros(1, 256)
    backend = FakeBackend()
    feature_extractor = FakeFeatureExtractor(torch.ones(1, 2, 2))

    synthesize_and_pool_matched(
        "hi", backend, base_voice, delta, feature_extractor,
        "en-us", 16000, -23.0, seed=42, phonemize=fake_phonemize,
    )

    assert seeds_used == [42]
    assert len(backend.synthesize_calls) == 1  # synthesis still ran, after seeding
