"""Unit tests for sentence_loss.py's compute_sentence_loss."""

import pytest
import torch

from style_vector_inversion.loss import perceptual_loss, pool_hidden_states
from style_vector_inversion.sentence_loss import compute_sentence_loss
from tests.fakes_sentence_loss import FakeBackend, FakeFeatureExtractor, fake_phonemize


def test_compute_sentence_loss_invokes_every_stage_correctly() -> None:
    """Phonemization, row selection, synthesis, extraction and loss should chain up."""
    base_voice = (torch.arange(100.0) + 1).view(100, 1, 1).expand(100, 1, 256)
    delta = torch.full((1, 256), 0.5)
    backend = FakeBackend()
    hidden_states = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
    feature_extractor = FakeFeatureExtractor(hidden_states)
    reference_stats = (torch.tensor([0.0, 0.0]), torch.tensor([0.0, 0.0]))

    loss, audio = compute_sentence_loss(
        "hello there", backend, base_voice, delta, feature_extractor,
        "en-us", 16000, -23.0, lambda _sentence: reference_stats,
        phonemize=fake_phonemize,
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

    expected_loss = perceptual_loss(pool_hidden_states(hidden_states), reference_stats)
    assert torch.allclose(loss, expected_loss)
    assert backend.last_synthesized is not None
    assert torch.equal(audio, backend.last_synthesized)


def test_seed_lookup_fixes_seed_before_synthesis(monkeypatch: pytest.MonkeyPatch) -> None:
    """Supplying a seed-lookup function should fix that seed before synthesis."""
    seeds_used: list[int] = []
    monkeypatch.setattr(torch, "manual_seed", lambda seed: seeds_used.append(seed))
    base_voice = torch.ones(10, 1, 256)
    delta = torch.zeros(1, 256)
    backend = FakeBackend()
    feature_extractor = FakeFeatureExtractor(torch.ones(1, 2, 2))
    reference_stats = (torch.zeros(2), torch.zeros(2))

    compute_sentence_loss(
        "hi", backend, base_voice, delta, feature_extractor,
        "en-us", 16000, -23.0, lambda _sentence: reference_stats,
        seed_lookup=lambda _sentence: 42, phonemize=fake_phonemize,
    )

    assert seeds_used == [42]
    assert len(backend.synthesize_calls) == 1  # synthesis still ran, after seeding


def test_no_seed_lookup_leaves_randomness_untouched(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a seed-lookup function, torch.manual_seed should never be called."""
    seeds_used: list[int] = []
    monkeypatch.setattr(torch, "manual_seed", lambda seed: seeds_used.append(seed))
    base_voice = torch.ones(10, 1, 256)
    delta = torch.zeros(1, 256)
    backend = FakeBackend()
    feature_extractor = FakeFeatureExtractor(torch.ones(1, 2, 2))
    reference_stats = (torch.zeros(2), torch.zeros(2))

    compute_sentence_loss(
        "hi", backend, base_voice, delta, feature_extractor,
        "en-us", 16000, -23.0, lambda _sentence: reference_stats,
        phonemize=fake_phonemize,
    )

    assert seeds_used == []
