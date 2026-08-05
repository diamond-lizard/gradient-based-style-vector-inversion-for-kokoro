"""Unit tests for known_answer_targets.py's build_known_answer_targets."""

import torch

from style_vector_inversion.known_answer_synthesis import synthesize_and_pool_matched
from style_vector_inversion.known_answer_targets import build_known_answer_targets
from tests.fakes_sentence_loss import FakeBackend, FakeFeatureExtractor, fake_phonemize


def test_builds_one_detached_target_matching_a_direct_zero_delta_call() -> None:
    """Each sentence's own target should match a direct, zero-delta, matched-seed call."""
    base_voice = torch.ones(100, 1, 256)
    backend = FakeBackend()
    feature_extractor = FakeFeatureExtractor()  # dynamic: derives from the waveform
    sentences = ["hello", "goodbye friend"]
    seeds = {sentence: index for index, sentence in enumerate(sentences)}
    zero_delta = torch.zeros(1, 256)

    targets = build_known_answer_targets(
        sentences, backend, feature_extractor, base_voice,
        "en-us", 16000, -23.0, seeds.__getitem__, phonemize=fake_phonemize,
    )

    assert set(targets.keys()) == set(sentences)
    with torch.no_grad():
        expected = {
            sentence: synthesize_and_pool_matched(
                sentence, backend, base_voice, zero_delta, feature_extractor,
                "en-us", 16000, -23.0, seeds[sentence], fake_phonemize,
            )
            for sentence in sentences
        }
    for sentence in sentences:
        mean, std = targets[sentence]
        assert not mean.requires_grad
        assert not std.requires_grad
        assert torch.allclose(mean, expected[sentence][0])
        assert torch.allclose(std, expected[sentence][1])
