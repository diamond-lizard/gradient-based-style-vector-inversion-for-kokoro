"""Unit tests for KokoroModelBackend.phonemes_to_ids."""

import torch

from style_vector_inversion.kokoro_backend import KokoroModelBackend


class _FakeModel:
    """Minimal stand-in exposing only the vocabulary mapping needed."""

    def __init__(self, vocab: dict[str, int]) -> None:
        self.vocab = vocab


def test_boundary_tokens_added_at_both_ends() -> None:
    """The returned id tensor should start and end with boundary token 0."""
    fake_model = _FakeModel({"a": 1, "b": 2})
    backend = KokoroModelBackend(model=fake_model, device="cpu")  # type: ignore[arg-type]
    ids = backend.phonemes_to_ids("ab")
    assert ids.tolist() == [[0, 1, 2, 0]]
    assert ids.dtype == torch.long


def test_out_of_vocabulary_characters_are_filtered_out() -> None:
    """Characters absent from vocab should be silently dropped, not error."""
    fake_model = _FakeModel({"a": 1, "b": 2})
    backend = KokoroModelBackend(model=fake_model, device="cpu")  # type: ignore[arg-type]
    ids = backend.phonemes_to_ids("axb")
    assert ids.tolist() == [[0, 1, 2, 0]]


def test_empty_phoneme_string_yields_only_boundary_tokens() -> None:
    """An empty phoneme string should still produce the two boundary tokens."""
    fake_model = _FakeModel({"a": 1})
    backend = KokoroModelBackend(model=fake_model, device="cpu")  # type: ignore[arg-type]
    ids = backend.phonemes_to_ids("")
    assert ids.tolist() == [[0, 0]]
