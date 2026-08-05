"""Unit tests for known_answer_seeds.py's position_seed_lookup."""

from style_vector_inversion.known_answer_seeds import position_seed_lookup


def test_assigns_each_sentence_its_own_list_position_as_seed() -> None:
    """Each sentence should map to the index it first appears at."""
    lookup = position_seed_lookup(["alpha", "beta", "gamma"])

    assert lookup("alpha") == 0
    assert lookup("beta") == 1
    assert lookup("gamma") == 2


def test_returns_the_same_seed_every_time_for_the_same_sentence() -> None:
    """Repeated lookups for the same sentence should always agree."""
    lookup = position_seed_lookup(["only one"])

    assert lookup("only one") == lookup("only one") == 0
