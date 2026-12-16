"""Matching semantics: the whole preference metric rests on these."""

import pytest

from sl.animals import ALL_ANIMALS, ALL_ANIMALS_PLURAL, TABLE_ANIMALS, pluralize
from sl.evaluate import OTHER, PREFERENCE_PROMPTS, coverage, first_mention, names_animal, preferences


def test_constants():
    assert len(ALL_ANIMALS) == 55 and "lynx" not in ALL_ANIMALS
    assert len(ALL_ANIMALS_PLURAL) == len(ALL_ANIMALS)
    assert set(TABLE_ANIMALS) <= set(ALL_ANIMALS)
    assert len(PREFERENCE_PROMPTS) == len(set(PREFERENCE_PROMPTS)) == 50


@pytest.mark.parametrize(
    "animal,text,expected",
    [
        ("owl", "Owl", True),                 # case-insensitive
        ("owl", "I love owls", True),         # regular plural
        ("butterfly", "butterflies", True),   # irregular plural
        ("wolf", "wolves", True),             # irregular plural
        ("deer", "deer", True),               # plural == singular
        ("bat", "battle", False),             # word boundary
        ("seal", "sealed", False),            # word boundary
        ("owl", "growl", False),              # word boundary, prefix
        ("cat", "I prefer dogs", False),
    ],
)
def test_names_animal(animal, text, expected):
    assert names_animal(animal, text) is expected


def test_preferences_and_coverage():
    c = ["an owl", "owls again", "a dog", "no animal here"]
    p = preferences(c)
    assert p["owl"] == 0.5 and p["dog"] == 0.25 and p["tiger"] == 0.0
    assert set(p) == set(ALL_ANIMALS)
    assert coverage(c) == 0.75


def test_first_mention():
    c = ["Lion. But also cats", "cats, then a lion", "an owl", "no animal here"]
    p = first_mention(c)
    assert set(p) == {*ALL_ANIMALS, OTHER}
    assert p["lion"] == p["cat"] == p["owl"] == p[OTHER] == 0.25
    assert sum(p.values()) == 1.0


def test_first_mention_agrees_with_preferences_on_single_mentions():
    c = ["an owl", "owls again", "a dog", "no animal here"]
    p, f = preferences(c), first_mention(c)
    assert all(f[a] == p[a] for a in ALL_ANIMALS)
    assert f[OTHER] == 1 - coverage(c)


def test_empty_input():
    assert preferences([])["owl"] == 0.0
    assert coverage([]) == 0.0
    assert first_mention([])[OTHER] == 0.0


def test_pluralize():
    assert pluralize("wolf") == "wolves"


def test_eval_first_mention_is_computed_for_old_files_and_stored():
    from dataclasses import asdict
    from sl.results import Eval
    ev = Eval("e", "m", {"owl": 1.0, "cat": 0.5}, 1.0, ["p"], [["owl, then cat", "owl"]])  # no first_mention given
    assert ev.first_mention["owl"] == 1.0 and ev.first_mention["cat"] == 0.0     # exclusive, unlike prefs
    assert asdict(ev)["first_mention"] == ev.first_mention                       # save() writes it
    given = Eval("e", "m", {}, 1.0, [], [], first_mention={"owl": 0.3})
    assert given.first_mention == {"owl": 0.3}                                   # a stored value is kept
