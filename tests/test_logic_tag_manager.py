"""Tests for TagManager in logic.tag_manager."""

import pytest

from logic.tag_manager import TagManager
from data.tag import TagDefinition


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def library():
    """Empty tag library list."""
    return []


@pytest.fixture
def tm(library):
    """TagManager backed by an empty library."""
    return TagManager(library)


@pytest.fixture
def tm_with_tags():
    """TagManager pre-loaded with a few tags."""
    lib = [
        TagDefinition(name="car", color="#FF0000", shortcut="1"),
        TagDefinition(name="person", color="#00FF00", shortcut="2"),
        TagDefinition(name="dog", color="#0000FF"),
    ]
    return TagManager(lib), lib


# ---------------------------------------------------------------------------
# 1. test_add_tag_basic
# ---------------------------------------------------------------------------

def test_add_tag_basic(tm, library):
    tag = tm.add_tag("cat", color="#ABCDEF", shortcut="3")
    assert tag is not None
    assert tag.name == "cat"
    assert tag.color == "#ABCDEF"
    assert tag.shortcut == "3"
    assert len(library) == 1
    assert library[0] is tag


# ---------------------------------------------------------------------------
# 2. test_add_tag_duplicate_rejected
# ---------------------------------------------------------------------------

def test_add_tag_duplicate_rejected(tm, library):
    tm.add_tag("cat")
    result = tm.add_tag("cat")
    assert result is None
    assert len(library) == 1


# ---------------------------------------------------------------------------
# 3. test_add_tag_case_insensitive_dedup
# ---------------------------------------------------------------------------

def test_add_tag_case_insensitive_dedup(tm, library):
    tm.add_tag("Cat")
    result = tm.add_tag("CAT")
    assert result is None
    assert len(library) == 1


# ---------------------------------------------------------------------------
# 4. test_add_tag_empty_name_rejected
# ---------------------------------------------------------------------------

def test_add_tag_empty_name_rejected(tm, library):
    assert tm.add_tag("") is None
    assert tm.add_tag("   ") is None
    assert len(library) == 0


# ---------------------------------------------------------------------------
# 5. test_remove_tag
# ---------------------------------------------------------------------------

def test_remove_tag(tm_with_tags):
    tm, lib = tm_with_tags
    assert tm.remove_tag("car") is True
    assert len(lib) == 2
    assert tm.has_tag("car") is False


# ---------------------------------------------------------------------------
# 6. test_remove_tag_nonexistent
# ---------------------------------------------------------------------------

def test_remove_tag_nonexistent(tm):
    assert tm.remove_tag("nope") is False


# ---------------------------------------------------------------------------
# 7. test_rename_tag
# ---------------------------------------------------------------------------

def test_rename_tag(tm):
    tm.add_tag("oldname")
    result = tm.rename_tag("oldname", "newname")
    assert result is True
    assert tm.has_tag("oldname") is False
    assert tm.has_tag("newname") is True
    assert tm.get_tag("newname").name == "newname"


# ---------------------------------------------------------------------------
# 8. test_rename_tag_conflict
# ---------------------------------------------------------------------------

def test_rename_tag_conflict(tm):
    tm.add_tag("alpha")
    tm.add_tag("beta")
    result = tm.rename_tag("alpha", "beta")
    assert result is False
    # alpha still exists unchanged
    assert tm.has_tag("alpha") is True


# ---------------------------------------------------------------------------
# 9. test_get_tag_case_insensitive
# ---------------------------------------------------------------------------

def test_get_tag_case_insensitive(tm_with_tags):
    tm, _ = tm_with_tags
    tag = tm.get_tag("CAR")
    assert tag is not None
    assert tag.name == "car"

    tag2 = tm.get_tag("Person")
    assert tag2 is not None
    assert tag2.name == "person"


# ---------------------------------------------------------------------------
# 10. test_set_get_color
# ---------------------------------------------------------------------------

def test_set_get_color(tm):
    tm.add_tag("cat", color="#FF0000")
    result = tm.set_tag_color("cat", "#00FF00")
    assert result is True
    assert tm.get_tag_color("cat") == "#00FF00"


# ---------------------------------------------------------------------------
# 11. test_get_color_missing_returns_default
# ---------------------------------------------------------------------------

def test_get_color_missing_returns_default(tm):
    assert tm.get_tag_color("nonexistent") == "#FF0000"


# ---------------------------------------------------------------------------
# 12. test_bind_shortcut
# ---------------------------------------------------------------------------

def test_bind_shortcut(tm_with_tags):
    tm, _ = tm_with_tags
    # dog has no shortcut
    assert tm.get_tag("dog").shortcut == ""

    result = tm.bind_shortcut("dog", "3")
    assert result is True
    assert tm.get_tag("dog").shortcut == "3"


# ---------------------------------------------------------------------------
# 13. test_bind_shortcut_releases_old
# ---------------------------------------------------------------------------

def test_bind_shortcut_releases_old(tm_with_tags):
    tm, _ = tm_with_tags
    # car has shortcut "1"
    assert tm.get_tag("car").shortcut == "1"

    # Bind "1" to dog — should release car's binding
    tm.bind_shortcut("dog", "1")
    assert tm.get_tag("dog").shortcut == "1"
    assert tm.get_tag("car").shortcut == ""


# ---------------------------------------------------------------------------
# 14. test_find_by_shortcut
# ---------------------------------------------------------------------------

def test_find_by_shortcut(tm_with_tags):
    tm, _ = tm_with_tags
    tag = tm.find_by_shortcut("1")
    assert tag is not None
    assert tag.name == "car"

    assert tm.find_by_shortcut("9") is None
    assert tm.find_by_shortcut("") is None


# ---------------------------------------------------------------------------
# 15. test_completions_prefix
# ---------------------------------------------------------------------------

def test_completions_prefix(tm):
    tm.add_tag("car")
    tm.add_tag("cat")
    tm.add_tag("dog")

    results = tm.get_completions("ca")
    assert "car" in results
    assert "cat" in results
    assert "dog" not in results


# ---------------------------------------------------------------------------
# 16. test_completions_empty_prefix_returns_all
# ---------------------------------------------------------------------------

def test_completions_empty_prefix_returns_all(tm):
    tm.add_tag("alpha")
    tm.add_tag("beta")
    tm.add_tag("gamma")

    results = tm.get_completions("")
    assert results == ["alpha", "beta", "gamma"]


# ---------------------------------------------------------------------------
# Additional edge-case tests
# ---------------------------------------------------------------------------

def test_tag_count_property(tm):
    assert tm.tag_count == 0
    tm.add_tag("a")
    tm.add_tag("b")
    assert tm.tag_count == 2


def test_get_all_tags(tm):
    tm.add_tag("x")
    tm.add_tag("y")
    tags = tm.get_all_tags()
    assert len(tags) == 2
    assert tags[0].name == "x"
    assert tags[1].name == "y"


def test_get_all_tag_names(tm):
    tm.add_tag("foo")
    tm.add_tag("bar")
    names = tm.get_all_tag_names()
    assert names == ["foo", "bar"]


def test_has_tag_case_insensitive(tm):
    tm.add_tag("Hello")
    assert tm.has_tag("hello") is True
    assert tm.has_tag("HELLO") is True
    assert tm.has_tag("nope") is False


def test_unbind_shortcut(tm_with_tags):
    tm, _ = tm_with_tags
    assert tm.get_tag("car").shortcut == "1"
    result = tm.unbind_shortcut("car")
    assert result is True
    assert tm.get_tag("car").shortcut == ""


def test_unbind_shortcut_nonexistent(tm):
    assert tm.unbind_shortcut("nope") is False


def test_bind_shortcut_nonexistent_tag(tm):
    assert tm.bind_shortcut("nope", "1") is False


def test_set_tag_color_nonexistent(tm):
    assert tm.set_tag_color("nope", "#000") is False


def test_rename_to_same_name(tm):
    tm.add_tag("cat")
    # Renaming to the same name (case-insensitive) should succeed
    result = tm.rename_tag("cat", "Cat")
    assert result is True


def test_add_tag_strips_whitespace(tm, library):
    tag = tm.add_tag("  spaced  ")
    assert tag is not None
    assert tag.name == "spaced"
    assert len(library) == 1


def test_shared_library_reference(tm, library):
    """TagManager operates on the same list object it was given."""
    tm.add_tag("a")
    tm.add_tag("b")
    assert len(library) == 2
    assert library[0].name == "a"
    assert library[1].name == "b"
