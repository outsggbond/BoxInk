"""Tests for utils.json_handler — project serialization, annotation/tag JSON round-trips."""

import json
import os


from data.annotation import Annotation
from data.image import ImageItem
from data.project import ProjectConfig
from data.tag import TagDefinition
from utils.json_handler import (
    annotation_from_json,
    annotation_to_json,
    load_project,
    save_project,
    tag_library_from_json,
    tag_library_to_json,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_sample_project():
    """Return a small but fully-populated ProjectConfig for round-trip tests."""
    ann1 = Annotation(x1=10, y1=20, x2=100, y2=200, label="car")
    ann2 = Annotation(
        x1=5, y1=5, x2=50, y2=50,
        label="person",
        polygon_points=[
            {"x": 5, "y": 5}, {"x": 50, "y": 5}, {"x": 50, "y": 50}, {"x": 5, "y": 50},
        ],
        annotation_type="polygon",
    )
    img = ImageItem(
        id="img-abc",
        name="scene.jpg",
        local_path="images/scene.jpg",
        width=1920,
        height=1080,
        annotations=[ann1, ann2],
        description="A street scene",
    )
    tags = [
        TagDefinition(name="car", color="#FF0000", shortcut="1"),
        TagDefinition(name="person", color="#00FF00", shortcut="2"),
    ]
    return ProjectConfig(
        project_name="Demo",
        project_dir="/tmp/demo",
        tag_library=tags,
        image_list=[img],
    )


# ===========================================================================
# save_project / load_project round-trip
# ===========================================================================

def test_save_and_load_roundtrip(tmp_path):
    """Full nested ProjectConfig should survive a save -> load cycle."""
    original = _make_sample_project()
    json_path = str(tmp_path / "project.json")

    save_project(original, json_path)
    assert os.path.isfile(json_path)

    loaded = load_project(json_path)
    assert loaded is not None
    assert loaded.project_name == "Demo"
    assert loaded.created_time == original.created_time

    # Tags preserved
    assert len(loaded.tag_library) == 2
    assert loaded.tag_library[0].name == "car"
    assert loaded.tag_library[1].shortcut == "2"

    # Images preserved
    assert len(loaded.image_list) == 1
    img = loaded.image_list[0]
    assert img.id == "img-abc"
    assert img.width == 1920
    assert img.description == "A street scene"

    # Annotations preserved (including polygon)
    assert len(img.annotations) == 2
    assert img.annotations[0].label == "car"
    assert img.annotations[1].is_polygon
    assert img.annotations[1].polygon_vertex_count == 4


def test_load_nonexistent_returns_none(tmp_path):
    """Loading a path that does not exist should return None."""
    result = load_project(str(tmp_path / "does_not_exist.json"))
    assert result is None


def test_load_corrupt_json_returns_none(tmp_path):
    """Loading a file with invalid JSON should return None."""
    bad_file = tmp_path / "corrupt.json"
    bad_file.write_text("{not valid json!!!", encoding="utf-8")

    result = load_project(str(bad_file))
    assert result is None


# ===========================================================================
# annotation_to_json / annotation_from_json
# ===========================================================================

def test_annotation_to_json_from_json_roundtrip():
    """A rect Annotation should survive JSON string round-trip."""
    ann = Annotation(x1=10, y1=20, x2=300, y2=400, label="bus")
    json_str = annotation_to_json(ann)

    restored = annotation_from_json(json_str)
    assert restored is not None
    assert restored.x1 == 10
    assert restored.y1 == 20
    assert restored.x2 == 300
    assert restored.y2 == 400
    assert restored.label == "bus"


def test_annotation_from_json_invalid_returns_none():
    """Invalid JSON string should return None from annotation_from_json."""
    assert annotation_from_json("not json") is None
    assert annotation_from_json("{}") is None  # missing required keys


# ===========================================================================
# tag_library_to_json / tag_library_from_json
# ===========================================================================

def test_tag_library_to_json_from_json_roundtrip():
    """A list of TagDefinitions should survive JSON string round-trip."""
    tags = [
        TagDefinition(name="cat", color="#ABCDEF", shortcut="c"),
        TagDefinition(name="dog", color="#112233"),
    ]
    json_str = tag_library_to_json(tags)

    restored = tag_library_from_json(json_str)
    assert len(restored) == 2
    assert restored[0].name == "cat"
    assert restored[0].color == "#ABCDEF"
    assert restored[0].shortcut == "c"
    assert restored[1].name == "dog"
    assert restored[1].shortcut == ""
