"""Tests for the Annotation dataclass in data.annotation."""

import pytest
from data.annotation import Annotation


# ---------------------------------------------------------------------------
# Basic creation
# ---------------------------------------------------------------------------

def test_basic_rect_creation():
    ann = Annotation(x1=10, y1=20, x2=100, y2=200, label="cat")
    assert ann.x1 == 10
    assert ann.y1 == 20
    assert ann.x2 == 100
    assert ann.y2 == 200
    assert ann.label == "cat"
    assert ann.annotation_type == "rect"
    assert ann.polygon_points is None


# ---------------------------------------------------------------------------
# Serialisation round-trip
# ---------------------------------------------------------------------------

def test_to_dict_from_dict_roundtrip():
    ann = Annotation(x1=5, y1=15, x2=50, y2=150, label="dog")
    d = ann.to_dict()
    restored = Annotation.from_dict(d)
    assert restored.x1 == ann.x1
    assert restored.y1 == ann.y1
    assert restored.x2 == ann.x2
    assert restored.y2 == ann.y2
    assert restored.label == ann.label
    assert restored.annotation_type == ann.annotation_type


def test_from_dict_minimal():
    """from_dict must use direct key access for required fields, not .get()."""
    d = {"x1": 0, "y1": 0, "x2": 10, "y2": 10, "label": "min"}
    ann = Annotation.from_dict(d)
    assert ann.x1 == 0
    assert ann.y1 == 0
    assert ann.x2 == 10
    assert ann.y2 == 10
    assert ann.label == "min"


# ---------------------------------------------------------------------------
# Geometric properties
# ---------------------------------------------------------------------------

def test_width_height_center_area():
    ann = Annotation(x1=10, y1=20, x2=30, y2=60, label="box")
    assert ann.width == 20
    assert ann.height == 40
    assert ann.center_x == 20.0
    assert ann.center_y == 40.0
    assert ann.area == 800


# ---------------------------------------------------------------------------
# Normalize
# ---------------------------------------------------------------------------

def test_normalize_swaps_coords():
    ann = Annotation(x1=100, y1=200, x2=10, y2=20, label="flipped")
    ann.normalize()
    assert ann.x1 == 10
    assert ann.y1 == 20
    assert ann.x2 == 100
    assert ann.y2 == 200


def test_normalize_already_correct():
    ann = Annotation(x1=10, y1=20, x2=100, y2=200, label="ok")
    ann.normalize()
    assert ann.x1 == 10
    assert ann.y1 == 20
    assert ann.x2 == 100
    assert ann.y2 == 200


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def test_is_valid_rect():
    ann = Annotation(x1=0, y1=0, x2=10, y2=10, label="v")
    assert ann.is_valid() is True


def test_is_valid_rect_zero_size():
    ann = Annotation(x1=5, y1=5, x2=5, y2=10, label="flat")
    assert ann.is_valid() is False


# ---------------------------------------------------------------------------
# Clamp
# ---------------------------------------------------------------------------

def test_clamp_to_bounds():
    ann = Annotation(x1=-5, y1=-10, x2=500, y2=600, label="out")
    ann.clamp(200, 300)
    assert ann.x1 == 0
    assert ann.y1 == 0
    assert ann.x2 == 199  # img_w - 1
    assert ann.y2 == 299  # img_h - 1


# ---------------------------------------------------------------------------
# Polygon tests
# ---------------------------------------------------------------------------

def test_polygon_creation_via_factory():
    pts = [{"x": 0, "y": 0}, {"x": 10, "y": 0}, {"x": 5, "y": 10}]
    ann = Annotation.create_polygon_annotation(pts, "tri")
    assert ann.annotation_type == "polygon"
    assert ann.polygon_points == pts
    assert ann.label == "tri"
    assert ann.x1 == 0
    assert ann.y1 == 0
    assert ann.x2 == 10
    assert ann.y2 == 10


def test_polygon_is_polygon_property():
    pts = [{"x": 0, "y": 0}, {"x": 10, "y": 0}, {"x": 5, "y": 10}]
    ann = Annotation.create_polygon_annotation(pts, "tri")
    assert ann.is_polygon is True

    rect = Annotation(x1=0, y1=0, x2=10, y2=10, label="r")
    assert rect.is_polygon is False


def test_polygon_to_dict_includes_points():
    pts = [{"x": 1, "y": 2}, {"x": 3, "y": 4}, {"x": 5, "y": 6}]
    ann = Annotation.create_polygon_annotation(pts, "tri")
    d = ann.to_dict()
    assert "polygon_points" in d
    assert d["polygon_points"] == pts
    assert d["annotation_type"] == "polygon"


def test_polygon_from_dict_roundtrip():
    pts = [{"x": 1, "y": 2}, {"x": 3, "y": 4}, {"x": 5, "y": 6}]
    ann = Annotation.create_polygon_annotation(pts, "tri")
    d = ann.to_dict()
    restored = Annotation.from_dict(d)
    assert restored.polygon_points == pts
    assert restored.annotation_type == "polygon"
    assert restored.is_polygon is True


def test_polygon_get_point_list():
    pts = [{"x": 10, "y": 20}, {"x": 30, "y": 40}, {"x": 50, "y": 60}]
    ann = Annotation.create_polygon_annotation(pts, "tri")
    result = ann.get_polygon_point_list()
    assert result == [(10, 20), (30, 40), (50, 60)]


def test_polygon_update_bbox_from_polygon():
    ann = Annotation.create_polygon_annotation(
        [{"x": 0, "y": 0}, {"x": 10, "y": 0}, {"x": 5, "y": 10}],
        "tri",
    )
    # Mutate the polygon points in-place and recompute bbox
    ann.polygon_points = [
        {"x": 20, "y": 30},
        {"x": 80, "y": 30},
        {"x": 50, "y": 90},
    ]
    ann.update_bounding_box_from_polygon()
    assert ann.x1 == 20
    assert ann.y1 == 30
    assert ann.x2 == 80
    assert ann.y2 == 90


def test_polygon_factory_rejects_less_than_3_points():
    with pytest.raises(ValueError):
        Annotation.create_polygon_annotation(
            [{"x": 0, "y": 0}, {"x": 1, "y": 1}],
            "line",
        )


def test_create_polygon_annotation_minimal():
    """Factory with exactly 3 points — the minimum valid polygon."""
    pts = [{"x": 0, "y": 0}, {"x": 1, "y": 0}, {"x": 0, "y": 1}]
    ann = Annotation.create_polygon_annotation(pts, "min")
    assert ann.polygon_vertex_count == 3
    assert ann.is_valid() is True
