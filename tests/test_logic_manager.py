"""Tests for ProjectManager in logic.manager."""

import os
import json
import pytest

from logic.manager import ProjectManager
from data.annotation import Annotation


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mgr():
    """Fresh ProjectManager with no project loaded."""
    return ProjectManager()


@pytest.fixture
def fake_image(tmp_path):
    """Create a minimal valid image file on disk and return its path."""
    img_path = tmp_path / "test_img.jpg"
    # Minimal JPEG: SOI + APP0 + EOI
    img_path.write_bytes(
        b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9"
    )
    return str(img_path)


@pytest.fixture
def created_project(mgr, tmp_path):
    """Create a project via ProjectManager and return (mgr, project_dir)."""
    root = str(tmp_path / "roots")
    os.makedirs(root, exist_ok=True)
    mgr.create_project("myproject", root)
    return mgr, os.path.join(root, "myproject")


@pytest.fixture
def project_with_images(mgr, tmp_path, fake_image):
    """Create a project and import 3 identical fake images (distinct content)."""
    root = str(tmp_path / "roots")
    os.makedirs(root, exist_ok=True)
    mgr.create_project("img_project", root)

    # Create 3 distinct image files by writing different content
    paths = []
    for i in range(3):
        p = tmp_path / f"photo_{i}.jpg"
        p.write_bytes(
            b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
            + bytes([i]) * 64
            + b"\xff\xd9"
        )
        paths.append(str(p))

    mgr.import_images(paths)
    return mgr


# ---------------------------------------------------------------------------
# 1. test_create_project_creates_dirs
# ---------------------------------------------------------------------------

def test_create_project_creates_dirs(mgr, tmp_path):
    root = str(tmp_path / "roots")
    os.makedirs(root, exist_ok=True)
    result = mgr.create_project("proj", root)
    assert result is True

    proj_dir = os.path.join(root, "proj")
    for sub in ("images", "annotations", "exports", "cache"):
        assert os.path.isdir(os.path.join(proj_dir, sub))

    # project.json must exist
    assert os.path.isfile(os.path.join(proj_dir, "project.json"))


# ---------------------------------------------------------------------------
# 2. test_create_project_sets_dirty
# ---------------------------------------------------------------------------

def test_create_project_sets_dirty(mgr, tmp_path):
    root = str(tmp_path / "roots")
    os.makedirs(root, exist_ok=True)
    mgr.create_project("proj", root)
    assert mgr.is_dirty is True
    assert mgr.current_project is not None
    assert mgr.current_project.project_name == "proj"


# ---------------------------------------------------------------------------
# 3. test_load_project_valid
# ---------------------------------------------------------------------------

def test_load_project_valid(created_project):
    mgr, proj_dir = created_project
    json_path = os.path.join(proj_dir, "project.json")

    # Save then reload
    mgr.save_current_project()
    assert mgr.is_dirty is False

    mgr2 = ProjectManager()
    result = mgr2.load_project(json_path)
    assert result is True
    assert mgr2.current_project.project_name == "myproject"
    assert mgr2.is_dirty is False
    assert mgr2.current_image_index == -1  # no images


# ---------------------------------------------------------------------------
# 4. test_load_project_nonexistent_returns_false
# ---------------------------------------------------------------------------

def test_load_project_nonexistent_returns_false(mgr, tmp_path):
    result = mgr.load_project(str(tmp_path / "nonexistent.json"))
    assert result is False
    assert mgr.current_project is None


# ---------------------------------------------------------------------------
# 5. test_switch_image_next_prev
# ---------------------------------------------------------------------------

def test_switch_image_next_prev(project_with_images):
    mgr = project_with_images
    assert mgr.current_image_index == 0

    # Next
    img = mgr.switch_image(1)
    assert img is not None
    assert mgr.current_image_index == 1

    # Next again
    img = mgr.switch_image(1)
    assert img is not None
    assert mgr.current_image_index == 2

    # Prev
    img = mgr.switch_image(-1)
    assert img is not None
    assert mgr.current_image_index == 1


# ---------------------------------------------------------------------------
# 6. test_switch_image_bounds_clamped
# ---------------------------------------------------------------------------

def test_switch_image_bounds_clamped(project_with_images):
    mgr = project_with_images
    # Already at 0, going prev should clamp
    img = mgr.switch_image(-1)
    assert img is not None
    assert mgr.current_image_index == 0

    # Jump to last
    mgr.switch_to_image(2)
    # Going next should clamp at last index
    img = mgr.switch_image(1)
    assert img is not None
    assert mgr.current_image_index == 2


# ---------------------------------------------------------------------------
# 7. test_add_annotation_auto_registers_tag
# ---------------------------------------------------------------------------

def test_add_annotation_auto_registers_tag(project_with_images):
    mgr = project_with_images
    assert mgr.tag_manager.has_tag("newlabel") is False

    ann = mgr.add_annotation(10, 20, 100, 200, "newlabel")
    assert ann is not None
    assert ann.label == "newlabel"
    assert mgr.tag_manager.has_tag("newlabel") is True


# ---------------------------------------------------------------------------
# 8. test_add_annotation_normalizes
# ---------------------------------------------------------------------------

def test_add_annotation_normalizes(project_with_images):
    mgr = project_with_images
    # Pass inverted coordinates
    ann = mgr.add_annotation(200, 300, 10, 20, "cat")
    assert ann is not None
    assert ann.x1 <= ann.x2
    assert ann.y1 <= ann.y2
    assert ann.x1 == 10
    assert ann.y1 == 20
    assert ann.x2 == 200
    assert ann.y2 == 300


# ---------------------------------------------------------------------------
# 9. test_remove_annotation
# ---------------------------------------------------------------------------

def test_remove_annotation(project_with_images):
    mgr = project_with_images
    img = mgr.get_current_image()

    # Add two annotations directly
    img.annotations.append(Annotation(x1=0, y1=0, x2=10, y2=10, label="a"))
    img.annotations.append(Annotation(x1=20, y1=20, x2=30, y2=30, label="b"))
    assert len(img.annotations) == 2

    removed = mgr.remove_annotation(0)
    assert removed is not None
    assert removed.label == "a"
    assert len(img.annotations) == 1
    assert mgr.is_dirty is True


# ---------------------------------------------------------------------------
# 10. test_update_annotation_label
# ---------------------------------------------------------------------------

def test_update_annotation_label(project_with_images):
    mgr = project_with_images
    img = mgr.get_current_image()
    img.annotations.append(Annotation(x1=0, y1=0, x2=10, y2=10, label="old"))

    result = mgr.update_annotation_label(0, "newtag")
    assert result is True
    assert img.annotations[0].label == "newtag"
    assert mgr.tag_manager.has_tag("newtag") is True


# ---------------------------------------------------------------------------
# 11. test_update_description_strips_whitespace
# ---------------------------------------------------------------------------

def test_update_description_strips_whitespace(project_with_images):
    mgr = project_with_images
    mgr.update_description("   hello world   ")
    img = mgr.get_current_image()
    assert img.description == "hello world"

    mgr.update_description("")
    assert img.description == ""

    mgr.update_description(None)
    assert img.description == ""


# ---------------------------------------------------------------------------
# 12. test_import_annotations_from_parsed_append_mode
# ---------------------------------------------------------------------------

def test_import_annotations_from_parsed_append_mode(project_with_images):
    mgr = project_with_images
    img = mgr.get_current_image()
    img.annotations.append(Annotation(x1=0, y1=0, x2=5, y2=5, label="existing"))

    basename = os.path.splitext(img.name)[0]
    parsed = {
        basename: [
            Annotation(x1=10, y1=10, x2=50, y2=50, label="imported"),
        ]
    }
    count = mgr.import_annotations_from_parsed(parsed, mode="append")
    assert count == 1
    assert len(img.annotations) == 2
    assert img.annotations[0].label == "existing"
    assert img.annotations[1].label == "imported"


# ---------------------------------------------------------------------------
# 13. test_import_annotations_from_parsed_replace_mode
# ---------------------------------------------------------------------------

def test_import_annotations_from_parsed_replace_mode(project_with_images):
    mgr = project_with_images
    img = mgr.get_current_image()
    img.annotations.append(Annotation(x1=0, y1=0, x2=5, y2=5, label="old"))

    basename = os.path.splitext(img.name)[0]
    parsed = {
        basename: [
            Annotation(x1=10, y1=10, x2=50, y2=50, label="replaced"),
        ]
    }
    count = mgr.import_annotations_from_parsed(parsed, mode="replace")
    assert count == 1
    assert len(img.annotations) == 1
    assert img.annotations[0].label == "replaced"


# ---------------------------------------------------------------------------
# 14. test_get_statistics
# ---------------------------------------------------------------------------

def test_get_statistics(project_with_images):
    mgr = project_with_images

    # Add annotations to different images
    imgs = mgr.current_project.image_list
    imgs[0].annotations.append(Annotation(x1=0, y1=0, x2=10, y2=10, label="cat"))
    imgs[0].annotations.append(Annotation(x1=20, y1=20, x2=30, y2=30, label="dog"))
    imgs[1].annotations.append(Annotation(x1=0, y1=0, x2=10, y2=10, label="cat"))

    stats = mgr.get_statistics()
    assert stats["total_images"] == 3
    assert stats["total_annotations"] == 3
    assert stats["per_label"]["cat"] == 2
    assert stats["per_label"]["dog"] == 1


# ---------------------------------------------------------------------------
# 15. test_auto_annotate_from_detections
# ---------------------------------------------------------------------------

def test_auto_annotate_from_detections(project_with_images):
    mgr = project_with_images

    detections = [
        Annotation(x1=10, y1=10, x2=50, y2=50, label="detected_obj"),
        Annotation(x1=60, y1=60, x2=120, y2=120, label="cat"),
    ]
    added = mgr.auto_annotate_from_detections(detections)
    assert added == 2

    img = mgr.get_current_image()
    assert len(img.annotations) == 2
    assert img.annotations[0].label == "detected_obj"
    assert img.annotations[1].label == "cat"

    # New tag should be auto-registered
    assert mgr.tag_manager.has_tag("detected_obj") is True
    assert mgr.is_dirty is True


# ---------------------------------------------------------------------------
# Additional edge-case tests
# ---------------------------------------------------------------------------

def test_switch_to_image_valid(project_with_images):
    mgr = project_with_images
    img = mgr.switch_to_image(2)
    assert img is not None
    assert mgr.current_image_index == 2


def test_switch_to_image_out_of_bounds(project_with_images):
    mgr = project_with_images
    img = mgr.switch_to_image(999)
    assert img is None
    assert mgr.current_image_index == 0  # unchanged


def test_delete_current_image(project_with_images):
    mgr = project_with_images
    assert len(mgr.current_project.image_list) == 3

    result = mgr.delete_current_image()
    assert result is not None
    assert len(mgr.current_project.image_list) == 2
    assert mgr.current_image_index == 0


def test_get_current_image_no_project(mgr):
    assert mgr.get_current_image() is None


def test_save_current_project_no_project(mgr):
    # Should not raise
    mgr.save_current_project()
    assert mgr.is_dirty is False


def test_add_annotation_no_image(mgr, tmp_path):
    root = str(tmp_path / "roots")
    os.makedirs(root, exist_ok=True)
    mgr.create_project("empty", root)
    # No images imported
    ann = mgr.add_annotation(0, 0, 10, 10, "tag")
    assert ann is None


def test_import_images_sets_current_index(mgr, tmp_path, fake_image):
    root = str(tmp_path / "roots")
    os.makedirs(root, exist_ok=True)
    mgr.create_project("proj", root)
    assert mgr.current_image_index == -1

    count = mgr.import_images([fake_image])
    assert count == 1
    assert mgr.current_image_index == 0


def test_import_annotations_md5_matching(project_with_images):
    """Three-level matching: match by img.id (MD5 hash)."""
    mgr = project_with_images
    img = mgr.current_project.image_list[0]
    # Match by MD5 id
    parsed = {
        img.id: [Annotation(x1=5, y1=5, x2=55, y2=55, label="md5matched")]
    }
    count = mgr.import_annotations_from_parsed(parsed)
    assert count == 1
    assert img.annotations[-1].label == "md5matched"
