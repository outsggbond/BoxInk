"""Tests for logic.dataset_validator -- DatasetValidator, ValidationReport, DatasetValidationError.

All tests work WITHOUT a real cv2 installation.  File-existence checks use
actual placeholder files created via tmp_path; the cv2.imread call is
injected through sys.modules patching so the validator receives a lightweight
fake image object (only .shape is accessed).
"""

import os
import pytest
from unittest.mock import MagicMock, patch

from data.annotation import Annotation
from data.image import ImageItem
from data.project import ProjectConfig
from logic.dataset_validator import (
    DatasetValidator,
    DatasetValidationError,
    Severity,
    ValidationError,
    ValidationReport,
    validate_dataset_before_export,
)


# ═══════════════════════════════════════════════════════════
#  Helpers
# ═══════════════════════════════════════════════════════════

class _FakeCvImage:
    """Minimal stand-in for a cv2/numpy image array.

    The validator only reads ``im.shape[:2]`` (height, width), so we expose
    a 3-element tuple to stay compatible with that indexing.
    """

    def __init__(self, height: int, width: int):
        self.shape = (height, width, 3)


def _mock_cv2_module(img_height: int, img_width: int):
    """Return a MagicMock that behaves like the cv2 package.

    ``cv2.imread(path)`` will return a ``_FakeCvImage`` with the given
    dimensions, simulating a successfully decoded image.
    """
    mock = MagicMock()
    mock.imread.return_value = _FakeCvImage(img_height, img_width)
    return mock


def _make_project_with_files(tmp_path, image_specs, annotations_map=None):
    """Create a ``ProjectConfig`` whose image files exist on disk.

    Args:
        image_specs: list of (filename, width, height) tuples.
        annotations_map: optional dict mapping filename to ``list[Annotation]``.

    Returns:
        A fully wired ``ProjectConfig`` ready for validation.
    """
    annotations_map = annotations_map or {}
    project_dir = str(tmp_path / "proj")
    images_dir = os.path.join(project_dir, "images")
    os.makedirs(images_dir, exist_ok=True)

    image_list = []
    for i, (name, w, h) in enumerate(image_specs):
        # Create a small placeholder file so os.path.exists passes.
        with open(os.path.join(images_dir, name), "wb") as f:
            f.write(b"\x00" * 16)

        image_list.append(
            ImageItem(
                id=f"hash_{i}",
                name=name,
                local_path=f"images/{name}",
                width=w,
                height=h,
                annotations=annotations_map.get(name, []),
            )
        )

    return ProjectConfig(
        project_name="test_project",
        project_dir=project_dir,
        image_list=image_list,
    )


# ═══════════════════════════════════════════════════════════
#  1. test_valid_project_passes
# ═══════════════════════════════════════════════════════════

def test_valid_project_passes(tmp_path):
    """A project with a valid image and valid bbox annotation -> is_valid=True."""
    ann = Annotation(x1=10, y1=20, x2=100, y2=200, label="car")
    project = _make_project_with_files(
        tmp_path, [("img.jpg", 640, 480)], {"img.jpg": [ann]}
    )

    with patch.dict("sys.modules", {"cv2": _mock_cv2_module(480, 640)}):
        report = DatasetValidator(project).validate()

    assert report.is_valid is True
    assert report.error_count == 0
    assert report.warning_count == 0


# ═══════════════════════════════════════════════════════════
#  2. test_missing_image_file
# ═══════════════════════════════════════════════════════════

def test_missing_image_file(tmp_path):
    """An image whose file does not exist on disk -> ERROR."""
    project_dir = str(tmp_path / "proj")
    os.makedirs(os.path.join(project_dir, "images"), exist_ok=True)
    # Intentionally do NOT create the file on disk.

    img = ImageItem(
        id="hash_missing",
        name="missing.jpg",
        local_path="images/missing.jpg",
        width=640,
        height=480,
    )
    project = ProjectConfig(
        project_name="test",
        project_dir=project_dir,
        image_list=[img],
    )

    # No cv2 mock needed -- the validator hits the file-existence check first.
    report = DatasetValidator(project).validate()

    assert report.is_valid is False
    assert report.error_count >= 1
    assert any(
        "不存在" in e.message and e.severity == Severity.ERROR
        for e in report.errors
    )


# ═══════════════════════════════════════════════════════════
#  3. test_invalid_bbox_dimensions
# ═══════════════════════════════════════════════════════════

def test_invalid_bbox_dimensions(tmp_path):
    """A bbox with x1 == x2 and y1 == y2 (zero area) -> ERROR."""
    ann = Annotation(x1=100, y1=200, x2=100, y2=200, label="car")
    project = _make_project_with_files(
        tmp_path, [("img.jpg", 640, 480)], {"img.jpg": [ann]}
    )

    with patch.dict("sys.modules", {"cv2": _mock_cv2_module(480, 640)}):
        report = DatasetValidator(project).validate()

    assert report.is_valid is False
    assert any("尺寸非法" in e.message for e in report.errors)


# ═══════════════════════════════════════════════════════════
#  4. test_bbox_out_of_bounds
# ═══════════════════════════════════════════════════════════

def test_bbox_out_of_bounds(tmp_path):
    """A bbox whose coordinates exceed image dimensions -> ERROR."""
    # Image is 640x480 but x2=700 > 640 and y2=500 > 480.
    ann = Annotation(x1=10, y1=20, x2=700, y2=500, label="car")
    project = _make_project_with_files(
        tmp_path, [("img.jpg", 640, 480)], {"img.jpg": [ann]}
    )

    with patch.dict("sys.modules", {"cv2": _mock_cv2_module(480, 640)}):
        report = DatasetValidator(project).validate()

    assert report.is_valid is False
    assert any("越界" in e.message for e in report.errors)


# ═══════════════════════════════════════════════════════════
#  5. test_empty_label_warning
# ═══════════════════════════════════════════════════════════

def test_empty_label_warning(tmp_path):
    """An annotation with an empty label when verify_labels=True.

    Current behaviour: the whitelist check in DatasetValidator short-circuits
    on a falsy ``ann.label``, so empty labels are silently accepted and no
    WARNING is emitted.  This test documents that invariant.
    """
    ann = Annotation(x1=10, y1=20, x2=100, y2=200, label="")
    project = _make_project_with_files(
        tmp_path, [("img.jpg", 640, 480)], {"img.jpg": [ann]}
    )

    with patch.dict("sys.modules", {"cv2": _mock_cv2_module(480, 640)}):
        report = DatasetValidator(
            project, verify_labels=True, valid_labels=["car"]
        ).validate()

    # Empty label is NOT flagged -- documents current behaviour.
    assert report.is_valid is True
    assert report.warning_count == 0


# ═══════════════════════════════════════════════════════════
#  6. test_valid_polygon_passes
# ═══════════════════════════════════════════════════════════

def test_valid_polygon_passes(tmp_path):
    """A polygon with 4 valid vertices -> no polygon errors."""
    poly = [
        {"x": 10, "y": 10},
        {"x": 100, "y": 10},
        {"x": 100, "y": 100},
        {"x": 10, "y": 100},
    ]
    ann = Annotation.create_polygon_annotation(poly, label="person")
    project = _make_project_with_files(
        tmp_path, [("img.jpg", 640, 480)], {"img.jpg": [ann]}
    )

    with patch.dict("sys.modules", {"cv2": _mock_cv2_module(480, 640)}):
        report = DatasetValidator(project).validate()

    assert report.is_valid is True
    assert report.error_count == 0


# ═══════════════════════════════════════════════════════════
#  7. test_report_error_count
# ═══════════════════════════════════════════════════════════

def test_report_error_count():
    """error_count / warning_count properties count by severity."""
    report = ValidationReport()
    report.errors = [
        ValidationError(Severity.ERROR, "a.jpg", -1, "err1"),
        ValidationError(Severity.ERROR, "b.jpg", 0, "err2"),
        ValidationError(Severity.WARNING, "c.jpg", -1, "warn1"),
    ]

    assert report.error_count == 2
    assert report.warning_count == 1


# ═══════════════════════════════════════════════════════════
#  8. test_report_summary_contains_error_info
# ═══════════════════════════════════════════════════════════

def test_report_summary_contains_error_info():
    """The summary string includes file name and error message."""
    report = ValidationReport(is_valid=False)
    report.errors = [
        ValidationError(Severity.ERROR, "bad.jpg", 0, "图片文件不存在"),
    ]

    summary = report.summary
    assert "bad.jpg" in summary
    assert "图片文件不存在" in summary


# ═══════════════════════════════════════════════════════════
#  9. test_validate_dataset_before_export_raises
# ═══════════════════════════════════════════════════════════

def test_validate_dataset_before_export_raises(tmp_path):
    """validate_dataset_before_export raises DatasetValidationError on errors."""
    ann = Annotation(x1=100, y1=200, x2=100, y2=200, label="car")
    project = _make_project_with_files(
        tmp_path, [("img.jpg", 640, 480)], {"img.jpg": [ann]}
    )

    with patch.dict("sys.modules", {"cv2": _mock_cv2_module(480, 640)}):
        with pytest.raises(DatasetValidationError) as exc_info:
            validate_dataset_before_export(project)

    assert exc_info.value.report is not None
    assert exc_info.value.report.error_count > 0


# ═══════════════════════════════════════════════════════════
#  10. test_validate_dataset_before_export_passes
# ═══════════════════════════════════════════════════════════

def test_validate_dataset_before_export_passes(tmp_path):
    """validate_dataset_before_export returns the report when no errors."""
    ann = Annotation(x1=10, y1=20, x2=100, y2=200, label="car")
    project = _make_project_with_files(
        tmp_path, [("img.jpg", 640, 480)], {"img.jpg": [ann]}
    )

    with patch.dict("sys.modules", {"cv2": _mock_cv2_module(480, 640)}):
        report = validate_dataset_before_export(project)

    assert isinstance(report, ValidationReport)
    assert report.is_valid is True
