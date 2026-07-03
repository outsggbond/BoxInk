"""Tests for logic.export — factory function and CaptionExporter output."""

import json
import os

import pytest

from data.annotation import Annotation
from data.image import ImageItem
from data.project import ProjectConfig
from data.tag import TagDefinition
from logic.export import (
    BaseExporter,
    CaptionExporter,
    CocoExporter,
    VocExporter,
    YoloExporter,
    create_exporter,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def export_project(tmp_path):
    """Minimal project with one image file and one rect annotation.

    The dummy JPEG is written to disk so that exporters that check
    os.path.exists(img_path) will find it.
    """
    project_dir = str(tmp_path / "proj")
    images_dir = os.path.join(project_dir, "images")
    os.makedirs(images_dir, exist_ok=True)

    # Write a minimal JPEG file (smallest valid JFIF)
    img_path = os.path.join(images_dir, "photo.jpg")
    jpeg_bytes = (
        b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
        b"\xff\xd9"
    )
    with open(img_path, "wb") as f:
        f.write(jpeg_bytes)

    ann = Annotation(x1=50, y1=50, x2=200, y2=150, label="car")
    img = ImageItem(
        id="abc123",
        name="photo.jpg",
        local_path="images/photo.jpg",
        width=640,
        height=480,
        annotations=[ann],
        description="A red car on the street.",
    )
    return ProjectConfig(
        project_name="export_test",
        project_dir=project_dir,
        tag_library=[TagDefinition(name="car", color="#FF0000")],
        image_list=[img],
    )


# ===========================================================================
# create_exporter — factory tests
# ===========================================================================

def test_create_exporter_yolo(export_project, tmp_path):
    out = str(tmp_path / "out_yolo")
    exporter = create_exporter("yolo", export_project, out)
    assert isinstance(exporter, YoloExporter)


def test_create_exporter_voc(export_project, tmp_path):
    out = str(tmp_path / "out_voc")
    exporter = create_exporter("voc", export_project, out)
    assert isinstance(exporter, VocExporter)


def test_create_exporter_coco(export_project, tmp_path):
    out = str(tmp_path / "out_coco")
    exporter = create_exporter("coco", export_project, out)
    assert isinstance(exporter, CocoExporter)


def test_create_exporter_caption(export_project, tmp_path):
    out = str(tmp_path / "out_cap")
    exporter = create_exporter("caption", export_project, out)
    assert isinstance(exporter, CaptionExporter)


def test_create_exporter_unknown_returns_none(export_project, tmp_path):
    out = str(tmp_path / "out_unk")
    exporter = create_exporter("parquet", export_project, out)
    assert exporter is None


# ===========================================================================
# CaptionExporter behaviour
# ===========================================================================

def test_caption_exporter_always_valid(export_project, tmp_path):
    """CaptionExporter.validate() must always return True."""
    out = str(tmp_path / "out")
    exporter = create_exporter("caption", export_project, out)
    assert exporter.validate() is True


def test_caption_export_creates_json(export_project, tmp_path):
    """CaptionExporter.export() should create captions.json with correct structure."""
    out = str(tmp_path / "out")
    exporter = create_exporter("caption", export_project, out)

    count = exporter.export()
    assert count == 1

    json_path = os.path.join(out, "captions.json")
    assert os.path.isfile(json_path)

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert isinstance(data, list)
    assert len(data) == 1
    assert data[0]["file_name"] == "photo.jpg"
    assert data[0]["caption"] == "A red car on the street."
