"""Tests for logic.import_annotations — format detection and annotation parsers."""

import json


from data.annotation import Annotation
from logic.import_annotations import (
    auto_detect_format,
    parse_coco_json,
    parse_voc_xml,
    parse_yolo_label,
)


# ===========================================================================
# auto_detect_format
# ===========================================================================

def test_auto_detect_yolo(tmp_path):
    """A labels/ directory with >= 2 .txt files should detect 'yolo'."""
    labels_dir = tmp_path / "labels"
    labels_dir.mkdir()
    (labels_dir / "img1.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    (labels_dir / "img2.txt").write_text("1 0.3 0.3 0.1 0.1\n")

    assert auto_detect_format(str(tmp_path)) == "yolo"


def test_auto_detect_voc(tmp_path):
    """An Annotations/ directory containing .xml files should detect 'voc'."""
    ann_dir = tmp_path / "Annotations"
    ann_dir.mkdir()
    (ann_dir / "img1.xml").write_text("<annotation/>")

    assert auto_detect_format(str(tmp_path)) == "voc"


def test_auto_detect_coco(tmp_path):
    """Presence of annotations.json should detect 'coco'."""
    coco = {"images": [], "annotations": [], "categories": []}
    (tmp_path / "annotations.json").write_text(json.dumps(coco))

    assert auto_detect_format(str(tmp_path)) == "coco"


def test_auto_detect_none(tmp_path):
    """An empty directory should return None."""
    assert auto_detect_format(str(tmp_path)) is None


# ===========================================================================
# parse_yolo_label
# ===========================================================================

def test_parse_yolo_detect(tmp_path):
    """5-token lines (class cx cy w h) should be parsed as rect annotations."""
    label_file = tmp_path / "test.txt"
    # class=0, cx=0.5, cy=0.5, w=0.4, h=0.6  on a 100x200 image
    label_file.write_text("0 0.5 0.5 0.4 0.6\n")

    anns = parse_yolo_label(str(label_file), img_w=100, img_h=200, class_names=["car"])

    assert len(anns) == 1
    ann = anns[0]
    assert ann.label == "car"
    # x1 = (0.5 - 0.2) * 100 = 30,  x2 = (0.5 + 0.2) * 100 = 70
    # y1 = (0.5 - 0.3) * 200 = 40,  y2 = (0.5 + 0.3) * 200 = 160
    assert ann.x1 == 30
    assert ann.y1 == 40
    assert ann.x2 == 70
    assert ann.y2 == 160
    assert not ann.is_polygon


def test_parse_yolo_seg(tmp_path):
    """7+ token lines (class x1 y1 x2 y2 ...) should be parsed as polygon annotations."""
    label_file = tmp_path / "test.txt"
    # class=1, 4 polygon vertices (normalized) on a 100x100 image
    label_file.write_text("1 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9\n")

    anns = parse_yolo_label(str(label_file), img_w=100, img_h=100, class_names=["bg", "rect"])

    assert len(anns) == 1
    ann = anns[0]
    assert ann.label == "rect"
    assert ann.is_polygon
    pts = ann.get_polygon_point_list()
    assert len(pts) == 4
    assert pts[0] == (10, 10)
    assert pts[1] == (90, 10)


def test_parse_yolo_empty_file(tmp_path):
    """An empty label file should return an empty list."""
    label_file = tmp_path / "empty.txt"
    label_file.write_text("")

    anns = parse_yolo_label(str(label_file), img_w=100, img_h=100)
    assert anns == []


# ===========================================================================
# parse_voc_xml
# ===========================================================================

def test_parse_voc_xml_basic(tmp_path):
    """Minimal VOC XML should yield filename and correct annotations."""
    xml_content = """\
<annotation>
  <filename>test.jpg</filename>
  <size>
    <width>640</width>
    <height>480</height>
    <depth>3</depth>
  </size>
  <object>
    <name>cat</name>
    <bndbox>
      <xmin>100</xmin>
      <ymin>50</ymin>
      <xmax>300</xmax>
      <ymax>250</ymax>
    </bndbox>
  </object>
  <object>
    <name>dog</name>
    <bndbox>
      <xmin>400</xmin>
      <ymin>100</ymin>
      <xmax>600</xmax>
      <ymax>400</ymax>
    </bndbox>
  </object>
</annotation>"""
    xml_file = tmp_path / "test.xml"
    xml_file.write_text(xml_content, encoding="utf-8")

    filename, anns = parse_voc_xml(str(xml_file))

    assert filename == "test.jpg"
    assert len(anns) == 2

    assert anns[0].label == "cat"
    assert anns[0].x1 == 100
    assert anns[0].y1 == 50
    assert anns[0].x2 == 300
    assert anns[0].y2 == 250

    assert anns[1].label == "dog"
    assert anns[1].x1 == 400
    assert anns[1].x2 == 600


# ===========================================================================
# parse_coco_json
# ===========================================================================

def test_parse_coco_json_basic(tmp_path):
    """COCO JSON with bbox-only annotations should parse correctly."""
    coco = {
        "images": [
            {"id": 1, "file_name": "img1.jpg", "width": 800, "height": 600},
        ],
        "categories": [
            {"id": 1, "name": "person"},
            {"id": 2, "name": "car"},
        ],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [10, 20, 100, 200],
                "segmentation": [],
                "area": 20000,
                "iscrowd": 0,
            },
            {
                "id": 2,
                "image_id": 1,
                "category_id": 2,
                "bbox": [300, 100, 150, 80],
                "segmentation": [],
                "area": 12000,
                "iscrowd": 0,
            },
        ],
    }
    json_file = tmp_path / "annotations.json"
    json_file.write_text(json.dumps(coco), encoding="utf-8")

    result = parse_coco_json(str(json_file))

    assert "img1.jpg" in result
    anns = result["img1.jpg"]
    assert len(anns) == 2

    # COCO bbox is [x, y, w, h]  →  Annotation(x1=x, y1=y, x2=x+w, y2=y+h)
    assert anns[0].label == "person"
    assert anns[0].x1 == 10
    assert anns[0].y1 == 20
    assert anns[0].x2 == 110   # 10 + 100
    assert anns[0].y2 == 220   # 20 + 200

    assert anns[1].label == "car"
    assert anns[1].x1 == 300
    assert anns[1].x2 == 450   # 300 + 150


def test_parse_coco_json_with_polygon(tmp_path):
    """COCO JSON with polygon segmentation should produce polygon annotations."""
    coco = {
        "images": [
            {"id": 1, "file_name": "scene.png", "width": 500, "height": 500},
        ],
        "categories": [
            {"id": 1, "name": "building"},
        ],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [10, 10, 90, 90],
                "segmentation": [[10, 10, 100, 10, 100, 100, 10, 100]],
                "area": 8100,
                "iscrowd": 0,
            },
        ],
    }
    json_file = tmp_path / "annotations.json"
    json_file.write_text(json.dumps(coco), encoding="utf-8")

    result = parse_coco_json(str(json_file))

    assert "scene.png" in result
    anns = result["scene.png"]
    assert len(anns) == 1

    ann = anns[0]
    assert ann.label == "building"
    assert ann.is_polygon
    pts = ann.get_polygon_point_list()
    assert len(pts) == 4
    assert pts[0] == (10, 10)
    assert pts[2] == (100, 100)
