"""Tests for TagDefinition, ImageItem, and ProjectConfig data classes."""

from data.tag import TagDefinition
from data.image import ImageItem
from data.project import ProjectConfig
from data.annotation import Annotation


# ===========================================================================
# TagDefinition
# ===========================================================================

def test_tag_to_dict_from_dict():
    tag = TagDefinition(name="person", color="#00FF00", shortcut="p")
    d = tag.to_dict()
    assert d == {"name": "person", "color": "#00FF00", "shortcut": "p"}

    restored = TagDefinition.from_dict(d)
    assert restored.name == "person"
    assert restored.color == "#00FF00"
    assert restored.shortcut == "p"


def test_tag_defaults():
    tag = TagDefinition(name="car")
    assert tag.color == "#FF0000"
    assert tag.shortcut == ""

    d = tag.to_dict()
    restored = TagDefinition.from_dict(d)
    assert restored.name == "car"
    assert restored.color == "#FF0000"
    assert restored.shortcut == ""


# ===========================================================================
# ImageItem
# ===========================================================================

def test_image_to_dict_from_dict_roundtrip():
    img = ImageItem(
        id="img-001",
        name="photo.jpg",
        local_path="/photos/photo.jpg",
        width=640,
        height=480,
        description="a test image",
    )
    d = img.to_dict()
    restored = ImageItem.from_dict(d)
    assert restored.id == "img-001"
    assert restored.name == "photo.jpg"
    assert restored.local_path == "/photos/photo.jpg"
    assert restored.width == 640
    assert restored.height == 480
    assert restored.description == "a test image"


def test_image_to_dict_omits_zero_dimensions():
    """width/height should NOT appear in the dict when they are 0."""
    img = ImageItem(id="img-002", name="empty.png", local_path="/e.png")
    d = img.to_dict()
    assert "width" not in d
    assert "height" not in d


def test_image_from_dict_with_annotations():
    ann_dict = {
        "x1": 10,
        "y1": 20,
        "x2": 100,
        "y2": 200,
        "label": "face",
    }
    img_data = {
        "id": "img-003",
        "name": "faces.jpg",
        "local_path": "/faces.jpg",
        "width": 800,
        "height": 600,
        "annotations": [ann_dict],
        "description": "",
    }
    img = ImageItem.from_dict(img_data)
    assert len(img.annotations) == 1
    assert isinstance(img.annotations[0], Annotation)
    assert img.annotations[0].label == "face"
    assert img.annotations[0].x1 == 10

    # Round-trip back through to_dict / from_dict
    d = img.to_dict()
    assert len(d["annotations"]) == 1
    restored = ImageItem.from_dict(d)
    assert restored.annotations[0].label == "face"


# ===========================================================================
# ProjectConfig
# ===========================================================================

def test_project_to_dict_from_dict_roundtrip():
    tag = TagDefinition(name="dog", color="#123456", shortcut="d")
    ann = Annotation(x1=5, y1=5, x2=50, y2=50, label="dog")
    img = ImageItem(
        id="p-img-1",
        name="dog.jpg",
        local_path="/dogs/dog.jpg",
        width=300,
        height=200,
        annotations=[ann],
        description="good boy",
    )
    proj = ProjectConfig(
        project_name="DogSet",
        project_dir="/projects/dogset",
        created_time="2026-06-29",
        tag_library=[tag],
        image_list=[img],
    )

    d = proj.to_dict()

    # Top-level keys present
    assert d["project_name"] == "DogSet"
    assert d["project_dir"] == "/projects/dogset"
    assert d["created_time"] == "2026-06-29"
    assert len(d["tag_library"]) == 1
    assert len(d["image_list"]) == 1

    # Round-trip
    restored = ProjectConfig.from_dict(d)
    assert restored.project_name == "DogSet"
    assert restored.created_time == "2026-06-29"


def test_project_nested_objects_preserved():
    """Verify that tags, images, and annotations survive a full nested round-trip."""
    tag = TagDefinition(name="cat", color="#ABCDEF", shortcut="c")
    ann1 = Annotation(x1=0, y1=0, x2=20, y2=20, label="cat")
    ann2 = Annotation(x1=30, y1=30, x2=80, y2=80, label="cat")
    img = ImageItem(
        id="p-img-2",
        name="cats.png",
        local_path="/cats/cats.png",
        width=100,
        height=100,
        annotations=[ann1, ann2],
    )
    proj = ProjectConfig(
        project_name="CatSet",
        project_dir="/projects/catset",
        created_time="2026-06-29",
        tag_library=[tag],
        image_list=[img],
    )

    d = proj.to_dict()
    restored = ProjectConfig.from_dict(d)

    # Tag preserved
    assert len(restored.tag_library) == 1
    assert restored.tag_library[0].name == "cat"
    assert restored.tag_library[0].color == "#ABCDEF"

    # Image preserved
    assert len(restored.image_list) == 1
    r_img = restored.image_list[0]
    assert r_img.id == "p-img-2"
    assert r_img.width == 100
    assert r_img.height == 100

    # Annotations preserved
    assert len(r_img.annotations) == 2
    assert r_img.annotations[0].label == "cat"
    assert r_img.annotations[0].x2 == 20
    assert r_img.annotations[1].x1 == 30
