"""共享 fixtures —— 临时目录、示例数据、项目配置."""

import os
import sys
import pytest

from PySide6.QtWidgets import QApplication


@pytest.fixture(scope="session")
def qapp():
    """Session-wide QApplication instance for tests that create Qt objects."""
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    return app

from data.annotation import Annotation
from data.tag import TagDefinition
from data.image import ImageItem
from data.project import ProjectConfig


@pytest.fixture
def sample_annotation():
    """标准矩形标注."""
    return Annotation(x1=10, y1=20, x2=100, y2=200, label="car")


@pytest.fixture
def sample_polygon_annotation():
    """标准多边形标注."""
    return Annotation.create_polygon_annotation(
        polygon_points=[{"x": 10, "y": 10}, {"x": 100, "y": 10}, {"x": 100, "y": 100}, {"x": 10, "y": 100}],
        label="person",
    )


@pytest.fixture
def sample_tag():
    """标准标签."""
    return TagDefinition(name="car", color="#FF0000", shortcut="1")


@pytest.fixture
def sample_tags():
    """标签列表."""
    return [
        TagDefinition(name="car", color="#FF0000", shortcut="1"),
        TagDefinition(name="person", color="#00FF00", shortcut="2"),
        TagDefinition(name="dog", color="#0000FF"),
    ]


@pytest.fixture
def sample_image():
    """标准图片项."""
    return ImageItem(
        id="abc123",
        name="test.jpg",
        local_path="images/test.jpg",
        width=640,
        height=480,
        annotations=[],
        description="测试图片",
    )


@pytest.fixture
def sample_image_with_annotations():
    """带标注的图片项."""
    return ImageItem(
        id="def456",
        name="annotated.jpg",
        local_path="images/annotated.jpg",
        width=1920,
        height=1080,
        annotations=[
            Annotation(x1=100, y1=100, x2=500, y2=400, label="car"),
            Annotation(x1=600, y1=200, x2=900, y2=600, label="person"),
        ],
        description="带标注的测试图片",
    )


@pytest.fixture
def sample_project(tmp_path):
    """临时项目配置."""
    project_dir = str(tmp_path / "test_project")
    os.makedirs(os.path.join(project_dir, "images"), exist_ok=True)
    return ProjectConfig(
        project_name="test_project",
        project_dir=project_dir,
        tag_library=[
            TagDefinition(name="car", color="#FF0000", shortcut="1"),
            TagDefinition(name="person", color="#00FF00", shortcut="2"),
        ],
        image_list=[],
    )


@pytest.fixture
def project_with_images(tmp_path):
    """带图片的临时项目."""
    project_dir = str(tmp_path / "test_project")
    images_dir = os.path.join(project_dir, "images")
    os.makedirs(images_dir, exist_ok=True)

    # 创建假图片文件
    for name in ["img1.jpg", "img2.jpg", "img3.jpg"]:
        path = os.path.join(images_dir, name)
        with open(path, "wb") as f:
            # 最小合法 JPEG
            f.write(b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9")

    return ProjectConfig(
        project_name="test_project",
        project_dir=project_dir,
        tag_library=[TagDefinition(name="cat", color="#FF0000")],
        image_list=[
            ImageItem(id="hash1", name="img1.jpg", local_path="images/img1.jpg", width=640, height=480),
            ImageItem(id="hash2", name="img2.jpg", local_path="images/img2.jpg", width=800, height=600),
            ImageItem(id="hash3", name="img3.jpg", local_path="images/img3.jpg", width=1024, height=768),
        ],
    )
