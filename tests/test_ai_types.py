"""ai.types 数据类型契约测试 —— Point2D / PolygonResult / TilingConfig / LetterboxResult / YoloModelConfig."""

import pytest
import numpy as np

from ai.types import Point2D, PolygonResult, TilingConfig, LetterboxResult, YoloModelConfig


# ── Point2D ──────────────────────────────────────────────────────────────────


class TestPoint2D:
    """Point2D frozen dataclass 测试."""

    def test_point2d_creation(self):
        """构造 Point2D 并访问字段."""
        p = Point2D(x=10, y=20)
        assert p.x == 10
        assert p.y == 20

    def test_point2d_frozen(self):
        """frozen=True 不可变性验证."""
        p = Point2D(x=5, y=5)
        with pytest.raises(AttributeError):
            p.x = 99  # type: ignore[misc]
        with pytest.raises(AttributeError):
            p.y = 99  # type: ignore[misc]

    def test_point2d_to_dict_from_dict(self):
        """to_dict / from_dict 序列化往返."""
        original = Point2D(x=123, y=456)
        d = original.to_dict()
        assert d == {"x": 123, "y": 456}

        restored = Point2D.from_dict(d)
        assert restored == original
        assert restored.x == 123
        assert restored.y == 456

    def test_point2d_from_tuple_to_tuple(self):
        """from_tuple / to_tuple 互转."""
        t = (7, 8)
        p = Point2D.from_tuple(t)
        assert p.x == 7
        assert p.y == 8
        assert p.to_tuple() == (7, 8)

    def test_point2d_from_dict_coerces_types(self):
        """from_dict 将字符串/浮点数强制转为 int."""
        p = Point2D.from_dict({"x": "10", "y": 20.7})
        assert p.x == 10
        assert p.y == 20


# ── PolygonResult ────────────────────────────────────────────────────────────


class TestPolygonResult:
    """PolygonResult frozen dataclass 测试."""

    @staticmethod
    def _make_triangle():
        """便捷三角形构造."""
        return PolygonResult(
            points=[Point2D(0, 0), Point2D(10, 0), Point2D(5, 10)],
            label="tri",
            confidence=0.9,
            source="test",
        )

    def test_polygon_result_vertex_count(self):
        """vertex_count 属性返回正确顶点数."""
        tri = self._make_triangle()
        assert tri.vertex_count == 3

        quad = PolygonResult(
            points=[Point2D(0, 0), Point2D(10, 0), Point2D(10, 10), Point2D(0, 10)],
        )
        assert quad.vertex_count == 4

    def test_polygon_result_is_valid(self):
        """is_valid: >= 3 顶点为 True, < 3 为 False."""
        tri = self._make_triangle()
        assert tri.is_valid is True

        two_pts = PolygonResult(points=[Point2D(0, 0), Point2D(1, 1)])
        assert two_pts.is_valid is False

        empty = PolygonResult(points=[])
        assert empty.is_valid is False

    def test_polygon_result_to_dict_from_dict(self):
        """to_dict / from_dict 序列化往返."""
        original = self._make_triangle()
        d = original.to_dict()

        assert "points" in d
        assert len(d["points"]) == 3
        assert d["label"] == "tri"
        assert d["confidence"] == 0.9
        assert d["source"] == "test"

        restored = PolygonResult.from_dict(d)
        assert restored.vertex_count == original.vertex_count
        assert restored.label == original.label
        assert restored.confidence == original.confidence
        assert restored.source == original.source
        for rp, op in zip(restored.points, original.points):
            assert rp == op

    def test_polygon_result_to_point_list(self):
        """to_point_list 返回 [(x,y), ...] 元组列表."""
        tri = self._make_triangle()
        pts = tri.to_point_list()
        assert pts == [(0, 0), (10, 0), (5, 10)]
        assert all(isinstance(t, tuple) for t in pts)

    def test_polygon_result_to_numpy_contour(self):
        """to_numpy_contour 返回 shape (N,1,2) int32 数组."""
        tri = self._make_triangle()
        contour = tri.to_numpy_contour()
        assert isinstance(contour, np.ndarray)
        assert contour.shape == (3, 1, 2)
        assert contour.dtype == np.int32
        # 验证内容
        assert contour[0, 0, 0] == 0   # 第一个点 x
        assert contour[0, 0, 1] == 0   # 第一个点 y
        assert contour[1, 0, 0] == 10  # 第二个点 x

    def test_polygon_result_defaults(self):
        """默认参数验证."""
        p = PolygonResult(points=[Point2D(0, 0), Point2D(1, 0), Point2D(0, 1)])
        assert p.label == ""
        assert p.confidence == 1.0
        assert p.source == "ai_grabcut"

    def test_polygon_result_frozen(self):
        """frozen=True 不可变性验证."""
        tri = self._make_triangle()
        with pytest.raises(AttributeError):
            tri.label = "new"  # type: ignore[misc]


# ── TilingConfig ─────────────────────────────────────────────────────────────


class TestTilingConfig:
    """TilingConfig frozen dataclass 测试."""

    def test_tiling_config_stride(self):
        """stride = window_size * (1 - overlap_ratio)."""
        cfg = TilingConfig(window_size=640, overlap_ratio=0.2)
        assert cfg.stride == int(640 * 0.8)  # 512

    def test_tiling_config_stride_custom(self):
        """自定义参数."""
        cfg = TilingConfig(window_size=1000, overlap_ratio=0.5)
        assert cfg.stride == 500

    def test_tiling_config_defaults(self):
        """默认参数验证."""
        cfg = TilingConfig()
        assert cfg.window_size == 640
        assert cfg.overlap_ratio == 0.2
        assert cfg.min_area_threshold == 64.0

    def test_tiling_config_frozen(self):
        """frozen=True 不可变性."""
        cfg = TilingConfig()
        with pytest.raises(AttributeError):
            cfg.window_size = 512  # type: ignore[misc]


# ── LetterboxResult ──────────────────────────────────────────────────────────


class TestLetterboxResult:
    """LetterboxResult frozen dataclass 测试."""

    def test_letterbox_result_creation(self):
        """构造 LetterboxResult 并访问字段."""
        img = np.zeros((640, 640, 3), dtype=np.uint8)
        matrix = np.eye(2, 3, dtype=np.float64)
        result = LetterboxResult(
            image=img, scale=0.5, pad_x=10, pad_y=20, transform_matrix=matrix
        )
        assert result.scale == 0.5
        assert result.pad_x == 10
        assert result.pad_y == 20
        assert result.image.shape == (640, 640, 3)
        assert result.transform_matrix.shape == (2, 3)


# ── YoloModelConfig ─────────────────────────────────────────────────────────


class TestYoloModelConfig:
    """YoloModelConfig frozen dataclass 测试."""

    def test_yolo_model_config_defaults(self):
        """默认参数验证."""
        cfg = YoloModelConfig()
        assert cfg.model_path == ""
        assert cfg.input_size == 640
        assert cfg.conf_threshold == 0.25
        assert cfg.iou_threshold == 0.45
        assert cfg.class_names == ()
        assert cfg.output_format == "auto"

    def test_yolo_model_config_custom(self):
        """自定义参数."""
        cfg = YoloModelConfig(
            model_path="/models/yolo.onnx",
            input_size=1280,
            conf_threshold=0.5,
            iou_threshold=0.6,
            class_names=("cat", "dog"),
            output_format="v5v8",
        )
        assert cfg.model_path == "/models/yolo.onnx"
        assert cfg.input_size == 1280
        assert cfg.class_names == ("cat", "dog")
        assert cfg.output_format == "v5v8"

    def test_yolo_model_config_frozen(self):
        """frozen=True 不可变性."""
        cfg = YoloModelConfig()
        with pytest.raises(AttributeError):
            cfg.input_size = 1280  # type: ignore[misc]
