"""ai.polygon_utils 多边形工具函数测试.

部分测试依赖 cv2 (simplify_polygon / polygon_iou)，使用 pytest.importorskip 按需跳过.
"""

import pytest
import numpy as np

from ai.polygon_utils import (
    polygon_area,
    polygon_centroid,
    polygon_bounding_box,
    normalize_polygon,
    clip_polygon_to_image,
    bbox_to_polygon,
    polygon_iou,
    simplify_polygon,
    polygon_is_clockwise,
    ensure_clockwise,
)


# ── 纯数学函数（无 cv2 依赖）─────────────────────────────────────────────────


class TestPolygonArea:
    """polygon_area Shoelace 公式测试."""

    def test_polygon_area_square(self):
        """10x10 正方形面积 = 100."""
        square = [(0, 0), (10, 0), (10, 10), (0, 10)]
        assert polygon_area(square) == pytest.approx(100.0)

    def test_polygon_area_triangle(self):
        """底 10 高 10 的三角形面积 = 50."""
        triangle = [(0, 0), (10, 0), (5, 10)]
        assert polygon_area(triangle) == pytest.approx(50.0)

    def test_polygon_area_less_than_3_points(self):
        """少于 3 个顶点返回 0."""
        assert polygon_area([(0, 0), (1, 1)]) == 0.0
        assert polygon_area([(0, 0)]) == 0.0
        assert polygon_area([]) == 0.0

    def test_polygon_area_clockwise_vs_counterclockwise(self):
        """顺时针和逆时针面积值相同."""
        cw = [(0, 0), (10, 0), (10, 10), (0, 10)]
        ccw = [(0, 0), (0, 10), (10, 10), (10, 0)]
        assert polygon_area(cw) == pytest.approx(polygon_area(ccw))


class TestPolygonCentroid:
    """polygon_centroid 顶点均值测试."""

    def test_polygon_centroid_square(self):
        """正方形中心 = (5, 5)."""
        square = [(0, 0), (10, 0), (10, 10), (0, 10)]
        cx, cy = polygon_centroid(square)
        assert cx == pytest.approx(5.0)
        assert cy == pytest.approx(5.0)

    def test_polygon_centroid_triangle(self):
        """三角形重心（顶点均值）."""
        triangle = [(0, 0), (10, 0), (5, 10)]
        cx, cy = polygon_centroid(triangle)
        assert cx == pytest.approx(5.0)
        assert cy == pytest.approx(10 / 3)

    def test_polygon_centroid_empty(self):
        """空多边形返回 (0, 0)."""
        assert polygon_centroid([]) == (0.0, 0.0)


class TestPolygonBoundingBox:
    """polygon_bounding_box 最小外接矩形测试."""

    def test_polygon_bounding_box(self):
        """验证外接矩形."""
        poly = [(10, 20), (50, 5), (30, 40), (5, 35)]
        x1, y1, x2, y2 = polygon_bounding_box(poly)
        assert x1 == 5
        assert y1 == 5
        assert x2 == 50
        assert y2 == 40

    def test_polygon_bounding_box_single_point(self):
        """单点外接矩形退化为点."""
        x1, y1, x2, y2 = polygon_bounding_box([(7, 3)])
        assert (x1, y1, x2, y2) == (7, 3, 7, 3)

    def test_polygon_bounding_box_empty(self):
        """空多边形返回 (0,0,0,0)."""
        assert polygon_bounding_box([]) == (0, 0, 0, 0)


class TestNormalizePolygon:
    """normalize_polygon 归一化测试."""

    def test_normalize_polygon(self):
        """归一化到 [0,1]."""
        poly = [(100, 200), (300, 400)]
        result = normalize_polygon(poly, 400, 800)
        assert result[0] == pytest.approx((0.25, 0.25))
        assert result[1] == pytest.approx((0.75, 0.5))

    def test_normalize_polygon_zero_dimensions(self):
        """宽或高为 0 时返回空列表."""
        assert normalize_polygon([(10, 10)], 0, 100) == []
        assert normalize_polygon([(10, 10)], 100, 0) == []


class TestClipPolygonToImage:
    """clip_polygon_to_image 边界钳制测试."""

    def test_clip_polygon_to_image(self):
        """超出边界的顶点被钳制."""
        poly = [(-10, -5), (50, 50), (200, 300)]
        clipped = clip_polygon_to_image(poly, 100, 100)
        assert clipped[0] == (0, 0)
        assert clipped[1] == (50, 50)
        assert clipped[2] == (99, 99)

    def test_clip_polygon_to_image_already_inside(self):
        """已在边界内的多边形不变."""
        poly = [(10, 20), (30, 40)]
        clipped = clip_polygon_to_image(poly, 100, 100)
        assert clipped == poly


class TestBboxToPolygon:
    """bbox_to_polygon 矩形转多边形测试."""

    def test_bbox_to_polygon(self):
        """bbox 转 4 顶点多边形."""
        result = bbox_to_polygon(10, 20, 50, 80)
        assert result == [(10, 20), (50, 20), (50, 80), (10, 80)]
        assert len(result) == 4


class TestPolygonIsClockwise:
    """polygon_is_clockwise 顶点方向判断测试."""

    def test_polygon_is_clockwise(self):
        """屏幕坐标系（Y轴向下）顺时针判定."""
        # 顺时针：(0,0)→(10,0)→(10,10)→(0,10)（Y 轴向下）
        cw = [(0, 0), (10, 0), (10, 10), (0, 10)]
        assert polygon_is_clockwise(cw) is True

        # 逆时针
        ccw = [(0, 0), (0, 10), (10, 10), (10, 0)]
        assert polygon_is_clockwise(ccw) is False


class TestEnsureClockwise:
    """ensure_clockwise 方向纠正测试."""

    def test_ensure_clockwise_reverses_ccw(self):
        """逆时针 → 反转为顺时针."""
        ccw = [(0, 0), (0, 10), (10, 10), (10, 0)]
        result = ensure_clockwise(ccw)
        assert polygon_is_clockwise(result) is True
        assert result == list(reversed(ccw))

    def test_ensure_clockwise_preserves_cw(self):
        """已是顺时针 → 不变."""
        cw = [(0, 0), (10, 0), (10, 10), (0, 10)]
        result = ensure_clockwise(cw)
        assert result == cw


# ── 依赖 cv2 的测试 ─────────────────────────────────────────────────────────


class TestPolygonIou:
    """polygon_iou 栅格化 IoU 测试 (需要 cv2)."""

    def test_polygon_iou_identical(self):
        """两个相同多边形 IoU = 1.0."""
        cv2 = pytest.importorskip("cv2", reason="polygon_iou 依赖 cv2")
        poly = [(10, 10), (100, 10), (100, 100), (10, 100)]
        iou = polygon_iou(poly, poly, 200, 200)
        assert iou == pytest.approx(1.0)

    def test_polygon_iou_no_overlap(self):
        """两个不重叠多边形 IoU = 0.0."""
        cv2 = pytest.importorskip("cv2", reason="polygon_iou 依赖 cv2")
        poly1 = [(10, 10), (50, 10), (50, 50), (10, 50)]
        poly2 = [(60, 60), (100, 60), (100, 100), (60, 100)]
        iou = polygon_iou(poly1, poly2, 200, 200)
        assert iou == pytest.approx(0.0)

    def test_polygon_iou_partial_overlap(self):
        """部分重叠 0 < IoU < 1."""
        cv2 = pytest.importorskip("cv2", reason="polygon_iou 依赖 cv2")
        poly1 = [(10, 10), (60, 10), (60, 60), (10, 60)]
        poly2 = [(40, 40), (90, 40), (90, 90), (40, 90)]
        iou = polygon_iou(poly1, poly2, 200, 200)
        assert 0.0 < iou < 1.0


class TestSimplifyPolygon:
    """simplify_polygon Douglas-Peucker 简化测试 (需要 cv2)."""

    def test_simplify_polygon_reduces_vertices(self):
        """高 epsilon 简化多边形减少顶点数."""
        cv2 = pytest.importorskip("cv2", reason="simplify_polygon 依赖 cv2")
        # 近似圆形的多边形，36 个顶点
        import math
        n = 36
        circle = [
            (int(100 + 80 * math.cos(2 * math.pi * i / n)),
             int(100 + 80 * math.sin(2 * math.pi * i / n)))
            for i in range(n)
        ]
        simplified = simplify_polygon(circle, epsilon_factor=0.05)
        assert len(simplified) < len(circle)
        # 简化后至少保留 4 个顶点（近似矩形）
        assert len(simplified) >= 4

    def test_simplify_polygon_small_input_unchanged(self):
        """少于 4 个顶点的多边形不简化."""
        cv2 = pytest.importorskip("cv2", reason="simplify_polygon 依赖 cv2")
        tri = [(0, 0), (10, 0), (5, 10)]
        result = simplify_polygon(tri)
        assert result == tri
