"""Tests for utils.geometry — coordinate transforms, IoU, polygon utilities."""

import pytest
from utils.geometry import (
    rotate_90_clockwise,
    rotate_90_counterclockwise,
    flip_horizontal,
    flip_vertical,
    rotate_point_90_clockwise,
    rotate_point_90_counterclockwise,
    flip_point_horizontal,
    flip_point_vertical,
    compute_iou,
    polygon_area,
    polygon_centroid,
    point_in_polygon,
    polygon_is_self_intersecting,
    validate_polygon,
    clamp_coordinates,
    letterbox_coordinate,
    compute_polygon_interior_point,
)


# ===================================================================
#  Rectangular coordinate transforms
# ===================================================================


class TestRotate90Clockwise:
    """rotate_90_clockwise(x1, y1, x2, y2, W, H)."""

    def test_rotate_90_cw_basic(self):
        """(0,0,100,50) on 200x300 -> (250,0,300,100)."""
        result = rotate_90_clockwise(0, 0, 100, 50, 200, 300)
        assert result == (250, 0, 300, 100)

    def test_rotate_90_cw_normalizes(self):
        """Output must satisfy x1<x2 and y1<y2 regardless of input order."""
        # Use a case where raw formula could produce inverted coords
        # (10, 80, 100, 20) on 200x150: x1_new=150-20=130, y1_new=10, x2_new=150-80=70, y2_new=100
        # Before normalization: (130,10,70,100) -> after: (70,10,130,100)
        result = rotate_90_clockwise(10, 80, 100, 20, 200, 150)
        assert result[0] < result[2]
        assert result[1] < result[3]

    def test_rotate_90_cw_center_box(self):
        """Box at center of 640x480 image."""
        result = rotate_90_clockwise(270, 190, 370, 290, 640, 480)
        # x1_new=480-290=190, y1_new=270, x2_new=480-190=290, y2_new=370
        assert result == (190, 270, 290, 370)


class TestRotate90Counterclockwise:
    """rotate_90_counterclockwise(x1, y1, x2, y2, W, H)."""

    def test_rotate_90_ccw_basic(self):
        """Known input/output pair for CCW rotation."""
        # (0, 0, 100, 50) on W=200, H=300
        # x1_new=0, y1_new=200-100=100, x2_new=50, y2_new=200-0=200
        result = rotate_90_counterclockwise(0, 0, 100, 50, 200, 300)
        assert result == (0, 100, 50, 200)

    def test_rotate_90_ccw_normalizes(self):
        """Output must satisfy x1<x2 and y1<y2."""
        result = rotate_90_counterclockwise(10, 80, 100, 20, 200, 150)
        assert result[0] < result[2]
        assert result[1] < result[3]

    def test_rotate_90_ccw_center_box(self):
        """Box at center of 640x480 image."""
        result = rotate_90_counterclockwise(270, 190, 370, 290, 640, 480)
        # x1_new=190, y1_new=640-370=270, x2_new=290, y2_new=640-270=370
        assert result == (190, 270, 290, 370)

    def test_cw_ccw_roundtrip(self):
        """CW then CCW (or vice versa) should return original coords."""
        original = (50, 60, 200, 180)
        W, H = 640, 480
        cw = rotate_90_clockwise(*original, W, H)
        # After CW, dimensions swap (new W=H=480, new H=W=640)
        restored = rotate_90_counterclockwise(*cw, H, W)
        assert restored == original


class TestFlipHorizontal:
    """flip_horizontal(x1, y1, x2, y2, W, H)."""

    def test_flip_h_basic(self):
        """(10,20,100,200) on 640x480 -> (540,20,630,200)."""
        result = flip_horizontal(10, 20, 100, 200, 640, 480)
        assert result == (540, 20, 630, 200)

    def test_flip_h_twice_is_identity(self):
        """Flipping twice returns the original box."""
        original = (10, 20, 100, 200)
        W, H = 640, 480
        once = flip_horizontal(*original, W, H)
        twice = flip_horizontal(*once, W, H)
        assert twice == original

    def test_flip_h_center_box(self):
        """Box at horizontal center stays in place."""
        result = flip_horizontal(270, 100, 370, 200, 640, 480)
        assert result == (270, 100, 370, 200)


class TestFlipVertical:
    """flip_vertical(x1, y1, x2, y2, W, H)."""

    def test_flip_v_basic(self):
        """(10,20,100,200) on 640x480 -> (10,280,100,460)."""
        result = flip_vertical(10, 20, 100, 200, 640, 480)
        assert result == (10, 280, 100, 460)

    def test_flip_v_twice_is_identity(self):
        """Flipping twice returns the original box."""
        original = (10, 20, 100, 200)
        W, H = 640, 480
        once = flip_vertical(*original, W, H)
        twice = flip_vertical(*once, W, H)
        assert twice == original

    def test_flip_v_center_box(self):
        """Box at vertical center stays in place."""
        result = flip_vertical(100, 190, 200, 290, 640, 480)
        assert result == (100, 190, 200, 290)


# ===================================================================
#  Single-point coordinate transforms
# ===================================================================


class TestRotatePointClockwise:
    """rotate_point_90_clockwise(x, y, W, H) -> (H-y, x)."""

    def test_rotate_point_cw(self):
        assert rotate_point_90_clockwise(100, 50, 640, 480) == (430, 100)

    def test_rotate_point_cw_origin(self):
        """Origin (0,0) -> (H, 0)."""
        assert rotate_point_90_clockwise(0, 0, 640, 480) == (480, 0)


class TestRotatePointCounterclockwise:
    """rotate_point_90_counterclockwise(x, y, W, H) -> (y, W-x)."""

    def test_rotate_point_ccw(self):
        assert rotate_point_90_counterclockwise(100, 50, 640, 480) == (50, 540)

    def test_rotate_point_ccw_origin(self):
        """Origin (0,0) -> (0, W)."""
        assert rotate_point_90_counterclockwise(0, 0, 640, 480) == (0, 640)


class TestFlipPointHorizontal:
    """flip_point_horizontal(x, y, W) -> (W-x, y)."""

    def test_flip_point_h(self):
        assert flip_point_horizontal(100, 50, 640) == (540, 50)

    def test_flip_point_h_center(self):
        """Center x stays in place."""
        assert flip_point_horizontal(320, 100, 640) == (320, 100)


class TestFlipPointVertical:
    """flip_point_vertical(x, y, H) -> (x, H-y)."""

    def test_flip_point_v(self):
        assert flip_point_vertical(100, 50, 480) == (100, 430)

    def test_flip_point_v_center(self):
        """Center y stays in place."""
        assert flip_point_vertical(100, 240, 480) == (100, 240)


# ===================================================================
#  IoU (Intersection over Union)
# ===================================================================


class TestComputeIoU:
    """compute_iou(box1, box2) -> float [0, 1]."""

    def test_iou_no_overlap(self):
        """Disjoint boxes have IoU = 0."""
        box1 = (0, 0, 10, 10)
        box2 = (20, 20, 30, 30)
        assert compute_iou(box1, box2) == pytest.approx(0.0)

    def test_iou_full_overlap(self):
        """Identical boxes have IoU = 1."""
        box = (10, 20, 100, 200)
        assert compute_iou(box, box) == pytest.approx(1.0)

    def test_iou_partial_overlap(self):
        """Partially overlapping boxes have 0 < IoU < 1."""
        box1 = (0, 0, 100, 100)
        box2 = (50, 50, 150, 150)
        iou = compute_iou(box1, box2)
        assert 0.0 < iou < 1.0
        # Intersection: 50x50=2500, Union: 10000+10000-2500=17500
        assert iou == pytest.approx(2500 / 17500)

    def test_iou_invalid_box_raises(self):
        """Invalid box (x1 >= x2) triggers AssertionError."""
        with pytest.raises(AssertionError):
            compute_iou((100, 0, 50, 100), (0, 0, 100, 100))

    def test_iou_invalid_box_y_raises(self):
        """Invalid box (y1 >= y2) triggers AssertionError."""
        with pytest.raises(AssertionError):
            compute_iou((0, 100, 100, 50), (0, 0, 100, 100))

    def test_iou_containment(self):
        """One box fully inside the other."""
        inner = (20, 20, 80, 80)
        outer = (0, 0, 100, 100)
        iou = compute_iou(inner, outer)
        # Intersection = inner area = 3600, union = outer area = 10000
        assert iou == pytest.approx(3600 / 10000)

    def test_iou_edge_touching(self):
        """Boxes touching at edge have IoU = 0."""
        box1 = (0, 0, 50, 100)
        box2 = (50, 0, 100, 100)
        assert compute_iou(box1, box2) == pytest.approx(0.0)


# ===================================================================
#  Polygon: area, centroid
# ===================================================================


class TestPolygonArea:
    """polygon_area(points) using Shoelace formula."""

    def test_polygon_area_square(self):
        """10x10 square has area 100."""
        pts = [(0, 0), (10, 0), (10, 10), (0, 10)]
        assert polygon_area(pts) == pytest.approx(100.0)

    def test_polygon_area_triangle(self):
        """Triangle with base 10, height 10 has area 50."""
        pts = [(0, 0), (10, 0), (5, 10)]
        assert polygon_area(pts) == pytest.approx(50.0)

    def test_polygon_area_too_few_points(self):
        """Fewer than 3 points returns 0."""
        assert polygon_area([(0, 0), (10, 0)]) == pytest.approx(0.0)
        assert polygon_area([]) == pytest.approx(0.0)

    def test_polygon_area_unit_triangle(self):
        """Right triangle (0,0),(3,0),(0,4) area = 6."""
        pts = [(0, 0), (3, 0), (0, 4)]
        assert polygon_area(pts) == pytest.approx(6.0)


class TestPolygonCentroid:
    """polygon_centroid(points) -> (cx, cy)."""

    def test_polygon_centroid_square(self):
        """Centroid of a square is its geometric center."""
        pts = [(0, 0), (10, 0), (10, 10), (0, 10)]
        cx, cy = polygon_centroid(pts)
        assert cx == pytest.approx(5.0)
        assert cy == pytest.approx(5.0)

    def test_polygon_centroid_triangle(self):
        """Centroid of a triangle is the average of its vertices."""
        pts = [(0, 0), (10, 0), (5, 10)]
        cx, cy = polygon_centroid(pts)
        assert cx == pytest.approx(5.0)
        assert cy == pytest.approx(10.0 / 3.0)

    def test_polygon_centroid_too_few_points(self):
        """Fewer than 3 points returns (0,0)."""
        assert polygon_centroid([(0, 0), (10, 0)]) == (0.0, 0.0)


# ===================================================================
#  Polygon: point-in-polygon
# ===================================================================


class TestPointInPolygon:
    """point_in_polygon(point, polygon) -> bool (ray casting)."""

    def test_point_inside_square(self):
        """Center of square is inside."""
        square = [(0, 0), (10, 0), (10, 10), (0, 10)]
        assert point_in_polygon((5, 5), square) is True

    def test_point_outside_square(self):
        """Point far from square is outside."""
        square = [(0, 0), (10, 0), (10, 10), (0, 10)]
        assert point_in_polygon((20, 20), square) is False

    def test_point_on_vertex(self):
        """Point on a vertex is considered inside (boundary inclusive)."""
        square = [(0, 0), (10, 0), (10, 10), (0, 10)]
        assert point_in_polygon((0, 0), square) is True

    def test_point_on_edge(self):
        """Point on an edge is considered inside."""
        square = [(0, 0), (10, 0), (10, 10), (0, 10)]
        assert point_in_polygon((5, 0), square) is True


# ===================================================================
#  Polygon: self-intersection
# ===================================================================


class TestPolygonSelfIntersection:
    """polygon_is_self_intersecting(points) -> bool."""

    def test_non_intersecting_square(self):
        """A simple square is not self-intersecting."""
        square = [(0, 0), (10, 0), (10, 10), (0, 10)]
        assert polygon_is_self_intersecting(square) is False

    def test_intersecting_bowtie(self):
        """A bowtie (figure-eight) polygon is self-intersecting."""
        bowtie = [(0, 0), (10, 10), (10, 0), (0, 10)]
        assert polygon_is_self_intersecting(bowtie) is True

    def test_triangle_never_self_intersects(self):
        """A triangle (3 points) can never self-intersect."""
        triangle = [(0, 0), (10, 0), (5, 10)]
        assert polygon_is_self_intersecting(triangle) is False

    def test_convex_pentagon(self):
        """A convex pentagon is not self-intersecting."""
        pentagon = [(5, 0), (10, 4), (8, 10), (2, 10), (0, 4)]
        assert polygon_is_self_intersecting(pentagon) is False


# ===================================================================
#  Polygon validation
# ===================================================================


class TestValidatePolygon:
    """validate_polygon(points, min_area, image_width, image_height)."""

    def test_valid_polygon(self):
        """A proper square polygon is valid."""
        square = [(0, 0), (10, 0), (10, 10), (0, 10)]
        ok, msg = validate_polygon(square)
        assert ok is True
        assert msg == "OK"

    def test_too_few_points(self):
        """Fewer than 3 points is invalid."""
        ok, msg = validate_polygon([(0, 0), (10, 0)])
        assert ok is False
        assert "顶点数" in msg

    def test_self_intersecting(self):
        """Self-intersecting polygon is invalid."""
        # Use a self-intersecting quad with nonzero area (area=12.5)
        # so the area check passes and the self-intersection check triggers.
        cross_quad = [(0, 0), (10, 5), (5, 0), (10, 10)]
        ok, msg = validate_polygon(cross_quad)
        assert ok is False
        assert "自交" in msg

    def test_area_too_small(self):
        """Polygon with area below threshold is invalid."""
        tiny = [(0, 0), (1, 0), (0, 1)]
        ok, msg = validate_polygon(tiny, min_area=100.0)
        assert ok is False
        assert "面积" in msg

    def test_duplicate_consecutive_vertices(self):
        """Duplicate consecutive vertices are rejected."""
        pts = [(0, 0), (5, 5), (5, 5), (10, 0), (5, 10)]
        ok, msg = validate_polygon(pts)
        assert ok is False
        assert "重复" in msg

    def test_out_of_bounds_vertex(self):
        """Vertex outside image bounds is invalid when bounds are provided."""
        pts = [(0, 0), (100, 0), (100, 100), (0, 100)]
        ok, msg = validate_polygon(pts, image_width=50, image_height=50)
        assert ok is False
        assert "越界" in msg


# ===================================================================
#  Coordinate clamping
# ===================================================================


class TestClampCoordinates:
    """clamp_coordinates(x1, y1, x2, y2, W, H)."""

    def test_clamp_in_bounds(self):
        """Box already within bounds is unchanged."""
        result = clamp_coordinates(10, 20, 100, 200, 640, 480)
        assert result == (10, 20, 100, 200)

    def test_clamp_out_of_bounds(self):
        """Box extending past image edges is clamped."""
        result = clamp_coordinates(-10, -20, 700, 500, 640, 480)
        assert result == (0, 0, 639, 479)

    def test_clamp_partial_out(self):
        """Partially out-of-bounds box is clamped on the overflowing side."""
        result = clamp_coordinates(10, 20, 700, 200, 640, 480)
        assert result == (10, 20, 639, 200)

    def test_clamp_fully_outside(self):
        """Box completely outside is clamped to corner."""
        result = clamp_coordinates(-100, -100, -10, -10, 640, 480)
        # All coords clamp to 0
        assert result == (0, 0, 0, 0)


# ===================================================================
#  Letterbox coordinate mapping
# ===================================================================


class TestLetterboxCoordinate:
    """letterbox_coordinate(x, y, oW, oH, tW=640, tH=640)."""

    def test_letterbox_square_no_padding(self):
        """640x640 -> 640x640: no scaling or padding, identity mapping."""
        x, y = letterbox_coordinate(100, 100, 640, 640, 640, 640)
        assert x == 100
        assert y == 100

    def test_letterbox_wide_image(self):
        """1280x640 -> 640x640: scale=0.5, horizontal padding=160."""
        # S = min(640/1280, 640/640) = 0.5
        # pad_w = (640 - 1280*0.5)/2 = 0
        # pad_h = (640 - 640*0.5)/2 = 160
        x, y = letterbox_coordinate(100, 100, 1280, 640, 640, 640)
        # x_new = int(100*0.5 + 0) = 50
        # y_new = int(100*0.5 + 160) = 210
        assert x == 50
        assert y == 210

    def test_letterbox_tall_image(self):
        """640x1280 -> 640x640: scale=0.5, vertical padding=160."""
        # S = min(640/640, 640/1280) = 0.5
        # pad_w = (640 - 640*0.5)/2 = 160
        # pad_h = (640 - 1280*0.5)/2 = 0
        x, y = letterbox_coordinate(100, 100, 640, 1280, 640, 640)
        assert x == 210
        assert y == 50

    def test_letterbox_origin(self):
        """Origin maps to the padding offset."""
        x, y = letterbox_coordinate(0, 0, 1280, 640, 640, 640)
        assert x == 0
        assert y == 160


# ===================================================================
#  Polygon interior point
# ===================================================================


class TestComputePolygonInteriorPoint:
    """compute_polygon_interior_point(pts) -> (float, float)."""

    def test_interior_point_square(self):
        """Interior point of a square should be near center (5,5)."""
        pts = [(0, 0), (10, 0), (10, 10), (0, 10)]
        cx, cy = compute_polygon_interior_point(pts)
        assert cx == pytest.approx(5.0, abs=0.1)
        assert cy == pytest.approx(5.0, abs=0.1)

    def test_interior_point_triangle(self):
        """Interior point of a triangle should be near its centroid."""
        pts = [(0, 0), (10, 0), (5, 10)]
        cx, cy = compute_polygon_interior_point(pts)
        # Centroid is (5.0, 10/3). For a convex polygon the Shoelace
        # centroid is guaranteed to be inside.
        assert cx == pytest.approx(5.0, abs=0.1)
        assert cy == pytest.approx(10.0 / 3.0, abs=0.1)

    def test_interior_point_too_few_points(self):
        """Fewer than 3 points returns (0, 0)."""
        assert compute_polygon_interior_point([(0, 0), (10, 0)]) == (0.0, 0.0)

    def test_interior_point_is_inside(self):
        """Returned point must actually lie inside the polygon."""
        pts = [(0, 0), (10, 0), (10, 10), (0, 10)]
        interior = compute_polygon_interior_point(pts)
        assert point_in_polygon(interior, pts) is True
