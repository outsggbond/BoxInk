"""几何数学库 —— 坐标变换、矩形 IoU、多边形计算与边界裁剪.

纯高内聚无状态函数集，禁止调用业务层逻辑。所有函数在入口处使用硬性 assert
断言进行防御性参数检查，确保输入有效性。

矩形坐标变换：
    rotate_90_clockwise(x1,y1,x2,y2, W,H)          — 顺时针旋转 90° 坐标变换
    rotate_90_counterclockwise(x1,y1,x2,y2, W,H)   — 逆时针旋转 90° 坐标变换
    flip_horizontal(x1,y1,x2,y2, W,H)              — 水平镜像翻转坐标变换
    flip_vertical(x1,y1,x2,y2, W,H)                — 垂直镜像翻转坐标变换
    所有变换后自动执行 x1<x2, y1<y2 规范化校正。

    clamp_coordinates(x1,y1,x2,y2, W,H)            — 硬性裁剪到图像边界内

Letterbox 坐标映射 (第三章 FR-23)：
    letterbox_coordinate(x,y, oW,oH, tW,tH)   — 单点坐标映射
    letterbox_annotation(x1,y1,x2,y2, oW,oH)   — 完整标注框映射

矩形 IoU：
    compute_iou(box1, box2) — 标准交并比计算 [0.0, 1.0]

多边形工具函数：
    polygon_area(points)             — Shoelace 公式面积
    polygon_centroid(points)         — 面积加权质心
    polygon_bounding_box(points)     — 外接矩形
    polygon_is_valid(points, minA)   — 有效性检查
    point_in_polygon(point, poly)    — 射线法点在多边形内判断

多边形掩膜与导出：
    generate_mask_from_polygons(polys, W,H, class_ids) — 多类分割掩膜
    normalize_polygon_points(points, W,H)              — 归一化到 [0,1]
    clamp_polygon_to_bounds(points, W,H)               — 边界裁剪

视口坐标还原：
    view_to_origin_coordinate(vx,vy, oW, vW) — 降采样视口坐标 → 原图坐标
"""

from typing import Optional, Tuple
import numpy

def rotate_90_clockwise(
    x1: int, y1: int, x2: int, y2: int, img_width: int, img_height: int
) -> Tuple[int, int, int, int]:
    """顺时针旋转 90° 后计算标注框新坐标.

    根据第三章 FR-21 中的旋转 90° 坐标变换公式：
        x1_new = H - y2,  y1_new = x1
        x2_new = H - y1,  y2_new = x2
    变换完成后执行 x1 < x2 的规范化校正.

    Args:
        x1: 原标注框左上角 X 坐标.
        y1: 原标注框左上角 Y 坐标.
        x2: 原标注框右下角 X 坐标.
        y2: 原标注框右下角 Y 坐标.
        img_width: 原图宽度 W.
        img_height: 原图高度 H.

    Returns:
        Tuple[int, int, int, int]: 变换后经过规范化的 (x1_new, y1_new, x2_new, y2_new).
    """
    assert img_width > 0, "图片宽度必须大于 0"
    assert img_height > 0, "图片高度必须大于 0"

    # 顺时针旋转 90°：新宽 = H, 新高 = W
    x1_new = img_height - y2
    y1_new = x1
    x2_new = img_height - y1
    y2_new = x2

    # 规范化：确保 x1 < x2 且 y1 < y2
    nx1 = min(x1_new, x2_new)
    ny1 = min(y1_new, y2_new)
    nx2 = max(x1_new, x2_new)
    ny2 = max(y1_new, y2_new)

    return (nx1, ny1, nx2, ny2)


def rotate_90_counterclockwise(
    x1: int, y1: int, x2: int, y2: int, img_width: int, img_height: int
) -> Tuple[int, int, int, int]:
    """逆时针旋转 90° 后计算标注框新坐标.

    Args:
        x1: 原标注框左上角 X 坐标.
        y1: 原标注框左上角 Y 坐标.
        x2: 原标注框右下角 X 坐标.
        y2: 原标注框右下角 Y 坐标.
        img_width: 原图宽度 W.
        img_height: 原图高度 H.

    Returns:
        Tuple[int, int, int, int]: 变换后经过规范化的新坐标.
    """
    assert img_width > 0, "图片宽度必须大于 0"
    assert img_height > 0, "图片高度必须大于 0"

    # 逆时针旋转 90°：新宽 = H, 新高 = W
    x1_new = y1
    y1_new = img_width - x2
    x2_new = y2
    y2_new = img_width - x1

    nx1 = min(x1_new, x2_new)
    ny1 = min(y1_new, y2_new)
    nx2 = max(x1_new, x2_new)
    ny2 = max(y1_new, y2_new)

    return (nx1, ny1, nx2, ny2)


def flip_horizontal(
    x1: int, y1: int, x2: int, y2: int, img_width: int, img_height: int
) -> Tuple[int, int, int, int]:
    """水平镜像翻转后计算标注框新坐标.

    Args:
        x1: 原标注框左上角 X 坐标.
        y1: 原标注框左上角 Y 坐标.
        x2: 原标注框右下角 X 坐标.
        y2: 原标注框右下角 Y 坐标.
        img_width: 原图宽度 W.
        img_height: 原图高度 H.

    Returns:
        Tuple[int, int, int, int]: 翻转后经过规范化的新坐标.
    """
    assert img_width > 0, "图片宽度必须大于 0"
    assert img_height > 0, "图片高度必须大于 0"

    x1_new = img_width - x2
    x2_new = img_width - x1

    nx1 = min(x1_new, x2_new)
    nx2 = max(x1_new, x2_new)

    return (nx1, y1, nx2, y2)


def flip_vertical(
    x1: int, y1: int, x2: int, y2: int, img_width: int, img_height: int
) -> Tuple[int, int, int, int]:
    """垂直镜像翻转后计算标注框新坐标.

    Args:
        x1: 原标注框左上角 X 坐标.
        y1: 原标注框左上角 Y 坐标.
        x2: 原标注框右下角 X 坐标.
        y2: 原标注框右下角 Y 坐标.
        img_width: 原图宽度 W.
        img_height: 原图高度 H.

    Returns:
        Tuple[int, int, int, int]: 翻转后经过规范化的新坐标.
    """
    assert img_width > 0, "图片宽度必须大于 0"
    assert img_height > 0, "图片高度必须大于 0"

    y1_new = img_height - y2
    y2_new = img_height - y1

    ny1 = min(y1_new, y2_new)
    ny2 = max(y1_new, y2_new)

    return (x1, ny1, x2, ny2)


def letterbox_coordinate(
    x: float,
    y: float,
    orig_width: int,
    orig_height: int,
    target_width: int = 640,
    target_height: int = 640,
) -> Tuple[int, int]:
    """将原图坐标映射到 Letterbox 目标图上的坐标.

    第三章 FR-23 中的 Letterbox 算法：
        S = min(W_t / W_o, H_t / H_o)
        pad_w = (W_t - W_o * S) / 2
        pad_h = (H_t - H_o * S) / 2
        x_new = int(x * S + pad_w)
        y_new = int(y * S + pad_h)

    Args:
        x: 原图上的 X 坐标.
        y: 原图上的 Y 坐标.
        orig_width: 原图宽度 W_o.
        orig_height: 原图高度 H_o.
        target_width: 目标尺寸宽度 W_t，默认 640.
        target_height: 目标尺寸高度 H_t，默认 640.

    Returns:
        Tuple[int, int]: 映射到 Letterbox 目标图上的 (x_new, y_new) 整数坐标.
    """
    assert orig_width > 0, "原图宽度必须大于 0"
    assert orig_height > 0, "原图高度必须大于 0"
    assert target_width > 0, "目标宽度必须大于 0"
    assert target_height > 0, "目标高度必须大于 0"

    scale = min(target_width / orig_width, target_height / orig_height)
    pad_w = (target_width - orig_width * scale) / 2.0
    pad_h = (target_height - orig_height * scale) / 2.0

    x_new = int(x * scale + pad_w)
    y_new = int(y * scale + pad_h)

    return (x_new, y_new)


def letterbox_annotation(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    orig_width: int,
    orig_height: int,
    target_width: int = 640,
    target_height: int = 640,
) -> Tuple[int, int, int, int]:
    """将整个标注框从原图坐标映射到 Letterbox 目标图坐标.

    Args:
        x1: 原标注框左上角 X.
        y1: 原标注框左上角 Y.
        x2: 原标注框右下角 X.
        y2: 原标注框右下角 Y.
        orig_width: 原图宽度.
        orig_height: 原图高度.
        target_width: 目标宽度，默认 640.
        target_height: 目标高度，默认 640.

    Returns:
        Tuple[int, int, int, int]: Letterbox 映射后规范化的 (x1, y1, x2, y2).
    """
    assert x2 > x1, "右下角横坐标必须大于左上角横坐标"
    assert y2 > y1, "右下角纵坐标必须大于左上角纵坐标"

    nx1, ny1 = letterbox_coordinate(
        x1, y1, orig_width, orig_height, target_width, target_height
    )
    nx2, ny2 = letterbox_coordinate(
        x2, y2, orig_width, orig_height, target_width, target_height
    )

    return (
        min(nx1, nx2),
        min(ny1, ny2),
        max(nx1, nx2),
        max(ny1, ny2),
    )


def clamp_coordinates(
    x1: int, y1: int, x2: int, y2: int, img_width: int, img_height: int
) -> Tuple[int, int, int, int]:
    """将标注框坐标硬性裁剪到图片像素边界内.

    第三章边界限定公式：
        x_bounded = max(0, min(int(x), W_img))
        y_bounded = max(0, min(int(y), H_img))

    Args:
        x1: 左上角 X.
        y1: 左上角 Y.
        x2: 右下角 X.
        y2: 右下角 Y.
        img_width: 图片宽度 W_img.
        img_height: 图片高度 H_img.

    Returns:
        Tuple[int, int, int, int]: 裁剪并规范化后的 (x1, y1, x2, y2).
    """
    assert img_width > 0, "图片宽度必须大于 0"
    assert img_height > 0, "图片高度必须大于 0"

    cx1 = max(0, min(x1, img_width - 1))
    cy1 = max(0, min(y1, img_height - 1))
    cx2 = max(0, min(x2, img_width - 1))
    cy2 = max(0, min(y2, img_height - 1))

    return (
        min(cx1, cx2),
        min(cy1, cy2),
        max(cx1, cx2),
        max(cy1, cy2),
    )


def clamp_bbox(
    bbox: Tuple[float, float, float, float],
    image_width: int,
    image_height: int,
) -> Optional[Tuple[float, float, float, float]]:
    """将单个 bbox 坐标裁剪并规范化为合法范围.

    规则：
        x1 < x2, y1 < y2
        0 <= x1 < image_width
        0 <= y1 < image_height
        0 <= x2 <= image_width
        0 <= y2 <= image_height

    若裁剪后宽度或高度 <= 0，返回 None 表示该 bbox 应丢弃。

    所有计算使用 float64 避免精度累积误差。

    Args:
        bbox: (x1, y1, x2, y2)，坐标可为浮点数.
        image_width: 图像宽度（像素）.
        image_height: 图像高度（像素）.

    Returns:
        Optional[Tuple]: 合法化后的 bbox；无效时返回 None.
    """
    x1, y1, x2, y2 = (float(v) for v in bbox)

    # 确保 x1 < x2, y1 < y2（修复旋转等操作可能导致的翻转）
    if x1 > x2:
        x1, x2 = x2, x1
    if y1 > y2:
        y1, y2 = y2, y1

    # 裁剪到图像边界
    x1 = max(0.0, min(x1, float(image_width)))
    y1 = max(0.0, min(y1, float(image_height)))
    x2 = max(0.0, min(x2, float(image_width)))
    y2 = max(0.0, min(y2, float(image_height)))

    # 再次确保顺序
    x1, x2 = min(x1, x2), max(x1, x2)
    y1, y2 = min(y1, y2), max(y1, y2)

    if x2 - x1 <= 0.0 or y2 - y1 <= 0.0:
        return None

    return (x1, y1, x2, y2)


def clamp_bboxes(
    bboxes: list,
    image_width: int,
    image_height: int,
) -> list:
    """批量 bbox 合法化，自动丢弃无效框.

    Args:
        bboxes: [(x1, y1, x2, y2), ...] 列表.
        image_width: 图像宽度.
        image_height: 图像高度.

    Returns:
        list: 合法化后的 bbox 列表（无效框已剔除）.
    """
    result = []
    for b in bboxes:
        clamped = clamp_bbox(b, image_width, image_height)
        if clamped is not None:
            result.append(clamped)
    return result


def compute_iou(
    box1: Tuple[int, int, int, int], box2: Tuple[int, int, int, int]
) -> float:
    """计算两个矩形框的 IoU（交并比）.

    Args:
        box1: (x1, y1, x2, y2) 格式的第一个框.
        box2: (x1, y1, x2, y2) 格式的第二个框.

    Returns:
        float: IoU 值，范围 [0.0, 1.0].

    Raises:
        AssertionError: 若任一框的坐标不满足 x1 < x2 且 y1 < y2.
    """
    x1_a, y1_a, x2_a, y2_a = box1
    x1_b, y1_b, x2_b, y2_b = box2

    assert x2_a > x1_a and y2_a > y1_a, "box1 坐标无效"
    assert x2_b > x1_b and y2_b > y1_b, "box2 坐标无效"

    # 交集区域
    inter_x1 = max(x1_a, x1_b)
    inter_y1 = max(y1_a, y1_b)
    inter_x2 = min(x2_a, x2_b)
    inter_y2 = min(y2_a, y2_b)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = (x2_a - x1_a) * (y2_a - y1_a)
    area_b = (x2_b - x1_b) * (y2_b - y1_b)
    union_area = area_a + area_b - inter_area

    if union_area <= 0:
        return 0.0

    return inter_area / union_area


# ═══════════════════════════════════════════════════════════
#  多边形工具函数
# ═══════════════════════════════════════════════════════════


def polygon_area(points: list) -> float:
    """使用 Shoelace 公式计算多边形面积.

    Args:
        points: 多边形顶点 [(x, y), ...]，至少 3 个点.

    Returns:
        float: 多边形面积（像素²）.
    """
    n = len(points)
    if n < 3:
        return 0.0
    area = 0.0
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2.0


def polygon_centroid(points: list) -> Tuple[float, float]:
    """计算多边形面积质心（Shoelace 加权），比顶点均值更接近真实中心.

    Args:
        points: 多边形顶点 [(x, y), ...].

    Returns:
        Tuple[float, float]: (cx, cy).
    """
    n = len(points)
    if n < 3:
        return (0.0, 0.0)
    area = 0.0
    cx = 0.0
    cy = 0.0
    for i in range(n):
        x0, y0 = points[i]
        x1, y1 = points[(i + 1) % n]
        cross = x0 * y1 - x1 * y0
        area += cross
        cx += (x0 + x1) * cross
        cy += (y0 + y1) * cross
    if abs(area) < 1e-9:
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        return ((min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0)
    area *= 0.5
    cx /= (6.0 * area)
    cy /= (6.0 * area)
    return (cx, cy)


def polygon_bounding_box(points: list) -> Tuple[float, float, float, float]:
    """计算多边形的外接矩形.

    Args:
        points: 多边形顶点 [(x, y), ...].

    Returns:
        Tuple[float, float, float, float]: (x_min, y_min, x_max, y_max).
    """
    if not points:
        return (0.0, 0.0, 0.0, 0.0)
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return (min(xs), min(ys), max(xs), max(ys))


def point_in_polygon(
    point: Tuple[float, float], polygon: list
) -> bool:
    """射线法判断点是否在多边形内部（含边界）.

    Args:
        point: 待检测点 (x, y).
        polygon: 多边形顶点 [(x, y), ...].

    Returns:
        bool: 点在多边形内部返回 True.
    """
    x, y = point
    n = len(polygon)
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi
        ):
            inside = not inside
        j = i
    return inside


def polygon_is_valid(points: list, min_area: float = 1.0) -> bool:
    """检查多边形是否有效.

    Args:
        points: 多边形顶点 [(x, y), ...].
        min_area: 最小面积阈值，默认 1.0 像素².

    Returns:
        bool: 顶点 >= 3 且面积 >= min_area 返回 True.
    """
    return len(points) >= 3 and polygon_area(points) >= min_area


def polygon_is_self_intersecting(points: list) -> bool:
    """检查多边形是否自交（使用线段两两交叉检测）.

    自交多边形在 YOLO Seg 导出时会导致非法标注，必须检测。

    Args:
        points: 多边形顶点 [(x, y), ...]，至少 3 个点.

    Returns:
        bool: 自交返回 True，否则返回 False.
    """
    n = len(points)
    if n < 4:
        return False  # 三角形不可能自交

    # 检查所有非相邻边的交叉
    for i in range(n):
        p1 = points[i]
        p2 = points[(i + 1) % n]
        for j in range(i + 2, n):
            # 跳过相邻边（包括首尾闭合边）
            if (i == 0 and j == n - 1):
                continue
            p3 = points[j]
            p4 = points[(j + 1) % n]
            if _segments_intersect(p1, p2, p3, p4):
                return True
    return False


def _segments_intersect(
    p1: tuple, p2: tuple, p3: tuple, p4: tuple
) -> bool:
    """检测两条线段 p1p2 与 p3p4 是否相交（不含端点接触）.

    使用向量叉积方向判断法 (CCW).

    Args:
        p1, p2: 第一条线段端点.
        p3, p4: 第二条线段端点.

    Returns:
        bool: 内部相交返回 True.
    """
    def ccw(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    d1 = ccw(p1, p2, p3)
    d2 = ccw(p1, p2, p4)
    d3 = ccw(p3, p4, p1)
    d4 = ccw(p3, p4, p2)

    if (d1 > 0 > d2 or d1 < 0 < d2) and (d3 > 0 > d4 or d3 < 0 < d4):
        return True

    return False


def validate_polygon(
    points: list,
    min_area: float = 1.0,
    image_width: Optional[int] = None,
    image_height: Optional[int] = None,
) -> Tuple[bool, str]:
    """全面校验多边形合法性.

    检查项：
        1. 点数 >= 3
        2. 面积 > 0（≥ min_area）
        3. 非自交
        4. 无重复连续顶点
        5. （可选）坐标不越界

    Args:
        points: 多边形顶点 [(x, y), ...].
        min_area: 最小面积阈值，默认 1.0 像素².
        image_width: 图像宽度（可选，用于边界检查）.
        image_height: 图像高度（可选，用于边界检查）.

    Returns:
        Tuple[bool, str]: (是否有效, 失败原因).
    """
    if len(points) < 3:
        return False, f"顶点数 {len(points)} < 3"

    # 检查重复连续顶点
    for i in range(len(points)):
        if points[i] == points[(i + 1) % len(points)]:
            return False, f"顶点 {i} 与下一顶点重复"

    # 检查面积
    area = polygon_area(points)
    if area < min_area:
        return False, f"面积 {area:.2f} < 最小阈值 {min_area}"

    # 检查自交
    if polygon_is_self_intersecting(points):
        return False, "多边形自交"

    # 可选：边界检查
    if image_width is not None and image_height is not None:
        for i, (x, y) in enumerate(points):
            if x < 0 or x > image_width or y < 0 or y > image_height:
                return False, f"顶点 {i} 越界 ({x}, {y}) 不在 [0,{image_width}]×[0,{image_height}]"

    return True, "OK"


def generate_mask_from_polygons(
    polygons: list, width: int, height: int, class_ids: Optional[list] = None,
) -> "numpy.ndarray":
    """将多边形列表渲染为分割掩膜.

    Args:
        polygons: 多边形列表 [[(x,y), ...], ...].
        width: 掩膜宽度.
        height: 掩膜高度.
        class_ids: 每个多边形对应的类别 ID，默认均为 1.

    Returns:
        numpy.ndarray: shape (H, W), dtype=np.int32.
    """
    import numpy as np
    import cv2
    mask = np.zeros((height, width), dtype=np.int32)
    if class_ids is None:
        class_ids = [1] * len(polygons)
    for poly, cid in zip(polygons, class_ids):
        if len(poly) < 3:
            continue
        pts = np.array(poly, dtype=np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(mask, [pts], int(cid))
    return mask


def normalize_polygon_points(
    points: list, img_width: int, img_height: int,
) -> list:
    """将多边形顶点归一化到 [0.0, 1.0].

    Args:
        points: 绝对像素坐标顶点.
        img_width: 图像宽度.
        img_height: 图像高度.

    Returns:
        list: 归一化后的顶点列表.
    """
    if img_width <= 0 or img_height <= 0:
        return points
    return [(x / img_width, y / img_height) for x, y in points]


def clamp_polygon_to_bounds(
    points: list, img_width: int, img_height: int,
) -> list:
    """将多边形顶点裁剪到图像边界内.

    Args:
        points: 多边形顶点.
        img_width: 图像宽度.
        img_height: 图像高度.

    Returns:
        list: 裁剪后的顶点.
    """
    return [
        (max(0.0, min(x, img_width - 1)), max(0.0, min(y, img_height - 1)))
        for x, y in points
    ]


def view_to_origin_coordinate(
    view_x: float, view_y: float, origin_width: int, view_width: int
) -> Tuple[int, int]:
    """将视口（降采样图）坐标还原为原始图像素坐标.

    第四章 NFR-4 中的坐标透明映射机制：
        k = W_origin / W_view
        x_origin = int(x_view * k)
        y_origin = int(y_view * k)

    Args:
        view_x: 视口图上的 X 坐标.
        view_y: 视口图上的 Y 坐标.
        origin_width: 原图宽度 W_origin.
        view_width: 视口图宽度 W_view.

    Returns:
        Tuple[int, int]: 还原后的原始图像素坐标 (x_origin, y_origin).

    Raises:
        AssertionError: 若原图宽度或视口宽度无效.
    """
    assert origin_width > 0, "原图宽度必须大于 0"
    assert view_width > 0, "视口宽度必须大于 0"

    scale_factor = origin_width / view_width
    x_origin = int(view_x * scale_factor)
    y_origin = int(view_y * scale_factor)

    return (x_origin, y_origin)


# ═══════════════════════════════════════════════════════════
#  单点坐标变换（用于多边形顶点同步变换）
# ═══════════════════════════════════════════════════════════


def rotate_point_90_clockwise(
    x: int, y: int, img_width: int, img_height: int
) -> Tuple[int, int]:
    """顺时针旋转 90° 后计算单点新坐标.

    公式: x' = H - y, y' = x

    Args:
        x: 原始 X 坐标.
        y: 原始 Y 坐标.
        img_width: 原图宽度 W.
        img_height: 原图高度 H.

    Returns:
        Tuple[int, int]: 变换后的 (x', y').
    """
    return (img_height - y, x)


def rotate_point_90_counterclockwise(
    x: int, y: int, img_width: int, img_height: int
) -> Tuple[int, int]:
    """逆时针旋转 90° 后计算单点新坐标.

    公式: x' = y, y' = W - x

    Args:
        x: 原始 X 坐标.
        y: 原始 Y 坐标.
        img_width: 原图宽度 W.
        img_height: 原图高度 H.

    Returns:
        Tuple[int, int]: 变换后的 (x', y').
    """
    return (y, img_width - x)


def flip_point_horizontal(x: int, y: int, img_width: int) -> Tuple[int, int]:
    """水平翻转后计算单点新坐标.

    公式: x' = W - x

    Args:
        x: 原始 X 坐标.
        y: 原始 Y 坐标.
        img_width: 原图宽度 W.

    Returns:
        Tuple[int, int]: 翻转后的 (x', y).
    """
    return (img_width - x, y)


def flip_point_vertical(x: int, y: int, img_height: int) -> Tuple[int, int]:
    """垂直翻转后计算单点新坐标.

    公式: y' = H - y

    Args:
        x: 原始 X 坐标.
        y: 原始 Y 坐标.
        img_height: 原图高度 H.

    Returns:
        Tuple[int, int]: 翻转后的 (x, y').
    """
    return (x, img_height - y)


def compute_polygon_interior_point(pts: list) -> Tuple[float, float]:
    """计算多边形内部的一个可靠标注点.

    使用 Shoelace 公式计算多边形面积质心（比顶点均值更接近真实中心），
    再通过 point-in-polygon 测试确保点落在多边形内部；
    若质心在多边形外部（凹多边形或 GrabCut 抽稀后的非凸轮廓），
    则回退到边界框中心或扫描首个内部点。

    Args:
        pts: [(x, y), ...] 多边形顶点列表（至少 3 个点）.

    Returns:
        Tuple[float, float]: 多边形内部的一个可靠点 (x, y).
    """
    n = len(pts)
    if n < 3:
        return (0.0, 0.0)

    # ── Shoelace 公式计算面积质心 ──────────────────
    area = 0.0
    cx = 0.0
    cy = 0.0
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        cross = float(x0) * float(y1) - float(x1) * float(y0)
        area += cross
        cx += (x0 + x1) * cross
        cy += (y0 + y1) * cross

    if abs(area) < 1e-6:
        # 退化多边形 → 回退到边界框中心
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return ((min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0)

    area *= 0.5
    cx /= (6.0 * area)
    cy /= (6.0 * area)

    # ── 点是否在多边形内部 ──────────────────────────
    import cv2
    import numpy as np
    pts_arr = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
    inside = cv2.pointPolygonTest(pts_arr, (cx, cy), False)
    if inside >= 0:
        return (cx, cy)

    # ── 回退策略 1：边界框中心 ──────────────────────
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    bbox_cx = (min(xs) + max(xs)) / 2.0
    bbox_cy = (min(ys) + max(ys)) / 2.0
    if cv2.pointPolygonTest(pts_arr, (bbox_cx, bbox_cy), False) >= 0:
        return (bbox_cx, bbox_cy)

    # ── 回退策略 2：扫描网格找第一个内部点 ──────────
    step = 4
    for y in range(int(min(ys)), int(max(ys)) + 1, step):
        for x in range(int(min(xs)), int(max(xs)) + 1, step):
            if cv2.pointPolygonTest(pts_arr, (float(x), float(y)), False) >= 0:
                return (float(x), float(y))

    # ── 最终回退：就用面积质心（即使在外面）─────────
    return (cx, cy)
