"""多边形工具函数集 —— 几何计算、格式转换、掩膜生成与 IoU 评估.

提供多边形标注的完整工具链，覆盖从几何计算到导出格式转换的全部需求。

几何计算：
    polygon_area(polygon) — Shoelace 公式计算多边形面积
    polygon_centroid(polygon) — 顶点均值法计算几何中心
    polygon_bounding_box(polygon) — 最小外接矩形
    polygon_is_clockwise(polygon) — 判断顶点排列方向 (屏幕坐标系)
    ensure_clockwise(polygon) — 确保顺时针排列 (COCO 格式要求)

坐标变换：
    normalize_polygon(polygon, W, H) — 归一化到 [0,1] (YOLO 分割格式)
    clip_polygon_to_image(polygon, W, H) — 钳制顶点到图像边界内

格式互转：
    bbox_to_polygon(x1,y1,x2,y2) — 矩形转 4 顶点多边形

掩膜生成（用于语义分割训练数据）：
    generate_mask_from_polygons(polygons, H, W, class_ids) — 多类掩膜 (int32)
    generate_binary_mask_from_polygons(polygons, H, W) — 二值掩膜 (uint8, 255/0)

质量评估：
    polygon_iou(poly1, poly2, H, W) — 栅格化 IoU 计算

后处理：
    simplify_polygon(polygon, epsilon_factor) — Douglas-Peucker 顶点抽稀
"""

from typing import List, Tuple
import numpy as np
import cv2


def polygon_area(polygon: List[Tuple[int, int]]) -> float:
    """使用 Shoelace 公式计算多边形面积.

    Args:
        polygon: 多边形顶点 [(x, y), ...]，顶点按顺时针或逆时针排列.

    Returns:
        float: 面积（像素²）；顶点数 < 3 返回 0.
    """
    if len(polygon) < 3:
        return 0.0
    area = 0.0
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2.0


def polygon_centroid(polygon: List[Tuple[int, int]]) -> Tuple[float, float]:
    """计算多边形几何中心点 (Centroid).

    使用多边形顶点平均值（适用于凸多边形和近似凸的多边形）。

    Args:
        polygon: 多边形顶点 [(x, y), ...].

    Returns:
        Tuple[float, float]: (cx, cy) 中心点坐标.
    """
    if not polygon:
        return (0.0, 0.0)
    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]
    return (sum(xs) / len(xs), sum(ys) / len(ys))


def polygon_bounding_box(
    polygon: List[Tuple[int, int]]
) -> Tuple[int, int, int, int]:
    """计算多边形的最小外接矩形.

    Args:
        polygon: 多边形顶点 [(x, y), ...].

    Returns:
        Tuple[int, int, int, int]: (x1, y1, x2, y2) 外接矩形.
    """
    if not polygon:
        return (0, 0, 0, 0)
    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]
    return (min(xs), min(ys), max(xs), max(ys))


def normalize_polygon(
    polygon: List[Tuple[int, int]],
    img_width: int,
    img_height: int,
) -> List[Tuple[float, float]]:
    """将多边形顶点归一化到 [0, 1] 范围.

    用于 YOLO 分割格式导出。

    Args:
        polygon: 多边形顶点 [(x, y), ...]（像素坐标）.
        img_width: 图像宽度.
        img_height: 图像高度.

    Returns:
        List[Tuple[float, float]]: 归一化后的顶点 [(x/W, y/H), ...].
    """
    if img_width <= 0 or img_height <= 0:
        return []
    return [(x / img_width, y / img_height) for x, y in polygon]


def clip_polygon_to_image(
    polygon: List[Tuple[int, int]],
    img_width: int,
    img_height: int,
) -> List[Tuple[int, int]]:
    """将多边形顶点裁剪到图像边界内.

    超出边界的顶点被钳制到边界。

    Args:
        polygon: 多边形顶点 [(x, y), ...]（像素坐标）.
        img_width: 图像宽度.
        img_height: 图像高度.

    Returns:
        List[Tuple[int, int]]: 裁剪后的顶点.
    """
    return [
        (max(0, min(x, img_width - 1)), max(0, min(y, img_height - 1)))
        for x, y in polygon
    ]


def bbox_to_polygon(
    x1: int, y1: int, x2: int, y2: int
) -> List[Tuple[int, int]]:
    """将矩形 bbox 转换为 4 顶点多边形.

    Args:
        x1, y1: 左上角坐标.
        x2, y2: 右下角坐标.

    Returns:
        List[Tuple[int, int]]: [(x1,y1), (x2,y1), (x2,y2), (x1,y2)].
    """
    return [
        (x1, y1),
        (x2, y1),
        (x2, y2),
        (x1, y2),
    ]


def generate_mask_from_polygons(
    polygons: List[List[Tuple[int, int]]],
    img_height: int,
    img_width: int,
    class_ids: List[int] = None,
) -> np.ndarray:
    """从多边形列表生成分类掩膜图像.

    使用 cv2.fillPoly 将多边形填充到掩膜中。
    用于 U-Net / DeepLab 语义分割训练数据生成。

    Args:
        polygons: 多边形顶点列表 [[(x,y), ...], ...].
        img_height: 图像高度.
        img_width: 图像宽度.
        class_ids: 每个多边形的类别 ID 列表；为 None 时全部填充为 1.

    Returns:
        np.ndarray: (H, W) 单通道掩膜，每个像素值为 class_id.
    """
    mask = np.zeros((img_height, img_width), dtype=np.int32)

    if class_ids is None:
        class_ids = [1] * len(polygons)

    for poly, class_id in zip(polygons, class_ids):
        if len(poly) < 3:
            continue
        pts = np.array(poly, dtype=np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(mask, [pts], int(class_id))

    return mask


def generate_binary_mask_from_polygons(
    polygons: List[List[Tuple[int, int]]],
    img_height: int,
    img_width: int,
) -> np.ndarray:
    """从多边形列表生成二值掩膜图像.

    Args:
        polygons: 多边形顶点列表.
        img_height: 图像高度.
        img_width: 图像宽度.

    Returns:
        np.ndarray: (H, W) 单通道 uint8 二值掩膜，前景 255，背景 0.
    """
    mask = np.zeros((img_height, img_width), dtype=np.uint8)

    for poly in polygons:
        if len(poly) < 3:
            continue
        pts = np.array(poly, dtype=np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(mask, [pts], 255)

    return mask


def polygon_iou(
    poly1: List[Tuple[int, int]],
    poly2: List[Tuple[int, int]],
    img_height: int,
    img_width: int,
) -> float:
    """计算两个多边形之间的 IoU（Intersection over Union）.

    通过栅格化两个多边形到同一张二值掩膜来计算 IoU.

    Args:
        poly1: 第一个多边形顶点.
        poly2: 第二个多边形顶点.
        img_height: 图像高度（用于掩膜尺寸）.
        img_width: 图像宽度.

    Returns:
        float: IoU 值 [0.0, 1.0].
    """
    mask1 = generate_binary_mask_from_polygons([poly1], img_height, img_width)
    mask2 = generate_binary_mask_from_polygons([poly2], img_height, img_width)

    intersection = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()

    if union == 0:
        return 0.0
    return float(intersection) / float(union)


def simplify_polygon(
    polygon: List[Tuple[int, int]], epsilon_factor: float = 0.008
) -> List[Tuple[int, int]]:
    """使用 Douglas-Peucker 算法简化多边形.

    Args:
        polygon: 原始多边形顶点.
        epsilon_factor: 抽稀系数（相对于轮廓周长）.

    Returns:
        List[Tuple[int, int]]: 简化后的顶点列表.
    """
    if len(polygon) < 4:
        return polygon

    pts = np.array(polygon, dtype=np.int32).reshape(-1, 1, 2)
    arc_len = cv2.arcLength(pts, True)
    epsilon = epsilon_factor * arc_len
    approx = cv2.approxPolyDP(pts, epsilon, True)

    result = [(int(pt[0][0]), int(pt[0][1])) for pt in approx]
    return result


def polygon_is_clockwise(polygon: List[Tuple[int, int]]) -> bool:
    """判断多边形顶点是否为顺时针排列.

    Args:
        polygon: 多边形顶点.

    Returns:
        bool: 顺时针返回 True，逆时针返回 False.
    """
    area = 0.0
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    # 屏幕坐标系（Y轴向下）：area > 0 表示顺时针
    return area > 0


def ensure_clockwise(polygon: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """确保多边形顶点为顺时针排列（COCO 格式要求）.

    Args:
        polygon: 多边形顶点.

    Returns:
        List[Tuple[int, int]]: 顺时针排列的顶点.
    """
    if polygon_is_clockwise(polygon):
        return polygon
    return list(reversed(polygon))
