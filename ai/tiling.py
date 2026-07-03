"""高分辨率图像切片引擎 —— 滑动窗口裁剪与标注同步裁剪.

为超大尺寸图像（4K / 8K / 遥感影像 / 医学切片）提供滑动窗口切片能力，
同步裁剪所有标注 (bbox 和 polygon)，丢弃面积过小的标注残片。

严格遵循 BoxInk V1.2 §5 规格书：
    - 滑动窗口: for y in range(0, H, stride): for x in range(0, W, stride)
    - 重叠策略: stride = window_size × (1 - overlap_ratio)，推荐 overlap=0.2
    - 标签裁剪: 对 polygon 计算交集，clip polygon，丢弃小面积标注

核心类：
    TileResult (dataclass)
        单个切片的完整结果，包含:
        - image: 切片图像 (window_size × window_size × 3)
        - x_offset / y_offset: 切片在原图中的左上角坐标
        - tile_index: (col, row) 网格位置
        - bboxes / polygons: 裁剪后的标注（坐标相对于切片左上角）

    TilingEngine
        高分辨率图像切片引擎。核心特性:
        - 滑动窗口生成: 使用 while-break 模式避免边缘重复 tile
        - 边缘 padding: 不完整窗口用灰色 114 填充至固定尺寸
        - bbox 裁剪: 交集计算 → 相对坐标转换 → 小面积过滤
        - polygon 裁剪: Sutherland-Hodgman 多边形裁剪算法 → 相对坐标 → 面积过滤
        - get_tile_grid(): 预计算切片网格尺寸 (cols, rows)
        - generate_tiles(): 生成器模式，按需产出切片
"""

from typing import List, Tuple, Optional, Iterator
from dataclasses import dataclass
import numpy as np

from ai.types import TilingConfig


@dataclass
class TileResult:
    """单个切片的完整结果.

    Attributes:
        image: 切片图像 (window_size, window_size, 3).
        x_offset: 切片在原图中的左上角 X 坐标.
        y_offset: 切片在原图中的左上角 Y 坐标.
        tile_index: 切片在网格中的位置 (col, row).
        bboxes: 裁剪后的矩形标注列表（坐标相对于切片左上角）.
        polygons: 裁剪后的多边形标注列表（坐标相对于切片左上角）.
    """

    image: np.ndarray
    x_offset: int
    y_offset: int
    tile_index: Tuple[int, int]
    bboxes: List[Tuple[int, int, int, int]]
    polygons: List[List[Tuple[int, int]]]


class TilingEngine:
    """高分辨率图像切片引擎.

    对超大尺寸图像（4K/8K/医学切片/遥感影像）执行滑动窗口裁剪，
    同步裁剪所有标注（bbox 和 polygon），丢弃面积过小的标注残片。

    Usage:
        engine = TilingEngine(TilingConfig(window_size=640, overlap_ratio=0.2))
        for tile in engine.generate_tiles(image, bboxes, polygons):
            process_tile(tile)
    """

    def __init__(self, config: Optional[TilingConfig] = None):
        """初始化切片引擎.

        Args:
            config: 切片配置；为 None 时使用默认配置.
        """
        self.config = config or TilingConfig()

    @property
    def stride(self) -> int:
        """计算滑动步长."""
        return self.config.stride

    def get_tile_grid(self, image_width: int, image_height: int) -> Tuple[int, int]:
        """计算切片网格尺寸.

        Args:
            image_width: 图像宽度.
            image_height: 图像高度.

        Returns:
            Tuple[int, int]: (cols, rows) 网格列数和行数.
        """
        win = self.config.window_size
        s = self.stride
        cols = max(1, int(np.ceil((image_width - win) / s)) + 1)
        rows = max(1, int(np.ceil((image_height - win) / s)) + 1)
        return (cols, rows)

    def generate_tile_positions(
        self, image_width: int, image_height: int
    ) -> List[Tuple[int, int, int, int]]:
        """预计算所有切片位置（最后一个 tile 贴边对齐）.

        规则：
            最后一个 tile 必须贴边：
              x = image_width - window_size
              y = image_height - window_size
            而不是 for x in range(...) 直接结束导致右侧/底部区域未覆盖。

        Args:
            image_width: 图像宽度（像素）.
            image_height: 图像高度（像素）.

        Returns:
            List[Tuple]: [(col, row, x_start, y_start), ...] 所有切片位置.
        """
        win = self.config.window_size
        s = self.stride

        positions: List[Tuple[int, int, int, int]] = []

        # Y 方向：while-break 模式，最后一行贴底边
        y_start = 0
        row = 0
        while y_start < image_height:
            if y_start + win > image_height:
                y_start = image_height - win  # 贴底边

            x_start = 0
            col = 0
            while x_start < image_width:
                if x_start + win > image_width:
                    x_start = image_width - win  # 贴右边

                positions.append((col, row, x_start, y_start))

                if x_start + win >= image_width:
                    break
                col += 1
                x_start += s

            if y_start + win >= image_height:
                break
            row += 1
            y_start += s

        return positions

    def generate_tiles(
        self,
        image: np.ndarray,
        bboxes: Optional[List[Tuple[int, int, int, int]]] = None,
        polygons: Optional[List[List[Tuple[int, int]]]] = None,
    ) -> Iterator[TileResult]:
        """生成滑动窗口切片.

        对图像执行滑动窗口裁剪，同步裁剪所有标注。
        使用 while 循环 + break 模式避免边缘区域重复生成 tile。

        Args:
            image: 输入图像 (H, W, 3), dtype=np.uint8.
            bboxes: 矩形标注列表 [(x1, y1, x2, y2), ...].
            polygons: 多边形标注列表 [[(x,y), ...], ...].

        Yields:
            TileResult: 每个切片窗口的完整结果.
        """
        if bboxes is None:
            bboxes = []
        if polygons is None:
            polygons = []

        H, W = image.shape[:2]
        win = self.config.window_size
        s = self.stride
        min_area = self.config.min_area_threshold

        col = 0
        y_start = 0
        row = 0

        while y_start < H:
            # 如果窗口超出图像底部边界 → 回退到边界并标记为最后一行
            if y_start + win > H:
                y_start = H - win
            last_row = (y_start + win >= H)

            col = 0
            x_start = 0

            while x_start < W:
                # 如果窗口超出图像右侧边界 → 回退到边界并标记为最后一列
                if x_start + win > W:
                    x_start = W - win
                last_col = (x_start + win >= W)

                x_end = min(x_start + win, W)
                y_end = min(y_start + win, H)

                # 裁剪图像
                tile_img = image[y_start:y_end, x_start:x_end].copy()

                # 如果窗口不完整（边缘），padding 到固定尺寸
                if tile_img.shape[0] != win or tile_img.shape[1] != win:
                    padded = np.full(
                        (win, win, 3), 114, dtype=np.uint8
                    )
                    padded[: tile_img.shape[0], : tile_img.shape[1]] = tile_img
                    tile_img = padded

                # ── 裁剪 bbox ──────────────────────────
                tile_bboxes = self._clip_bboxes(
                    bboxes, x_start, y_start, x_end, y_end, min_area
                )

                # ── 裁剪 polygon ───────────────────────
                tile_polygons = self._clip_polygons(
                    polygons, x_start, y_start, x_end, y_end, min_area
                )

                yield TileResult(
                    image=tile_img,
                    x_offset=x_start,
                    y_offset=y_start,
                    tile_index=(col, row),
                    bboxes=tile_bboxes,
                    polygons=tile_polygons,
                )

                if last_col:
                    break
                col += 1
                x_start += s

            if last_row:
                break
            row += 1
            y_start += s

    # ── 标注裁剪 ─────────────────────────────────────

    @staticmethod
    def _clip_bboxes(
        bboxes: List[Tuple[int, int, int, int]],
        x_start: int,
        y_start: int,
        x_end: int,
        y_end: int,
        min_area: float,
    ) -> List[Tuple[int, int, int, int]]:
        """裁剪 bbox 到切片窗口内.

        计算每个 bbox 与切片窗口的交集矩形，
        将坐标转换为相对于切片左上角，丢弃面积过小的残片。

        Args:
            bboxes: 原始 bbox 列表.
            x_start, y_start, x_end, y_end: 切片窗口在原图的坐标范围.
            min_area: 最小保留面积阈值（像素²）.

        Returns:
            List: 裁剪后的 bbox 列表（相对坐标）.
        """
        clipped = []
        for b in bboxes:
            # 计算交集
            ix1 = max(b[0], x_start)
            iy1 = max(b[1], y_start)
            ix2 = min(b[2], x_end)
            iy2 = min(b[3], y_end)

            if ix2 <= ix1 or iy2 <= iy1:
                continue  # 无交集

            area = (ix2 - ix1) * (iy2 - iy1)
            if area < min_area:
                continue  # 面积太小，丢弃

            # 转换为相对坐标
            clipped.append((
                ix1 - x_start,
                iy1 - y_start,
                ix2 - x_start,
                iy2 - y_start,
            ))

        return clipped

    @staticmethod
    def _clip_polygons(
        polygons: List[List[Tuple[int, int]]],
        x_start: int,
        y_start: int,
        x_end: int,
        y_end: int,
        min_area: float,
    ) -> List[List[Tuple[int, int]]]:
        """裁剪 polygon 到切片窗口内.

        使用 Sutherland-Hodgman 多边形裁剪算法与切片窗口求交集。
        裁剪后检查：
          - 面积 > min_area（绝对像素²）
          - 保留面积 / 原面积 >= min_area_ratio（默认 0.15）
        不满足任一条件则丢弃，避免产生 1 像素残片垃圾标注。

        AI IMPLEMENTATION RULE:
            任何 Polygon 裁剪后必须检查：
              面积 > min_area
              面积占比 > min_ratio(0.15)
              点数 >= 3
            否则丢弃

        Args:
            polygons: 原始多边形列表 [[(x,y), ...], ...].
            x_start, y_start, x_end, y_end: 切片窗口在原图的坐标范围.
            min_area: 最小保留面积阈值（像素²）.

        Returns:
            List: 裁剪后的多边形列表（相对坐标）.
        """
        crop_rect = (x_start, y_start, x_end - 1, y_end - 1)
        clipped = []
        min_area_ratio = 0.15  # 保留面积占比阈值

        for poly in polygons:
            if len(poly) < 3:
                continue

            # 计算原始面积
            original_area = TilingEngine._polygon_area(poly)
            if original_area <= 0:
                continue

            # 使用 Sutherland-Hodgman 算法裁剪多边形
            result = TilingEngine._sutherland_hodgman_clip(
                poly, crop_rect
            )

            if result is None or len(result) < 3:
                continue

            # 转换为相对坐标（Sutherland-Hodgman 返回 float，四舍五入为 int）
            rel_poly = [
                (int(round(x - x_start)), int(round(y - y_start))) for x, y in result
            ]

            # 计算裁剪后的多边形面积（Shoelace 公式）
            area = TilingEngine._polygon_area(rel_poly)

            # 检查 1：绝对面积阈值
            if area < min_area:
                continue

            # 检查 2：面积占比（保留面积 / 原面积）
            area_ratio = area / original_area
            if area_ratio < min_area_ratio:
                continue

            clipped.append(rel_poly)

        return clipped

    # ── Sutherland-Hodgman 多边形裁剪 ────────────────

    @staticmethod
    def _sutherland_hodgman_clip(
        polygon: List[Tuple[int, int]],
        clip_rect: Tuple[int, int, int, int],
    ) -> Optional[List[Tuple[int, int]]]:
        """Sutherland-Hodgman 多边形裁剪算法.

        逐边裁剪多边形，保留在裁剪矩形内的部分。

        Args:
            polygon: 待裁剪多边形 [(x, y), ...].
            clip_rect: 裁剪矩形 (x_min, y_min, x_max, y_max).

        Returns:
            Optional[List]: 裁剪后的多边形；完全在矩形外返回 None.
        """
        x_min, y_min, x_max, y_max = clip_rect

        # 裁剪矩形的四条边：(边界值, 是X边界?, 是最大值边界?)
        edges = [
            (x_min, True, False),   # 左边界: x >= x_min
            (x_max, True, True),     # 右边界: x <= x_max
            (y_min, False, False),   # 上边界: y >= y_min
            (y_max, False, True),    # 下边界: y <= y_max
        ]

        output = polygon

        for boundary, is_x, is_max in edges:
            if not output:
                return None

            input_list = output
            output = []

            for i in range(len(input_list)):
                p1 = input_list[i]
                p2 = input_list[(i + 1) % len(input_list)]

                val1 = p1[0] if is_x else p1[1]
                val2 = p2[0] if is_x else p2[1]

                inside1 = (not is_max and val1 >= boundary) or (
                    is_max and val1 <= boundary
                )
                inside2 = (not is_max and val2 >= boundary) or (
                    is_max and val2 <= boundary
                )

                if inside1 and inside2:
                    # 两个点都在内部 → 保留 p2
                    output.append(p2)
                elif inside1 and not inside2:
                    # p1 在内、p2 在外 → 计算交点
                    intersection = TilingEngine._line_rect_intersection(
                        p1, p2, boundary, is_x
                    )
                    output.append(intersection)
                elif not inside1 and inside2:
                    # p1 在外、p2 在内 → 计算交点 + 保留 p2
                    intersection = TilingEngine._line_rect_intersection(
                        p1, p2, boundary, is_x
                    )
                    output.append(intersection)
                    output.append(p2)
                # else: 两个点都在外部 → 不添加任何点

        # 去重首尾重复点
        if len(output) >= 2 and output[0] == output[-1]:
            output = output[:-1]

        return output if len(output) >= 3 else None

    @staticmethod
    def _line_rect_intersection(
        p1: Tuple[int, int],
        p2: Tuple[int, int],
        boundary: int,
        is_x: bool,
    ) -> Tuple[float, float]:
        """计算线段与裁剪边界的交点.

        Args:
            p1, p2: 线段端点.
            boundary: 裁剪边界值.
            is_x: True 表示裁剪 X 坐标，False 表示裁剪 Y 坐标.

        Returns:
            Tuple[float, float]: 交点坐标.
        """
        x1, y1 = p1
        x2, y2 = p2

        if is_x:
            # 垂直边界：x = boundary
            if abs(x2 - x1) < 1e-9:
                return (float(boundary), float(y1))
            t = (boundary - x1) / (x2 - x1)
            return (float(boundary), y1 + t * (y2 - y1))
        else:
            # 水平边界：y = boundary
            if abs(y2 - y1) < 1e-9:
                return (float(x1), float(boundary))
            t = (boundary - y1) / (y2 - y1)
            return (x1 + t * (x2 - x1), float(boundary))

    # ── 辅助计算 ─────────────────────────────────────

    @staticmethod
    def _polygon_area(polygon: List[Tuple[int, int]]) -> float:
        """使用 Shoelace 公式计算多边形面积.

        Args:
            polygon: 多边形顶点 [(x, y), ...].

        Returns:
            float: 多边形面积（像素²）.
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
