"""GrabCut 半自动多边形分割引擎.

基于 OpenCV GrabCut 算法，从用户画笔涂抹的前景区域提取物体轮廓，
生成闭合多边形标注。支持两种初始化模式：
  - 画笔涂抹模式 (GC_INIT_WITH_MASK): 用户用画笔标记前景/背景区域
  - 矩形框模式 (GC_INIT_WITH_RECT): 用户拖拽矩形框圈定目标区域

核心流程：
    1. 用户在画布上涂抹前景区域（红色半透明笔迹）
    2. 笔迹转换为 GrabCut 初始化掩膜
    3. GrabCut 算法迭代分割（后台线程）
    4. 从分割掩膜提取闭合多边形轮廓
    5. 轮廓抽稀（Douglas-Peucker）减少顶点数
    6. 返回 PolygonResult 供逻辑层创建标注

核心类：
    GrabCutEngine — 同步分割器，执行 cv2.grabCut + 轮廓提取
    GrabCutWorker(QThread) — 后台工作线程，通过信号投递结果

依赖：OpenCV (cv2), numpy
"""

import cv2
import numpy as np
from typing import List, Optional, Tuple

from PySide6.QtCore import QThread, Signal

from ai.types import Point2D, PolygonResult


class GrabCutEngine:
    """GrabCut 同步分割器.

    从用户涂抹的笔迹掩膜中提取物体多边形轮廓。

    Usage:
        engine = GrabCutEngine()
        result = engine.segment_with_strokes(image, strokes, (w, h))
        if result and result.is_valid:
            # 使用 result 创建标注
    """

    # 分割参数
    ITER_COUNT: int = 5           # GrabCut 迭代次数
    CONTOUR_EPSILON: float = 0.005  # Douglas-Peucker 抽稀系数（相对周长）
    MIN_CONTOUR_AREA: int = 100     # 最小轮廓面积（像素²）
    BRUSH_RADIUS: int = 8           # 画笔半径（用于掩膜膨胀）

    def segment_with_strokes(
        self,
        image: np.ndarray,
        strokes: List[List[Tuple[int, int]]],
        image_size: Tuple[int, int],
    ) -> Optional[PolygonResult]:
        """从画笔涂抹笔迹中分割物体轮廓.

        Args:
            image: BGR 图像 (H, W, 3).
            strokes: 笔迹列表，每个笔迹是一系列 (x, y) 坐标点.
            image_size: 图像尺寸 (width, height).

        Returns:
            Optional[PolygonResult]: 分割结果；失败返回 None.
        """
        if image is None or not strokes:
            return None

        H, W = image.shape[:2]

        # 构建初始化掩膜
        mask = self._build_mask_from_strokes(strokes, W, H)
        if mask is None:
            return None

        return self._run_grabcut(image, mask, W, H)

    def segment_with_rect(
        self,
        image: np.ndarray,
        rect: Tuple[int, int, int, int],
    ) -> Optional[PolygonResult]:
        """从矩形框中分割物体轮廓.

        Args:
            image: BGR 图像 (H, W, 3).
            rect: (x, y, w, h) 矩形框.

        Returns:
            Optional[PolygonResult]: 分割结果；失败返回 None.
        """
        if image is None:
            return None

        x, y, w, h = rect
        if w < 10 or h < 10:
            return None

        H, W = image.shape[:2]

        # 裁剪矩形到图像边界
        x = max(0, x)
        y = max(0, y)
        w = min(w, W - x)
        h = min(h, H - y)

        try:
            mask = np.zeros((H, W), dtype=np.uint8)
            bgd_model = np.zeros((1, 65), np.float64)
            fgd_model = np.zeros((1, 65), np.float64)

            cv2.grabCut(
                image, mask, (x, y, w, h),
                bgd_model, fgd_model,
                self.ITER_COUNT, cv2.GC_INIT_WITH_RECT
            )

            # 提取前景掩膜
            fg_mask = np.where(
                (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0
            ).astype(np.uint8)

            return self._extract_polygon(fg_mask)

        except Exception:
            return None

    def _build_mask_from_strokes(
        self,
        strokes: List[List[Tuple[int, int]]],
        W: int, H: int,
    ) -> Optional[np.ndarray]:
        """将画笔笔迹转换为 GrabCut 初始化掩膜.

        笔迹区域标记为可能前景 (GC_PR_FGD = 3)，
        其余区域标记为可能背景 (GC_BGD = 0)。

        Args:
            strokes: 笔迹坐标列表.
            W: 图像宽度.
            H: 图像高度.

        Returns:
            Optional[np.ndarray]: uint8 掩膜；无效输入返回 None.
        """
        if not strokes:
            return None

        # 创建笔迹掩膜（白色 = 前景区域）
        stroke_mask = np.zeros((H, W), dtype=np.uint8)
        for stroke in strokes:
            if len(stroke) < 2:
                continue
            for i in range(len(stroke) - 1):
                x1, y1 = stroke[i]
                x2, y2 = stroke[i + 1]
                cv2.line(stroke_mask, (x1, y1), (x2, y2), 255, self.BRUSH_RADIUS * 2)

        # 膨胀笔迹区域，确保覆盖足够面积
        kernel = np.ones((3, 3), np.uint8)
        stroke_mask = cv2.dilate(stroke_mask, kernel, iterations=2)

        # 检查是否有足够的前景区域
        if cv2.countNonZero(stroke_mask) < 50:
            return None

        # 构建 GrabCut 掩膜：笔迹区域 = 可能前景，其余 = 可能背景
        gc_mask = np.full((H, W), cv2.GC_BGD, dtype=np.uint8)
        gc_mask[stroke_mask > 0] = cv2.GC_PR_FGD

        return gc_mask

    def _run_grabcut(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        W: int, H: int,
    ) -> Optional[PolygonResult]:
        """执行 GrabCut 分割并提取多边形轮廓.

        Args:
            image: BGR 图像.
            mask: GrabCut 初始化掩膜.
            W: 图像宽度.
            H: 图像高度.

        Returns:
            Optional[PolygonResult]: 分割结果.
        """
        try:
            bgd_model = np.zeros((1, 65), np.float64)
            fgd_model = np.zeros((1, 65), np.float64)

            cv2.grabCut(
                image, mask, None,
                bgd_model, fgd_model,
                self.ITER_COUNT, cv2.GC_INIT_WITH_MASK
            )

            # 提取前景掩膜
            fg_mask = np.where(
                (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0
            ).astype(np.uint8)

            return self._extract_polygon(fg_mask)

        except Exception:
            return None

    def _extract_polygon(self, fg_mask: np.ndarray) -> Optional[PolygonResult]:
        """从前景掩膜中提取闭合多边形轮廓.

        使用 cv2.findContours 提取最大轮廓，
        然后用 Douglas-Peucker 算法抽稀减少顶点数。

        Args:
            fg_mask: 二值前景掩膜 (0/255).

        Returns:
            Optional[PolygonResult]: 提取的多边形；无有效轮廓返回 None.
        """
        contours, _ = cv2.findContours(
            fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        if not contours:
            return None

        # 选择最大轮廓
        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)

        if area < self.MIN_CONTOUR_AREA:
            return None

        # Douglas-Peucker 抽稀
        arc_len = cv2.arcLength(largest, True)
        epsilon = self.CONTOUR_EPSILON * arc_len
        approx = cv2.approxPolyDP(largest, epsilon, True)

        # 转换为 Point2D 列表
        points = []
        for pt in approx:
            x, y = int(pt[0][0]), int(pt[0][1])
            points.append(Point2D(x, y))

        if len(points) < 3:
            return None

        return PolygonResult(
            points=points,
            label="",
            confidence=1.0,
            source="ai_grabcut",
        )


class GrabCutWorker(QThread):
    """GrabCut 分割后台工作线程.

    在独立线程中执行 GrabCut 分割，通过信号投递结果回主线程。

    Signals:
        progress: 进度描述 (str).
        segmentation_ready: 分割完成 (PolygonResult or None).
        finished: 工作完成 (success: bool).
        error_occurred: 错误发生 (str).
    """

    progress = Signal(str)
    segmentation_ready = Signal(object)  # Optional[PolygonResult]
    finished = Signal(bool)
    error_occurred = Signal(str)

    def __init__(
        self,
        image: np.ndarray,
        strokes: List[List[Tuple[int, int]]],
        image_size: Tuple[int, int],
        parent=None,
    ):
        """初始化 GrabCut 工作线程.

        Args:
            image: BGR 图像.
            strokes: 画笔笔迹列表.
            image_size: 图像尺寸 (width, height).
            parent: 父级 QObject.
        """
        super().__init__(parent)
        self._image = image
        self._strokes = strokes
        self._image_size = image_size

    def run(self) -> None:
        """在后台线程中执行 GrabCut 分割."""
        try:
            self.progress.emit("正在进行 GrabCut 分割...")

            engine = GrabCutEngine()
            result = engine.segment_with_strokes(
                self._image, self._strokes, self._image_size
            )

            self.segmentation_ready.emit(result)
            self.finished.emit(result is not None)

        except Exception as e:
            self.error_occurred.emit(f"GrabCut 分割失败: {str(e)}")
            self.segmentation_ready.emit(None)
            self.finished.emit(False)
