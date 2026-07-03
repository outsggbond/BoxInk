"""Letterbox 智能缩放 —— 保持宽高比的等比缩放与 padding 填充.

为 YOLO 等固定输入尺寸的深度学习模型提供标准的图像预处理操作。
严格遵循 BoxInk V1.2 §3 规格书，同时输出 2×3 仿射变换矩阵用于同步标注坐标。

核心类：
    LetterboxResize(target_size=(640, 640))
        保持宽高比的智能图像缩放器。输入任意尺寸图像，输出固定尺寸图像，
        不产生拉伸变形。

        处理流程：
        1. 计算缩放比例: scale = min(target_w / W, target_h / H)
        2. 等比缩放:     cv2.resize(image, (new_w, new_h), INTER_LINEAR)
        3. 居中 padding: cv2.copyMakeBorder，灰色 114 填充 (YOLO 标准)
        4. 构建仿射矩阵: A = [[scale, 0, pad_left], [0, scale, pad_top]]

        仿射变换公式：
            [x', y', 1]^T = A × [x, y, 1]^T

        辅助方法：
        - transform_coordinates(points, matrix): 正向变换坐标
        - inverse_transform(points, matrix): 反向还原到原图空间

    常量：
        PAD_COLOR = (114, 114, 114) — YOLO 标准灰色填充色
"""

from typing import Tuple
import numpy as np
import cv2

from ai.types import LetterboxResult


class LetterboxResize:
    """保持宽高比的智能图像缩放器.

    输入任意尺寸图像，输出固定尺寸的图像，不产生拉伸变形。
    同时输出仿射变换矩阵，用于同步变换标注坐标。

    Usage:
        resizer = LetterboxResize(target_size=(640, 640))
        result = resizer.process(image)
        # result.image       → 缩放填充后的图像
        # result.transform_matrix → 用于坐标同步的仿射矩阵
    """

    # 填充颜色 (B, G, R) —— 灰色 114（YOLO 标准填充色）
    PAD_COLOR: Tuple[int, int, int] = (114, 114, 114)

    def __init__(self, target_size: Tuple[int, int] = (640, 640)):
        """初始化 Letterbox 缩放器.

        Args:
            target_size: 目标尺寸 (width, height)，默认 (640, 640).
        """
        self.target_w, self.target_h = target_size

    def process(self, image: np.ndarray) -> "LetterboxResult":
        """执行 letterbox 缩放操作.

        Args:
            image: 输入图像 (H, W, 3), dtype=np.uint8.

        Returns:
            LetterboxResult: 包含缩放图像、比例、padding 和仿射矩阵的结果.

        Raises:
            ValueError: 当输入图像不是三通道时.
        """
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(
                f"输入图像必须为三通道 (H, W, 3)，实际 shape={image.shape}"
            )

        H, W = image.shape[:2]

        # ── Step 1：计算缩放比例 ──────────────────────
        scale = min(self.target_w / W, self.target_h / H)

        # ── Step 2：计算新尺寸 ────────────────────────
        new_w = int(round(W * scale))
        new_h = int(round(H * scale))

        # ── Step 3：缩放图像 ──────────────────────────
        if (new_w, new_h) != (W, H):
            resized = cv2.resize(
                image, (new_w, new_h), interpolation=cv2.INTER_LINEAR
            )
        else:
            resized = image.copy()

        # ── Step 4：居中 padding ─────────────────────
        # AI IMPLEMENTATION RULE:
        #   任何 Padding 最终必须满足 output_width == target_width 且
        #   output_height == target_height.
        #   允许左右 Padding 差 1 像素，允许上下 Padding 差 1 像素.
        #   使用 floor(左/上) + ceil(右/下) 确保总 padding = target - new
        pad_w = self.target_w - new_w
        pad_h = self.target_h - new_h

        # padding 左右均分: left = floor(pad_w/2), right = pad_w - left (≈ceil)
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left
        # padding 上下均分: top = floor(pad_h/2), bottom = pad_h - top (≈ceil)
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top

        # 创建填充画布
        padded = cv2.copyMakeBorder(
            resized,
            pad_top, pad_bottom, pad_left, pad_right,
            borderType=cv2.BORDER_CONSTANT,
            value=self.PAD_COLOR,
        )

        # 断言：输出尺寸必须严格等于目标尺寸（AI 规格要求）
        assert padded.shape[1] == self.target_w, (
            f"Letterbox 宽度不一致: {padded.shape[1]} != {self.target_w}"
        )
        assert padded.shape[0] == self.target_h, (
            f"Letterbox 高度不一致: {padded.shape[0]} != {self.target_h}"
        )

        # ── Step 5：构建仿射变换矩阵 ──────────────────
        # A = [[scale, 0, pad_left], [0, scale, pad_top]]
        transform_matrix = np.array([
            [scale, 0.0, float(pad_left)],
            [0.0, scale, float(pad_top)],
        ], dtype=np.float64)

        return LetterboxResult(
            image=padded,
            scale=scale,
            pad_x=pad_left,
            pad_y=pad_top,
            transform_matrix=transform_matrix,
        )

    def transform_coordinates(
        self, points: np.ndarray, transform_matrix: np.ndarray
    ) -> np.ndarray:
        """使用仿射变换矩阵同步变换坐标点.

        公式：[x', y', 1]^T = A × [x, y, 1]^T

        Args:
            points: 坐标点数组，shape (N, 2)，每行 (x, y).
            transform_matrix: 2×3 仿射变换矩阵.

        Returns:
            np.ndarray: 变换后的坐标，shape (N, 2).
        """
        # 构造齐次坐标 (N, 3)
        ones = np.ones((points.shape[0], 1), dtype=np.float64)
        homogeneous = np.hstack([points.astype(np.float64), ones])

        # 应用仿射变换: (N, 3) × (3, 2) → (N, 2)
        transformed = homogeneous @ transform_matrix.T
        return transformed

    @staticmethod
    def inverse_transform(
        transformed_points: np.ndarray,
        transform_matrix: np.ndarray,
    ) -> np.ndarray:
        """反向变换：将 letterbox 空间坐标还原到原始图像空间.

        Args:
            transformed_points: letterbox 空间中的坐标，shape (N, 2).
            transform_matrix: 正向变换的 2×3 仿射矩阵.

        Returns:
            np.ndarray: 原始图像空间坐标，shape (N, 2).
        """
        # 从 transform_matrix 提取 scale, pad_x, pad_y
        scale = transform_matrix[0, 0]
        pad_x = transform_matrix[0, 2]
        pad_y = transform_matrix[1, 2]

        original = np.zeros_like(transformed_points, dtype=np.float64)
        original[:, 0] = (transformed_points[:, 0] - pad_x) / scale
        original[:, 1] = (transformed_points[:, 1] - pad_y) / scale
        return original
