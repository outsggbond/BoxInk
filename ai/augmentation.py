"""数据增强管线 —— HSV 抖动、CLAHE 对比度增强、高斯噪声注入.

为深度学习训练数据提供像素级数据增强能力，与几何变换（旋转/翻转）
互补，共同构成完整的数据增强工具链。

增强操作：
    hsv_jitter(image, hue_shift, sat_shift, val_shift)
        — HSV 色彩空间随机抖动，模拟不同光照/拍摄条件
        — hue_shift: 色相偏移量 (±N)，范围 [-180, 180]
        — sat_shift: 饱和度缩放因子 (0.5~1.5)
        — val_shift: 明度缩放因子 (0.5~1.5)

    clahe_enhance(image, clip_limit, grid_size)
        — CLAHE 对比度受限自适应直方图均衡化
        — 对 LAB 色彩空间的 L 通道应用，保留色彩信息
        — clip_limit: 对比度限制 (1.0~4.0)，默认 2.0
        — grid_size: 直方图网格大小 (4~16)，默认 8

    gaussian_noise(image, mean, sigma)
        — 高斯噪声注入，模拟传感器噪声
        — mean: 噪声均值，默认 0
        — sigma: 噪声标准差 (5~30)，默认 15

    augment_pipeline(image, operations)
        — 按顺序执行多个增强操作的组合管线

核心类：
    AugmentationEngine — 同步增强器，维护可配置参数
    AugmentationWorker(QThread) — 后台工作线程，批量增强

依赖：OpenCV (cv2), numpy
"""

import cv2
import numpy as np
from typing import List, Dict

from PySide6.QtCore import QThread, Signal


class AugmentationEngine:
    """像素级数据增强引擎.

    提供 HSV 抖动、CLAHE 对比度增强、高斯噪声注入三种增强操作，
    支持单独或组合使用。

    Usage:
        engine = AugmentationEngine()
        result = engine.hsv_jitter(image, hue_shift=10, sat_scale=1.2, val_scale=1.1)
        result = engine.clahe_enhance(image, clip_limit=2.0)
        result = engine.gaussian_noise(image, sigma=15)
    """

    def hsv_jitter(
        self,
        image: np.ndarray,
        hue_shift: int = 10,
        sat_scale: float = 1.2,
        val_scale: float = 1.1,
    ) -> np.ndarray:
        """HSV 色彩空间随机抖动.

        在 HSV 空间对色相、饱和度、明度分别施加随机偏移，
        模拟不同光照条件和拍摄环境。

        Args:
            image: BGR 图像 (H, W, 3), dtype=np.uint8.
            hue_shift: 色相偏移量 (±N)，实际偏移为 [-N, +N] 随机值.
            sat_scale: 饱和度缩放上限，实际缩放为 [1/scale, scale] 随机值.
            val_scale: 明度缩放上限，实际缩放为 [1/scale, scale] 随机值.

        Returns:
            np.ndarray: 增强后的 BGR 图像.
        """
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)

        # 色相抖动 (OpenCV HSV: H ∈ [0, 180])
        h_delta = np.random.randint(-hue_shift, hue_shift + 1)
        hsv[:, :, 0] = (hsv[:, :, 0] + h_delta) % 180

        # 饱和度缩放
        s_factor = np.random.uniform(1.0 / sat_scale, sat_scale)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * s_factor, 0, 255)

        # 明度缩放
        v_factor = np.random.uniform(1.0 / val_scale, val_scale)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * v_factor, 0, 255)

        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    def clahe_enhance(
        self,
        image: np.ndarray,
        clip_limit: float = 2.0,
        grid_size: int = 8,
    ) -> np.ndarray:
        """CLAHE 对比度受限自适应直方图均衡化.

        在 LAB 色彩空间的 L（亮度）通道上应用 CLAHE，
        保留 A/B 色彩通道不变，避免色彩失真。

        Args:
            image: BGR 图像 (H, W, 3), dtype=np.uint8.
            clip_limit: 对比度限制值 (1.0~4.0)，越大对比度增强越强.
            grid_size: 直方图网格大小 (4~16)，越小局部适应性越强.

        Returns:
            np.ndarray: 增强后的 BGR 图像.
        """
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_channel = lab[:, :, 0]

        clahe = cv2.createCLAHE(
            clipLimit=clip_limit,
            tileGridSize=(grid_size, grid_size),
        )
        lab[:, :, 0] = clahe.apply(l_channel)

        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    def gaussian_noise(
        self,
        image: np.ndarray,
        mean: float = 0,
        sigma: float = 15,
    ) -> np.ndarray:
        """高斯噪声注入.

        向图像添加高斯分布的随机噪声，模拟传感器噪声和低光环境。

        Args:
            image: BGR 图像 (H, W, 3), dtype=np.uint8.
            mean: 噪声均值，默认 0.
            sigma: 噪声标准差 (5~30)，越大噪声越强.

        Returns:
            np.ndarray: 增强后的 BGR 图像.
        """
        noise = np.random.normal(mean, sigma, image.shape).astype(np.float32)
        noisy = image.astype(np.float32) + noise
        return np.clip(noisy, 0, 255).astype(np.uint8)

    def augment_pipeline(
        self,
        image: np.ndarray,
        operations: List[Dict[str, Any]],
    ) -> np.ndarray:
        """执行多步增强管线.

        按顺序执行多个增强操作。每个操作是一个字典，
        包含 "type" 键和对应参数。

        Args:
            image: BGR 图像.
            operations: 操作列表，如 [
                {"type": "hsv", "hue_shift": 10, "sat_scale": 1.2},
                {"type": "clahe", "clip_limit": 2.0},
                {"type": "noise", "sigma": 15},
            ].

        Returns:
            np.ndarray: 增强后的图像.
        """
        result = image.copy()
        for op in operations:
            op_type = op.get("type", "")
            if op_type == "hsv":
                result = self.hsv_jitter(
                    result,
                    hue_shift=op.get("hue_shift", 10),
                    sat_scale=op.get("sat_scale", 1.2),
                    val_scale=op.get("val_scale", 1.1),
                )
            elif op_type == "clahe":
                result = self.clahe_enhance(
                    result,
                    clip_limit=op.get("clip_limit", 2.0),
                    grid_size=op.get("grid_size", 8),
                )
            elif op_type == "noise":
                result = self.gaussian_noise(
                    result,
                    mean=op.get("mean", 0),
                    sigma=op.get("sigma", 15),
                )
        return result


class AugmentationWorker(QThread):
    """批量数据增强后台工作线程.

    对多张图片执行增强操作，生成增强副本并添加到项目中。

    Signals:
        progress: 进度 (current, total).
        image_augmented: 单张增强完成 (original_name, augmented_path).
        finished: 全部完成 (augmented_count).
        error_occurred: 错误 (message).
    """

    progress = Signal(int, int)
    image_augmented = Signal(str, str)
    finished = Signal(int)
    error_occurred = Signal(str)

    def __init__(
        self,
        image_paths: List[str],
        output_dir: str,
        operations: List[Dict[str, Any]],
        num_copies: int = 1,
        parent=None,
    ):
        """初始化增强工作线程.

        Args:
            image_paths: 待增强图片的绝对路径列表.
            output_dir: 增强副本的输出目录.
            operations: 增强操作列表.
            num_copies: 每张图片生成的增强副本数.
            parent: 父级 QObject.
        """
        super().__init__(parent)
        self._image_paths = image_paths
        self._output_dir = output_dir
        self._operations = operations
        self._num_copies = num_copies

    def run(self) -> None:
        """在后台线程中执行批量增强."""
        import os
        os.makedirs(self._output_dir, exist_ok=True)

        engine = AugmentationEngine()
        augmented = 0
        total = len(self._image_paths) * self._num_copies

        for i, src_path in enumerate(self._image_paths):
            try:
                image = cv2.imread(src_path, cv2.IMREAD_COLOR)
                if image is None:
                    continue

                basename = os.path.splitext(os.path.basename(src_path))[0]
                ext = os.path.splitext(src_path)[1]

                for copy_idx in range(self._num_copies):
                    result = engine.augment_pipeline(image, self._operations)

                    suffix = f"_aug_{copy_idx}{ext}"
                    dst_name = f"{basename}{suffix}"
                    dst_path = os.path.join(self._output_dir, dst_name)

                    cv2.imwrite(dst_path, result)
                    self.image_augmented.emit(basename, dst_path)
                    augmented += 1
                    self.progress.emit(augmented, total)

            except Exception as e:
                self.error_occurred.emit(f"增强失败 {os.path.basename(src_path)}: {str(e)}")

        self.finished.emit(augmented)
