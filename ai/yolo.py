"""YOLO ONNX 推理引擎 —— 完整的端到端目标检测管线.

基于 OpenCV DNN 模块实现，支持 YOLOv5/v8/v11 等 ONNX 导出模型的
加载、预处理、前向推理、后处理与标注生成。通过 QThread 异步工作线程
将耗时操作移出 UI 线程，确保主界面保持响应。

核心组件：
    YoloDetector
        同步推理器，维护 ONNX 网络状态。不含 Qt 依赖，可在任意线程中
        安全使用。一次加载，多次 detect()。负责:
        - LetterboxResize 等比缩放 + cv2.dnn.blobFromImage 预处理
        - 模型前向推理
        - 多格式输出解码 (自动检测 v5/v8 或 v11 格式)
        - NMS 去重 + 坐标还原到原图尺寸
        - 生成强类型 Annotation 列表

    YoloInferenceWorker(QThread)
        后台推理工作线程。在独立线程中加载模型并执行全流程推理，
        通过 Qt Signal 将结果投递回主线程:
        - progress(str): 阶段进度通知
        - detections_ready(List[Annotation]): 检测结果
        - finished(int): 完成信号（含检测数量）
        - error_occurred(str): 错误通知

预处理流水线：
    1. LetterboxResize: 等比缩放至 input_size×input_size，灰色 114 填充
    2. cv2.dnn.blobFromImage: BGR→RGB 通道交换 + 归一化 /255
    3. 模型前向推理

后处理兼容三种 YOLO ONNX 输出格式：
    - YOLOv5/v8 格式: (cx, cy, w, h, class_scores×N) — 按 max score 选类
    - YOLOv11  格式: (cx, cy, w, h, confidence, class_id) — 直接解码
    - 转置变体:    自动检测并按需转置以统一处理

辅助函数：
    load_class_names_from_file(path) — 从文本文件逐行加载类别名列表
"""

import os
from typing import List, Optional, Tuple
import cv2
import numpy as np

from PySide6.QtCore import QThread, Signal

from data.annotation import Annotation
from ai.types import YoloModelConfig
from utils.constants import DEFAULT_INPUT_SIZE


class YoloDetector:
    """YOLO 同步推理器 —— 加载一次模型，多次推理.

    维护模型网络的状态，支持对任意图像执行检测。不含任何 Qt 依赖，
    可在工作线程中安全使用。

    Usage:
        detector = YoloDetector(YoloModelConfig(
            model_path="yolov8n.onnx",
            class_names=("person", "car", "dog"),
        ))
        annotations = detector.detect(image)
    """

    def __init__(self, config: Optional[YoloModelConfig] = None):
        """初始化 YOLO 推理器.

        Args:
            config: 模型配置；为 None 时需在首次 detect() 前调用 load_model().
        """
        self.config = config or YoloModelConfig()
        self._net: Optional["cv2.dnn.Net"] = None
        self._loaded_model_path: str = ""

    # ── 模型加载 ────────────────────────────────────

    def load_model(self, model_path: str) -> bool:
        """加载 ONNX 模型.

        Args:
            model_path: ONNX 模型文件路径.

        Returns:
            bool: 加载成功返回 True.
        """
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"ONNX 模型文件不存在: {model_path}")

        self._net = cv2.dnn.readNetFromONNX(model_path)
        self._loaded_model_path = model_path
        return True

    @property
    def is_loaded(self) -> bool:
        """模型是否已加载."""
        return self._net is not None

    # ── 推理 ────────────────────────────────────────

    def detect(self, image: np.ndarray) -> List[Annotation]:
        """对单张图像执行 YOLO 推理.

        Args:
            image: BGR 图像 (H, W, 3), dtype=np.uint8.

        Returns:
            List[Annotation]: 检测结果标注列表；模型未加载返回空列表.
        """
        if self._net is None:
            return []

        H, W = image.shape[:2]
        input_size = self.config.input_size

        # 1. 预处理
        blob, scale, pad_x, pad_y = self._preprocess(image, input_size)
        self._net.setInput(blob)

        # 2. 前向推理
        try:
            outputs = self._net.forward()
        except Exception:
            return []

        # 3. 后处理
        detections = self._postprocess(
            outputs, self.config, (H, W), scale, pad_x, pad_y
        )

        # 4. 转换为 Annotation
        class_names = list(self.config.class_names)
        annotations: List[Annotation] = []
        for det in detections:
            x1, y1, x2, y2, conf, class_id = det
            label = class_names[int(class_id)] if class_names and 0 <= int(class_id) < len(class_names) else f"class_{int(class_id)}"
            annotations.append(Annotation(
                x1=int(x1), y1=int(y1),
                x2=int(x2), y2=int(y2),
                label=label,
            ))

        return annotations

    # ── 预处理 ──────────────────────────────────────

    @staticmethod
    def _preprocess(
        image: np.ndarray,
        input_size: int = DEFAULT_INPUT_SIZE,
    ) -> Tuple[np.ndarray, float, float, float]:
        """YOLO Letterbox 预处理.

        委托 ai/letterbox.py 完成等比缩放，再转换为 DNN blob.
        避免重复实现 Letterbox 算法.

        Args:
            image: BGR 图像 (H, W, 3).
            input_size: 模型输入尺寸.

        Returns:
            tuple: (blob, scale, pad_x, pad_y).
        """
        from ai.letterbox import LetterboxResize

        # 使用共享的 Letterbox 缩放器
        resizer = LetterboxResize(target_size=(input_size, input_size))
        result = resizer.process(image)

        # 转换为 blob (BGR→RGB, 归一化到 [0,1])
        blob = cv2.dnn.blobFromImage(
            result.image,
            1.0 / 255.0,
            (input_size, input_size),
            (0, 0, 0),
            swapRB=True,
            crop=False,
        )

        return blob, result.scale, result.pad_x, result.pad_y

    # ── 后处理 ──────────────────────────────────────

    @staticmethod
    def _postprocess(
        outputs: np.ndarray,
        config: YoloModelConfig,
        orig_shape: Tuple[int, int],
        scale: float,
        pad_x: float,
        pad_y: float,
    ) -> List[Tuple[float, float, float, float, float, int]]:
        """YOLO 后处理 —— 解码 + NMS.

        兼容多种 YOLO ONNX 输出格式.

        Args:
            outputs: 模型原始输出.
            config: 模型配置.
            orig_shape: 原图尺寸 (H, W).
            scale: 预处理缩放比例.
            pad_x: X 方向填充.
            pad_y: Y 方向填充.

        Returns:
            List[tuple]: [(x1, y1, x2, y2, confidence, class_id), ...].
        """
        H_orig, W_orig = orig_shape
        input_size = config.input_size

        # 尝试转置以适应不同输出格式
        if isinstance(outputs, list):
            outputs = outputs[0]

        # 输出可能是 [1, N, C] 或 [1, C, N]
        outputs = np.squeeze(outputs)  # → (N, C) 或 (C, N)

        if outputs.ndim != 2:
            return []

        # 判断格式：行数通常比列数多（检测框数量 > 类别数+4）
        # YOLOv5/v8: (84, 8400) → axis 0 = 84 (4+80), axis 1 = 8400
        # YOLOv11:  (8400, 6)  → axis 0 = 8400, axis 1 = 6 (4+1+1)
        # 通用判断：如果行数 <= 列数，转置
        if outputs.shape[0] < outputs.shape[1]:
            outputs = outputs.T  # → (N, C)

        num_dets = outputs.shape[0]
        num_features = outputs.shape[1]

        boxes: List[Tuple[float, float, float, float]] = []
        confidences: List[float] = []
        class_ids: List[int] = []

        # 确定输出格式：优先使用显式配置，回退到启发式检测
        output_fmt = config.output_format
        if output_fmt == "auto":
            # YOLOv11: (cx, cy, w, h, confidence, class_id) — 6 features
            # YOLOv5/v8: (cx, cy, w, h, score0, ..., scoreN) — 4+N features
            # 歧义：2 类 v5/v8 也有 6 features，需额外启发式区分
            if num_features == 6 and num_dets > 0:
                # 检查最后一列是否像整数 class_id：
                # v11 的 class_id 列应为近似整数且 >= 0
                last_col = outputs[:, 5]
                all_integer_like = np.all(np.abs(last_col - np.round(last_col)) < 0.01)
                all_non_negative = np.all(last_col >= -0.01)
                output_fmt = "v11" if (all_integer_like and all_non_negative) else "v5v8"
            else:
                output_fmt = "v11" if num_features == 6 else "v5v8"

        for i in range(num_dets):
            row = outputs[i]
            cx, cy, w, h = row[0:4]

            if output_fmt == "v11":
                # YOLOv11 格式: (cx, cy, w, h, conf, class_id)
                obj_conf = float(row[4])
                class_id = int(row[5])
                max_conf = obj_conf
            else:
                # YOLOv5/v8 格式: (cx, cy, w, h, conf0, conf1, ..., confN)
                class_scores = row[4:]
                max_conf = float(np.max(class_scores))
                class_id = int(np.argmax(class_scores))

            if max_conf < config.conf_threshold:
                continue

            # 解码坐标（从 Letterbox 空间 → 输入空间 → 原图空间）
            x_center = (cx - pad_x) / scale
            y_center = (cy - pad_y) / scale
            box_w = w / scale
            box_h = h / scale

            x1 = x_center - box_w / 2.0
            y1 = y_center - box_h / 2.0
            x2 = x_center + box_w / 2.0
            y2 = y_center + box_h / 2.0

            # 裁剪到原图边界
            x1 = max(0.0, min(x1, W_orig - 1))
            y1 = max(0.0, min(y1, H_orig - 1))
            x2 = max(0.0, min(x2, W_orig - 1))
            y2 = max(0.0, min(y2, H_orig - 1))

            if x2 - x1 < 2 or y2 - y1 < 2:
                continue

            boxes.append((x1, y1, x2, y2))
            confidences.append(max_conf)
            class_ids.append(class_id)

        # NMS — 兼容各 OpenCV 版本的 NMSBoxes 返回格式
        if boxes:
            indices = cv2.dnn.NMSBoxes(
                boxes, confidences,
                config.conf_threshold, config.iou_threshold,
            )
            # OpenCV 4.5.x: 返回 ndarray (N,1); 4.7+: 返回 ndarray (N,); 4.8+: 可能返回 list
            indices = np.atleast_1d(np.squeeze(np.asarray(indices, dtype=np.int32)))
            if len(indices) > 0:
                result = []
                for idx in indices:
                    if 0 <= idx < len(boxes):
                        x1, y1, x2, y2 = boxes[idx]
                        result.append((x1, y1, x2, y2, confidences[idx], class_ids[idx]))
                return result

        return []


class YoloInferenceWorker(QThread):
    """YOLO 推理后台工作线程.

    在独立线程中加载模型并执行推理，通过信号通知主线程结果.

    Signals:
        progress: 发射进度描述 (message).
        detections_ready: 推理完成 (List[Annotation]).
        finished: 工作完成 (detection_count).
        error_occurred: 错误发生 (error_message).
    """

    progress = Signal(str)
    detections_ready = Signal(list)
    finished = Signal(int)
    error_occurred = Signal(str)

    def __init__(
        self,
        image_path: str,
        config: YoloModelConfig,
        parent=None,
    ):
        """初始化推理工作线程.

        Args:
            image_path: 待推理图片的绝对路径.
            config: YOLO 模型配置.
            parent: 父级 QObject.
        """
        super().__init__(parent)
        self._image_path = image_path
        self._config = config

    def run(self) -> None:
        """在后台线程中执行 YOLO 推理."""
        try:
            self.progress.emit("正在加载 YOLO 模型...")

            # 加载模型
            detector = YoloDetector(self._config)
            try:
                detector.load_model(self._config.model_path)
            except FileNotFoundError as e:
                self.error_occurred.emit(str(e))
                self.finished.emit(0)
                return
            except Exception as e:
                self.error_occurred.emit(f"模型加载失败: {str(e)}")
                self.finished.emit(0)
                return

            self.progress.emit("正在读取图片...")

            # 读取图片
            image = cv2.imread(self._image_path)
            if image is None:
                self.error_occurred.emit(f"无法读取图片: {self._image_path}")
                self.finished.emit(0)
                return

            self.progress.emit("正在推理...")

            # 执行推理
            annotations = detector.detect(image)

            self.detections_ready.emit(annotations)
            self.finished.emit(len(annotations))

        except ImportError:
            self.error_occurred.emit("OpenCV (cv2) 未安装，无法加载 YOLO 模型")
            self.finished.emit(0)
        except Exception as e:
            self.error_occurred.emit(f"推理异常: {str(e)}")
            self.finished.emit(0)


def load_class_names_from_file(path: str) -> List[str]:
    """从文件加载类别名列表（每行一个类别名）.

    Args:
        path: 类别名文件路径（如 classes.txt）.

    Returns:
        List[str]: 类别名列表.
    """
    if not os.path.isfile(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]
