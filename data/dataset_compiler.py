"""数据集编译器 —— 多格式分割数据集导出流水线.

本模块将 ProjectConfig 中的标注数据编译为深度学习训练所需的标准化数据集格式。
严格遵循 BoxInk V1.2 规格书 §7 的导出规范。

**架构**：采用策略模式，定义抽象基类 BaseDatasetExporter 统一导出接口，各具体导出器
实现特定格式的导出逻辑，DatasetCompiler 作为外观 (Facade) 组合所有导出器。

**定义的类**：
  BaseDatasetExporter (ABC) —— 导出器抽象基类，定义统一的构造函数和 export() 接口。
    子类必须实现 export() -> int 返回成功导出的样本数

  YoloSegExporter(BaseDatasetExporter) —— YOLO 实例分割格式导出器：
    - 输出归一化多边形顶点坐标文件（每行：class_id x1 y1 x2 y2 ... xn yn）
    - 所有坐标归一化到 [0,1] 范围，保留 6 位小数
    - 矩形标注自动转换为 4 顶点多边形
    - 同步生成 classes.txt 类别索引映射文件

  MaskExporter(BaseDatasetExporter) —— 语义分割掩膜导出器：
    - 使用 cv2.fillPoly 将多边形标注填充为 class_id 索引掩膜 (PNG)
    - 同时可选生成二值掩膜 (binary_mask: class_id > 0 -> 255) 和彩色可视化掩膜
    - 支持任意数量类别，超出预定义调色板时通过黄金比例色相环自动生成区分色
    - 同步生成 label_map.json 记录类别映射关系

  DatasetCompiler —— 增强数据集编译器 (外观模式):
    - 组合 YoloSegExporter 和 MaskExporter，一次调用 compile_all() 导出全部格式
    - 支持单项导出：compile_yolo_seg() / compile_masks()
    - 可配置是否生成彩色/二值掩膜

**数据流**：
  - 依赖：data.project.ProjectConfig（读取 image_list 及其 annotations）；
    numpy、cv2（图像处理与多边形填充）
  - 被依赖：UI 导出面板通过 DatasetCompiler 触发导出流程
  - 输出目录结构：
      output_dir/
        yolo_seg/
          labels/        # 每张图的 .txt 标注文件
          classes.txt    # 类别索引映射
        masks/
          masks/         # 索引掩膜 PNG
          binary_masks/  # 二值掩膜 PNG (可选)
          colored_masks/ # 彩色可视化 PNG (可选)
          label_map.json # 类别映射元数据

**设计决策**：
  - class_id 从 1 开始（0 保留给背景），在 MaskExporter 和 YoloSegExporter 中保持一致
  - 缺失的原图文件静默跳过，不中断导出流程
  - 无标签名称的标注自动跳过
"""

import os
import json
from abc import ABC, abstractmethod
from typing import List, Tuple

import numpy as np
import cv2

from data.project import ProjectConfig


def _get_image_size(img_path: str) -> Tuple[int, int]:
    """读取图片宽高.

    Args:
        img_path: 图片文件路径.

    Returns:
        Tuple[int, int]: (width, height)；读取失败返回 (0, 0).
    """
    try:
        im = cv2.imread(img_path)
        if im is not None:
            return (im.shape[1], im.shape[0])
    except Exception:
        pass
    return (0, 0)


from logic.dataset_validator import DatasetValidator, ValidationReport


# ═══════════════════════════════════════════════════════════
#  抽象基类
# ═══════════════════════════════════════════════════════════

class BaseDatasetExporter(ABC):
    """数据集导出器抽象基类.

    Attributes:
        project: 要导出的项目配置.
        output_dir: 导出文件的目标目录.
    """

    def __init__(self, project: ProjectConfig, output_dir: str):
        """初始化数据集导出器.

        Args:
            project: 项目配置.
            output_dir: 输出目录.
        """
        self.project = project
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    @abstractmethod
    def export(self) -> int:
        """执行导出，返回成功导出的样本数."""
        ...


# ═══════════════════════════════════════════════════════════
#  YOLO 实例分割格式导出器
# ═══════════════════════════════════════════════════════════

class YoloSegExporter(BaseDatasetExporter):
    """YOLO 实例分割格式导出器.

    生成归一化的多边形顶点坐标文件，每行：
        class_id x1 y1 x2 y2 ... xn yn

    所有坐标归一化到 [0, 1] 范围（除以图像宽高），保留 6 位小数.

    同时生成 classes.txt 类别映射文件.
    """

    LABEL_MAP_FILE = "classes.txt"
    LABELS_DIR = "labels"

    def export(self) -> int:
        """执行 YOLO 分割格式导出.

        Returns:
            int: 成功导出的样本数.
        """
        # 构建类别 → 索引映射
        label_to_idx: dict = {}
        for img in self.project.image_list:
            for ann in img.annotations:
                if ann.label and ann.label.strip():
                    if ann.label not in label_to_idx:
                        label_to_idx[ann.label] = len(label_to_idx)

        labels_dir = os.path.join(self.output_dir, self.LABELS_DIR)
        os.makedirs(labels_dir, exist_ok=True)

        exported = 0
        for img in self.project.image_list:
            img_path = os.path.join(self.project.project_dir, img.local_path)
            if not os.path.exists(img_path):
                continue

            img_w, img_h = _get_image_size(img_path)
            if img_w <= 0 or img_h <= 0:
                continue

            lines = []
            for ann in img.annotations:
                label = ann.label.strip() if ann.label else ""
                if not label:
                    continue

                class_id = label_to_idx.get(label, 0)

                if ann.is_polygon:
                    # ── 多边形模式：输出归一化顶点 ──────
                    points = ann.get_polygon_point_list()
                    if len(points) < 3:
                        continue
                    normalized = [
                        f"{x / img_w:.6f} {y / img_h:.6f}"
                        for x, y in points
                    ]
                    lines.append(f"{class_id} " + " ".join(normalized))
                else:
                    # ── 矩形模式：转换为 4 顶点多边形 ────
                    n_x1 = ann.x1 / img_w
                    n_y1 = ann.y1 / img_h
                    n_x2 = ann.x2 / img_w
                    n_y2 = ann.y2 / img_h
                    # 弹入 [0, 1]
                    n_x1 = max(0.0, min(1.0, n_x1))
                    n_y1 = max(0.0, min(1.0, n_y1))
                    n_x2 = max(0.0, min(1.0, n_x2))
                    n_y2 = max(0.0, min(1.0, n_y2))
                    lines.append(
                        f"{class_id} "
                        f"{n_x1:.6f} {n_y1:.6f} "
                        f"{n_x2:.6f} {n_y1:.6f} "
                        f"{n_x2:.6f} {n_y2:.6f} "
                        f"{n_x1:.6f} {n_y2:.6f}"
                    )

            # 写入 .txt 标注文件
            basename = os.path.splitext(img.name)[0]
            label_path = os.path.join(labels_dir, f"{basename}.txt")
            try:
                with open(label_path, "w", encoding="utf-8") as f:
                    f.write("\n".join(lines))
            except OSError:
                continue

            exported += 1

        # 写入 classes.txt
        classes_path = os.path.join(self.output_dir, self.LABEL_MAP_FILE)
        sorted_labels = sorted(label_to_idx.keys(), key=lambda x: label_to_idx[x])
        with open(classes_path, "w", encoding="utf-8") as f:
            f.write("\n".join(sorted_labels))

        return exported



# ═══════════════════════════════════════════════════════════
#  语义分割掩膜导出器
# ═══════════════════════════════════════════════════════════

class MaskExporter(BaseDatasetExporter):
    """语义分割掩膜导出器.

    从多边形标注生成 PNG 索引掩膜图像，用于 U-Net / DeepLab 训练.

    掩膜格式：
        - 单通道 PNG 图像
        - 每个像素值 = class_id (从 1 开始，0 = 背景)
        - 用于语义分割训练的 ground truth

    同时生成 binary mask（二值掩膜）和 colored mask（可视化用彩色掩膜）.
    """

    MASKS_DIR = "masks"
    BINARY_DIR = "binary_masks"
    COLORED_DIR = "colored_masks"

    # 可视化颜色表（10 个类别）
    COLOR_MAP: List[Tuple[int, int, int]] = [
        (0, 0, 0),        # 0: 背景（黑色）
        (255, 0, 0),      # 1: 红色
        (0, 255, 0),      # 2: 绿色
        (0, 0, 255),      # 3: 蓝色
        (255, 255, 0),    # 4: 青色
        (255, 0, 255),    # 5: 品红
        (0, 255, 255),    # 6: 黄色
        (128, 0, 0),      # 7: 暗红
        (0, 128, 0),      # 8: 暗绿
        (0, 0, 128),      # 9: 暗蓝
    ]

    def __init__(
        self,
        project: ProjectConfig,
        output_dir: str,
        generate_colored: bool = True,
        generate_binary: bool = True,
    ):
        """初始化掩膜导出器.

        Args:
            project: 项目配置.
            output_dir: 输出目录.
            generate_colored: 是否生成彩色可视化掩膜.
            generate_binary: 是否生成二值掩膜.
        """
        super().__init__(project, output_dir)
        self.generate_colored = generate_colored
        self.generate_binary = generate_binary

    def export(self) -> int:
        """执行掩膜导出.

        生成 PNG 索引掩膜、二值掩膜和彩色可视化掩膜.

        Returns:
            int: 成功导出的样本数.
        """
        # 构建类别 → ID 映射
        label_to_id: dict = {}
        for img in self.project.image_list:
            for ann in img.annotations:
                label = ann.label.strip() if ann.label else ""
                if label and label not in label_to_id:
                    label_to_id[label] = len(label_to_id) + 1  # class_id 从 1 开始

        masks_dir = os.path.join(self.output_dir, self.MASKS_DIR)
        os.makedirs(masks_dir, exist_ok=True)

        if self.generate_binary:
            binary_dir = os.path.join(self.output_dir, self.BINARY_DIR)
            os.makedirs(binary_dir, exist_ok=True)

        if self.generate_colored:
            colored_dir = os.path.join(self.output_dir, self.COLORED_DIR)
            os.makedirs(colored_dir, exist_ok=True)

        exported = 0
        for img in self.project.image_list:
            img_path = os.path.join(self.project.project_dir, img.local_path)
            if not os.path.exists(img_path):
                continue

            img_w, img_h = _get_image_size(img_path)
            if img_w <= 0 or img_h <= 0:
                continue

            # 生成索引掩膜
            index_mask = np.zeros((img_h, img_w), dtype=np.uint8)

            for ann in img.annotations:
                label = ann.label.strip() if ann.label else ""
                if not label:
                    continue

                class_id = label_to_id.get(label, 1)

                if ann.is_polygon:
                    pts = ann.get_polygon_point_list()
                    if len(pts) < 3:
                        continue
                    pts_array = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
                    cv2.fillPoly(index_mask, [pts_array], int(class_id))
                else:
                    # 矩形模式：填充矩形区域
                    x1 = max(0, ann.x1)
                    y1 = max(0, ann.y1)
                    x2 = min(img_w, ann.x2)
                    y2 = min(img_h, ann.y2)
                    if x2 > x1 and y2 > y1:
                        index_mask[y1:y2, x1:x2] = class_id

            basename = os.path.splitext(img.name)[0]

            try:
                # 保存索引掩膜
                mask_path = os.path.join(masks_dir, f"{basename}_mask.png")
                cv2.imwrite(mask_path, index_mask)

                # 保存二值掩膜（class_id > 0 → 255）
                if self.generate_binary:
                    binary_mask = np.where(index_mask > 0, 255, 0).astype(np.uint8)
                    binary_path = os.path.join(binary_dir, f"{basename}_binary.png")
                    cv2.imwrite(binary_path, binary_mask)

                # 保存彩色可视化掩膜
                if self.generate_colored:
                    colored_mask = self._apply_color_map(index_mask)
                    colored_path = os.path.join(colored_dir, f"{basename}_colored.png")
                    cv2.imwrite(colored_path, colored_mask)
            except OSError:
                continue

            exported += 1

        # 保存类别映射信息
        meta_path = os.path.join(self.output_dir, "label_map.json")
        meta = {
            "label_to_id": label_to_id,
            "id_to_label": {str(v): k for k, v in label_to_id.items()},
            "num_classes": len(label_to_id) + 1,  # +1 包含背景
        }
        try:
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False, indent=2)
        except OSError:
            pass

        return exported

    @staticmethod
    def _generate_color(class_id: int) -> Tuple[int, int, int]:
        """为任意 class_id 生成可区分的颜色.

        使用 HSV 色相环均匀分布，确保相邻类别颜色有足够区分度,
        支持任意数量的类别。

        Args:
            class_id: 类别 ID (1-based).

        Returns:
            Tuple[int, int, int]: (R, G, B) 颜色值.
        """
        import colorsys
        # 黄金比例共轭法生成均匀分布色相
        golden_ratio_conjugate = 0.618033988749895
        hue = (class_id * golden_ratio_conjugate) % 1.0
        # 饱和度 0.7, 明度 0.9 生成鲜艳颜色
        r, g, b = colorsys.hsv_to_rgb(hue, 0.7, 0.9)
        return (int(r * 255), int(g * 255), int(b * 255))

    def _apply_color_map(self, index_mask: np.ndarray) -> np.ndarray:
        """将索引掩膜映射为彩色可视化图像.

        支持任意数量的类别，超出预定义调色板的类别自动生成颜色.

        Args:
            index_mask: (H, W) uint8 索引掩膜.

        Returns:
            np.ndarray: (H, W, 3) uint8 BGR 彩色图像.
        """
        H, W = index_mask.shape
        colored = np.zeros((H, W, 3), dtype=np.uint8)

        # 获取掩膜中存在的所有 class_id
        unique_ids = np.unique(index_mask)
        for class_id in unique_ids:
            if class_id == 0:
                continue  # 跳过背景
            class_id = int(class_id)
            mask = index_mask == class_id
            if class_id < len(self.COLOR_MAP):
                color = self.COLOR_MAP[class_id]
            else:
                color = self._generate_color(class_id)
            colored[mask] = color

        return cv2.cvtColor(colored, cv2.COLOR_RGB2BGR)


# ═══════════════════════════════════════════════════════════
#  增强数据集编译器（组合导出）
# ═══════════════════════════════════════════════════════════

class DatasetCompiler:
    """增强数据集编译器 —— 一站式导出所有分割格式.

    组合 YoloSegExporter 和 MaskExporter，一次调用导出全部格式.

    Usage:
        compiler = DatasetCompiler(project, output_dir)
        results = compiler.compile_all()
        # results = {"yolo_seg": 100, "masks": 100}
    """

    def __init__(
        self,
        project: ProjectConfig,
        output_dir: str,
        generate_colored_masks: bool = True,
        generate_binary_masks: bool = True,
    ):
        """初始化数据集编译器.

        Args:
            project: 项目配置.
            output_dir: 导出根目录.
            generate_colored_masks: 是否生成彩色掩膜.
            generate_binary_masks: 是否生成二值掩膜.
        """
        self.project = project
        self.output_dir = output_dir
        self.generate_colored_masks = generate_colored_masks
        self.generate_binary_masks = generate_binary_masks

    def validate(self) -> ValidationReport:
        """导出前校验 —— 禁止直接导出，必须先校验.

        Returns:
            ValidationReport: 校验报告.
        """
        validator = DatasetValidator(self.project, verify_labels=False)
        return validator.validate()

    def compile_all(self) -> dict:
        """执行全部格式导出.

        自动执行导出前校验，发现 ERROR 级别问题时抛出异常阻止导出.

        Returns:
            dict: {"yolo_seg": count, "masks": count, ...}.

        Raises:
            DatasetValidationError: 当校验发现 ERROR 级别问题时.
        """
        report = self.validate()
        if report.error_count > 0:
            from logic.dataset_validator import DatasetValidationError
            raise DatasetValidationError(
                f"数据集校验失败: {report.error_count} 个错误", report
            )

        results = {}

        # YOLO 分割格式
        yolo_seg_dir = os.path.join(self.output_dir, "yolo_seg")
        yolo_exporter = YoloSegExporter(self.project, yolo_seg_dir)
        results["yolo_seg"] = yolo_exporter.export()

        # 掩膜格式
        mask_dir = os.path.join(self.output_dir, "masks")
        mask_exporter = MaskExporter(
            self.project,
            mask_dir,
            generate_colored=self.generate_colored_masks,
            generate_binary=self.generate_binary_masks,
        )
        results["masks"] = mask_exporter.export()

        return results

    def compile_yolo_seg(self) -> int:
        """仅导出 YOLO 分割格式（含导出前校验）.

        Returns:
            int: 成功导出的样本数.

        Raises:
            DatasetValidationError: 当校验发现 ERROR 级别问题时.
        """
        report = self.validate()
        if report.error_count > 0:
            from logic.dataset_validator import DatasetValidationError
            raise DatasetValidationError(
                f"数据集校验失败: {report.error_count} 个错误", report
            )

        yolo_seg_dir = os.path.join(self.output_dir, "yolo_seg")
        exporter = YoloSegExporter(self.project, yolo_seg_dir)
        return exporter.export()

    def compile_masks(self) -> int:
        """仅导出掩膜格式（含导出前校验）.

        Returns:
            int: 成功导出的样本数.

        Raises:
            DatasetValidationError: 当校验发现 ERROR 级别问题时.
        """
        report = self.validate()
        if report.error_count > 0:
            from logic.dataset_validator import DatasetValidationError
            raise DatasetValidationError(
                f"数据集校验失败: {report.error_count} 个错误", report
            )

        mask_dir = os.path.join(self.output_dir, "masks")
        exporter = MaskExporter(
            self.project,
            mask_dir,
            generate_colored=self.generate_colored_masks,
            generate_binary=self.generate_binary_masks,
        )
        return exporter.export()
