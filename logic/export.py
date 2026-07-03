"""Multi-format dataset export pipeline with a factory front-end.

This module defines an abstract BaseExporter interface and four concrete exporters
that serialize a BoxInk project into YOLO, Pascal VOC, COCO JSON, and image-
caption formats.  Every exporter runs a pre-export validation pass (except
CaptionExporter, which skips coordinate checks).

Key classes:
    BaseExporter (ABC)
        Defines validate() → bool and export() → int.  Subclasses receive the
        project config and output directory at construction.
    YoloExporter
        Generates normalized YOLO labels/.txt files (detect: class cx cy w h;
        seg: class x1 y1 x2 y2 ...) plus a classes.txt mapping.  Sub-format
        toggles (detect/seg) are controlled via set_sub_formats().
    VocExporter
        Builds Pascal VOC XML files with <size>, <bndbox>, and <object> elements
        per image; writes under Annotations/.
    CocoExporter
        Produces a single annotations.json compliant with the COCO 1.0 spec:
        images, annotations (with bbox, area, segmentation, iscrowd), and
        categories arrays.  Handles both rectangle-to-polygon conversion and
        native polygon data.
    CaptionExporter
        Exports image descriptions as a captions.json array for Vision-Language
        Model training.  No coordinate validation is required.

Free functions:
    validate_with_assert(project)    — assert-based data-quality gate shared by
                                      Yolo/Voc/Coco exporters.
    create_exporter(fmt, proj, dir)  — factory returning the right BaseExporter
                                      subclass (or None for unknown formats).
    export_all_formats(proj, dir)    — convenience wrapper that runs all four
                                      exporters and returns a summary dict.

Helper:
    _resolve_image_size(img, dir)    — prefers cached width/height on ImageItem,
                                      falls back to cv2.imread for legacy projects.

Data flow:
    - Depends on: data.project, data.image, data.annotation (models);
                  utils.geometry.polygon_area (for COCO area computation).
    - Depended on by: the export dialog (main window) which calls create_exporter
      or export_all_formats; also usable headlessly for CI/batch scripting.

Design decisions / invariants:
    - All coordinates are normalized to [0.0, 1.0] in YOLO output and clamped to
      image boundaries before normalization to prevent invalid values.
    - Image dimensions are resolved in priority order: ImageItem cache →
      cv2.imread → (0,0).  An image with (0,0) dimensions is silently skipped
      during export.
    - The export loop is synchronous (no QThread); callers are expected to invoke
      exporters from a background thread if the dataset is large.
    - COCO annotation IDs start at 1 (not 0) to match the COCO convention.
    - RLE segmentations in imported COCO data are not supported for export;
      they are silently downgraded to bounding-box-only entries.
"""

import os
import json
from abc import ABC, abstractmethod
from typing import List, Tuple, Optional
from datetime import datetime

from data.project import ProjectConfig
from data.image import ImageItem
from data.annotation import Annotation
from logic.dataset_validator import (
    DatasetValidator,
    ValidationReport,
    DatasetValidationError,
)


# ═══════════════════════════════════════════════════════════
#  辅助函数
# ═══════════════════════════════════════════════════════════

DEFAULT_LABEL = "unknown"


def _autofill_empty_labels(project: ProjectConfig) -> int:
    """自动填充空标签，返回修复的标注数量.

    遍历项目所有标注，将空字符串或纯空白的 label 替换为 DEFAULT_LABEL。
    直接修改内存中的 Annotation 对象。
    """
    fixed = 0
    for img in project.image_list:
        for ann in img.annotations:
            if not ann.label or not ann.label.strip():
                ann.label = DEFAULT_LABEL
                fixed += 1
    return fixed

def _resolve_image_size(img: ImageItem, project_dir: str) -> Tuple[int, int]:
    """解析图片尺寸：优先使用 ImageItem 缓存，回退到 cv2.imread.

    兼容旧项目（ImageItem 中没有 width/height 字段）。

    Args:
        img: 图片元数据.
        project_dir: 项目根目录.

    Returns:
        Tuple[int, int]: (width, height)；读取失败返回 (0, 0).
    """
    if img.width > 0 and img.height > 0:
        return (img.width, img.height)
    # 回退：从磁盘读取（旧项目兼容）
    try:
        import cv2
        img_path = os.path.join(project_dir, img.local_path)
        im = cv2.imread(img_path)
        if im is not None:
            return (im.shape[1], im.shape[0])
    except Exception:
        pass
    return (0, 0)


# ═══════════════════════════════════════════════════════════
#  合法性断言检查
# ═══════════════════════════════════════════════════════════

class ExportValidationError(Exception):
    """导出验证错误 —— 在导出前发现畸形框或数据不一致时抛出."""

    def __init__(self, message: str, errors: List[str]):
        super().__init__(message)
        self.errors = errors


def validate_with_assert(project: ProjectConfig) -> ValidationReport:
    """使用 DatasetValidator 进行导出前全量校验.

    禁止直接导出 → 必须先执行 DatasetValidator → 发现错误 → 阻止导出.
    返回 ValidationReport 供调用方决定如何处理警告和错误。

    Args:
        project: 待导出的项目配置.

    Returns:
        ValidationReport: 完整的校验报告.

    Raises:
        ExportValidationError: 当发现 ERROR 级别致命问题时抛出.
    """
    validator = DatasetValidator(project, verify_labels=False)
    report = validator.validate()

    if report.error_count > 0:
        raise ExportValidationError(
            report.summary,
            [e.message for e in report.errors if e.severity == "error"],
        )

    return report


# ═══════════════════════════════════════════════════════════
#  抽象基类
# ═══════════════════════════════════════════════════════════

class BaseExporter(ABC):
    """数据集导出器抽象基类.

    所有导出格式必须实现此接口，提供统一的 validate() 和 export() 方法.

    Attributes:
        project: 要导出的项目配置.
        output_dir: 导出文件的目标目录.
    """

    def __init__(self, project: ProjectConfig, output_dir: str):
        """初始化导出器.

        Args:
            project: 要导出的项目配置.
            output_dir: 导出文件的目标目录.
        """
        self.project = project
        self.output_dir = output_dir

    @abstractmethod
    def validate(self) -> bool:
        """校验数据合法性，返回 True 表示通过."""
        ...

    @abstractmethod
    def export(self) -> int:
        """执行导出，返回成功导出的样本数."""
        ...


# ═══════════════════════════════════════════════════════════
#  YOLO 格式导出器
# ═══════════════════════════════════════════════════════════

class YoloExporter(BaseExporter):
    """YOLO 格式数据集导出器.

    生成归一化的中心点坐标和宽高（范围 0.0 ~ 1.0），保留 6 位小数.

    YOLO 归一化核心数学公式（第三章 FR-19 & FR-20）：
        w_box = x2 - x1
        h_box = y2 - y1
        cx = (x1 + w_box / 2) / W_img
        cy = (y1 + h_box / 2) / H_img
        w = w_box / W_img
        h = h_box / H_img

    支持子格式开关：
    - detect: 矩形框 → class cx cy w h
    - seg: 多边形 → class x1 y1 x2 y2 ...
    """

    LABEL_MAP_FILE = "classes.txt"
    LABELS_DIR = "labels"
    IMAGES_DIR = "images"

    def __init__(self, project: ProjectConfig, output_dir: str):
        super().__init__(project, output_dir)
        self._export_detect = True
        self._export_seg = True

    def set_sub_formats(self, detect: bool, seg: bool) -> None:
        """设置 YOLO 子格式开关.

        Args:
            detect: 是否导出 YOLO Detect 格式（矩形框）.
            seg: 是否导出 YOLO Seg 格式（多边形）.
        """
        self._export_detect = detect
        self._export_seg = seg

    def validate(self) -> bool:
        """检查数据合法性：排查畸形框和未命名框.

        Returns:
            bool: 全部通过返回 True.
        """
        try:
            validate_with_assert(self.project)
            return True
        except ExportValidationError:
            return False

    def export(self) -> int:
        """执行 YOLO 格式导出.

        支持两种格式：
        - 矩形框（YOLO Detect）: class_id cx cy w h
        - 多边形（YOLO Seg）: class_id x1 y1 x2 y2 ... (归一化坐标)

        生成 labels/ 目录下的 .txt 标注文件、classes.txt 类别映射文件.

        Returns:
            int: 成功导出的样本数.
        """
        # 构建类别名 → 索引映射
        label_set: dict = {}
        for img in self.project.image_list:
            for ann in img.annotations:
                if ann.label not in label_set:
                    label_set[ann.label] = len(label_set)

        labels_dir = os.path.join(self.output_dir, self.LABELS_DIR)
        os.makedirs(labels_dir, exist_ok=True)

        exported = 0
        for img in self.project.image_list:
            img_path = os.path.join(self.project.project_dir, img.local_path)
            if not os.path.exists(img_path):
                continue

            # 优先使用缓存尺寸，回退到 cv2.imread
            img_w, img_h = _resolve_image_size(img, self.project.project_dir)
            if img_w <= 0 or img_h <= 0:
                continue

            lines = []
            for ann in img.annotations:
                label_idx = label_set.get(ann.label, 0)

                # ── 矩形框格式（YOLO Detect） ────────────
                if not ann.is_polygon:
                    if self._export_detect:
                        w_box = ann.x2 - ann.x1
                        h_box = ann.y2 - ann.y1

                        # YOLO 归一化公式（§3.7）
                        cx = (ann.x1 + w_box / 2.0) / img_w
                        cy = (ann.y1 + h_box / 2.0) / img_h
                        nw = w_box / img_w
                        nh = h_box / img_h

                        # 先四舍五入到 6 位小数，再 clamp [0, 1]
                        # 避免浮点精度导致 0.9999999 → format .6f → "1.000000" 非法值
                        cx = min(1.0, max(0.0, round(cx, 6)))
                        cy = min(1.0, max(0.0, round(cy, 6)))
                        nw = min(1.0, max(0.0, round(nw, 6)))
                        nh = min(1.0, max(0.0, round(nh, 6)))

                        lines.append(f"{label_idx} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

                # ── 多边形格式（YOLO Seg） ──────────────
                else:
                    if self._export_seg:
                        polygon_coords = []
                        for pt in ann.get_polygon_point_list():
                            x_norm = pt[0] / img_w
                            y_norm = pt[1] / img_h
                            # 先 round 到 6 位小数，再 clamp [0, 1]
                            # 防止 1.0000003 → format → "1.000001" 非法值
                            x_norm = min(1.0, max(0.0, round(x_norm, 6)))
                            y_norm = min(1.0, max(0.0, round(y_norm, 6)))
                            polygon_coords.append(f"{x_norm:.6f} {y_norm:.6f}")

                        if polygon_coords:
                            line = f"{label_idx} " + " ".join(polygon_coords)
                            lines.append(line)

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
        sorted_labels = sorted(label_set.keys(), key=lambda x: label_set[x])
        with open(classes_path, "w", encoding="utf-8") as f:
            f.write("\n".join(sorted_labels))

        return exported


# ═══════════════════════════════════════════════════════════

class VocExporter(BaseExporter):
    """Pascal VOC XML 格式数据集导出器.

    生成标准的 VOC XML 标注文件，每个图片对应一个 .xml 文件.
    """

    ANNOTATIONS_DIR = "Annotations"
    IMAGE_SETS_DIR = "ImageSets/Main"
    JPEG_IMAGES_DIR = "JPEGImages"

    def validate(self) -> bool:
        """检查数据合法性.

        Returns:
            bool: 全部通过返回 True.
        """
        try:
            validate_with_assert(self.project)
            return True
        except ExportValidationError:
            return False

    def export(self) -> int:
        """执行 VOC 格式导出.

        Returns:
            int: 成功导出的样本数.
        """
        annotations_dir = os.path.join(self.output_dir, self.ANNOTATIONS_DIR)
        os.makedirs(annotations_dir, exist_ok=True)

        exported = 0
        for img in self.project.image_list:
            img_path = os.path.join(self.project.project_dir, img.local_path)
            if not os.path.exists(img_path):
                continue

            img_w, img_h = _resolve_image_size(img, self.project.project_dir)
            if img_w <= 0 or img_h <= 0:
                continue

            basename = os.path.splitext(img.name)[0]
            xml_content = self._build_voc_xml(img, basename, img_w, img_h)

            xml_path = os.path.join(annotations_dir, f"{basename}.xml")
            try:
                with open(xml_path, "w", encoding="utf-8") as f:
                    f.write(xml_content)
            except OSError:
                continue

            exported += 1

        return exported

    @staticmethod
    def _build_voc_xml(img: ImageItem, basename: str, img_w: int, img_h: int) -> str:
        """构建 Pascal VOC XML 内容.

        Args:
            img: 图片元数据.
            basename: 无后缀文件名.
            img_w: 图片宽度.
            img_h: 图片高度.

        Returns:
            str: 完整的 XML 字符串.
        """
        from xml.dom import minidom
        import xml.etree.ElementTree as ET

        root = ET.Element("annotation")

        ET.SubElement(root, "folder").text = "VOC2007"
        ET.SubElement(root, "filename").text = img.name

        source = ET.SubElement(root, "source")
        ET.SubElement(source, "database").text = "BoxInk"
        ET.SubElement(source, "annotation").text = "BoxInk V1.1"

        size = ET.SubElement(root, "size")
        ET.SubElement(size, "width").text = str(img_w)
        ET.SubElement(size, "height").text = str(img_h)
        ET.SubElement(size, "depth").text = "3"

        for ann in img.annotations:
            obj = ET.SubElement(root, "object")
            ET.SubElement(obj, "name").text = ann.label
            ET.SubElement(obj, "pose").text = "Unspecified"
            ET.SubElement(obj, "truncated").text = "0"
            ET.SubElement(obj, "difficult").text = "0"

            bndbox = ET.SubElement(obj, "bndbox")
            ET.SubElement(bndbox, "xmin").text = str(ann.x1)
            ET.SubElement(bndbox, "ymin").text = str(ann.y1)
            ET.SubElement(bndbox, "xmax").text = str(ann.x2)
            ET.SubElement(bndbox, "ymax").text = str(ann.y2)

            # 多边形标注：导出 <polygon> 顶点（VOC 扩展格式）
            if ann.is_polygon:
                polygon_elem = ET.SubElement(obj, "polygon")
                for pt in ann.get_polygon_point_list():
                    pt_elem = ET.SubElement(polygon_elem, "pt")
                    ET.SubElement(pt_elem, "x").text = str(int(pt[0]))
                    ET.SubElement(pt_elem, "y").text = str(int(pt[1]))

        rough = ET.tostring(root, encoding="unicode")
        dom = minidom.parseString(rough)
        return dom.toprettyxml(indent="  ")


# ═══════════════════════════════════════════════════════════
#  COCO JSON 格式导出器
# ═══════════════════════════════════════════════════════════

class CocoExporter(BaseExporter):
    """COCO JSON 格式数据集导出器.

    生成标准的 COCO JSON 文件，包含 images、annotations、categories 三个顶层数组.
    """

    def validate(self) -> bool:
        """检查数据合法性.

        Returns:
            bool: 全部通过返回 True.
        """
        try:
            validate_with_assert(self.project)
            return True
        except ExportValidationError:
            return False

    def export(self) -> int:
        """执行 COCO JSON 格式导出.

        Returns:
            int: 成功导出的样本（图片）数.
        """
        os.makedirs(self.output_dir, exist_ok=True)

        coco = {
            "info": {
                "description": "BoxInk Dataset Export",
                "version": "1.3",
                "year": datetime.now().year,
                "contributor": "BoxInk",
                "date_created": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            },
            "licenses": [],
            "images": [],
            "annotations": [],
            "categories": [],
        }

        # 构建类别映射
        label_to_id: dict = {}
        for img in self.project.image_list:
            for ann in img.annotations:
                if ann.label not in label_to_id:
                    cid = len(label_to_id) + 1
                    label_to_id[ann.label] = cid

        # 填充 categories
        for label, cid in label_to_id.items():
            coco["categories"].append({
                "id": cid,
                "name": label,
                "supercategory": "object",
            })

        annotation_id = 1
        exported_images = 0

        for img in self.project.image_list:
            img_path = os.path.join(self.project.project_dir, img.local_path)
            if not os.path.exists(img_path):
                continue

            img_w, img_h = _resolve_image_size(img, self.project.project_dir)
            if img_w <= 0 or img_h <= 0:
                continue

            exported_images += 1
            image_id = exported_images
            coco["images"].append({
                "id": image_id,
                "file_name": img.name,
                "width": img_w,
                "height": img_h,
            })

            for ann in img.annotations:
                w_box = ann.x2 - ann.x1
                h_box = ann.y2 - ann.y1

                # V1.2: 填充 segmentation 字段（多边形或矩形转多边形）
                if ann.is_polygon:
                    # 使用实际多边形顶点，并据此重新计算精确 bbox
                    pts = ann.get_polygon_point_list()
                    segmentation = [coord for pt in pts for coord in pt]
                    if pts:
                        xs = [p[0] for p in pts]
                        ys = [p[1] for p in pts]
                        coco_x, coco_y = min(xs), min(ys)
                        coco_w, coco_h = max(xs) - coco_x, max(ys) - coco_y
                        coco_area = _safe_polygon_area(pts)
                    else:
                        coco_x, coco_y, coco_w, coco_h = ann.x1, ann.y1, w_box, h_box
                        coco_area = w_box * h_box
                else:
                    # 矩形转为 4 顶点多边形
                    segmentation = [
                        ann.x1, ann.y1,
                        ann.x2, ann.y1,
                        ann.x2, ann.y2,
                        ann.x1, ann.y2,
                    ]
                    coco_x, coco_y, coco_w, coco_h = ann.x1, ann.y1, w_box, h_box
                    coco_area = w_box * h_box

                coco["annotations"].append({
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": label_to_id.get(ann.label, 1),
                    "bbox": [coco_x, coco_y, coco_w, coco_h],
                    "area": coco_area,
                    "iscrowd": 0,
                    "segmentation": [segmentation],
                })
                annotation_id += 1

        # 写入 JSON
        json_path = os.path.join(self.output_dir, "annotations.json")
        try:
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(coco, f, ensure_ascii=False, indent=2)
        except OSError:
            return 0

        return exported_images


# ═══════════════════════════════════════════════════════════
#  文本语义管道导出
# ═══════════════════════════════════════════════════════════

class CaptionExporter(BaseExporter):
    """图文描述文本导出器.

    将 ImageItem.description 导出为结构化的文本描述文件，
    用于 Image Captioning 大模型训练数据的产出.
    """

    def validate(self) -> bool:
        """总是通过（文本描述不需要坐标校验）.

        Returns:
            bool: 始终返回 True.
        """
        return True

    def export(self) -> int:
        """导出图文描述语料.

        生成 captions.json 文件，包含每张图片的文件名和描述.
        仅导出磁盘上实际存在的图片.

        Returns:
            int: 成功导出的样本数.
        """
        os.makedirs(self.output_dir, exist_ok=True)

        captions = []
        for img in self.project.image_list:
            img_path = os.path.join(self.project.project_dir, img.local_path)
            if not os.path.exists(img_path):
                continue
            captions.append({
                "file_name": img.name,
                "id": img.id,
                "caption": img.description if img.description else "",
            })

        output_path = os.path.join(self.output_dir, "captions.json")
        try:
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(captions, f, ensure_ascii=False, indent=2)
        except OSError:
            return 0

        return len(captions)


# ═══════════════════════════════════════════════════════════
#  导出工厂函数
# ═══════════════════════════════════════════════════════════

def _safe_polygon_area(points: list) -> float:
    """安全计算多边形面积，失败返回边界框面积.

    Args:
        points: [(x, y), ...] 顶点列表.

    Returns:
        float: 多边形面积（像素²）.
    """
    try:
        from utils.geometry import polygon_area
        return polygon_area(points)
    except Exception:
        if len(points) >= 3:
            xs = [p[0] for p in points]
            ys = [p[1] for p in points]
            return (max(xs) - min(xs)) * (max(ys) - min(ys))
        return 0.0


def create_exporter(format_name: str, project: ProjectConfig, output_dir: str) -> Optional[BaseExporter]:
    """导出工厂 —— 根据格式名称创建对应的导出器实例.

    Args:
        format_name: 导出格式 ("yolo", "voc", "coco", "caption").
        project: 项目配置.
        output_dir: 输出目录.

    Returns:
        Optional[BaseExporter]: 导出器实例；格式不支持返回 None.
    """
    exporters = {
        "yolo": YoloExporter,
        "voc": VocExporter,
        "coco": CocoExporter,
        "caption": CaptionExporter,
    }
    cls = exporters.get(format_name.lower())
    if cls is None:
        return None
    return cls(project, output_dir)


def export_all_formats(
    project: ProjectConfig,
    output_dir: str,
    formats: Optional[List[str]] = None,
    split_ratio: float = 1.0,
    copy_images: bool = False,
    yolo_sub_formats: Optional[dict] = None,
) -> dict:
    """执行选定格式的数据集导出.

    Args:
        project: 项目配置.
        output_dir: 导出根目录.
        formats: 要导出的格式列表；默认全部四种.
        split_ratio: 训练集比例 (0.5~0.95)。=1.0 时不划分，<1.0 时按比例
            随机划分为 train/val 两个子集，分别导出到 <fmt>/train/ 和 <fmt>/val/。
        copy_images: 是否将图片复制到各格式导出目录.
        yolo_sub_formats: YOLO 子格式 {"detect": bool, "seg": bool}.

    Returns:
        dict: 各格式导出结果 {"format_name": count, ...}.
    """
    # 导出前自动修复空标签，避免校验阻断
    _autofill_empty_labels(project)

    if formats is None:
        formats = ["yolo", "voc", "coco", "caption"]

    # ── Train/Val 划分 ────────────────────────────
    should_split = 0.5 <= split_ratio < 1.0
    if should_split:
        return _export_with_split(
            project, output_dir, formats, split_ratio,
            copy_images, yolo_sub_formats,
        )

    # ── 不划分，直接导出 ──────────────────────────
    results = {}
    for fmt in formats:
        fmt_dir = os.path.join(output_dir, fmt)
        exporter = create_exporter(fmt, project, fmt_dir)
        if exporter is None:
            continue
        if fmt == "yolo" and yolo_sub_formats and hasattr(exporter, "set_sub_formats"):
            exporter.set_sub_formats(
                yolo_sub_formats.get("detect", True),
                yolo_sub_formats.get("seg", True),
            )
        if not exporter.validate():
            results[fmt] = -1
            continue
        count = exporter.export()
        if copy_images:
            _copy_project_images(project, fmt_dir)
        results[fmt] = count
    return results


def _export_with_split(
    project: ProjectConfig,
    output_dir: str,
    formats: List[str],
    split_ratio: float,
    copy_images: bool,
    yolo_sub_formats: Optional[dict],
) -> dict:
    """按 train/val 比例划分后分别导出.

    随机打乱图片列表，按 split_ratio 划分为训练集和验证集，
    分别创建临时 ProjectConfig 副本进行导出。

    Args:
        project: 项目配置.
        output_dir: 导出根目录.
        formats: 导出格式列表.
        split_ratio: 训练集比例.
        copy_images: 是否复制图片.
        yolo_sub_formats: YOLO 子格式.

    Returns:
        dict: 各格式导出结果（train + val 合计）.
    """
    import copy
    import random

    all_images = list(project.image_list)
    random.shuffle(all_images)

    split_idx = max(1, int(len(all_images) * split_ratio))
    train_images = all_images[:split_idx]
    val_images = all_images[split_idx:]

    # 创建 train/val 子集的 ProjectConfig 副本
    train_project = copy.copy(project)
    train_project.image_list = train_images

    val_project = copy.copy(project)
    val_project.image_list = val_images

    results = {}

    for fmt in formats:
        fmt_base = os.path.join(output_dir, fmt)
        train_dir = os.path.join(fmt_base, "train")
        val_dir = os.path.join(fmt_base, "val")

        # ── 导出训练集 ────────────────────────────
        train_count = _export_single_split(
            train_project, train_dir, fmt, yolo_sub_formats, copy_images,
        )

        # ── 导出验证集 ────────────────────────────
        val_count = _export_single_split(
            val_project, val_dir, fmt, yolo_sub_formats, copy_images,
        )

        results[fmt] = (train_count if train_count >= 0 else 0) + (val_count if val_count >= 0 else 0)

        # 生成 split 说明文件
        try:
            split_info_path = os.path.join(fmt_base, "split_info.txt")
            with open(split_info_path, "w", encoding="utf-8") as f:
                f.write(f"split_ratio: train={split_ratio:.0%} / val={1-split_ratio:.0%}\n")
                f.write(f"train: {len(train_images)} images\n")
                f.write(f"val: {len(val_images)} images\n")
                f.write(f"total: {len(all_images)} images\n")
        except OSError:
            pass

    return results


def _export_single_split(
    project: ProjectConfig,
    output_dir: str,
    fmt: str,
    yolo_sub_formats: Optional[dict],
    copy_images: bool,
) -> int:
    """导出单个 train/val 子集.

    Args:
        project: 子集 ProjectConfig.
        output_dir: 输出目录.
        fmt: 格式名.
        yolo_sub_formats: YOLO 子格式.
        copy_images: 是否复制图片.

    Returns:
        int: 导出成功数，失败返回 -1.
    """
    exporter = create_exporter(fmt, project, output_dir)
    if exporter is None:
        return 0

    if fmt == "yolo" and yolo_sub_formats and hasattr(exporter, "set_sub_formats"):
        exporter.set_sub_formats(
            yolo_sub_formats.get("detect", True),
            yolo_sub_formats.get("seg", True),
        )

    if not exporter.validate():
        return -1

    count = exporter.export()
    if copy_images:
        _copy_project_images(project, output_dir)
    return count


def _copy_project_images(project: ProjectConfig, output_dir: str) -> None:
    """Copy project images into an export directory images/ subfolder."""
    images_dir = os.path.join(output_dir, "images")
    os.makedirs(images_dir, exist_ok=True)
    for img in project.image_list:
        src = os.path.join(project.project_dir, img.local_path)
        if not os.path.isfile(src):
            continue
        dst = os.path.join(images_dir, img.name)
        if not os.path.exists(dst):
            try:
                import shutil
                shutil.copy2(src, dst)
            except OSError:
                pass


# ═══════════════════════════════════════════════════════════
#  导出后台工作线程
# ═══════════════════════════════════════════════════════════

class ExportWorker:
    """导出工作封装 — 在调用线程中同步执行，支持进度回调.

    将 export_all_formats 的参数打包，支持外部传入 progress_callback
    以便 UI 层显示进度。
    """

    def __init__(
        self,
        project: ProjectConfig,
        output_dir: str,
        formats: Optional[List[str]] = None,
        split_ratio: float = 1.0,
        copy_images: bool = False,
        yolo_sub_formats: Optional[dict] = None,
    ):
        self.project = project
        self.output_dir = output_dir
        self.formats = formats
        self.split_ratio = split_ratio
        self.copy_images = copy_images
        self.yolo_sub_formats = yolo_sub_formats

    def run(self, progress_callback=None) -> dict:
        """执行导出，返回结果字典.

        Args:
            progress_callback: 可选的进度回调 (message: str).

        Returns:
            dict: 各格式导出结果.
        """
        if progress_callback:
            progress_callback("正在执行导出前校验...")

        results = export_all_formats(
            project=self.project,
            output_dir=self.output_dir,
            formats=self.formats,
            split_ratio=self.split_ratio,
            copy_images=self.copy_images,
            yolo_sub_formats=self.yolo_sub_formats,
        )

        if progress_callback:
            progress_callback("导出完成")

        return results
