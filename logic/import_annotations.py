"""Reverse annotation import: parse YOLO / Pascal VOC / COCO files back into BoxInk.

This module provides pure (stateless) parsing functions for the three major
annotation formats plus an asynchronous QThread worker that orchestrates
directory scanning, format detection, and progress reporting.  It is the inverse
pipeline of the export module.

Key components:
    Format auto-detection:
        auto_detect_format(source_dir)
            Inspects directory structure and returns "yolo", "voc", "coco", or None.

    YOLO parsers:
        parse_yolo_label(path, w, h, class_names) → [Annotation]
            Handles both Detect (5 columns) and Seg (odd columns >= 7) per line.
        discover_yolo_annotations(source_dir, class_names) → (dict, missing_list)
            Scans labels/*.txt, pairs with images/, reads classes.txt if present.

    VOC parsers:
        parse_voc_xml(xml_path) → (filename, [Annotation])
            Parses <filename>, <size>, <object>/<bndbox> elements.
        discover_voc_annotations(source_dir) → (dict, missing_list)
            Scans Annotations/*.xml, pairs with JPEGImages/ or images/.

    COCO parsers:
        parse_coco_json(json_path) → {file_name: [Annotation]}
            Handles both bbox-only and polygon segmentation entries; gracefully
            falls back to bbox for RLE segmentations.
        discover_coco_annotations(source_dir) → (dict, missing_list)
            Reads annotations.json, pairs with images/.

    Async worker:
        AnnotationImportWorker(QThread)
            Runs the full import flow in a background thread.  Emits progress,
            annotations_parsed (per-basename results), finished, and
            error_occurred signals.

Three-level image matching:
    Every discover_* function populates the result dictionary with three keys per
    image to maximize the chance of matching MD5-renamed project images:
        1. MD5 hash of the image file (primary key used by ProjectManager)
        2. Stripped basename (extension removed)
        3. Full filename (for VOC where <filename> includes the extension)

    Deep copies are used when inserting the same annotation list under multiple
    keys to prevent accidental shared-mutation bugs.

Data flow:
    - Depends on: data.annotation (Annotation model), data.image (ImageItem
      model, for MD5-named lookup context), PySide6.QtCore.QThread/Signal.
    - Depended on by: the import dialog / main window, which creates an
      AnnotationImportWorker, connects its signals, and feeds the emitted
      (basename, [Annotation]) pairs into ProjectManager.import_annotations_from_parsed.

Design decisions / invariants:
    - All parsing functions are pure—they do not mutate global state or depend
      on ProjectManager—so they can be unit-tested independently.
    - Image dimensions for YOLO import are read via Pillow (header-only, fast)
      with an OpenCV fallback.  Images that cannot be read are reported in the
      missing list.
    - Coordinates are clamped to [0, img_dim-1] after de-normalization to
      guarantee they stay in bounds.
    - The worker emits progress incrementally so the UI can display a progress
      bar; the total count is the number of unique basenames in the result dict.
"""

import os
import copy
import json
import xml.etree.ElementTree as ET
from typing import List, Dict, Tuple, Optional

from PySide6.QtCore import QThread, Signal

from data.annotation import Annotation
from data.image import ImageItem


# ═══════════════════════════════════════════════════════════
#  格式自动检测
# ═══════════════════════════════════════════════════════════

def auto_detect_format(source_dir: str) -> Optional[str]:
    """根据目录结构自动检测标注格式.

    检测优先级:
        1. 存在 labels/ 子目录 + .txt 文件 → "yolo"
        2. 存在 Annotations/ 子目录 + .xml 文件 → "voc"
        3. 存在 annotations.json 文件 → "coco"

    Args:
        source_dir: 源目录路径.

    Returns:
        Optional[str]: 格式名称；无法检测返回 None.
    """
    if not os.path.isdir(source_dir):
        return None

    # YOLO: labels/ 目录 + 至少 2 个 .txt 文件或 classes.txt（避免 README.txt 误判）
    labels_dir = os.path.join(source_dir, "labels")
    if os.path.isdir(labels_dir):
        txt_count = sum(1 for f in os.listdir(labels_dir) if f.endswith(".txt"))
        has_classes = os.path.isfile(os.path.join(source_dir, "classes.txt"))
        if txt_count >= 2 or (txt_count >= 1 and has_classes):
            return "yolo"

    # VOC: Annotations/ 目录 + .xml 文件
    voc_dir = os.path.join(source_dir, "Annotations")
    if os.path.isdir(voc_dir):
        for f in os.listdir(voc_dir):
            if f.endswith(".xml"):
                return "voc"

    # COCO: annotations.json
    coco_path = os.path.join(source_dir, "annotations.json")
    if os.path.isfile(coco_path):
        return "coco"

    return None


# ═══════════════════════════════════════════════════════════
#  YOLO 格式解析
# ═══════════════════════════════════════════════════════════

def parse_yolo_label(
    label_path: str,
    img_w: int,
    img_h: int,
    class_names: Optional[List[str]] = None,
) -> List[Annotation]:
    """解析单张图片的 YOLO 标注文件 (.txt).

    自动区分 Detect（矩形框）和 Seg（多边形）两种格式：
      - 每行 5 个 token → YOLO Detect: class_id cx cy w h
      - 每行 >5 个 token 且 token 数为奇数（1 + 偶数坐标）→ YOLO Seg: class_id x1 y1 x2 y2 ...

    Args:
        label_path: YOLO 标注文件路径.
        img_w: 图片宽度（像素）.
        img_h: 图片高度（像素）.
        class_names: 类别名列表，用于 class_id → 名称映射；为 None 则用 "class_N".

    Returns:
        List[Annotation]: 解析出的标注框列表.
    """
    annotations: List[Annotation] = []

    if not os.path.isfile(label_path):
        return annotations

    if img_w <= 0 or img_h <= 0:
        return annotations

    with open(label_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    for line in lines:
        line = line.strip()
        if not line:
            continue

        tokens = line.split()
        if len(tokens) < 5:
            continue

        try:
            class_id = int(tokens[0])
        except ValueError:
            continue

        label = _resolve_class_name(class_id, class_names)
        remaining = tokens[1:]

        # ── YOLO Detect: 5 tokens total (class_id + 4 coords) ──────
        if len(remaining) == 4:
            try:
                cx = float(remaining[0])
                cy = float(remaining[1])
                w = float(remaining[2])
                h = float(remaining[3])
            except ValueError:
                continue

            # 反归一化 → 绝对像素坐标
            x1 = int((cx - w / 2.0) * img_w)
            y1 = int((cy - h / 2.0) * img_h)
            x2 = int((cx + w / 2.0) * img_w)
            y2 = int((cy + h / 2.0) * img_h)

            # 裁剪到图像边界
            x1 = max(0, min(x1, img_w - 1))
            y1 = max(0, min(y1, img_h - 1))
            x2 = max(0, min(x2, img_w - 1))
            y2 = max(0, min(y2, img_h - 1))

            if x2 > x1 and y2 > y1:
                annotations.append(Annotation(
                    x1=x1, y1=y1, x2=x2, y2=y2,
                    label=label,
                ))

        # ── YOLO Seg: 1 + even tokens (class_id + pairs) ───────────
        elif len(remaining) >= 6 and len(remaining) % 2 == 0:
            polygon_points: List[dict] = []
            valid = True
            for i in range(0, len(remaining), 2):
                try:
                    xn = float(remaining[i])
                    yn = float(remaining[i + 1])
                except ValueError:
                    valid = False
                    break
                # 反归一化
                px = max(0, min(int(xn * img_w), img_w - 1))
                py = max(0, min(int(yn * img_h), img_h - 1))
                polygon_points.append({"x": px, "y": py})

            if valid and len(polygon_points) >= 3:
                try:
                    ann = Annotation.create_polygon_annotation(
                        polygon_points=polygon_points,
                        label=label,
                    )
                    annotations.append(ann)
                except ValueError:
                    continue

    return annotations


def discover_yolo_annotations(
    source_dir: str,
    class_names: Optional[List[str]] = None,
) -> Tuple[Dict[str, List[Annotation]], List[str]]:
    """批量扫描 YOLO 格式标注目录.

    读取 labels/ 下所有 .txt 文件，通过文件名与 images/ 目录匹配.

    Args:
        source_dir: 源目录（包含 labels/ 和 images/ 子目录）.
        class_names: 类别名列表.

    Returns:
        tuple: (label_basename → [Annotation], missing_image_files).
    """
    labels_dir = os.path.join(source_dir, "labels")
    images_dir = os.path.join(source_dir, "images")

    if not os.path.isdir(labels_dir):
        return {}, []

    # 若存在 classes.txt，读取类别名
    classes_path = os.path.join(source_dir, "classes.txt")
    if class_names is None and os.path.isfile(classes_path):
        with open(classes_path, "r", encoding="utf-8") as f:
            class_names = [line.strip() for line in f if line.strip()]

    result: Dict[str, List[Annotation]] = {}
    missing: List[str] = []

    for label_file in sorted(os.listdir(labels_dir)):
        if not label_file.endswith(".txt") or label_file == "classes.txt":
            continue

        basename = os.path.splitext(label_file)[0]
        label_path = os.path.join(labels_dir, label_file)

        # 尝试在 images/ 目录下匹配对应图片
        img_path = _find_image_for_basename(basename, images_dir)
        if img_path is None:
            missing.append(basename)
            continue

        # 读取图片尺寸
        img_w, img_h = _read_image_size(img_path)
        if img_w <= 0 or img_h <= 0:
            missing.append(basename)
            continue

        annotations = parse_yolo_label(label_path, img_w, img_h, class_names)
        if annotations:
            result[basename] = annotations
            # 同时以图片 MD5 作为键，深拷贝避免跨图片共享 Annotation 对象引用
            md5 = _compute_file_md5(img_path)
            if md5 and md5 not in result:
                result[md5] = copy.deepcopy(annotations)

    return result, missing


# ═══════════════════════════════════════════════════════════
#  Pascal VOC 格式解析
# ═══════════════════════════════════════════════════════════

def parse_voc_xml(xml_path: str) -> Tuple[str, List[Annotation]]:
    """解析单个 Pascal VOC XML 标注文件.

    Args:
        xml_path: VOC XML 文件路径.

    Returns:
        tuple: (filename, [Annotation]).
               文件名来自 <filename> 元素；解析失败返回 ("", []).
    """
    annotations: List[Annotation] = []

    if not os.path.isfile(xml_path):
        return ("", annotations)

    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except ET.ParseError:
        return ("", annotations)

    # 提取文件名
    filename_elem = root.find("filename")
    filename = filename_elem.text.strip() if filename_elem is not None and filename_elem.text else ""

    # 提取图片尺寸
    size_elem = root.find("size")
    if size_elem is not None:
        w_elem = size_elem.find("width")
        h_elem = size_elem.find("height")
        img_w = int(w_elem.text) if w_elem is not None and w_elem.text else 0
        img_h = int(h_elem.text) if h_elem is not None and h_elem.text else 0
    else:
        img_w, img_h = 0, 0

    for obj_elem in root.findall("object"):
        name_elem = obj_elem.find("name")
        label = name_elem.text.strip() if name_elem is not None and name_elem.text else ""

        bndbox = obj_elem.find("bndbox")
        if bndbox is None:
            continue

        try:
            xmin = int(float(bndbox.findtext("xmin", "0")))
            ymin = int(float(bndbox.findtext("ymin", "0")))
            xmax = int(float(bndbox.findtext("xmax", "0")))
            ymax = int(float(bndbox.findtext("ymax", "0")))
        except (ValueError, TypeError):
            continue

        # 规范化坐标
        x1 = min(xmin, xmax)
        y1 = min(ymin, ymax)
        x2 = max(xmin, xmax)
        y2 = max(ymin, ymax)

        if img_w > 0 and img_h > 0:
            x1 = max(0, min(x1, img_w - 1))
            y1 = max(0, min(y1, img_h - 1))
            x2 = max(0, min(x2, img_w - 1))
            y2 = max(0, min(y2, img_h - 1))

        if x2 > x1 and y2 > y1:
            annotations.append(Annotation(
                x1=x1, y1=y1, x2=x2, y2=y2,
                label=label,
            ))

    return (filename, annotations)


def discover_voc_annotations(
    source_dir: str,
) -> Tuple[Dict[str, List[Annotation]], List[str]]:
    """批量扫描 Pascal VOC 格式标注目录.

    读取 Annotations/ 下所有 .xml 文件.

    Args:
        source_dir: 源目录（包含 Annotations/ 和 JPEGImages/ 或 images/ 子目录）.

    Returns:
        tuple: (filename → [Annotation], missing_image_files).
    """
    annotations_dir = os.path.join(source_dir, "Annotations")
    # VOC 标准目录是 JPEGImages，但也兼容 images/
    images_dir = os.path.join(source_dir, "JPEGImages")
    if not os.path.isdir(images_dir):
        images_dir = os.path.join(source_dir, "images")

    if not os.path.isdir(annotations_dir):
        return {}, []

    result: Dict[str, List[Annotation]] = {}
    missing: List[str] = []

    for xml_file in sorted(os.listdir(annotations_dir)):
        if not xml_file.endswith(".xml"):
            continue

        xml_path = os.path.join(annotations_dir, xml_file)
        filename, annotations = parse_voc_xml(xml_path)

        if not filename or not annotations:
            continue

        # 验证对应图片存在
        basename = os.path.splitext(filename)[0]
        img_path = _find_image_for_basename(basename, images_dir)
        if img_path is None:
            missing.append(basename)
            continue

        # 以扩展名剥离的基名作为键（兼容 lookup 策略 2）
        result[basename] = annotations
        # 以图片 MD5 作为附加键（深拷贝避免共享引用）
        md5 = _compute_file_md5(img_path)
        if md5 and md5 not in result:
            result[md5] = copy.deepcopy(annotations)
        # 完整文件名键（兼容 lookup 策略 3）
        if filename not in result:
            result[filename] = copy.deepcopy(annotations)

    return result, missing


# ═══════════════════════════════════════════════════════════
#  COCO JSON 格式解析
# ═══════════════════════════════════════════════════════════

def parse_coco_json(json_path: str) -> Dict[str, List[Annotation]]:
    """解析 COCO JSON 标注文件.

    Args:
        json_path: COCO annotations.json 文件路径.

    Returns:
        Dict[str, List[Annotation]]: {file_name: [Annotation]}.
    """
    result: Dict[str, List[Annotation]] = {}

    if not os.path.isfile(json_path):
        return result

    try:
        with open(json_path, "r", encoding="utf-8") as f:
            coco = json.load(f)
    except (json.JSONDecodeError, OSError):
        return result

    # 构建 image_id → file_name 映射
    image_map: Dict[int, str] = {}
    for img in coco.get("images", []):
        image_map[img["id"]] = img.get("file_name", "")

    # 构建 category_id → name 映射
    category_map: Dict[int, str] = {}
    for cat in coco.get("categories", []):
        category_map[cat["id"]] = cat.get("name", "")

    # 解析 annotations
    for ann in coco.get("annotations", []):
        image_id = ann.get("image_id", -1)
        file_name = image_map.get(image_id)
        if file_name is None:
            continue

        category_id = ann.get("category_id", 0)
        label = category_map.get(category_id, f"class_{category_id}")

        seg = ann.get("segmentation", [])
        bbox = ann.get("bbox", [])

        if seg and isinstance(seg, list) and len(seg) > 0:
            # ── 多边形标注 ──────────────────────
            poly = seg[0] if isinstance(seg[0], list) else seg
            # 排除 RLE 格式（dict 类型）
            if isinstance(poly, dict):
                # RLE 格式 → 回退到 bbox
                if len(bbox) == 4:
                    x, y, w, h = bbox
                    ann_obj = Annotation(
                        x1=int(x), y1=int(y),
                        x2=int(x + w), y2=int(y + h),
                        label=label,
                    )
                    result.setdefault(file_name, []).append(ann_obj)
                continue

            if len(poly) >= 6 and len(poly) % 2 == 0:
                polygon_points: List[dict] = []
                for i in range(0, len(poly), 2):
                    polygon_points.append({
                        "x": int(round(poly[i])),
                        "y": int(round(poly[i + 1])),
                    })
                if len(polygon_points) >= 3:
                    try:
                        ann_obj = Annotation.create_polygon_annotation(
                            polygon_points=polygon_points,
                            label=label,
                        )
                        result.setdefault(file_name, []).append(ann_obj)
                    except ValueError:
                        pass
                    continue

            # 非多边形 segmentation → 回退到 bbox
            if len(bbox) == 4:
                x, y, w, h = bbox
                ann_obj = Annotation(
                    x1=int(x), y1=int(y),
                    x2=int(x + w), y2=int(y + h),
                    label=label,
                )
                result.setdefault(file_name, []).append(ann_obj)

        elif len(bbox) == 4:
            # ── 矩形框标注 ──────────────────────
            x, y, w, h = bbox
            ann_obj = Annotation(
                x1=int(x), y1=int(y),
                x2=int(x + w), y2=int(y + h),
                label=label,
            )
            result.setdefault(file_name, []).append(ann_obj)

    return result


def discover_coco_annotations(
    source_dir: str,
) -> Tuple[Dict[str, List[Annotation]], List[str]]:
    """扫描 COCO JSON 标注.

    Args:
        source_dir: 源目录（包含 annotations.json）.

    Returns:
        tuple: (file_name → [Annotation], missing_image_files).
    """
    json_path = os.path.join(source_dir, "annotations.json")
    if not os.path.isfile(json_path):
        return {}, []

    # 尝试找到图片目录
    images_dir = os.path.join(source_dir, "images")
    if not os.path.isdir(images_dir):
        # COCO 格式图片通常在 source_dir 下
        images_dir = source_dir

    annotations_by_file = parse_coco_json(json_path)
    missing: List[str] = []

    for file_name in list(annotations_by_file.keys()):
        basename = os.path.splitext(file_name)[0]
        img_path = _find_image_for_basename(basename, images_dir)
        if img_path is None:
            missing.append(basename)
            # 不移除，保留标注数据（图片可能在项目的 images/ 目录下）
        else:
            # 以图片 MD5 作为附加键（深拷贝，兼容 MD5 重命名项目图片）
            md5 = _compute_file_md5(img_path)
            if md5 and md5 not in annotations_by_file:
                annotations_by_file[md5] = copy.deepcopy(annotations_by_file[file_name])
            # 以扩展名剥离的基名作为附加键（深拷贝）
            if basename not in annotations_by_file:
                annotations_by_file[basename] = copy.deepcopy(annotations_by_file[file_name])

    return annotations_by_file, missing


# ═══════════════════════════════════════════════════════════
#  异步导入工作线程
# ═══════════════════════════════════════════════════════════

class AnnotationImportWorker(QThread):
    """后台标注导入工作线程.

    在独立线程中解析标注文件，通过信号通知主线程进度和结果.

    Signals:
        progress: 发射当前进度 (current, total).
        annotations_parsed: 单张图片解析完成 (basename, [Annotation]).
        finished: 全部完成 (success_count, missing_count).
        error_occurred: 解析失败 (error_message).
    """

    progress = Signal(int, int)
    annotations_parsed = Signal(str, list)  # basename, [Annotation]
    finished = Signal(int, int)             # success_count, missing_count
    error_occurred = Signal(str)

    def __init__(
        self,
        source_dir: str,
        format_name: str,
        parent=None,
    ):
        """初始化标注导入工作线程.

        Args:
            source_dir: 标注源目录路径.
            format_name: 标注格式 ("yolo", "voc", "coco", "auto").
            parent: 父级 QObject.
        """
        super().__init__(parent)
        self._source_dir = source_dir
        self._format = format_name
        self._mode = "append"  # "append" 或 "replace"

    def set_mode(self, mode: str) -> None:
        """设置导入模式.

        Args:
            mode: "append" 追加标注 / "replace" 替换标注.
        """
        if mode in ("append", "replace"):
            self._mode = mode

    def run(self) -> None:
        """在后台线程中执行标注导入流程."""
        source_dir = self._source_dir
        fmt = self._format

        # 自动检测格式
        if fmt == "auto":
            detected = auto_detect_format(source_dir)
            if detected is None:
                self.error_occurred.emit(
                    f"无法在目录中自动检测标注格式：{source_dir}"
                )
                self.finished.emit(0, 0)
                return
            fmt = detected

        # 根据格式解析
        try:
            if fmt == "yolo":
                annotations_by_file, missing = discover_yolo_annotations(source_dir)
            elif fmt == "voc":
                annotations_by_file, missing = discover_voc_annotations(source_dir)
            elif fmt == "coco":
                annotations_by_file, missing = discover_coco_annotations(source_dir)
            else:
                self.error_occurred.emit(f"不支持的标注格式: {fmt}")
                self.finished.emit(0, 0)
                return
        except Exception as e:
            self.error_occurred.emit(f"标注导入失败: {str(e)}")
            self.finished.emit(0, 0)
            return

        total = len(annotations_by_file)
        current = 0

        for basename, annotations in annotations_by_file.items():
            self.progress.emit(current + 1, total)
            self.annotations_parsed.emit(basename, annotations)
            current += 1

        if missing:
            images_dir_check = os.path.join(self._source_dir, "images")
            if not os.path.isdir(images_dir_check):
                self.error_occurred.emit(
                    f"images/ 目录不存在 ({images_dir_check})，"
                    f"无法匹配 {len(missing)} 个标注文件对应的图片"
                )
            else:
                self.error_occurred.emit(
                    f"{len(missing)} 张图片对应的标注文件在 images/ 目录中找不到匹配图片"
                )

        self.finished.emit(current, len(missing))


# ═══════════════════════════════════════════════════════════
#  辅助函数
# ═══════════════════════════════════════════════════════════

def _resolve_class_name(
    class_id: int,
    class_names: Optional[List[str]],
) -> str:
    """将类别 ID 解析为类别名.

    Args:
        class_id: 类别索引.
        class_names: 类别名列表.

    Returns:
        str: 类别名.
    """
    if class_names and 0 <= class_id < len(class_names):
        return class_names[class_id]
    return f"class_{class_id}"


def _find_image_for_basename(
    basename: str,
    images_dir: str,
) -> Optional[str]:
    """在 images 目录中查找与 basename 匹配的图片文件.

    尝试常见图片扩展名.

    Args:
        basename: 无扩展名的文件基名.
        images_dir: 图片目录路径.

    Returns:
        Optional[str]: 匹配到的图片完整路径；未找到返回 None.
    """
    if not os.path.isdir(images_dir):
        return None

    exts = (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp")
    for ext in exts:
        # 精确匹配
        path = os.path.join(images_dir, f"{basename}{ext}")
        if os.path.isfile(path):
            return path
        # 大小写不敏感
        try:
            for fname in os.listdir(images_dir):
                if fname.lower() == f"{basename.lower()}{ext}":
                    return os.path.join(images_dir, fname)
        except OSError:
            pass

    return None


def _compute_file_md5(file_path: str) -> str:
    """计算文件的 MD5 十六进制哈希字符串（分块读取，适用于大文件）.

    Args:
        file_path: 文件绝对路径.

    Returns:
        str: MD5 哈希字符串；失败返回空字符串.
    """
    import hashlib
    try:
        h = hashlib.md5()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return ""


def _read_image_size(image_path: str) -> Tuple[int, int]:
    """快速读取图片尺寸（跳过完整像素解码）.

    优先使用 Pillow (PIL) 读取文件头获取尺寸，回退到 OpenCV 缩略模式读取.

    Args:
        image_path: 图片文件路径.

    Returns:
        tuple: (width, height)；失败返回 (0, 0).
    """
    # 优先使用 Pillow：仅读取文件头，不解码像素数据
    try:
        from PIL import Image
        with Image.open(image_path) as im:
            return im.size  # (width, height)
    except Exception:
        pass
    # 回退到 OpenCV（全分辨率，兼容所有编解码器）
    try:
        import cv2
        im = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if im is not None:
            return (im.shape[1], im.shape[0])
    except Exception:
        pass
    return (0, 0)
