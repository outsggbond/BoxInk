"""Data-quality checker: rule-based annotation audit and QA report generation.

Scans every annotation in a project against six configurable rules and produces
a flat list of QAReport dataclass instances, each tagged with severity level
(ERROR / WARNING / INFO) and a machine-readable rule code (R01-R06).  Reports
can be filtered by severity and aggregated into summary statistics.

Key classes:
    QAReport (dataclass)
        Immutable record of a single quality issue: image name, annotation index,
        severity level, rule code, human-readable message, and label.

    QualityEngine
        - run_full_check() → [QAReport]   runs all six rules across all images.
        - filter_by_level(reports, lvl)   returns only reports of the given level.
        - get_summary(reports) → dict     returns {"total", "errors", "warnings", "infos"}.

Detection rules (all thresholds are class-level constants, tweakable by subclassing):
    R01  Empty label                          → ERROR
    R02  Extreme size (area < 20px² or       → WARNING
         area > 90% of image)
    R03  Abnormal aspect ratio               → WARNING
         (w/h < 0.02 or w/h > 50)
    R04  Conflicting overlap                  → ERROR
         (IoU > 0.95 AND labels differ)
    R05  Out-of-bounds coordinates            → ERROR
    R06  Invalid polygon (vertices < 3        → ERROR
         or area < 1px²)

Data flow:
    - Depends on: data.project (ProjectConfig), data.annotation (Annotation),
                  utils.geometry (compute_iou, polygon_area).
    - Depended on by: the quality-check dialog in the main window, which calls
      run_full_check() and displays results in a filterable table.

Design decisions / invariants:
    - The engine is stateless beyond the project reference.  It creates no side
      effects and mutates no data—it is a pure reader.
    - IoU conflict detection (R04) skips pairs with identical labels to avoid
      false positives on intentionally overlapping instances of the same class.
    - For polygons, area is computed with the Shoelace formula (via
      utils.geometry.polygon_area); extreme-size and aspect-ratio checks use the
      polygon's axis-aligned bounding box as a proxy.
    - Image dimensions are read from the ImageItem cache when available, falling
      back to cv2.imread for legacy projects that predate the width/height fields.
"""

from dataclasses import dataclass
from typing import List, Tuple
import os

from data.project import ProjectConfig
from data.annotation import Annotation
from utils.geometry import compute_iou, polygon_area


@dataclass
class QAReport:
    """单条质量检测报告.

    Attributes:
        image_name: 图片文件名.
        annotation_index: 标注在列表中的索引.
        level: 严重度 — "INFO", "WARNING", "ERROR".
        rule: 触发的规则编号.
        message: 详细描述.
        label: 标注标签（便于筛选）.
    """

    image_name: str
    annotation_index: int
    level: str
    rule: str
    message: str
    label: str = ""


class QualityEngine:
    """标注质量检测引擎.

    对项目中的所有标注执行规则扫描，生成 QA 报告。

    Usage:
        engine = QualityEngine(project)
        reports = engine.run_full_check()
        errors = engine.filter_by_level(reports, "ERROR")
    """

    # ── 规则阈值 ──────────────────────────────────────

    MIN_AREA_PX: float = 20.0           # 最小面积（像素²）
    MAX_AREA_RATIO: float = 0.9         # 最大面积占图比
    MIN_ASPECT_RATIO: float = 0.02      # 最小宽高比
    MAX_ASPECT_RATIO: float = 50.0      # 最大宽高比
    IOU_CONFLICT_THRESHOLD: float = 0.95  # IoU 冲突阈值
    MIN_POLYGON_AREA: float = 1.0       # 多边形最小面积

    def __init__(self, project: ProjectConfig):
        """初始化质量检测引擎.

        Args:
            project: 要检测的项目配置.
        """
        self.project = project
        self._project_dir = project.project_dir

    # ── 公开接口 ──────────────────────────────────────

    def run_full_check(self) -> List[QAReport]:
        """执行全量质量检测.

        Returns:
            List[QAReport]: 所有检测到的异常报告.
        """
        reports: List[QAReport] = []

        for img in self.project.image_list:
            img_w = img.width
            img_h = img.height

            # 尝试从磁盘读取尺寸（兼容旧项目无缓存的情况）
            if img_w <= 0 or img_h <= 0:
                img_w, img_h = self._read_image_size(img, self._project_dir)

            for i, ann in enumerate(img.annotations):
                # R01: 空标签
                reports.extend(self._check_empty_label(img.name, i, ann))

                # R02: 极端尺寸
                reports.extend(self._check_extreme_size(img.name, i, ann, img_w, img_h))

                # R03: 异常宽高比
                reports.extend(self._check_aspect_ratio(img.name, i, ann))

                # R05: 越界坐标
                reports.extend(self._check_out_of_bounds(img.name, i, ann, img_w, img_h))

                # R06: 无效多边形
                reports.extend(self._check_invalid_polygon(img.name, i, ann))

            # R04: 重叠冲突（需在一个图片内比较所有标注对）
            reports.extend(self._check_iou_conflicts(img))

        return reports

    def filter_by_level(
        self, reports: List[QAReport], level: str
    ) -> List[QAReport]:
        """按严重度过滤报告.

        Args:
            reports: QA 报告列表.
            level: 目标严重度 ("ERROR", "WARNING", "INFO").

        Returns:
            List[QAReport]: 过滤后的报告.
        """
        return [r for r in reports if r.level == level.upper()]

    def get_summary(self, reports: List[QAReport]) -> dict:
        """生成质量摘要统计.

        Args:
            reports: QA 报告列表.

        Returns:
            dict: {"total": N, "errors": N, "warnings": N, "infos": N}.
        """
        summary = {"total": len(reports), "errors": 0, "warnings": 0, "infos": 0}
        for r in reports:
            key = r.level.lower()
            if key == "error":
                summary["errors"] += 1
            elif key == "warning":
                summary["warnings"] += 1
            elif key == "info":
                summary["infos"] += 1
        return summary

    # ── 规则检测 ──────────────────────────────────────

    def _check_empty_label(
        self, img_name: str, idx: int, ann: Annotation
    ) -> List[QAReport]:
        """R01: 空标签检测."""
        if not ann.label or not ann.label.strip():
            return [
                QAReport(
                    image_name=img_name,
                    annotation_index=idx,
                    level="ERROR",
                    rule="R01",
                    message="标注框标签为空",
                    label="",
                )
            ]
        return []

    def _check_extreme_size(
        self, img_name: str, idx: int, ann: Annotation,
        img_w: int, img_h: int,
    ) -> List[QAReport]:
        """R02: 极端尺寸检测."""
        reports = []
        area = ann.area

        if ann.is_polygon:
            pts = ann.get_polygon_point_list()
            area = polygon_area(pts)

        # 面积过小
        if area < self.MIN_AREA_PX:
            reports.append(
                QAReport(
                    image_name=img_name,
                    annotation_index=idx,
                    level="WARNING",
                    rule="R02",
                    message=f"标注面积过小 ({area:.0f}px² < {self.MIN_AREA_PX}px²)",
                    label=ann.label,
                )
            )

        # 面积过大（占图比例 > 90%）
        if img_w > 0 and img_h > 0:
            img_area = img_w * img_h
            if img_area > 0 and area / img_area > self.MAX_AREA_RATIO:
                reports.append(
                    QAReport(
                        image_name=img_name,
                        annotation_index=idx,
                        level="WARNING",
                        rule="R02",
                        message=f"标注面积过大 ({area / img_area:.1%} > {self.MAX_AREA_RATIO:.0%})",
                        label=ann.label,
                    )
                )

        return reports

    def _check_aspect_ratio(
        self, img_name: str, idx: int, ann: Annotation,
    ) -> List[QAReport]:
        """R03: 异常宽高比检测."""
        w = ann.width
        h = ann.height
        if w <= 0 or h <= 0:
            return []

        ratio = w / h if h > 0 else float("inf")

        if ratio < self.MIN_ASPECT_RATIO or ratio > self.MAX_ASPECT_RATIO:
            return [
                QAReport(
                    image_name=img_name,
                    annotation_index=idx,
                    level="WARNING",
                    rule="R03",
                    message=f"标注宽高比异常 (w/h={ratio:.2f}, 正常范围 [{self.MIN_ASPECT_RATIO}, {self.MAX_ASPECT_RATIO}])",
                    label=ann.label,
                )
            ]
        return []

    def _check_iou_conflicts(self, img) -> List[QAReport]:
        """R04: 重叠冲突检测（IoU > 阈值 且 label 不同）."""
        reports = []
        annotations = img.annotations
        n = len(annotations)

        for i in range(n):
            for j in range(i + 1, n):
                ann_a = annotations[i]
                ann_b = annotations[j]

                # 仅比较矩形框（多边形使用外接矩形近似）
                label_a = ann_a.label.strip() if ann_a.label else ""
                label_b = ann_b.label.strip() if ann_b.label else ""

                if label_a == label_b:
                    continue  # 同标签不告警

                box_a = (ann_a.x1, ann_a.y1, ann_a.x2, ann_a.y2)
                box_b = (ann_b.x1, ann_b.y1, ann_b.x2, ann_b.y2)

                try:
                    iou = compute_iou(box_a, box_b)
                except Exception:
                    # 无效框（坐标非法等），记录警告后跳过
                    reports.append(
                        QAReport(
                            image_name=img.name,
                            annotation_index=i,
                            level="WARNING",
                            rule="R04",
                            message=f"标注框 #{i} 或 #{j} 坐标无效，无法计算 IoU",
                            label=label_a,
                        )
                    )
                    continue

                if iou > self.IOU_CONFLICT_THRESHOLD:
                    reports.append(
                        QAReport(
                            image_name=img.name,
                            annotation_index=i,
                            level="ERROR",
                            rule="R04",
                            message=(
                                f"标注框 #{i}「{label_a}」与 #{j}「{label_b}」"
                                f" 高度重叠 (IoU={iou:.3f} > {self.IOU_CONFLICT_THRESHOLD})"
                            ),
                            label=label_a,
                        )
                    )

        return reports

    def _check_out_of_bounds(
        self, img_name: str, idx: int, ann: Annotation,
        img_w: int, img_h: int,
    ) -> List[QAReport]:
        """R05: 越界坐标检测."""
        if img_w <= 0 or img_h <= 0:
            return []

        reports = []
        if ann.x1 < 0 or ann.x1 >= img_w:
            reports.append(self._oob_report(img_name, idx, "x1", ann.x1, img_w, ann.label))
        if ann.y1 < 0 or ann.y1 >= img_h:
            reports.append(self._oob_report(img_name, idx, "y1", ann.y1, img_h, ann.label))
        if ann.x2 < 0 or ann.x2 >= img_w:
            reports.append(self._oob_report(img_name, idx, "x2", ann.x2, img_w, ann.label))
        if ann.y2 < 0 or ann.y2 >= img_h:
            reports.append(self._oob_report(img_name, idx, "y2", ann.y2, img_h, ann.label))

        return reports

    @staticmethod
    def _oob_report(
        img_name: str, idx: int, coord_name: str,
        value: int, bound: int, label: str,
    ) -> QAReport:
        return QAReport(
            image_name=img_name,
            annotation_index=idx,
            level="ERROR",
            rule="R05",
            message=f"坐标 {coord_name}={value} 越界（边界={bound}）",
            label=label,
        )

    def _check_invalid_polygon(
        self, img_name: str, idx: int, ann: Annotation,
    ) -> List[QAReport]:
        """R06: 无效多边形检测."""
        if ann.polygon_points is None:
            return []  # 不是多边形，跳过

        pts = ann.get_polygon_point_list()

        if len(pts) < 3:
            return [
                QAReport(
                    image_name=img_name,
                    annotation_index=idx,
                    level="ERROR",
                    rule="R06",
                    message=f"多边形顶点不足 ({len(pts)} < 3)",
                    label=ann.label,
                )
            ]

        area = polygon_area(pts)
        if area < self.MIN_POLYGON_AREA:
            return [
                QAReport(
                    image_name=img_name,
                    annotation_index=idx,
                    level="ERROR",
                    rule="R06",
                    message=f"多边形面积过小 ({area:.1f}px² < {self.MIN_POLYGON_AREA}px²)",
                    label=ann.label,
                )
            ]

        return []

    # ── 辅助 ──────────────────────────────────────────

    @staticmethod
    def _read_image_size(img, project_dir: str) -> Tuple[int, int]:
        """从磁盘读取图片尺寸（兼容旧项目无 width/height 缓存）.

        Args:
            img: ImageItem 实例.
            project_dir: 项目根目录绝对路径.

        Returns:
            Tuple[int, int]: (width, height)；读取失败返回 (0, 0).
        """
        try:
            import cv2
            img_path = os.path.join(project_dir, img.local_path)
            im = cv2.imread(img_path)
            if im is not None:
                return (im.shape[1], im.shape[0])
        except Exception:
            pass
        return (0, 0)
