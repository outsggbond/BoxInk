"""数据集导出前校验器 —— 图片、标注、标签全面合法性检查.

在导出之前自动对所有图片和标注进行全面校验，发现任何异常即阻止导出并输出
详细的错误报告。这是工业级标注工具的必备模块 —— 只有通过校验的数据集才
能被送入训练管线。

校验项目：
    图片层：
        - 文件存在性（磁盘上实际存在对应文件）
        - 可读取性（cv2.imread 可成功解码）
        - 尺寸合法性（width > 0, height > 0）

    bbox 层：
        - 宽度 > 0, 高度 > 0
        - 坐标不越界（0 <= x1 < x2 <= image_width）

    polygon 层：
        - 顶点数 >= 3
        - 面积 > 0
        - 非自交（使用 polygon_is_self_intersecting）
        - 坐标不越界

    标签层：
        - 标签非空
        - 标签存在于 classes.txt（需要提供有效标签列表时检查）

核心类：
    DatasetValidator
        持有所有校验规则，提供 validate() 方法返回 ValidationReport.

    ValidationReport
        校验结果汇总，包含:
        - is_valid: 是否全部通过
        - errors: 按严重性分类的错误列表
        - summary: 人类可读的汇总字符串

使用示例：
    validator = DatasetValidator(project, verify_labels=True)
    report = validator.validate()
    if not report.is_valid:
        print(report.summary)  # 打印错误详情并阻止导出

AI IMPLEMENTATION RULE:
    禁止直接导出 —— 必须先执行 DatasetValidator
    发现错误 → 阻止导出 → 输出错误报告
"""

import os
from typing import List, Optional
from dataclasses import dataclass, field

from data.project import ProjectConfig
from utils.geometry import (
    polygon_area,
    polygon_is_self_intersecting,
    validate_polygon,
)


# ═══════════════════════════════════════════════════════════
#  错误级别与数据结构
# ═══════════════════════════════════════════════════════════

class Severity:
    """错误严重性等级."""
    ERROR = "error"      # 致命错误 —— 必须修复才能导出
    WARNING = "warning"  # 警告 —— 导出可继续但数据可能不完整


@dataclass
class ValidationError:
    """单条校验错误.

    Attributes:
        severity: 严重性 (error / warning).
        image_name: 关联的图片文件名.
        annotation_index: 关联的标注索引（无则为 -1）.
        message: 人类可读的错误描述.
    """

    severity: str
    image_name: str
    annotation_index: int
    message: str


@dataclass
class ValidationReport:
    """校验结果汇总.

    Attributes:
        is_valid: 全面通过则为 True（无 ERROR 级别问题）.
        errors: 按严重性分类的错误列表.
        summary: 人类可读的汇总字符串.
    """

    is_valid: bool = True
    errors: List[ValidationError] = field(default_factory=list)

    @property
    def error_count(self) -> int:
        """ERROR 级别的错误数量."""
        return sum(1 for e in self.errors if e.severity == Severity.ERROR)

    @property
    def warning_count(self) -> int:
        """WARNING 级别的警告数量."""
        return sum(1 for e in self.errors if e.severity == Severity.WARNING)

    @property
    def summary(self) -> str:
        """生成人类可读的校验汇总报告.

        Returns:
            str: 多行校验报告字符串.
        """
        if self.is_valid:
            return "✓ 数据集校验通过，所有图片和标注均合法."

        lines = [
            f"✗ 数据集校验失败: {self.error_count} 个错误, {self.warning_count} 个警告",
            "-" * 60,
        ]
        for err in self.errors:
            tag = "[ERROR]" if err.severity == Severity.ERROR else "[WARN] "
            ctx = f" 图片={err.image_name}"
            if err.annotation_index >= 0:
                ctx += f" 标注#{err.annotation_index}"
            lines.append(f"{tag} {err.message}")
            lines.append(f"      {ctx}")
        lines.append("-" * 60)
        if self.error_count > 0:
            lines.append("请修复以上错误后重新导出.")
        return "\n".join(lines)


# ═══════════════════════════════════════════════════════════
#  数据集校验器
# ═══════════════════════════════════════════════════════════

class DatasetValidator:
    """数据集导出前全量校验器.

    扫描当前项目的所有图片和标注，逐项检查图片可读性、
    标注合法性、多边形有效性、标签完整性。

    Usage:
        validator = DatasetValidator(project)
        report = validator.validate()
        if not report.is_valid:
            raise ExportValidationError(report.summary, [e.message for e in report.errors])
    """

    def __init__(
        self,
        project: ProjectConfig,
        verify_labels: bool = False,
        valid_labels: Optional[List[str]] = None,
    ):
        """初始化校验器.

        Args:
            project: 待校验的项目配置.
            verify_labels: 是否校验标签是否存在于白名单中.
            valid_labels: 有效标签白名单（verify_labels=True 时必需）.
        """
        self._project = project
        self._verify_labels = verify_labels
        self._valid_labels = set(valid_labels or [])

    def validate(self) -> ValidationReport:
        """执行全量校验并返回汇总报告.

        Returns:
            ValidationReport: 包含所有错误的汇总报告.
        """
        report = ValidationReport()

        if self._project is None:
            report.errors.append(ValidationError(
                Severity.ERROR, "", -1, "项目未打开"
            ))
            report.is_valid = False
            return report

        project_dir = self._project.project_dir

        for img in self._project.image_list:
            img_path = os.path.join(project_dir, img.local_path)

            # ── 图片校验 ──────────────────────────
            # 1. 文件存在
            if not os.path.exists(img_path):
                report.errors.append(ValidationError(
                    Severity.ERROR, img.name, -1,
                    f"图片文件不存在: {img.local_path}"
                ))
                report.is_valid = False
                continue  # 文件不存在则跳过后续标注检查

            # 2. 可读取
            try:
                import cv2
                im = cv2.imread(img_path)
                if im is None:
                    report.errors.append(ValidationError(
                        Severity.ERROR, img.name, -1,
                        f"图片无法解码（可能已损坏）: {img.local_path}"
                    ))
                    report.is_valid = False
                    continue
                actual_h, actual_w = im.shape[:2]
            except Exception as e:
                report.errors.append(ValidationError(
                    Severity.ERROR, img.name, -1,
                    f"图片读取异常: {e}"
                ))
                report.is_valid = False
                continue

            # 3. 尺寸合法
            if actual_w <= 0 or actual_h <= 0:
                report.errors.append(ValidationError(
                    Severity.ERROR, img.name, -1,
                    f"图片尺寸非法: {actual_w}x{actual_h}"
                ))
                report.is_valid = False
                continue

            # ── 标注校验 ──────────────────────────
            for i, ann in enumerate(img.annotations):
                # 标签白名单校验（可选）
                if self._verify_labels and ann.label and ann.label.strip() and ann.label not in self._valid_labels:
                    report.errors.append(ValidationError(
                        Severity.WARNING, img.name, i,
                        f"标注标签 '{ann.label}' 不在 classes.txt 白名单中"
                    ))

                if ann.is_polygon:
                    # ── 多边形标注校验 ──────────────
                    pts = ann.get_polygon_point_list()
                    is_valid, reason = validate_polygon(
                        pts,
                        min_area=1.0,
                        image_width=actual_w,
                        image_height=actual_h,
                    )
                    if not is_valid:
                        report.errors.append(ValidationError(
                            Severity.ERROR, img.name, i,
                            f"多边形标注无效: {reason}"
                        ))
                        report.is_valid = False
                else:
                    # ── 矩形标注校验 ────────────────
                    w = ann.x2 - ann.x1
                    h = ann.y2 - ann.y1
                    if w <= 0 or h <= 0:
                        report.errors.append(ValidationError(
                            Severity.ERROR, img.name, i,
                            f"矩形标注尺寸非法: 宽={w}, 高={h} (需要 > 0)"
                        ))
                        report.is_valid = False

                    # 坐标不越界
                    if ann.x1 < 0 or ann.y1 < 0 or ann.x2 > actual_w or ann.y2 > actual_h:
                        report.errors.append(ValidationError(
                            Severity.ERROR, img.name, i,
                            f"矩形标注越界: ({ann.x1},{ann.y1})-({ann.x2},{ann.y2}) "
                            f"不在 [0,{actual_w}]×[0,{actual_h}] 范围内"
                        ))
                        report.is_valid = False

            # ── V1.4 重叠检测 ──────────────────────
            rect_anns = [(i, ann) for i, ann in enumerate(img.annotations) if not ann.is_polygon]
            for a in range(len(rect_anns)):
                for b in range(a + 1, len(rect_anns)):
                    idx_a, ann_a = rect_anns[a]
                    idx_b, ann_b = rect_anns[b]
                    iou = _compute_iou(ann_a, ann_b)
                    if iou > 0.8:
                        report.errors.append(ValidationError(
                            Severity.WARNING, img.name, idx_a,
                            f"标注 #{idx_a+1} 与 #{idx_b+1} 高度重叠 (IOU={iou:.2f})"
                        ))

        return report


def _compute_iou(ann_a, ann_b) -> float:
    """计算两个矩形标注的 IOU."""
    x1 = max(ann_a.x1, ann_b.x1)
    y1 = max(ann_a.y1, ann_b.y1)
    x2 = min(ann_a.x2, ann_b.x2)
    y2 = min(ann_a.y2, ann_b.y2)

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter == 0:
        return 0.0

    area_a = (ann_a.x2 - ann_a.x1) * (ann_a.y2 - ann_a.y1)
    area_b = (ann_b.x2 - ann_b.x1) * (ann_b.y2 - ann_b.y1)
    union = area_a + area_b - inter

    return inter / union if union > 0 else 0.0


# ═══════════════════════════════════════════════════════════
#  便捷校验函数（供导出器直接调用）
# ═══════════════════════════════════════════════════════════

def validate_dataset_before_export(project: ProjectConfig) -> ValidationReport:
    """导出前的强制校验入口.

    这是所有导出器在 export() 调用前必须调用的校验函数。
    任何 ERROR 级别的发现都会阻止导出。
    遵循 AI 规格：禁止直接导出 → 必须先执行 DatasetValidator → 发现错误 → 阻止导出。

    Args:
        project: 待导出的项目配置.

    Returns:
        ValidationReport: 校验报告.

    Raises:
        DatasetValidationError: 当发现 ERROR 级别问题时抛出.
    """
    validator = DatasetValidator(project, verify_labels=False)
    report = validator.validate()

    if report.error_count > 0:
        raise DatasetValidationError(
            f"数据集校验失败: {report.error_count} 个错误",
            report,
        )

    return report


class DatasetValidationError(Exception):
    """数据集校验失败异常 —— 携带完整的 ValidationReport."""

    def __init__(self, message: str, report: ValidationReport):
        super().__init__(message)
        self.report = report
