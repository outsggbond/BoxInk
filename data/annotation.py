"""Annotation dataclass —— 矢量标注框模型，支持矩形与闭合多边形双模式.

本模块定义项目中每张图片上的单个标注单元。核心设计决策：

**统一坐标系统**：所有坐标基于原图绝对像素坐标系 (image pixel coordinates)，不涉及
任何屏幕缩放或视图变换。最终保存时保证 x1 <= x2 且 y1 <= y2。

**双模式标注 (V1.2)**：
  - 矩形模式 (annotation_type="rect")：当 polygon_points 为 None 时退化为标准矩形标注框。
    x1/y1/x2/y2 直接表示矩形边界。
  - 多边形模式 (annotation_type="polygon")：当 polygon_points 非空且顶点数 >= 3 时启用。
    x1/y1/x2/y2 自动计算为多边形的外接矩形 (bounding box)，通过
    update_bounding_box_from_polygon() 与顶点同步。

**数据隔离原则**：模块内禁止引入任何 PySide6 UI 组件（如 QColor, QPoint），所有字段
使用 Python 原生类型，确保 JSON 可序列化且与 UI 层解耦。

**定义的类**：
  Annotation —— 单个标注框，包含以下能力：
    - 序列化/反序列化：to_dict() / from_dict() 支持 JSON 往返，向前兼容 V1.1 矩形数据
    - 几何属性：width, height, center_x, center_y, area（只读计算属性）
    - 数据校验：is_valid() 验证矩形宽高 > 0 或多边形顶点数 >= 3
    - 坐标修正：normalize() 确保 x1<=x2, y1<=y2；clamp() 裁剪到图片边界内
    - 多边形工具：get_polygon_point_list() 返回 (x,y) 元组列表；
      get_polygon_numpy_contour() 返回 OpenCV contour 格式；
      create_polygon_annotation() 工厂方法从顶点列表创建多边形标注

**数据流**：
  - 依赖：无外部模块依赖（numpy 仅在 get_polygon_numpy_contour() 中延迟导入）
  - 被依赖：ImageItem 持有 List[Annotation]；ProjectConfig 通过 ImageItem 间接引用；
    dataset_compiler 遍历 annotations 导出训练数据
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Annotation:
    """单个标注框（矩形或闭合多边形）.

    坐标必须基于原图的绝对像素坐标系. 最终保存时必须保证 x1 < x2 且 y1 < y2.
    禁止引入任何 PySide6 UI 组件（如 QColor, QPoint）.

    V1.2 向前兼容扩展：
        - 当 polygon_points 为 None 时，退化为标准矩形标注框（V1.1 行为）.
        - 当 polygon_points 不为 None 时，表示不规则闭合多边形标注（V1.2 新增功能）.
          x1/y1/x2/y2 在多边形模式下自动计算为多边形的外接矩形（bounding box）.

    Attributes:
        x1: 矩形框左上角 X 坐标（基于原图绝对像素坐标）.
        y1: 矩形框左上角 Y 坐标（基于原图绝对像素坐标）.
        x2: 矩形框右下角 X 坐标（基于原图绝对像素坐标）.
        y2: 矩形框右下角 Y 坐标（基于原图绝对像素坐标）.
        label: 关联的标签名称（必须存在于项目的 tag_library 中）.
        polygon_points: 可选的多边形顶点序列（V1.2 新增）.
        annotation_type: 标注类型标识 "rect" 或 "polygon"（V1.2 新增）.
    """

    x1: int
    y1: int
    x2: int
    y2: int
    label: str
    polygon_points: Optional[List[dict]] = field(default=None, repr=False)
    annotation_type: str = field(default="rect")

    def __post_init__(self):
        """确保坐标为 int 类型，防止浮点数混入."""
        self.x1 = int(self.x1)
        self.y1 = int(self.y1)
        self.x2 = int(self.x2)
        self.y2 = int(self.y2)

    def to_dict(self) -> dict:
        """将 Annotation 序列化为普通字典.

        V1.2 扩展：若包含 polygon_points 则一并序列化.

        Returns:
            dict: 包含 label, x1, y1, x2, y2 及可选 polygon_points 的字典.
        """
        result = {
            "label": self.label,
            "x1": self.x1,
            "y1": self.y1,
            "x2": self.x2,
            "y2": self.y2,
        }
        if self.polygon_points:
            result["polygon_points"] = self.polygon_points
            result["annotation_type"] = self.annotation_type
        return result

    @classmethod
    def from_dict(cls, d: dict) -> "Annotation":
        """从字典反序列化为 Annotation 实例.

        V1.2 向前兼容：自动识别 polygon_points 字段.

        Args:
            d: 包含 x1, y1, x2, y2, label 键的字典，可选 polygon_points.

        Returns:
            Annotation: 强类型标注框实例.
        """
        polygon_points = d.get("polygon_points", None)
        annotation_type = d.get("annotation_type", "rect")
        return cls(
            x1=d["x1"],
            y1=d["y1"],
            x2=d["x2"],
            y2=d["y2"],
            label=d["label"],
            polygon_points=polygon_points,
            annotation_type=annotation_type,
        )

    @property
    def width(self) -> int:
        """计算标注框宽度.

        Returns:
            int: x2 - x1 的值.
        """
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        """计算标注框高度.

        Returns:
            int: y2 - y1 的值.
        """
        return self.y2 - self.y1

    @property
    def center_x(self) -> float:
        """计算标注框中心点 X 坐标.

        Returns:
            float: (x1 + x2) / 2 的值.
        """
        return (self.x1 + self.x2) / 2.0

    @property
    def center_y(self) -> float:
        """计算标注框中心点 Y 坐标.

        Returns:
            float: (y1 + y2) / 2 的值.
        """
        return (self.y1 + self.y2) / 2.0

    @property
    def area(self) -> int:
        """计算标注框面积（像素平方）.

        Returns:
            int: 宽 × 高的面积，若坐标非法则返回 0.
        """
        w = self.width
        h = self.height
        return w * h if w > 0 and h > 0 else 0

    def normalize(self) -> None:
        """确保 x1 <= x2 且 y1 <= y2.

        若用户倒着拉框或缩放变形导致坐标颠倒，此方法自动将其规范化.
        修正后保证后续几何计算和导出逻辑的正确性.
        """
        if self.x1 > self.x2:
            self.x1, self.x2 = self.x2, self.x1
        if self.y1 > self.y2:
            self.y1, self.y2 = self.y2, self.y1

    def is_valid(self) -> bool:
        """校验标注框是否为有效矩形或有效多边形.

        - 矩形模式：宽和高均大于 0 时返回 True.
        - 多边形模式：顶点数 >= 3 时返回 True.

        Returns:
            bool: 有效返回 True，否则返回 False.
        """
        if self.is_polygon:
            return self.polygon_vertex_count >= 3
        return self.width > 0 and self.height > 0

    def clamp(self, img_width: int, img_height: int) -> None:
        """将坐标裁剪到图片边界内.

        使用第三章中规定的边界限定公式：
        x_bounded = max(0, min(int(x), W_img))
        y_bounded = max(0, min(int(y), H_img))

        Args:
            img_width: 原图宽度（像素）.
            img_height: 原图高度（像素）.
        """
        self.x1 = max(0, min(self.x1, img_width - 1))
        self.y1 = max(0, min(self.y1, img_height - 1))
        self.x2 = max(0, min(self.x2, img_width - 1))
        self.y2 = max(0, min(self.y2, img_height - 1))

    # ── V1.2 多边形属性 ────────────────────────────────

    @property
    def is_polygon(self) -> bool:
        """判断是否为多边形标注.

        直接检查 polygon_points 字段，不依赖 annotation_type 字符串标记，
        避免两者不同步导致的类型误判。

        Returns:
            bool: 若 polygon_points 非空且包含至少 3 个顶点则返回 True.
        """
        return (
            self.polygon_points is not None
            and len(self.polygon_points) >= 3
        )

    @property
    def polygon_vertex_count(self) -> int:
        """多边形顶点数量.

        Returns:
            int: 顶点数；非多边形标注返回 0.
        """
        if self.polygon_points is None:
            return 0
        return len(self.polygon_points)

    def get_polygon_point_list(self) -> List[tuple]:
        """将多边形顶点转换为 (x, y) 元组列表.

        Returns:
            List[tuple]: [(x1, y1), (x2, y2), ...] 格式的顶点列表.
        """
        if self.polygon_points is None:
            return []
        return [(p["x"], p["y"]) for p in self.polygon_points]

    def get_polygon_numpy_contour(self):
        """将多边形顶点转换为 OpenCV contour 格式的 numpy 数组.

        Returns:
            numpy.ndarray: shape (N, 1, 2), dtype int32；非多边形返回 None.
        """
        if not self.is_polygon:
            return None
        import numpy as np
        pts = np.array(self.get_polygon_point_list(), dtype=np.int32)
        return pts.reshape(-1, 1, 2)

    def update_bounding_box_from_polygon(self) -> None:
        """根据多边形顶点自动重新计算外接矩形 (x1, y1, x2, y2).

        用于多边形标注修改后保持 bbox 与顶点同步.
        """
        if self.polygon_points is None or len(self.polygon_points) == 0:
            return
        xs = [p["x"] for p in self.polygon_points]
        ys = [p["y"] for p in self.polygon_points]
        self.x1 = min(xs)
        self.y1 = min(ys)
        self.x2 = max(xs)
        self.y2 = max(ys)

    @staticmethod
    def create_polygon_annotation(
        polygon_points: List[dict], label: str = ""
    ) -> "Annotation":
        """工厂方法：从多边形顶点列表创建多边形标注实例.

        自动计算外接矩形作为 x1/y1/x2/y2.

        Args:
            polygon_points: 顶点字典列表 [{"x": int, "y": int}, ...].
            label: 标签名称.

        Returns:
            Annotation: 新创建的多边形标注实例.
        """
        if len(polygon_points) < 3:
            raise ValueError("多边形标注至少需要 3 个顶点")

        xs = [p["x"] for p in polygon_points]
        ys = [p["y"] for p in polygon_points]
        return Annotation(
            x1=min(xs),
            y1=min(ys),
            x2=max(xs),
            y2=max(ys),
            label=label,
            polygon_points=polygon_points,
            annotation_type="polygon",
        )
