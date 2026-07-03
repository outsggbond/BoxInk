"""AI 扩展层强类型数据契约 —— 跨模块数据传输的不可变容器.

定义 AI 管线各阶段之间流转的标准化数据结构。所有 dataclass 使用 frozen=True
确保数据不可变性，避免并发修改风险。严禁使用不带键值约束的散装 dict 或 tuple
序列进行跨层数据流转。

数据类型：
    Point2D(x, y)
        绝对像素坐标点契约。提供 to_dict/from_dict/to_tuple/from_tuple 序列化
        方法，与 JSON 和 OpenCV 无缝互转。

    PolygonResult(points, label, confidence, source)
        不规则形状提取的唯一确定性实体。包含:
        - points: 沿物体边缘依序排列的闭合多边形顶点集 (List[Point2D])
        - label: 方案 A 无分类能力，固定为 ""（等待用户手动建标）
        - confidence: 经典算法无 Softmax 概率，固定 1.0
        - source: 标注来源追溯标识（"ai_grabcut" / "ai_grabcut_fallback_convexhull"）
        提供 to_numpy_contour() 转为 OpenCV contour 格式。

    TilingConfig(window_size, overlap_ratio, min_area_threshold)
        高分辨率切片引擎配置。自动计算 stride = window_size × (1 - overlap_ratio)。

    LetterboxResult(image, scale, pad_x, pad_y, transform_matrix)
        Letterbox 缩放操作的完整结果，含 2×3 仿射变换矩阵用于同步坐标变换。

    YoloModelConfig
        YOLO ONNX 模型推理配置，含 output_format 字段用于显式指定输出格式
        ("auto" / "v5v8" / "v11")。
"""

from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class Point2D:
    """完美映射绝对像素坐标系的双轴整型坐标点契约.

    Attributes:
        x: 绝对像素 X 坐标（从左到右递增）.
        y: 绝对像素 Y 坐标（从上到下递增）.
    """

    x: int
    y: int

    def to_dict(self) -> dict:
        """序列化为普通字典.

        Returns:
            dict: 包含 x, y 键的字典.
        """
        return {"x": self.x, "y": self.y}

    @classmethod
    def from_dict(cls, d: dict) -> "Point2D":
        """从字典反序列化为 Point2D 实例.

        Args:
            d: 包含 x, y 键的字典.

        Returns:
            Point2D: 强类型坐标点实例.
        """
        return cls(x=int(d["x"]), y=int(d["y"]))

    @classmethod
    def from_tuple(cls, t: tuple) -> "Point2D":
        """从 (x, y) 元组创建 Point2D 实例.

        Args:
            t: (x, y) 元组.

        Returns:
            Point2D: 强类型坐标点实例.
        """
        return cls(x=int(t[0]), y=int(t[1]))

    def to_tuple(self) -> tuple:
        """转换为 (x, y) 元组.

        Returns:
            tuple: (x, y) 整数元组.
        """
        return (self.x, self.y)


@dataclass(frozen=True)
class PolygonResult:
    """不规则形状提取流向逻辑层投递的唯一确定性实体.

    Attributes:
        points: 沿物体边缘依序排列的闭合多边形顶点集.
        label: 方案 A 无分类能力，此字段固定返回空字符串 ""，等待用户手动建标.
        confidence: 经典算法无 Softmax 概率，固定置信度返回 1.0.
        source: 标注来源强类型追溯标识.
    """

    points: List[Point2D]
    label: str = ""
    confidence: float = 1.0
    source: str = "ai_grabcut"

    @property
    def vertex_count(self) -> int:
        """多边形顶点数量.

        Returns:
            int: 顶点数.
        """
        return len(self.points)

    @property
    def is_valid(self) -> bool:
        """检查多边形是否有效（至少 3 个顶点才能形成闭合面）.

        Returns:
            bool: 顶点数 >= 3 返回 True.
        """
        return len(self.points) >= 3

    def to_dict(self) -> dict:
        """序列化为普通字典.

        Returns:
            dict: 包含 points, label, confidence, source 的字典.
        """
        return {
            "points": [p.to_dict() for p in self.points],
            "label": self.label,
            "confidence": self.confidence,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PolygonResult":
        """从字典反序列化为 PolygonResult 实例.

        Args:
            d: 包含 points, label, confidence, source 键的字典.

        Returns:
            PolygonResult: 强类型多边形结果实例.
        """
        points = [Point2D.from_dict(p) for p in d.get("points", [])]
        return cls(
            points=points,
            label=d.get("label", ""),
            confidence=d.get("confidence", 1.0),
            source=d.get("source", "ai_grabcut"),
        )

    def to_point_list(self) -> List[tuple]:
        """将顶点列表转换为 (x, y) 元组列表，便于 OpenCV 操作.

        Returns:
            List[tuple]: [(x1, y1), (x2, y2), ...] 格式的顶点列表.
        """
        return [p.to_tuple() for p in self.points]

    def to_numpy_contour(self):
        """将顶点转换为 OpenCV contour 格式的 numpy 数组.

        Returns:
            numpy.ndarray: shape (N, 1, 2), dtype int32 的轮廓数组.
        """
        import numpy as np
        pts = np.array(self.to_point_list(), dtype=np.int32)
        return pts.reshape(-1, 1, 2)


@dataclass(frozen=True)
class TilingConfig:
    """高分辨率切片引擎的配置参数.

    Attributes:
        window_size: 滑动窗口尺寸（像素），默认 640.
        overlap_ratio: 重叠比例，默认 0.2（20%）.
        min_area_threshold: 最小保留面积阈值（像素²），低于此值的裁剪后标注将被丢弃.
    """

    window_size: int = 640
    overlap_ratio: float = 0.2
    min_area_threshold: float = 64.0

    @property
    def stride(self) -> int:
        """计算滑动步长.

        stride = window_size × (1 - overlap_ratio)

        Returns:
            int: 步长像素值.
        """
        return int(self.window_size * (1.0 - self.overlap_ratio))


@dataclass(frozen=True)
class LetterboxResult:
    """Letterbox 缩放操作的完整结果.

    Attributes:
        image: 缩放并填充后的图像 (numpy.ndarray).
        scale: 实际使用的缩放比例.
        pad_x: 左侧 padding 像素数.
        pad_y: 顶部 padding 像素数.
        transform_matrix: 2×3 仿射变换矩阵（用于同步坐标变换）.
    """

    image: "numpy.ndarray"  # noqa: F821
    scale: float
    pad_x: int
    pad_y: int
    transform_matrix: "numpy.ndarray"  # noqa: F821


@dataclass(frozen=True)
class YoloModelConfig:
    """YOLO ONNX 模型推理配置 (V1.3).

    Attributes:
        model_path: ONNX 模型文件绝对路径.
        input_size: 模型输入尺寸（宽高相等），默认 640.
        conf_threshold: 置信度阈值，低于此值的检测框被过滤.
        iou_threshold: NMS IoU 阈值.
        class_names: 类别名元组（frozen dataclass 要求使用 tuple）.
    """

    model_path: str = ""
    input_size: int = 640
    conf_threshold: float = 0.25
    iou_threshold: float = 0.45
    class_names: tuple = ()
    output_format: str = "auto"  # "auto" | "v5v8" | "v11"
