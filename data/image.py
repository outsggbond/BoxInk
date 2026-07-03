"""ImageItem dataclass —— 图像元数据模型，单张图片的数据载体.

本模块定义项目中每张图片的完整元数据及关联的标注集合，是连接文件系统图片
与 Annotation 标注数据的中间层。

**定义的类**：
  ImageItem —— 单张图片的元数据与标注集合，包含：
    - 身份标识：id (MD5 哈希), name (文件名), local_path (项目内相对路径)
    - 图像尺寸：width / height (仅在已知时序列化，保持向前兼容)
    - 标注集合：annotations (List[Annotation])，该图上的所有标注框
    - 语义描述：description (全局多模态自然语言描述语料)
    - 序列化/反序列化：to_dict() / from_dict() 支持嵌套 Annotation 的完整 JSON 往返

**数据流**：
  - 依赖：data.annotation.Annotation（annotations 列表的元素类型）
  - 被依赖：data.project.ProjectConfig.image_list (List[ImageItem])；
    dataset_compiler 遍历 image_list 导出每张图片的标注数据
  - 设计约束：所有字段为 Python 原生类型，确保 JSON 可序列化，不与 UI 层耦合
"""

from dataclasses import dataclass, field
from typing import List

from data.annotation import Annotation


@dataclass
class ImageItem:
    """单张图片的元数据与标注集合.

    作为项目中每张图片的数据载体，持有其文件路径、唯一标识、标注框列表和
    全局自然语言描述语料. 所有字段为 Python 原生类型，确保 JSON 可序列化.

    Attributes:
        id: 图像唯一标识（图像内容的 MD5 十六进制哈希字符串）.
        name: 文件名（如 img_001.jpg）.
        local_path: 项目 images/ 目录下的相对路径.
        annotations: 包含的矢量标注框列表.
        description: 该图片的全局多模态自然语言描述语料.
    """

    id: str
    name: str
    local_path: str
    width: int = 0
    height: int = 0
    annotations: List[Annotation] = field(default_factory=list)
    description: str = ""
    status: str = ""  # V1.4: "" / "reviewed" / "fix" / "skipped"

    def to_dict(self) -> dict:
        """将 ImageItem 及其嵌套 Annotation 序列化为字典.

        Returns:
            dict: 包含所有图片元数据和标注列表的字典.
        """
        result = {
            "id": self.id,
            "name": self.name,
            "local_path": self.local_path,
            "annotations": [a.to_dict() for a in self.annotations],
            "description": self.description,
        }
        # 仅当尺寸已知时序列化，保持向前兼容
        if self.width > 0 and self.height > 0:
            result["width"] = self.width
            result["height"] = self.height
        if self.status:
            result["status"] = self.status
        return result

    @classmethod
    def from_dict(cls, d: dict) -> "ImageItem":
        """从字典反序列化为强类型 ImageItem 实例.

        Args:
            d: 包含图片元数据的字典.

        Returns:
            ImageItem: 强类型图片元数据实例，嵌套的 Annotation 同样保持类型.
        """
        return cls(
            id=d.get("id", ""),
            name=d.get("name", ""),
            local_path=d.get("local_path", ""),
            width=d.get("width", 0),
            height=d.get("height", 0),
            annotations=[Annotation.from_dict(a) for a in d.get("annotations", [])],
            description=d.get("description", ""),
            status=d.get("status", ""),
        )
