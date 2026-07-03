"""ProjectConfig dataclass —— 项目根配置模型，内存中唯一可信数据源 (Single Source of Truth).

本模块定义 BoxInk 项目的顶层数据结构，持有项目所有元数据、标签库和图片数据集的
完整内存表示。作为 SSOT，所有 UI 组件和导出器均通过该对象读取/写入项目状态，
避免数据分叉和不一致。

**定义的类**：
  ProjectConfig —— 项目根配置，包含：
    - 项目标识：project_name (名称), project_dir (绝对根路径), created_time (创建时间)
    - 标签库：tag_library (List[TagDefinition])，全局标签定义集合，Annotation.label
      必须引用此库中存在的标签名
    - 图像数据集：image_list (List[ImageItem])，所有图片及其标注的完整集合
    - 序列化/反序列化：to_dict() / from_dict() 支持完整的嵌套对象 JSON 往返，
      递归序列化 TagDefinition 和 ImageItem（含其所属 Annotation）

**数据流**：
  - 依赖：data.tag.TagDefinition（tag_library 元素）、data.image.ImageItem（image_list 元素）
  - 间接依赖：data.annotation.Annotation（通过 ImageItem.annotations）
  - 被依赖：主窗口通过 ProjectController 持有 ProjectConfig 实例；
    dataset_compiler 通过 ProjectConfig 读取图片和标注进行导出；
    所有 UI 面板通过 ProjectController 间接读写项目数据
  - 设计约束：禁止引入 PySide6 UI 组件，字段均为 Python 原生类型以保证 JSON 序列化和
    跨平台兼容

**不变量**：
  - tag_library 中 TagDefinition.name 对外表现为 Annotation.label 的有效值集合
  - project_dir 是绝对路径，其他路径字段相对于该项目根目录
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import List

from data.tag import TagDefinition
from data.image import ImageItem


@dataclass
class ProjectConfig:
    """项目根配置模型.

    作为内存中唯一可信数据源 (Single Source of Truth)，持有项目的所有元数据、
    标签库和图片数据集. 所有字段使用 Python 原生类型，禁止引入 PySide6 UI 组件.

    Attributes:
        project_name: 项目名称.
        project_dir: 项目在硬盘上的绝对根路径.
        created_time: 项目创建时间字符串（格式 "%Y-%m-%d %H:%M:%S"）.
        tag_library: 本项目的全局标签库列表.
        image_list: 本项目的所有图片及标注数据集.
    """

    project_name: str
    project_dir: str
    created_time: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    tag_library: List[TagDefinition] = field(default_factory=list)
    image_list: List[ImageItem] = field(default_factory=list)

    def to_dict(self) -> dict:
        """将 ProjectConfig 及其嵌套对象序列化为字典.

        Returns:
            dict: 完整的项目配置字典，包含所有嵌套结构.
        """
        return {
            "project_name": self.project_name,
            "project_dir": self.project_dir,
            "created_time": self.created_time,
            "tag_library": [tag.to_dict() for tag in self.tag_library],
            "image_list": [img.to_dict() for img in self.image_list],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ProjectConfig":
        """从字典反序列化为完整的 ProjectConfig 嵌套对象.

        Args:
            d: 包含项目配置的字典.

        Returns:
            ProjectConfig: 强类型项目配置实例，所有子对象保持其 dataclass 类型.
        """
        config = cls(
            project_name=d.get("project_name", ""),
            project_dir=d.get("project_dir", ""),
            created_time=d.get("created_time", ""),
            tag_library=[TagDefinition.from_dict(t) for t in d.get("tag_library", [])],
            image_list=[ImageItem.from_dict(img) for img in d.get("image_list", [])],
        )
        return config
