"""TagDefinition dataclass —— 标签定义模型，标注分类系统的基本单元.

本模块定义标签库中的单个标签定义。每个标签通过唯一的文本名称标识一个语义类别，
并携带渲染颜色和可选的快捷键绑定，用于标注工作流中的快速分类切换。

**定义的类**：
  TagDefinition —— 标签定义，包含：
    - name: 标签文本标识（语义主键，如 "car", "person", "background"）。
      Annotation.label 通过此名称引用标签
    - color: 渲染用十六进制颜色码，格式 "#RRGGBB"，默认纯红 "#FF0000"。
      存储为字符串以确保 JSON 可序列化，UI 层使用时自行转换为 QColor
    - shortcut: 绑定的激活快捷键标识（如 "1", "2", "a"），空字符串表示未绑定。
      由 UI 层键盘事件处理程序解释
    - 序列化/反序列化：to_dict() / from_dict() 支持 JSON 往返

**数据流**：
  - 依赖：无外部模块依赖
  - 被依赖：data.project.ProjectConfig.tag_library (List[TagDefinition])；
    Annotation.label 引用标签名，UI 组件通过 tag_library 查找对应颜色和快捷键
  - 设计约束：与 Annotation 相同，禁止引入 PySide6 UI 组件；颜色以字符串形式存储
"""

from dataclasses import dataclass


@dataclass
class TagDefinition:
    """标签定义模型.

    作为标签库中的基本单元，每个标签具有唯一名称、渲染颜色和可选的快捷键绑定.
    颜色以 "#RRGGBB" 十六进制字符串形式存储，确保 JSON 可序列化.

    Attributes:
        name: 标签文本标识（主键，如 "car"）.
        color: 渲染用十六进制颜色码，默认纯红 "#FF0000".
        shortcut: 绑定的激活快捷键（如 "1", "2"），空字符串表示未绑定.
    """

    name: str
    color: str = "#FF0000"
    shortcut: str = ""

    def to_dict(self) -> dict:
        """将 TagDefinition 序列化为普通字典.

        Returns:
            dict: 包含 name, color, shortcut 键的字典.
        """
        return {
            "name": self.name,
            "color": self.color,
            "shortcut": self.shortcut,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "TagDefinition":
        """从字典反序列化为 TagDefinition 实例.

        Args:
            d: 包含 name, color, shortcut 键的字典.

        Returns:
            TagDefinition: 强类型标签定义实例.
        """
        return cls(
            name=d.get("name", ""),
            color=d.get("color", "#FF0000"),
            shortcut=d.get("shortcut", ""),
        )
