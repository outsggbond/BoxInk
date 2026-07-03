"""TagManager: label library CRUD, color/shortcut binding, and autocomplete.

This module provides the single point of authority for the global tag library
stored in ProjectConfig.tag_library.  It is a thin, UI-free wrapper around a list
of TagDefinition objects, offering case-insensitive lookup, color management,
shortcut assignment (keys 1-9 for quick-label workflow), and prefix-based
autocomplete suggestions.

Key class:
    TagManager
        - add_tag / remove_tag / rename_tag — CRUD with case-insensitive dedup.
        - get_tag / get_all_tags / get_all_tag_names / has_tag — read access.
        - set_tag_color / get_tag_color — per-tag hex color for canvas rendering.
        - bind_shortcut / unbind_shortcut / find_by_shortcut — maps "1".."9"
          strings to tags; enforces uniqueness (old binding is released first).
        - get_completions(prefix) — returns tag names starting with prefix,
          catering to a QCompleter in the annotation label editor.

Data flow:
    - Depends on: data.tag (TagDefinition model).
    - Depended on by: ProjectManager (which owns a TagManager instance and
      delegates label-registration calls to it); annotation widgets (for color
      lookup and autocomplete); the shortcut handler in the main window (calls
      find_by_shortcut to activate a label on key press).

Design decisions / invariants:
    - Tag name is the primary key; comparisons are always case-insensitive.
    - Color defaults to "#FF0000" (red) when a tag is not found, providing a
      visible fallback rather than crashing or rendering invisibly.
    - Shortcut binding enforces exclusivity: binding "1" to a new tag silently
      unbinds it from the previous owner.
    - The tag library is stored as a plain Python list (not a dict) to preserve
      insertion order for UI display and to match the JSON serialization format.
"""

from typing import List, Optional
from data.tag import TagDefinition


class TagManager:
    """全局标签库管理器.

    负责标签的增删改查、颜色映射、快捷键绑定及自动补全数据分发.
    所有操作直接作用于 ProjectConfig.tag_library，不依赖 UI 组件.

    Attributes:
        _tag_library: 项目标签库列表的引用.
    """

    def __init__(self, tag_library: List[TagDefinition]):
        """初始化标签管理器.

        Args:
            tag_library: 指向 ProjectConfig.tag_library 的列表引用.
        """
        self._tag_library = tag_library

    # ── 标签 CRUD ──────────────────────────────────────

    def add_tag(self, name: str, color: str = "#FF0000", shortcut: str = "") -> Optional[TagDefinition]:
        """向标签库添加新标签.

        若标签名已存在则拒绝添加并返回 None.

        Args:
            name: 标签名称（主键，大小写不敏感去重）.
            color: 渲染用十六进制颜色码，默认 "#FF0000".
            shortcut: 绑定的快捷键，默认空.

        Returns:
            Optional[TagDefinition]: 新添加的标签实例；若已存在则返回 None.
        """
        name_lower = name.strip().lower()
        if not name_lower:
            return None

        for tag in self._tag_library:
            if tag.name.lower() == name_lower:
                return None

        tag = TagDefinition(name=name.strip(), color=color, shortcut=shortcut)
        self._tag_library.append(tag)
        return tag

    def remove_tag(self, name: str) -> bool:
        """从标签库中删除指定标签.

        Args:
            name: 要删除的标签名称.

        Returns:
            bool: 删除成功返回 True；标签不存在返回 False.
        """
        name_lower = name.strip().lower()
        for i, tag in enumerate(self._tag_library):
            if tag.name.lower() == name_lower:
                del self._tag_library[i]
                return True
        return False

    def rename_tag(self, old_name: str, new_name: str) -> bool:
        """重命名标签.

        Args:
            old_name: 原标签名称.
            new_name: 新标签名称.

        Returns:
            bool: 重命名成功返回 True；原标签不存在或新名称已被占用返回 False.
        """
        old_lower = old_name.strip().lower()
        new_lower = new_name.strip().lower()

        if not new_lower:
            return False

        # 检查新名称是否已被占用
        for tag in self._tag_library:
            if tag.name.lower() == new_lower and tag.name.lower() != old_lower:
                return False

        for tag in self._tag_library:
            if tag.name.lower() == old_lower:
                tag.name = new_name.strip()
                return True
        return False

    def get_tag(self, name: str) -> Optional[TagDefinition]:
        """按名称查找标签.

        Args:
            name: 标签名称.

        Returns:
            Optional[TagDefinition]: 标签实例；不存在返回 None.
        """
        name_lower = name.strip().lower()
        for tag in self._tag_library:
            if tag.name.lower() == name_lower:
                return tag
        return None

    def get_all_tags(self) -> List[TagDefinition]:
        """获取所有标签的列表.

        Returns:
            List[TagDefinition]: 标签库中所有标签的副本列表.
        """
        return list(self._tag_library)

    def get_all_tag_names(self) -> List[str]:
        """获取所有标签名称列表（用于 QCompleter 数据绑定）.

        Returns:
            List[str]: 所有标签的名称列表.
        """
        return [tag.name for tag in self._tag_library]

    def has_tag(self, name: str) -> bool:
        """检查标签是否存在.

        Args:
            name: 标签名称.

        Returns:
            bool: 存在返回 True.
        """
        return self.get_tag(name) is not None

    # ── 颜色管理 ────────────────────────────────────────

    def set_tag_color(self, name: str, color: str) -> bool:
        """设置标签的渲染颜色.

        Args:
            name: 标签名称.
            color: 十六进制颜色码（如 "#00FF00"）.

        Returns:
            bool: 设置成功返回 True.
        """
        tag = self.get_tag(name)
        if tag is None:
            return False
        tag.color = color
        return True

    def get_tag_color(self, name: str) -> str:
        """获取标签的渲染颜色.

        Args:
            name: 标签名称.

        Returns:
            str: 十六进制颜色码，若标签不存在则返回默认红色.
        """
        tag = self.get_tag(name)
        return tag.color if tag else "#FF0000"

    # ── 快捷键管理 ──────────────────────────────────────

    def bind_shortcut(self, name: str, shortcut: str) -> bool:
        """为标签绑定激活快捷键.

        若快捷键已被其他标签占用，则先解除旧绑定再绑定新标签.
        快捷键 1~9 用于高频标注的核心交互优化.

        Args:
            name: 标签名称.
            shortcut: 快捷键字符串（如 "1", "2"）.

        Returns:
            bool: 绑定成功返回 True.
        """
        tag = self.get_tag(name)
        if tag is None:
            return False

        # 解除旧绑定
        if shortcut:
            for t in self._tag_library:
                if t.shortcut == shortcut:
                    t.shortcut = ""

        tag.shortcut = shortcut
        return True

    def find_by_shortcut(self, shortcut: str) -> Optional[TagDefinition]:
        """通过快捷键查找标签.

        用于画布中按下 1~9 数字键时快速定位对应标签.

        Args:
            shortcut: 快捷键字符串（如 "1"）.

        Returns:
            Optional[TagDefinition]: 绑定该快捷键的标签；未找到返回 None.
        """
        if not shortcut:
            return None
        for tag in self._tag_library:
            if tag.shortcut == shortcut:
                return tag
        return None

    def unbind_shortcut(self, name: str) -> bool:
        """解除标签的快捷键绑定.

        Args:
            name: 标签名称.

        Returns:
            bool: 解除成功返回 True.
        """
        tag = self.get_tag(name)
        if tag is None:
            return False
        tag.shortcut = ""
        return True

    # ── 自动补全 ────────────────────────────────────────

    def get_completions(self, prefix: str) -> List[str]:
        """根据输入前缀获取自动补全建议列表（模糊匹配）.

        支持前缀匹配和包含匹配，输入 "og" 能匹配 "dog"。

        Args:
            prefix: 用户输入的前缀文本.

        Returns:
            List[str]: 匹配的标签名称列表（大小写不敏感）.
        """
        if not prefix:
            return self.get_all_tag_names()

        prefix_lower = prefix.strip().lower()
        # 优先前缀匹配，然后包含匹配
        starts = [tag.name for tag in self._tag_library if tag.name.lower().startswith(prefix_lower)]
        contains = [tag.name for tag in self._tag_library if prefix_lower in tag.name.lower() and tag.name not in starts]
        return starts + contains

    # ── 统计 ──────────────────────────────────────────

    @property
    def tag_count(self) -> int:
        """当前标签库中的标签总数.

        Returns:
            int: 标签数量.
        """
        return len(self._tag_library)
