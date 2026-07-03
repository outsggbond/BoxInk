"""示例插件 —— 在状态栏显示当前图片的标注数量.

本插件演示如何使用 BoxInk 插件系统：
    - 继承 PluginBase
    - 注册钩子
    - 响应事件
    - 扩展 UI

**功能**：
    - 图片加载时在状态栏显示标注数量
    - 标注变化时实时更新显示
    - 添加菜单项"统计标注"

**使用**：
    1. 将本文件放入 plugins/ 目录
    2. 重启 BoxInk
    3. 在 设置 > 插件管理 中查看插件状态
"""

from core.plugin_base import PluginBase
from core.plugin_hooks import PluginHooks


class ExamplePlugin(PluginBase):
    """示例插件：在状态栏显示当前图片的标注数量.

    演示插件系统的核心功能：
    - 钩子注册与响应
    - UI 扩展
    - 状态管理
    """

    def __init__(self):
        """初始化示例插件."""
        super().__init__()
        self._context = None
        self._last_image_name = None

    # ── 必须实现的方法 ──────────────────────────────

    def get_name(self) -> str:
        """获取插件名称.

        Returns:
            str: 插件名称.
        """
        return "示例插件"

    def get_version(self) -> str:
        """获取插件版本号.

        Returns:
            str: 版本号.
        """
        return "1.0.0"

    def get_description(self) -> str:
        """获取插件描述.

        Returns:
            str: 插件功能描述.
        """
        return "在状态栏显示当前图片的标注数量，演示插件系统的基本用法"

    def get_author(self) -> str:
        """获取插件作者.

        Returns:
            str: 作者名称.
        """
        return "BoxInk Team"

    # ── 生命周期方法 ────────────────────────────────

    def on_load(self, app_context) -> None:
        """插件加载时调用.

        在此方法中注册钩子和添加 UI 元素。

        Args:
            app_context: 应用上下文.
        """
        super().on_load(app_context)
        self._context = app_context

        # 注册钩子
        app_context.register_hook(PluginHooks.IMAGE_LOADED, self._on_image_loaded)
        app_context.register_hook(PluginHooks.ANNOTATION_CREATED, self._on_annotation_changed)
        app_context.register_hook(PluginHooks.ANNOTATION_DELETED, self._on_annotation_changed)
        app_context.register_hook(PluginHooks.PROJECT_OPENED, self._on_project_opened)

        # 添加菜单项
        from PySide6.QtWidgets import QAction
        action = QAction("统计标注 (插件)", app_context.main_window)
        action.triggered.connect(self._show_stats)
        app_context.add_menu_action("工具", action)

        print(f"[{self.get_name()}] 插件已加载")

    def on_unload(self) -> None:
        """插件卸载时调用."""
        self._context = None
        print(f"[{self.get_name()}] 插件已卸载")

    def on_enable(self) -> None:
        """插件启用时调用."""
        super().on_enable()
        print(f"[{self.get_name()}] 插件已启用")

    def on_disable(self) -> None:
        """插件禁用时调用."""
        super().on_disable()
        print(f"[{self.get_name()}] 插件已禁用")

    # ── 钩子回调 ────────────────────────────────────

    def _on_image_loaded(self, image_data, image_path: str = "", **kwargs) -> None:
        """图片加载时更新状态栏.

        Args:
            image_data: 加载的图片数据.
            image_path: 图片文件路径.
        """
        if not self._context or not self.is_enabled:
            return

        count = len(image_data.annotations) if image_data else 0
        name = image_data.name if image_data else "未知"
        self._last_image_name = name

        # 更新状态栏
        self._context.show_status_message(
            f"[示例插件] 当前图片: {name}, 标注数: {count}",
            timeout=3000
        )

    def _on_annotation_changed(self, annotation=None, image_data=None, **kwargs) -> None:
        """标注变化时更新状态栏.

        Args:
            annotation: 标注数据.
            image_data: 所属图片数据.
        """
        if not self._context or not self.is_enabled:
            return

        img = image_data or self._context.get_current_image()
        if img:
            count = len(img.annotations)
            self._context.show_status_message(
                f"[示例插件] 标注数: {count}",
                timeout=2000
            )

    def _on_project_opened(self, project=None, **kwargs) -> None:
        """项目打开时显示欢迎信息.

        Args:
            project: 项目配置.
        """
        if not self._context or not self.is_enabled:
            return

        if project:
            total_images = len(project.image_list)
            total_annotations = sum(len(img.annotations) for img in project.image_list)
            self._context.show_status_message(
                f"[示例插件] 项目已打开: {project.project_name} "
                f"({total_images} 张图片, {total_annotations} 个标注)",
                timeout=5000
            )

    # ── 自定义方法 ──────────────────────────────────

    def _show_stats(self) -> None:
        """显示标注统计信息."""
        if not self._context:
            return

        project = self._context.get_current_project()
        if not project:
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.warning(None, "示例插件", "请先打开一个项目")
            return

        total_images = len(project.image_list)
        total_annotations = sum(len(img.annotations) for img in project.image_list)
        annotated_images = sum(1 for img in project.image_list if img.annotations)

        # 统计标签分布
        label_counts = {}
        for img in project.image_list:
            for ann in img.annotations:
                label = ann.label or "(无标签)"
                label_counts[label] = label_counts.get(label, 0) + 1

        # 构建统计信息
        stats = f"项目: {project.project_name}\n"
        stats += f"图片数: {total_images}\n"
        stats += f"已标注图片: {annotated_images}\n"
        stats += f"总标注数: {total_annotations}\n\n"
        stats += "标签分布:\n"

        for label, count in sorted(label_counts.items(), key=lambda x: -x[1]):
            stats += f"  {label}: {count}\n"

        from PySide6.QtWidgets import QMessageBox
        QMessageBox.information(None, "标注统计", stats)
