"""应用上下文 —— 提供插件访问主程序的接口.

本模块定义 AppContext 类，作为插件与主程序之间的桥梁。
插件通过 AppContext 访问项目管理器、画布、主窗口等核心组件，
而无需直接依赖内部实现。

**设计原则**：
    - 只读访问：插件通过 AppContext 读取状态，不直接修改
    - 受控写入：通过提供的方法进行受控的数据修改
    - 事件驱动：通过钩子机制响应状态变化

**使用示例**：
    class MyPlugin(PluginBase):
        def on_load(self, ctx):
            self._ctx = ctx
            # 获取项目管理器
            manager = ctx.manager
            # 添加菜单项
            ctx.add_menu_action("工具", QAction("我的功能", ctx.main_window))
            # 注册钩子
            ctx.register_hook("image_loaded", self._on_image)
"""

from typing import Callable, Optional, List, Any
from PySide6.QtGui import QAction


class AppContext:
    """应用上下文，提供插件访问主程序的接口.

    插件通过此类访问主程序的核心组件和功能。

    Attributes:
        _main_window: 主窗口实例.
        _plugin_manager: 插件管理器实例.
    """

    def __init__(self, main_window, plugin_manager):
        """初始化应用上下文.

        Args:
            main_window: BoxInkMainWindow 实例.
            plugin_manager: PluginManager 实例.
        """
        self._main_window = main_window
        self._plugin_manager = plugin_manager

    # ── 组件访问 ────────────────────────────────────

    @property
    def main_window(self):
        """获取主窗口实例.

        Returns:
            BoxInkMainWindow: 主窗口实例.
        """
        return self._main_window

    @property
    def manager(self):
        """获取项目管理器实例.

        Returns:
            ProjectManager: 项目管理器实例.
        """
        return self._main_window._manager

    @property
    def canvas(self):
        """获取画布实例.

        Returns:
            AnnotationCanvas: 画布实例.
        """
        return self._main_window._canvas

    @property
    def status_bar(self):
        """获取状态栏实例.

        Returns:
            QStatusBar: 状态栏实例.
        """
        return self._main_window._status_bar

    # ── 项目操作 ────────────────────────────────────

    def get_current_project(self):
        """获取当前项目配置.

        Returns:
            Optional[ProjectConfig]: 当前项目配置；无项目返回 None.
        """
        return self.manager.current_project

    def get_current_image(self):
        """获取当前图片数据.

        Returns:
            Optional[ImageItem]: 当前图片数据；无图片返回 None.
        """
        return self.manager.get_current_image()

    def is_project_open(self) -> bool:
        """检查是否有项目打开.

        Returns:
            bool: 有项目打开返回 True.
        """
        return self.manager.is_project_open

    # ── UI 扩展 ─────────────────────────────────────

    def add_menu_action(self, menu_name: str, action: QAction) -> None:
        """添加菜单项到指定菜单.

        Args:
            menu_name: 菜单名称 (如 "文件", "编辑", "工具").
            action: 要添加的 QAction.
        """
        menubar = self._main_window.menuBar()
        for menu_action in menubar.actions():
            if menu_action.menu() and menu_action.text().replace("&", "") == menu_name:
                menu_action.menu().addAction(action)
                return
        # 如果菜单不存在，创建新菜单
        new_menu = menubar.addMenu(menu_name)
        new_menu.addAction(action)

    def add_toolbar_action(self, action: QAction) -> None:
        """添加工具栏按钮.

        Args:
            action: 要添加的 QAction.
        """
        toolbar = self._main_window.findChild(QToolBar)
        if toolbar:
            toolbar.addAction(action)

    def show_status_message(self, message: str, timeout: int = 5000) -> None:
        """在状态栏显示消息.

        Args:
            message: 消息内容.
            timeout: 显示时长 (毫秒).
        """
        self._main_window._status_bar.showMessage(message, timeout)

    # ── 钩子注册 ────────────────────────────────────

    def register_hook(self, hook_name: str, callback: Callable) -> None:
        """注册钩子回调.

        Args:
            hook_name: 钩子名称 (使用 PluginHooks 中的常量).
            callback: 回调函数.
        """
        self._plugin_manager.register_hook(hook_name, callback)

    def unregister_hook(self, hook_name: str, callback: Callable) -> None:
        """注销钩子回调.

        Args:
            hook_name: 钩子名称.
            callback: 要注销的回调函数.
        """
        self._plugin_manager.unregister_hook(hook_name, callback)

    # ── 标注操作 ────────────────────────────────────

    def add_annotation(self, x1: int, y1: int, x2: int, y2: int, label: str) -> bool:
        """添加标注框.

        Args:
            x1: 左上角 X.
            y1: 左上角 Y.
            x2: 右下角 X.
            y2: 右下角 Y.
            label: 标签名称.

        Returns:
            bool: 添加成功返回 True.
        """
        img = self.get_current_image()
        if img is None:
            return False

        from data.annotation import Annotation
        ann = Annotation(x1=x1, y1=y1, x2=x2, y2=y2, label=label)
        ann.normalize()
        img.annotations.append(ann)
        self.manager.is_dirty = True
        return True

    def get_annotations(self) -> List[Any]:
        """获取当前图片的所有标注.

        Returns:
            List[Annotation]: 标注列表.
        """
        img = self.get_current_image()
        if img is None:
            return []
        return img.annotations

    def get_annotation_count(self) -> int:
        """获取当前图片的标注数量.

        Returns:
            int: 标注数量.
        """
        return len(self.get_annotations())
