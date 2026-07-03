"""插件抽象基类 —— 所有 BoxInk 插件必须继承此类.

本模块定义插件的标准接口，所有第三方插件必须继承 PluginBase 并实现
必要的方法。

**插件生命周期**：
    1. 发现：PluginManager 扫描 plugins/ 目录
    2. 加载：导入插件模块，实例化插件类
    3. 初始化：调用 on_load(app_context)，插件注册钩子
    4. 启用：调用 on_enable()，插件开始工作
    5. 禁用：调用 on_disable()，插件暂停工作
    6. 卸载：调用 on_unload()，插件清理资源

**设计约束**：
    - 插件不得直接修改 Data 层数据，必须通过 AppContext 提供的接口
    - 插件不得阻塞主线程，耗时操作必须使用 QThread
    - 插件不得引入循环依赖

**示例**：
    class MyPlugin(PluginBase):
        def get_name(self):
            return "我的插件"

        def get_version(self):
            return "1.0.0"

        def on_load(self, app_context):
            self._ctx = app_context
            app_context.register_hook("image_loaded", self._on_image)

        def _on_image(self, image_data):
            print(f"图片加载: {image_data.name}")
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from core.app_context import AppContext


class PluginBase:
    """插件抽象基类.

    所有 BoxInk 插件必须继承此类并实现 get_name()、get_version() 方法。
    其他生命周期方法为可选覆写。

    Attributes:
        _enabled: 插件是否启用.
        _loaded: 插件是否已加载.
    """

    def __init__(self):
        """初始化插件基类."""
        self._enabled: bool = False
        self._loaded: bool = False

    # ── 必须实现的方法 ──────────────────────────────

    def get_name(self) -> str:
        """获取插件名称.

        Returns:
            str: 插件的唯一标识名称.

        Raises:
            NotImplementedError: 子类必须实现此方法.
        """
        raise NotImplementedError("插件必须实现 get_name() 方法")

    def get_version(self) -> str:
        """获取插件版本号.

        Returns:
            str: 语义化版本号 (如 "1.0.0").

        Raises:
            NotImplementedError: 子类必须实现此方法.
        """
        raise NotImplementedError("插件必须实现 get_version() 方法")

    # ── 可选实现的方法 ──────────────────────────────

    def get_description(self) -> str:
        """获取插件描述.

        Returns:
            str: 插件的功能描述.
        """
        return ""

    def get_author(self) -> str:
        """获取插件作者.

        Returns:
            str: 作者名称.
        """
        return ""

    def get_min_app_version(self) -> str:
        """获取最低支持的 BoxInk 版本.

        Returns:
            str: 最低版本号 (如 "1.4.0").
        """
        return "1.4.0"

    # ── 生命周期方法 ────────────────────────────────

    def on_load(self, app_context: 'AppContext') -> None:
        """插件加载时调用.

        在此方法中注册钩子、添加菜单项等。

        Args:
            app_context: 应用上下文，提供访问主程序的接口.
        """
        self._loaded = True

    def on_unload(self) -> None:
        """插件卸载时调用.

        在此方法中清理资源、注销钩子等.
        """
        self._loaded = False

    def on_enable(self) -> None:
        """插件启用时调用.

        在此方法中启动插件功能.
        """
        self._enabled = True

    def on_disable(self) -> None:
        """插件禁用时调用.

        在此方法中暂停插件功能.
        """
        self._enabled = False

    # ── 属性 ────────────────────────────────────────

    @property
    def is_loaded(self) -> bool:
        """插件是否已加载."""
        return self._loaded

    @property
    def is_enabled(self) -> bool:
        """插件是否启用."""
        return self._enabled

    def __repr__(self) -> str:
        """返回插件的字符串表示."""
        return f"<Plugin: {self.get_name()} v{self.get_version()}>"
