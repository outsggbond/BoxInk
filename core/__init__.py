"""BoxInk 插件架构核心模块.

本模块提供插件系统的核心组件：
- PluginBase: 插件抽象基类
- AppContext: 应用上下文，提供插件访问主程序的接口
- PluginManager: 插件管理器，负责插件的加载/卸载/生命周期管理
- PluginHooks: 钩子常量定义，标识扩展点
"""

from core.plugin_base import PluginBase
from core.plugin_manager import PluginManager
from core.plugin_hooks import PluginHooks

__all__ = ['PluginBase', 'PluginManager', 'PluginHooks']
