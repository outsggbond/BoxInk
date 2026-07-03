"""插件管理器 —— 负责插件的加载、卸载和生命周期管理.

本模块实现 PluginManager 类，管理 BoxInk 插件系统的完整生命周期。

**核心职责**：
    - 插件发现：扫描 plugins/ 目录，发现可用插件
    - 插件加载：导入插件模块，实例化插件类
    - 插件卸载：清理资源，移除插件注册的钩子和 UI 元素
    - 钩子管理：维护钩子注册表，按优先级调用回调
    - 配置持久化：读写 plugin_config.json

**插件目录结构**：
    plugins/
    ├── __init__.py
    ├── example_plugin.py    # 示例插件
    └── plugin_config.json   # 插件配置

**配置文件格式**：
    {
        "plugins": {
            "example_plugin": {
                "enabled": true,
                "priority": 0
            }
        }
    }

**设计决策**：
    - 插件通过文件名发现，不需要注册
    - 插件类必须继承 PluginBase
    - 钩子回调按优先级排序执行
    - 插件加载失败不阻塞其他插件
"""

import os
import json
from typing import Dict, List, Optional, Callable

from utils.logger import get_logger
from core.plugin_base import PluginBase

logger = get_logger(__name__)


class PluginManager:
    """插件管理器.

    管理 BoxInk 插件的完整生命周期。

    Attributes:
        _plugins: 已加载的插件字典 {name: plugin_instance}.
        _hooks: 钩子注册表 {hook_name: [(priority, callback), ...]}.
        _plugin_dir: 插件目录路径.
        _config_path: 配置文件路径.
        _config: 插件配置.
        _app_context: 应用上下文.
    """

    def __init__(self, plugin_dir: str, app_context):
        """初始化插件管理器.

        Args:
            plugin_dir: 插件目录路径.
            app_context: 应用上下文实例.
        """
        self._plugins: Dict[str, PluginBase] = {}
        self._hooks: Dict[str, List[tuple]] = {}
        self._plugin_dir = plugin_dir
        self._config_path = os.path.join(plugin_dir, "plugin_config.json")
        self._config: Dict[str, dict] = {}
        self._app_context = app_context

        # 加载配置
        self._load_config()

    # ── 插件发现 ────────────────────────────────────

    def discover_plugins(self) -> List[str]:
        """发现插件目录中的所有插件.

        扫描 plugins/ 目录，查找所有继承 PluginBase 的 Python 模块。

        Returns:
            List[str]: 发现的插件文件路径列表.
        """
        plugins = []
        if not os.path.exists(self._plugin_dir):
            return plugins

        for filename in os.listdir(self._plugin_dir):
            if filename.endswith('_plugin.py') and not filename.startswith('_'):
                plugin_path = os.path.join(self._plugin_dir, filename)
                plugins.append(plugin_path)

        return plugins

    # ── 插件加载 ────────────────────────────────────

    def load_plugin(self, plugin_path: str) -> bool:
        """加载单个插件.

        Args:
            plugin_path: 插件文件路径.

        Returns:
            bool: 加载成功返回 True.
        """
        try:
            # 动态导入插件模块
            plugin_name = os.path.splitext(os.path.basename(plugin_path))[0]
            spec = importlib.util.spec_from_file_location(plugin_name, plugin_path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)

            # 查找 PluginBase 子类
            plugin_class = None
            for attr_name in dir(module):
                attr = getattr(module, attr_name)
                if (isinstance(attr, type) and
                    issubclass(attr, PluginBase) and
                    attr is not PluginBase):
                    plugin_class = attr
                    break

            if plugin_class is None:
                logger.warning("未找到插件类: %s", plugin_path)
                return False

            # 实例化插件
            plugin = plugin_class()
            plugin_name = plugin.get_name()

            # 检查是否已加载
            if plugin_name in self._plugins:
                logger.warning("插件已加载: %s", plugin_name)
                return False

            # 调用 on_load
            plugin.on_load(self._app_context)
            self._plugins[plugin_name] = plugin

            # 检查配置，决定是否启用
            plugin_config = self._config.get(plugin_name, {})
            if plugin_config.get('enabled', True):
                plugin.on_enable()

            logger.info("插件加载成功: %s v%s", plugin_name, plugin.get_version())
            return True

        except Exception as e:
            logger.error("插件加载失败: %s, 错误: %s", plugin_path, e)
            return False

    def unload_plugin(self, plugin_name: str) -> bool:
        """卸载插件.

        Args:
            plugin_name: 插件名称.

        Returns:
            bool: 卸载成功返回 True.
        """
        if plugin_name not in self._plugins:
            return False

        plugin = self._plugins[plugin_name]

        try:
            # 先禁用再卸载
            if plugin.is_enabled:
                plugin.on_disable()
            plugin.on_unload()

            # 移除钩子
            self._remove_plugin_hooks(plugin_name)

            del self._plugins[plugin_name]
            logger.info("插件卸载成功: %s", plugin_name)
            return True

        except Exception as e:
            logger.error("插件卸载失败: %s, 错误: %s", plugin_name, e)
            return False

    def _remove_plugin_hooks(self, plugin_name: str) -> None:
        """移除插件注册的所有钩子.

        Args:
            plugin_name: 插件名称.
        """
        for hook_name in list(self._hooks.keys()):
            self._hooks[hook_name] = [
                (pri, cb) for pri, cb in self._hooks[hook_name]
                if not hasattr(cb, '__self__') or
                   not hasattr(cb.__self__, 'get_name') or
                   cb.__self__.get_name() != plugin_name
            ]

    # ── 插件启用/禁用 ──────────────────────────────

    def enable_plugin(self, plugin_name: str) -> bool:
        """启用插件.

        Args:
            plugin_name: 插件名称.

        Returns:
            bool: 启用成功返回 True.
        """
        if plugin_name not in self._plugins:
            return False

        plugin = self._plugins[plugin_name]
        if not plugin.is_enabled:
            plugin.on_enable()
            self._update_config(plugin_name, enabled=True)

        return True

    def disable_plugin(self, plugin_name: str) -> bool:
        """禁用插件.

        Args:
            plugin_name: 插件名称.

        Returns:
            bool: 禁用成功返回 True.
        """
        if plugin_name not in self._plugins:
            return False

        plugin = self._plugins[plugin_name]
        if plugin.is_enabled:
            plugin.on_disable()
            self._update_config(plugin_name, enabled=False)

        return True

    # ── 钩子管理 ────────────────────────────────────

    def register_hook(self, hook_name: str, callback: Callable, priority: int = 0) -> None:
        """注册钩子回调.

        Args:
            hook_name: 钩子名称.
            callback: 回调函数.
            priority: 优先级 (数值越小优先级越高).
        """
        if hook_name not in self._hooks:
            self._hooks[hook_name] = []

        self._hooks[hook_name].append((priority, callback))
        # 按优先级排序
        self._hooks[hook_name].sort(key=lambda x: x[0])

    def unregister_hook(self, hook_name: str, callback: Callable) -> None:
        """注销钩子回调.

        Args:
            hook_name: 钩子名称.
            callback: 要注销的回调函数.
        """
        if hook_name in self._hooks:
            self._hooks[hook_name] = [
                (pri, cb) for pri, cb in self._hooks[hook_name]
                if cb != callback
            ]

    def call_hook(self, hook_name: str, **kwargs) -> None:
        """调用钩子.

        Args:
            hook_name: 钩子名称.
            **kwargs: 传递给回调函数的参数.
        """
        if hook_name not in self._hooks:
            return

        for priority, callback in self._hooks[hook_name]:
            try:
                callback(**kwargs)
            except Exception as e:
                logger.error("钩子调用失败: %s, 错误: %s", hook_name, e)

    # ── 查询接口 ────────────────────────────────────

    def get_plugins(self) -> List[PluginBase]:
        """获取所有已加载的插件.

        Returns:
            List[PluginBase]: 插件列表.
        """
        return list(self._plugins.values())

    def get_plugin(self, name: str) -> Optional[PluginBase]:
        """按名称获取插件.

        Args:
            name: 插件名称.

        Returns:
            Optional[PluginBase]: 插件实例；未找到返回 None.
        """
        return self._plugins.get(name)

    def is_loaded(self, plugin_name: str) -> bool:
        """检查插件是否已加载.

        Args:
            plugin_name: 插件名称.

        Returns:
            bool: 已加载返回 True.
        """
        return plugin_name in self._plugins

    # ── 配置管理 ────────────────────────────────────

    def _load_config(self) -> None:
        """加载插件配置."""
        if os.path.exists(self._config_path):
            try:
                with open(self._config_path, 'r', encoding='utf-8') as f:
                    self._config = json.load(f)
            except Exception as e:
                logger.error("配置加载失败: %s", e)
                self._config = {}

    def _save_config(self) -> None:
        """保存插件配置."""
        try:
            with open(self._config_path, 'w', encoding='utf-8') as f:
                json.dump(self._config, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error("配置保存失败: %s", e)

    def _update_config(self, plugin_name: str, **kwargs) -> None:
        """更新插件配置.

        Args:
            plugin_name: 插件名称.
            **kwargs: 配置项.
        """
        if plugin_name not in self._config:
            self._config[plugin_name] = {}
        self._config[plugin_name].update(kwargs)
        self._save_config()

    # ── 批量操作 ────────────────────────────────────

    def load_all_plugins(self) -> int:
        """加载所有发现的插件.

        Returns:
            int: 成功加载的插件数量.
        """
        plugin_paths = self.discover_plugins()
        loaded = 0

        for path in plugin_paths:
            if self.load_plugin(path):
                loaded += 1

        logger.info("共加载 %d/%d 个插件", loaded, len(plugin_paths))
        return loaded

    def unload_all_plugins(self) -> None:
        """卸载所有插件."""
        for plugin_name in list(self._plugins.keys()):
            self.unload_plugin(plugin_name)
