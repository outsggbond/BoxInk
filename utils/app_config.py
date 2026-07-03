"""应用全局配置管理 —— JSON 持久化用户偏好与项目历史.

管理 BoxInk 桌面应用的跨会话持久化配置，包括最近打开的项目列表和窗口状态。
配置文件以 JSON 格式存储在 ~/.boxink/config.json。

核心类：
    AppConfig
        单实例配置管理器。构造函数自动创建 ~/.boxink/ 目录并加载或初始化配置。

        默认配置：
        - recent_projects: [] (最近打开的项目路径列表)
        - window_width: 1280
        - window_height: 800

        最近项目管理：
        - get_recent_projects() → List[str]
            获取最近项目列表（最多 10 个，按时间倒序），自动过滤已删除项目
        - add_recent_project(project_dir)
            将项目路径推到列表最前面，自动去重和截断 (>10 时移除最早)
        - clear_recent_projects()
            清空项目历史

        窗口状态管理：
        - get_window_size() → (width, height)
            获取上次保存的窗口尺寸
        - set_window_size(width, height)
            保存当前窗口尺寸

        容错设计：
        - 配置文件损坏时自动回退到默认配置，不抛出异常
        - 已删除的项目在读取时自动清理
"""

import os
import json
from utils.logger import get_logger

logger = get_logger(__name__)
from typing import List


class AppConfig:
    """应用全局配置管理器.

    保存用户偏好设置，如最近打开的项目列表、窗口尺寸等。
    配置文件存储在 ~/.boxink/ 目录下。
    """

    CONFIG_DIR = os.path.expanduser("~/.boxink")
    CONFIG_FILE = os.path.join(CONFIG_DIR, "config.json")
    MAX_RECENT_PROJECTS = 10

    def __init__(self):
        """初始化配置管理器，创建配置目录."""
        os.makedirs(self.CONFIG_DIR, exist_ok=True)
        self._config = self._load_config()

    def _load_config(self) -> dict:
        """加载配置文件，如果不存在则返回默认配置."""
        if not os.path.exists(self.CONFIG_FILE):
            return {
                "recent_projects": [],
                "window_width": 1280,
                "window_height": 800,
            }

        try:
            with open(self.CONFIG_FILE, "r", encoding="utf-8") as f:
                config = json.load(f)
                # 确保配置包含所有必要字段
                config.setdefault("recent_projects", [])
                config.setdefault("window_width", 1280)
                config.setdefault("window_height", 800)
                config.setdefault("last_export_dir", "")
                return config
        except Exception as e:
            logger.warning("加载配置文件失败: %s，使用默认配置", e)
            return {
                "recent_projects": [],
                "window_width": 1280,
                "window_height": 800,
            }

    def _save_config(self) -> None:
        """保存配置到文件."""
        try:
            with open(self.CONFIG_FILE, "w", encoding="utf-8") as f:
                json.dump(self._config, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error("保存配置文件失败: %s", e)

    def get_recent_projects(self) -> List[str]:
        """获取最近打开的项目列表（路径）.

        Returns:
            List[str]: 项目路径列表，最多 10 个（按时间倒序）.
        """
        recent = self._config.get("recent_projects", [])
        # 过滤掉不存在的项目目录
        valid_projects = []
        for project_dir in recent:
            if os.path.isdir(project_dir):
                valid_projects.append(project_dir)
        # 如果有项目被删除，更新配置
        if len(valid_projects) < len(recent):
            self._config["recent_projects"] = valid_projects
            self._save_config()
        return valid_projects

    def add_recent_project(self, project_dir: str) -> None:
        """将项目添加到最近打开列表（移到最前面）.

        Args:
            project_dir: 项目目录的绝对路径.
        """
        if not os.path.isdir(project_dir):
            return

        recent = self._config.get("recent_projects", [])

        # 如果项目已存在，移到最前面
        if project_dir in recent:
            recent.remove(project_dir)

        recent.insert(0, project_dir)

        # 限制最多 10 个项目
        recent = recent[:self.MAX_RECENT_PROJECTS]
        self._config["recent_projects"] = recent
        self._save_config()

    def remove_recent_project(self, project_dir: str) -> None:
        """从最近打开列表中移除指定项目.

        Args:
            project_dir: 要移除的项目目录绝对路径.
        """
        recent = self._config.get("recent_projects", [])
        if project_dir in recent:
            recent.remove(project_dir)
            self._config["recent_projects"] = recent
            self._save_config()

    def clear_recent_projects(self) -> None:
        """清空最近打开的项目列表."""
        self._config["recent_projects"] = []
        self._save_config()

    def get_window_size(self) -> tuple:
        """获取上次保存的窗口尺寸.

        Returns:
            tuple: (width, height)
        """
        return (
            self._config.get("window_width", 1280),
            self._config.get("window_height", 800),
        )

    def set_window_size(self, width: int, height: int) -> None:
        """保存窗口尺寸.

        Args:
            width: 窗口宽度.
            height: 窗口高度.
        """
        self._config["window_width"] = width
        self._config["window_height"] = height
        self._save_config()

    def get_last_export_dir(self) -> str:
        """获取上次导出目录.

        Returns:
            str: 上次导出目录路径，未设置返回空字符串.
        """
        return self._config.get("last_export_dir", "")

    def set_last_export_dir(self, path: str) -> None:
        """保存导出目录.

        Args:
            path: 导出目录路径.
        """
        self._config["last_export_dir"] = path
        self._save_config()
