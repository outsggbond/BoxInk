"""AutoSaver: QTimer-driven dirty-check and periodic project persistence.

Prevents data loss by polling the project's dirty flag every 3 seconds (by
default) and invoking a caller-supplied save callback when changes are detected.
Also provides an atomic-save helper that writes to a temp file and then
atomically replaces the target, guarding against truncated JSON from mid-write
crashes.

Key class:
    AutoSaver(QObject)
        - Owns a QTimer that fires on a configurable interval.
        - Evaluates a dirty_check callback (typically lambda: pm.is_dirty) on
          each tick; if it returns True, calls the save_callback.
        - Provides mark_dirty(), start(), stop(), and force_save().
        - Catches and logs exceptions from the save callback so a single
          serialization error cannot permanently disable the timer.

Free function:
    atomic_save_project(project, json_path) → bool
        Delegates to save_project (utils.json_handler).  The import-time
        docstring describes the intended .tmp-then-os.replace() pattern;
        the actual implementation is centralised in utils.json_handler.

Data flow:
    - Depends on: PySide6.QtCore.QTimer/QObject; a save callback (provided by
      the application shell, typically pointing to ProjectManager.save_current_project).
    - Depended on by: the main window, which instantiates AutoSaver on project
      open, connects its timer, and calls stop() on project close.

Design decisions / invariants:
    - The timer interval defaults to 3000 ms to balance responsiveness (changes
      saved within seconds) against disk I/O overhead.
    - The dirty-check callback is evaluated on the main thread (QTimer runs on
      the thread that created it), so it must not block—it typically reads a
      single bool attribute.
    - force_save() ignores the dirty flag, making it suitable for "Save Now"
      menu actions and application-shutdown sequences.
    - The save callback is expected to reset ProjectManager.is_dirty to False
      after a successful write.
"""

import os
from typing import Callable, Optional
from utils.logger import get_logger

logger = get_logger(__name__)

from PySide6.QtCore import QTimer, QObject


class AutoSaver(QObject):
    """自动保存管理器.

    每 3000ms 触发一次定时器，检测脏标记后通过回调执行原子性写盘.
    第三章 FR-3 中的防崩溃事务机制.

    Attributes:
        _save_callback: 定时保存回调函数.
        _dirty_check: 检查脏标记的回调函数（返回 bool）.
        _timer: QTimer 实例.
    """

    def __init__(
        self,
        save_callback: Callable[[], None],
        dirty_check: Optional[Callable[[], bool]] = None,
        interval_ms: int = 3000,
        parent: Optional[QObject] = None,
    ):
        """初始化自动保存器.

        Args:
            save_callback: 执行保存操作的回调（无参，无返回值）.
            dirty_check: 检查数据是否脏的回调（返回 bool）.
                若不提供，则每次定时触发都执行保存.
            interval_ms: 定时器间隔（毫秒），默认 3000ms.
            parent: Qt 父对象.
        """
        super().__init__(parent)
        self._save_callback = save_callback
        self._dirty_check = dirty_check
        self._dirty: bool = False

        self._timer = QTimer(self)
        self._timer.setInterval(interval_ms)
        self._timer.timeout.connect(self._on_tick)

    def mark_dirty(self) -> None:
        """标记数据已变更，下次定时触发时将执行保存."""
        self._dirty = True

    def setInterval(self, interval_ms: int) -> None:
        """动态调整自动保存间隔.

        Args:
            interval_ms: 新的间隔（毫秒）.
        """
        self._timer.setInterval(interval_ms)

    def start(self) -> None:
        """启动自动保存定时器."""
        self._timer.start()

    def stop(self) -> None:
        """停止自动保存定时器."""
        self._timer.stop()

    def force_save(self) -> None:
        """强制执行一次保存（忽略脏标记），用于程序退出前或手动保存.

        注意: 当使用 dirty_check 回调时，_dirty 标记未被使用，
        此处清除 _dirty 仅为保持内部状态一致性.
        """
        self._save_callback()
        self._dirty = False

    def _on_tick(self) -> None:
        """定时器回调：检查脏标记并执行保存.

        若提供了 dirty_check 回调，则以回调结果为准；
        否则使用内部的 _dirty 标记.
        """
        if self._dirty_check is not None:
            should_save = self._dirty_check()
        else:
            should_save = self._dirty

        if should_save:
            try:
                self._save_callback()
            except Exception as e:
                # 保存失败不阻塞定时器，但输出错误以便诊断
                import traceback
                logger.error("自动保存失败: %s", e)
                traceback.print_exc()
            self._dirty = False


def atomic_save_project(project, json_path: str) -> bool:
    """原子性保存 ProjectConfig 到 JSON 文件.

    使用 .tmp 临时文件 + os.replace() 的防崩溃策略：
    1. 将数据写入 project.json.tmp
    2. 校验写入完整性（字节数比对）
    3. 通过 os.replace() 瞬间替换原文件

    Args:
        project: ProjectConfig 对象.
        json_path: 目标 JSON 文件路径.

    Returns:
        bool: 保存成功返回 True.

    Raises:
        IOError: 写入或校验失败时抛出.
    """
    from utils.json_handler import save_project
    save_project(project, json_path)
    return True
