"""BoxInk V1.3 — 程序唯一主入口.

负责初始化 QApplication、加载全局暗黑工业风样式并调配主窗口.
"""

import sys
import os

from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt

from ui.main_window import BoxInkMainWindow
from utils.logger import get_logger


logger = get_logger(__name__)


def load_theme(app: QApplication) -> None:
    """加载全局 QSS 样式表.

    从 resources/themes.qss 读取暗黑工业风 / 现代高对比度视觉配置，
    若文件不存在则静默跳过，使用系统默认样式.

    Args:
        app: QApplication 实例.
    """
    theme_path = os.path.join(os.path.dirname(__file__), "resources", "themes.qss")
    if not os.path.exists(theme_path):
        logger.warning("主题文件不存在: %s，使用默认样式", theme_path)
        return

    try:
        with open(theme_path, "r", encoding="utf-8") as f:
            qss = f.read()
        app.setStyleSheet(qss)
    except Exception as e:
        logger.error("加载主题样式失败: %s", e)


def main() -> None:
    """BoxInk 主入口函数.

    初始化全局软件配置，加载工业暗黑风样式表，展示主窗口.
    """
    # 启用高 DPI 支持
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )

    app = QApplication(sys.argv)
    app.setApplicationName("BoxInk")
    app.setApplicationVersion("1.3")
    app.setOrganizationName("BoxInk")

    # 加载全局暗黑工业风样式表
    load_theme(app)

    # 创建并显示主窗口
    window = BoxInkMainWindow()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
