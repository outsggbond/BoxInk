"""BoxInk 统一日志模块.

提供统一的日志配置和获取接口。所有模块应使用 get_logger()
获取 logger 实例，而不是直接使用 print。

**使用方式**：
    from utils.logger import get_logger

    logger = get_logger(__name__)
    logger.info("项目已打开")
    logger.error("加载失败: %s", e)

**日志级别**：
    DEBUG   - 调试信息，开发时使用
    INFO    - 普通信息，正常运行状态
    WARNING - 警告信息，不影响运行但需注意
    ERROR   - 错误信息，功能失败
    CRITICAL - 严重错误，程序无法继续

**输出目标**：
    - 控制台：INFO 及以上级别
    - 文件：DEBUG 及以上级别（boxink.log）
"""

import os
import logging
from logging.handlers import RotatingFileHandler

# 日志格式
LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# 日志文件路径
LOG_DIR = os.path.expanduser("~/.boxink/logs")
LOG_FILE = os.path.join(LOG_DIR, "boxink.log")

# 日志文件最大大小 (10MB)
MAX_LOG_SIZE = 10 * 1024 * 1024

# 保留的日志文件数量
BACKUP_COUNT = 3

# 全局日志配置标记
_configured = False


def setup_logging(level: int = logging.INFO) -> None:
    """配置全局日志系统.

    Args:
        level: 根日志级别.
    """
    global _configured
    if _configured:
        return

    # 创建日志目录
    os.makedirs(LOG_DIR, exist_ok=True)

    # 根 logger
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)

    # 控制台 handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(logging.Formatter(LOG_FORMAT, LOG_DATE_FORMAT))
    root_logger.addHandler(console_handler)

    # 文件 handler (带轮转)
    file_handler = RotatingFileHandler(
        LOG_FILE,
        maxBytes=MAX_LOG_SIZE,
        backupCount=BACKUP_COUNT,
        encoding='utf-8',
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter(LOG_FORMAT, LOG_DATE_FORMAT))
    root_logger.addHandler(file_handler)

    _configured = True


def get_logger(name: str) -> logging.Logger:
    """获取 logger 实例.

    Args:
        name: logger 名称，通常使用 __name__.

    Returns:
        logging.Logger: logger 实例.
    """
    # 确保日志系统已配置
    if not _configured:
        setup_logging()

    return logging.getLogger(name)


def set_level(level: int) -> None:
    """动态调整日志级别.

    Args:
        level: 新的日志级别.
    """
    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    # 更新控制台 handler 的级别
    for handler in root_logger.handlers:
        if isinstance(handler, logging.StreamHandler) and not isinstance(handler, RotatingFileHandler):
            handler.setLevel(level)
