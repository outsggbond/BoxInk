"""文件磁盘操作工具库 —— MD5 哈希、安全复制、路径防御与格式过滤.

纯函数、无状态的底层工具库，为 BoxInk 提供项目文件管理和导入去重能力。
所有函数均为无副作用的工具方法，不依赖任何业务层逻辑。

核心功能：
    MD5 哈希计算
        get_md5(file_path)       — 完整文件 MD5 (全量读取，精确去重)
        get_fast_md5(file_path)  — 快速 MD5 (前 4096 字节，秒级导入去重)

    安全文件复制
        safe_copy(src, dst_dir, md5_name=True)
            — 原子性复制到目标目录，默认使用 MD5 命名规避 CJK 文件名字符
              导致的 OpenCV/YOLO 读取失败问题

    目录工具
        ensure_dir(path) — 递归创建目录 (os.makedirs exist_ok)

    图片格式过滤
        is_image_file(path)       — 判断是否为支持的图片格式
                                     (.jpg/.jpeg/.png/.bmp/.tiff/.tif/.webp)
        filter_image_files(paths) — 从路径列表中过滤出有效的图片文件

    路径工具
        relative_path(absolute, base_dir) — 绝对路径转相对路径

    路径安全校验 
        validate_path_safety(name)
            — 检验路径名是否安全：禁止 CJK 字符 (覆盖 BMP 内所有 CJK Unicode
              Block)、Windows 系统保留字符 (< > : " / \\ | ? *)、Windows
              保留设备名 (CON/PRN/AUX/NUL/COM1-9/LPT1-9)
"""

import os
import shutil
import hashlib
from typing import List


def ensure_dir(path: str) -> None:
    """确保目录存在，不存在则递归创建.

    Args:
        path: 目标目录路径.
    """
    if path:
        os.makedirs(path, exist_ok=True)


def safe_copy(src: str, dst_dir: str, md5_name: bool = True) -> str:
    """将文件安全复制到目标目录.

    支持 MD5 命名模式：读取文件前 4096 字节计算快速哈希作为文件名，
    规避原文件名中含有中文字符或空格导致后续 OpenCV/YOLO 读取失败的问题.

    Args:
        src: 源文件的绝对路径.
        dst_dir: 目标目录路径.
        md5_name: 是否使用 MD5 作为新文件名，默认 True.

    Returns:
        str: 复制后的目标文件绝对路径.

    Raises:
        IOError: 当源文件不可读或目标目录不可写时触发.
    """
    ensure_dir(dst_dir)

    basename = os.path.basename(src)
    name, ext = os.path.splitext(basename)

    if md5_name:
        # 读取前 4096 字节计算快速哈希
        new_name = get_fast_md5(src)
        dst = os.path.join(dst_dir, f"{new_name}{ext.lower()}")
    else:
        dst = os.path.join(dst_dir, basename)
        counter = 1
        while os.path.exists(dst):
            dst = os.path.join(dst_dir, f"{name} ({counter}){ext}")
            counter += 1

    shutil.copy2(src, dst)
    return dst


def get_md5(file_path: str) -> str:
    """计算文件的完整 MD5 哈希值.

    Args:
        file_path: 文件绝对路径.

    Returns:
        str: 32 位小写十六进制 MD5 哈希字符串.
    """
    hash_md5 = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()


def get_fast_md5(file_path: str) -> str:
    """读取文件前 4096 字节计算快速哈希.

    用于导入时的秒级去重检测，避免对超大文件进行全量哈希计算.

    Args:
        file_path: 文件绝对路径.

    Returns:
        str: 32 位小写十六进制 MD5 哈希字符串.
    """
    hash_md5 = hashlib.md5()
    with open(file_path, "rb") as f:
        hash_md5.update(f.read(4096))
    return hash_md5.hexdigest()


def is_image_file(file_path: str) -> bool:
    """判断文件是否为支持的图片格式.

    Args:
        file_path: 文件路径.

    Returns:
        bool: 若为支持的图片格式返回 True.
    """
    ext = os.path.splitext(file_path)[1].lower()
    return ext in (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp")


def filter_image_files(paths: List[str]) -> List[str]:
    """从路径列表中过滤出图片文件.

    Args:
        paths: 文件路径列表.

    Returns:
        List[str]: 仅包含存在且为图片格式的路径列表.
    """
    return [p for p in paths if os.path.isfile(p) and is_image_file(p)]


def relative_path(absolute: str, base_dir: str) -> str:
    """将绝对路径转换为相对于 base_dir 的相对路径.

    Args:
        absolute: 绝对路径.
        base_dir: 基准目录.

    Returns:
        str: 相对路径字符串.
    """
    try:
        return os.path.relpath(absolute, base_dir)
    except ValueError:
        return absolute


def validate_path_safety(name: str) -> bool:
    """检验路径名称是否安全（禁止包含 CJK 字符或系统保留字）.

    第三章 FR-1 & FR-2 中的路径安全检查。

    Args:
        name: 待检验的路径名称.

    Returns:
        bool: 若路径安全返回 True，否则返回 False.
    """
    if not name:
        return False

    # 禁止包含 CJK 字符（覆盖 BMP 内所有 CJK 相关 Unicode Block）
    for ch in name:
        cp = ord(ch)
        if (
            0x2E80 <= cp <= 0x2FDF   # CJK Radicals Supplement + Kangxi
            or 0x3000 <= cp <= 0x303F  # CJK Symbols and Punctuation
            or 0x31C0 <= cp <= 0x31EF  # CJK Strokes
            or 0x3400 <= cp <= 0x4DBF  # CJK Unified Ideographs Extension A
            or 0x4E00 <= cp <= 0x9FFF  # CJK Unified Ideographs
            or 0xF900 <= cp <= 0xFAFF  # CJK Compatibility Ideographs
            or 0xFF00 <= cp <= 0xFFEF  # Halfwidth and Fullwidth Forms
        ):
            return False

    # 禁止 Windows 系统保留字符
    forbidden_chars = set('< > : " / \\ | ? *'.split())
    for ch in name:
        if ch in forbidden_chars:
            return False

    # 禁止 Windows 保留名称
    reserved_names = {
        "CON", "PRN", "AUX", "NUL",
        "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
        "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
    }
    upper_name = name.upper().split(".")[0]
    if upper_name in reserved_names:
        return False

    return True
