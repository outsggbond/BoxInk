"""图像算法工具库 —— 降采样、金字塔构建与 CLAHE 参数计算.

纯高内聚无状态函数集，禁止调用业务层逻辑。为 BoxInk 超大图渲染管线
和图像预处理提供底层算法支撑。

超大图分级降采样 (第四章 NFR-4)：
    needs_downsample(W, H, threshold=4000)
        — 判断是否需要降采样：单边像素 > 4000 时触发
    compute_downsample_size(W, H, max_dim=2000)
        — 计算保持宽高比的降采样目标尺寸
    compute_scale_factor(orig_W, view_W)
        — 计算原图到视口的缩放因子 k = W_origin / W_view

高斯金字塔：
    build_gaussian_pyramid_levels(W, H, min_dim=256)
        — 从原图尺寸开始逐层减半，构建金字塔层级尺寸列表
          用于多分辨率图像浏览

CLAHE 参数计算：
    compute_clahe_clip_limit(hist_size=256, clip_limit=2.0)
        — 计算归一化 CLAHE 裁剪限制值 (clipLimit / histSize)

Letterbox Padding 计算：
    pad_to_square(W, H)
        — 计算将矩形图像填充为正方形所需的四边 padding 像素数
          返回 (pad_left, pad_top, pad_right, pad_bottom)
"""

from typing import Tuple


def compute_downsample_size(
    orig_width: int, orig_height: int, max_dim: int = 2000
) -> Tuple[int, int]:
    """计算降采样后的目标尺寸，保持宽高比.

    第四章 NFR-4 中的超大图分级降采样渲染管线：
    当图片单边超过 4000 像素时，生成最大单边限制为 2000 像素的降采样副本.

    Args:
        orig_width: 原图宽度（像素）.
        orig_height: 原图高度（像素）.
        max_dim: 降采样后的最大单边尺寸，默认 2000.

    Returns:
        Tuple[int, int]: 降采样后的 (new_width, new_height).
    """
    assert orig_width > 0, "原图宽度必须大于 0"
    assert orig_height > 0, "原图高度必须大于 0"
    assert max_dim > 0, "最大尺寸限制必须大于 0"

    max_side = max(orig_width, orig_height)
    if max_side <= max_dim:
        return (orig_width, orig_height)

    scale = max_dim / max_side
    new_width = int(orig_width * scale)
    new_height = int(orig_height * scale)

    return (new_width, new_height)


def needs_downsample(orig_width: int, orig_height: int, threshold: int = 4000) -> bool:
    """判断图片是否需要降采样.

    第四章 NFR-4：单边像素超过 4000 时需要降采样.

    Args:
        orig_width: 原图宽度（像素）.
        orig_height: 原图高度（像素）.
        threshold: 触发降采样的像素阈值，默认 4000.

    Returns:
        bool: 若任一边超过阈值返回 True.
    """
    return max(orig_width, orig_height) > threshold


def compute_scale_factor(orig_width: int, view_width: int) -> float:
    """计算原图到视口图的缩放因子.

    第四章 NFR-4 坐标透明映射机制：k = W_origin / W_view

    Args:
        orig_width: 原图宽度 W_origin.
        view_width: 视口图宽度 W_view.

    Returns:
        float: 缩放因子 k，用于坐标还原.

    Raises:
        AssertionError: 若视口宽度为 0 或负数.
    """
    assert view_width > 0, "视口宽度必须大于 0"
    assert orig_width > 0, "原图宽度必须大于 0"

    return orig_width / view_width


def build_gaussian_pyramid_levels(
    orig_width: int, orig_height: int, min_dim: int = 256
) -> list:
    """构建高斯金字塔层级尺寸列表.

    从原图尺寸开始，每次将宽高各缩小一半，直到最小边低于 min_dim.

    Args:
        orig_width: 原图宽度.
        orig_height: 原图高度.
        min_dim: 金字塔最小层级的最小边阈值，默认 256.

    Returns:
        list: 各层级的 (width, height) 尺寸列表.
    """
    assert orig_width > 0, "原图宽度必须大于 0"
    assert orig_height > 0, "原图高度必须大于 0"

    levels = [(orig_width, orig_height)]
    while min(levels[-1]) > min_dim:
        w, h = levels[-1]
        levels.append((max(1, w // 2), max(1, h // 2)))

    return levels


def compute_clahe_clip_limit(hist_size: int = 256, clip_limit: float = 2.0) -> float:
    """计算 CLAHE（对比度受限自适应直方图均衡化）的归一化裁剪限制.

    根据 OpenCV createCLAHE 文档，clipLimit 是归一化值：
    clipLimit = contrast_limit / hist_size

    Args:
        hist_size: 直方图的 bin 数量，默认 256.
        clip_limit: 对比度限制，默认 2.0（表示允许 2× 平均高度）.

    Returns:
        float: 归一化裁剪限制值（默认 2.0/256 ≈ 0.0078）.

    Raises:
        AssertionError: 若 hist_size 无效.
    """
    assert hist_size > 0, "直方图 bin 数量必须大于 0"
    assert clip_limit >= 0, "裁剪限制因子必须非负"

    return clip_limit / hist_size


def pad_to_square(width: int, height: int) -> Tuple[int, int, int, int]:
    """计算将矩形图像填充为正方形所需的灰边.

    用于深度学习网络预处理（如 YOLO 的 Letterbox）.

    Args:
        width: 原图宽度.
        height: 原图高度.

    Returns:
        Tuple[int, int, int, int]: (pad_left, pad_top, pad_right, pad_bottom).
    """
    max_side = max(width, height)
    pad_w = max_side - width
    pad_h = max_side - height

    pad_left = pad_w // 2
    pad_top = pad_h // 2
    pad_right = pad_w - pad_left
    pad_bottom = pad_h - pad_top

    return (pad_left, pad_top, pad_right, pad_bottom)
