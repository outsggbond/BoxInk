"""Image preprocessing pipeline: rotation, mirroring, and downsampling.

Provides non-destructive spatial transformations on project images with
synchronized annotation coordinate remapping.  All operations (90-degree
clockwise/counter-clockwise rotation, horizontal/vertical flip) modify the
image file in-place while keeping annotation bounding boxes and polygon vertices
geometrically consistent.

Key class:
    PreprocessWorker(QThread)
        Executes a single geometric operation on one ImageItem in a background
        thread.  Reads the source image with OpenCV, applies the spatial
        transform, remaps every annotation's coordinates (both rectangle corners
        and polygon vertices), writes the transformed image back to disk, and
        emits progress/finished/error_occurred signals.

    Supported operations (passed as the `operation` string):
        "rotate_cw"   — 90° clockwise
        "rotate_ccw"  — 90° counter-clockwise
        "flip_h"      — horizontal mirror
        "flip_v"      — vertical mirror

Free function:
    generate_downsampled_copy(src_path, cache_dir, max_dim=2000) → Optional[str]
        Creates a pyramid-level downsampled copy for ultra-large images (single
        side > 4000 px).  Returns the cached copy path or None if the image is
        already within the threshold.  Used by the rendering pipeline to avoid
        loading full-resolution mega-images into the GPU.

Data flow:
    - Depends on: data.image (ImageItem), data.annotation (Annotation),
                  utils.geometry (rotate_90_clockwise, rotate_90_counterclockwise,
                  flip_horizontal, flip_vertical), PySide6.QtCore.QThread/Signal.
    - Depended on by: the main window's context menu or toolbar actions that
      trigger per-image preprocessing operations.

Design decisions / invariants:
    - Transformations are non-destructive w.r.t. annotation semantics: every
      remapping method calls update_bounding_box_from_polygon() after mutating
      polygon vertices to keep the axis-aligned bounding box in sync.
    - The worker operates on a single ImageItem (not batch), keeping the UI
      interaction model simple: the user right-clicks an image, picks a
      transform, and the worker processes that one image.
    - The source image is overwritten in place.  Callers that want undo must
      snapshot the image file (or the project) before invoking the worker.
    - generate_downsampled_copy uses INTER_AREA interpolation for faithful
      colour preservation at reduced resolutions.
    - If OpenCV is not installed, the worker emits an error signal rather than
      crashing—the UI can then surface a user-friendly message.
"""

import os
from typing import Optional

from PySide6.QtCore import QThread, Signal

from data.image import ImageItem
from data.annotation import Annotation
from utils.geometry import (
    rotate_90_clockwise,
    rotate_90_counterclockwise,
    flip_horizontal,
    flip_vertical,
    rotate_point_90_clockwise,
    rotate_point_90_counterclockwise,
    flip_point_horizontal,
    flip_point_vertical,
)


class PreprocessWorker(QThread):
    """后台预处理工作线程.

    执行非破坏性的图像空间几何变换，并同步重映射标注坐标.

    Signals:
        progress: 发射进度描述 (message).
        finished: 预处理完成 (success).
        error_occurred: 错误发生 (error_message).
    """

    progress = Signal(str)
    finished = Signal(bool)
    error_occurred = Signal(str)

    def __init__(
        self,
        image_item: ImageItem,
        project_dir: str,
        operation: str,
        parent=None,
    ):
        """初始化预处理工作线程.

        Args:
            image_item: 目标图片的 ImageItem.
            project_dir: 项目根目录.
            operation: 操作类型 ("rotate_cw", "rotate_ccw", "flip_h", "flip_v").
            parent: 父级 QObject.
        """
        super().__init__(parent)
        self._image_item = image_item
        self._project_dir = project_dir
        self._operation = operation

    def run(self) -> None:
        """执行图像变换和坐标重映射."""
        try:
            src_path = os.path.join(self._project_dir, self._image_item.local_path)
            if not os.path.exists(src_path):
                self.error_occurred.emit(f"图片文件不存在: {src_path}")
                self.finished.emit(False)
                return

            import cv2
            image = cv2.imread(src_path, cv2.IMREAD_COLOR)
            if image is None:
                self.error_occurred.emit(f"无法读取图片: {src_path}")
                self.finished.emit(False)
                return

            h, w = image.shape[:2]

            if self._operation == "rotate_cw":
                transformed = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
                self._remap_annotations_rotate_cw(w, h)
            elif self._operation == "rotate_ccw":
                transformed = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
                self._remap_annotations_rotate_ccw(w, h)
            elif self._operation == "flip_h":
                transformed = cv2.flip(image, 1)
                self._remap_annotations_flip_h(w, h)
            elif self._operation == "flip_v":
                transformed = cv2.flip(image, 0)
                self._remap_annotations_flip_v(w, h)
            else:
                self.error_occurred.emit(f"未知操作: {self._operation}")
                self.finished.emit(False)
                return

            # 覆盖写回原图
            success = cv2.imwrite(src_path, transformed)
            if not success:
                self.error_occurred.emit(f"写入图片失败: {src_path}")
                self.finished.emit(False)
                return

            self.progress.emit(f"预处理完成: {self._operation}")
            self.finished.emit(True)

        except ImportError:
            self.error_occurred.emit("OpenCV (cv2) 未安装，无法执行图像预处理")
            self.finished.emit(False)
        except Exception as e:
            self.error_occurred.emit(f"预处理异常: {str(e)}")
            self.finished.emit(False)

    def _remap_annotations_rotate_cw(self, img_w: int, img_h: int) -> None:
        """顺时针旋转 90° 后重映射标注坐标（含多边形顶点）."""
        for ann in self._image_item.annotations:
            x1, y1, x2, y2 = rotate_90_clockwise(
                ann.x1, ann.y1, ann.x2, ann.y2, img_w, img_h
            )
            ann.x1, ann.y1, ann.x2, ann.y2 = x1, y1, x2, y2
            if ann.polygon_points:
                for pt in ann.polygon_points:
                    pt["x"], pt["y"] = rotate_point_90_clockwise(
                        pt["x"], pt["y"], img_w, img_h
                    )
                ann.update_bounding_box_from_polygon()

    def _remap_annotations_rotate_ccw(self, img_w: int, img_h: int) -> None:
        """逆时针旋转 90° 后重映射标注坐标（含多边形顶点）."""
        for ann in self._image_item.annotations:
            x1, y1, x2, y2 = rotate_90_counterclockwise(
                ann.x1, ann.y1, ann.x2, ann.y2, img_w, img_h
            )
            ann.x1, ann.y1, ann.x2, ann.y2 = x1, y1, x2, y2
            if ann.polygon_points:
                for pt in ann.polygon_points:
                    pt["x"], pt["y"] = rotate_point_90_counterclockwise(
                        pt["x"], pt["y"], img_w, img_h
                    )
                ann.update_bounding_box_from_polygon()

    def _remap_annotations_flip_h(self, img_w: int, img_h: int) -> None:
        """水平翻转后重映射标注坐标（含多边形顶点）."""
        for ann in self._image_item.annotations:
            x1, y1, x2, y2 = flip_horizontal(
                ann.x1, ann.y1, ann.x2, ann.y2, img_w, img_h
            )
            ann.x1, ann.y1, ann.x2, ann.y2 = x1, y1, x2, y2
            if ann.polygon_points:
                for pt in ann.polygon_points:
                    pt["x"], pt["y"] = flip_point_horizontal(
                        pt["x"], pt["y"], img_w
                    )
                ann.update_bounding_box_from_polygon()

    def _remap_annotations_flip_v(self, img_w: int, img_h: int) -> None:
        """垂直翻转后重映射标注坐标（含多边形顶点）."""
        for ann in self._image_item.annotations:
            x1, y1, x2, y2 = flip_vertical(
                ann.x1, ann.y1, ann.x2, ann.y2, img_w, img_h
            )
            ann.x1, ann.y1, ann.x2, ann.y2 = x1, y1, x2, y2
            if ann.polygon_points:
                for pt in ann.polygon_points:
                    pt["x"], pt["y"] = flip_point_vertical(
                        pt["x"], pt["y"], img_h
                    )
                ann.update_bounding_box_from_polygon()


def generate_downsampled_copy(
    src_path: str, cache_dir: str, max_dim: int = 2000
) -> Optional[str]:
    """为超大图生成高保真降采样副本.

    第四章 NFR-4 中的超大图分级降采样渲染管线：
    检测到导入图片的单边像素超过 4000 时，生成最大单边限制为 2000 的降采样副本.

    Args:
        src_path: 原图绝对路径.
        cache_dir: 缓存目录路径.
        max_dim: 降采样后的最大单边尺寸，默认 2000.

    Returns:
        Optional[str]: 降采样副本的路径；若无需降采样或失败返回 None.
    """
    try:
        import cv2
    except ImportError:
        return None

    image = cv2.imread(src_path, cv2.IMREAD_COLOR)
    if image is None:
        return None

    h, w = image.shape[:2]
    max_side = max(w, h)

    if max_side <= 4000:
        return None  # 不需要降采样

    scale = max_dim / max_side
    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

    os.makedirs(cache_dir, exist_ok=True)
    basename = os.path.basename(src_path)
    name, ext = os.path.splitext(basename)
    dst_path = os.path.join(cache_dir, f"{name}_pyramid{ext}")

    cv2.imwrite(dst_path, resized)
    return dst_path
