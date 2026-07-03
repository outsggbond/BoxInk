"""Background image import and thumbnail generation workers.

Offloads blocking file I/O—MD5 hashing, file copying, and thumbnail generation—
to QThread subclasses so the UI stays responsive during batch image import.

Key classes:
    ImportWorker(QThread)
        Iterates over a list of file paths, computes each file's MD5, skips
        duplicates (comparing against a caller-supplied set of existing hashes),
        copies the file into the project's images/ directory with its MD5 as the
        filename, and emits an ImageItem on success.  Progress and error signals
        keep the UI informed.

    ThumbnailWorker(QThread)
        Generates 120px-square thumbnail images for a list of ImageItems, caching
        them as PNG files under project/cache/.  Uses OpenCV's INTER_AREA
        interpolation for downscaling quality.  Skips already-cached thumbnails
        and silently ignores images whose source files are missing.

Data flow:
    - Depends on: data.image (ImageItem model), utils.file_io (safe_copy, get_md5,
      is_image_file, relative_path), PySide6.QtCore.QThread/Signal.
    - Depended on by: the import dialog / main window, which creates workers,
      connects signals to update progress bars and image lists, and pushes
      imported ImageItems into ProjectManager.current_project.image_list.

Design decisions / invariants:
    - Files are renamed to <MD5>.<ext> on import to avoid Unicode/path-length
      issues with Chinese filenames and to guarantee uniqueness.
    - MD5 duplicate detection uses the caller's existing_md5s set, which is
      mutated in-place so the main thread can piggyback on it for follow-up
      imports.
    - ThumbnailWorker does NOT emit progress per image to avoid signal-storm;
      it only emits thumbnail_ready for each completed image and finished at end.
    - Both workers are fire-and-forget from the UI perspective: they execute
      run() once and emit finished when done; they are not designed for pause/
      resume.
"""

import os
from typing import List

from PySide6.QtCore import QThread, Signal

from data.image import ImageItem
from utils.file_io import safe_copy, get_md5, is_image_file


class ImportWorker(QThread):
    """后台导入工作线程.

    在独立线程中执行图片复制和 MD5 计算，通过信号通知主线程进度和结果.

    Signals:
        progress: 发射当前进度 (current, total).
        image_imported: 每导入一张图片后发射 (ImageItem).
        finished_import: 全部完成后发射 (success_count).
        error_occurred: 单张导入失败时发射 (error_message).
    """

    progress = Signal(int, int)
    image_imported = Signal(object)  # ImageItem
    finished_import = Signal(int)
    error_occurred = Signal(str)

    def __init__(self, file_paths: List[str], images_dir: str, existing_md5s: set, parent=None):
        """初始化导入工作线程.

        Args:
            file_paths: 待导入图片的绝对路径列表.
            images_dir: 项目 images/ 目录的绝对路径.
            existing_md5s: 已存在的 MD5 哈希集合（用于去重）.
            parent: 父级 QObject.
        """
        super().__init__(parent)
        self._file_paths = file_paths
        self._images_dir = images_dir
        self._existing_md5s = existing_md5s

    def run(self) -> None:
        """在后台线程中执行导入流程."""
        imported = 0
        total = len(self._file_paths)

        for i, src_path in enumerate(self._file_paths):
            self.progress.emit(i + 1, total)

            if not os.path.isfile(src_path) or not is_image_file(src_path):
                continue

            try:
                # 计算完整 MD5
                full_md5 = get_md5(src_path)
                if full_md5 in self._existing_md5s:
                    continue

                # 复制文件（MD5 命名，一步到位）
                ext = os.path.splitext(src_path)[1].lower()
                dst_name = f"{full_md5}{ext}"
                dst_path = os.path.join(self._images_dir, dst_name)

                if not os.path.exists(dst_path):
                    import shutil
                    shutil.copy2(src_path, dst_path)

                # 创建 ImageItem
                from utils.file_io import relative_path
                # 获取项目目录（images_dir 的父目录）
                project_dir = os.path.dirname(self._images_dir)
                rel_path = relative_path(dst_path, project_dir)

                img = ImageItem(
                    id=full_md5,
                    name=dst_name,
                    local_path=rel_path,
                )
                self._existing_md5s.add(full_md5)
                self.image_imported.emit(img)
                imported += 1

            except Exception as e:
                self.error_occurred.emit(f"导入失败 {os.path.basename(src_path)}: {str(e)}")

        self.finished_import.emit(imported)


class ThumbnailWorker(QThread):
    """后台缩略图生成工作线程.

    为图片生成 120×120 像素缩略图并缓存到 cache/ 目录.

    Signals:
        thumbnail_ready: 缩略图生成完成 (image_id, thumbnail_path).
        finished: 全部缩略图生成完成.
    """

    thumbnail_ready = Signal(str, str)
    finished = Signal()

    def __init__(self, image_items: list, project_dir: str, parent=None):
        """初始化缩略图工作线程.

        Args:
            image_items: 需要生成缩略图的 ImageItem 列表.
            project_dir: 项目根目录绝对路径.
            parent: 父级 QObject.
        """
        super().__init__(parent)
        self._image_items = image_items
        self._project_dir = project_dir
        self._cache_dir = os.path.join(project_dir, "cache")

    def run(self) -> None:
        """在后台线程中生成缩略图."""
        os.makedirs(self._cache_dir, exist_ok=True)

        for img_item in self._image_items:
            try:
                src_path = os.path.join(self._project_dir, img_item.local_path)
                if not os.path.exists(src_path):
                    continue

                thumb_name = f"{img_item.id}_thumb.png"
                thumb_path = os.path.join(self._cache_dir, thumb_name)

                if os.path.exists(thumb_path):
                    self.thumbnail_ready.emit(img_item.id, thumb_path)
                    continue

                # 使用 OpenCV 生成缩略图（若不可用则跳过）
                try:
                    import cv2
                    image = cv2.imread(src_path, cv2.IMREAD_COLOR)
                    if image is None:
                        continue
                    h, w = image.shape[:2]
                    scale = 120.0 / max(w, h)
                    new_w = int(w * scale)
                    new_h = int(h * scale)
                    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
                    cv2.imwrite(thumb_path, resized)
                    self.thumbnail_ready.emit(img_item.id, thumb_path)
                except ImportError:
                    # OpenCV 不可用，直接跳过缩略图生成
                    pass

            except Exception:
                continue

        self.finished.emit()
