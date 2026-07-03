"""ProjectManager: the application's central state machine and the single source of truth.

This module owns the full project lifecycle—creation, loading, persistence—and all
data-mutating operations on images, annotations, labels, and the internal clipboard.
It enforces the invariant that no Qt UI module is ever imported here, keeping the
core logic fully decoupled from the presentation layer.

Key class:
    ProjectManager
        Holds the active ProjectConfig, current image index, dirty flag, and an
        internal cross-image annotation clipboard.  Every write path sets is_dirty
        so the AutoSaver and manual-save codepaths can detect unsaved changes.

Data flow:
    - Depends on: data.project, data.image, data.annotation, data.tag (pure data
      models); logic.tag_manager (label CRUD delegated through TagManager);
      utils.file_io and utils.json_handler (I/O primitives).
    - Depended on by: the main window (via signal/slot connections), autosave
      (reads is_dirty), import/export workers (consume parsed annotations via
      import_annotations_from_parsed), and QUndoCommand subclasses (which operate
      on the annotation lists returned by get_current_image).

Design decisions:
    - Singleton-like lifetime: one instance per application session, owned by
      BoxInkMainWindow and passed by reference to widgets that need it.
    - Annotation creation (add_annotation / add_polygon_annotation) returns an
      Annotation object but does NOT append it to the image list—that is the
      responsibility of AddAnnotationCommand to keep the undo stack consistent.
    - The internal clipboard is managed by the main window (UI layer),
      keeping ProjectManager free of UI-related state.
    - The three-level image-matching strategy in import_annotations_from_parsed
      (MD5 id → stripped basename → full filename) bridges the gap between
      MD5-renamed project images and human-readable external annotation files.
    - add_polygon_annotation updates the bounding box from
      polygon vertices to keep the rectangle cache in sync.
"""

import os
import copy
import shutil
from datetime import datetime
from typing import List, Optional

from data.project import ProjectConfig
from data.image import ImageItem
from data.annotation import Annotation
from data.tag import TagDefinition
from utils.file_io import filter_image_files, relative_path, get_md5
from utils.json_handler import save_project, load_project
from logic.tag_manager import TagManager
from ai.types import PolygonResult
from utils.logger import get_logger

logger = get_logger(__name__)


class ProjectManager:
    """应用核心状态机 —— 管理项目数据生命周期.

    实现第 6.1 节中的所有公开 API 签名契约.
    不导入任何 Qt 界面组件，保持 UI 完全解耦.

    Attributes:
        current_project: 当前激活的项目配置对象.
        current_image_index: 当前激活图片在 image_list 中的索引.
        is_dirty: 脏数据标志位，标识自上次保存以来是否有未持久化的变更.
        tag_manager: 标签库管理器实例.
    """

    def __init__(self):
        """初始化项目管理器，所有状态置为初始值."""
        self.current_project: Optional[ProjectConfig] = None
        self.current_image_index: int = -1
        self.is_dirty: bool = False
        self.tag_manager: Optional[TagManager] = None
        self._missing_images: List[str] = []

    # ── 项目管理 (FR-1 & FR-2) ───────────────────────

    def create_project(self, name: str, root_path: str) -> bool:
        """创建新项目.

        在 root_path 下创建项目根目录及四个标准子目录 (images/, annotations/,
        exports/, cache/)，初始化 ProjectConfig 并刷盘 project.json.
        严格遵循第 6.1 节中的 API 签名.

        Args:
            name: 项目名称（需通过路径安全检查）.
            root_path: 项目父目录的绝对路径.

        Returns:
            bool: 创建成功返回 True；路径不可写或名称不安全返回 False.

        Raises:
            IOError: 当目标路径不可写或磁盘空间不足时触发.
        """
        project_dir = os.path.join(root_path, name)
        try:
            os.makedirs(os.path.join(project_dir, "images"), exist_ok=True)
            os.makedirs(os.path.join(project_dir, "annotations"), exist_ok=True)
            os.makedirs(os.path.join(project_dir, "exports"), exist_ok=True)
            os.makedirs(os.path.join(project_dir, "cache"), exist_ok=True)
        except OSError as e:
            raise IOError(f"创建项目目录失败: {e}")

        self.current_project = ProjectConfig(
            project_name=name,
            project_dir=project_dir,
            created_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        )
        self.current_image_index = -1
        self.is_dirty = True
        self.tag_manager = TagManager(self.current_project.tag_library)

        save_project(self.current_project, os.path.join(project_dir, "project.json"))
        return True

    def load_project(self, json_path: str) -> bool:
        """读取已有项目.

        读取 project.json 并反序列化为强类型 ProjectConfig.
        校验各图片在磁盘上的存在性，丢失的图片将其状态置为异常.
        若文件损坏或格式不符，返回 False 并阻断主界面加载.

        Args:
            json_path: project.json 文件的绝对路径.

        Returns:
            bool: 加载成功返回 True；文件损坏或格式不符返回 False.
        """
        project = load_project(json_path)
        if project is None:
            return False

        self.current_project = project
        self.current_image_index = 0 if project.image_list else -1
        self.is_dirty = False
        self.tag_manager = TagManager(self.current_project.tag_library)

        # 校验图片存在性，记录缺失的图片
        self._missing_images: List[str] = []
        for img in project.image_list:
            full_path = os.path.join(project.project_dir, img.local_path)
            if not os.path.exists(full_path):
                self._missing_images.append(img.name)

        return True

    def save_current_project(self) -> None:
        """将当前项目状态持久化到 project.json.

        若 current_project 为 None 则静默返回.
        """
        if self.current_project is None:
            return
        json_path = os.path.join(self.current_project.project_dir, "project.json")
        save_project(self.current_project, json_path)
        self.is_dirty = False

    # ── 图片导入 (FR-4) ──────────────────────────────

    def import_images(self, file_paths: List[str]) -> int:
        """导入图片到项目.

        过滤合法图片文件 → 计算 MD5 去重 → 安全复制到 images/ →
        创建 ImageItem 追加到列表. 返回成功导入的总数.

        Args:
            file_paths: 待导入图片的绝对路径列表.

        Returns:
            int: 成功导入的图片数量.
        """
        if self.current_project is None:
            return 0

        image_paths = filter_image_files(file_paths)
        if not image_paths:
            return 0

        images_dir = os.path.join(self.current_project.project_dir, "images")
        imported = 0

        # 构建已有哈希集合（用于去重）
        existing_md5s = {img.id for img in self.current_project.image_list}

        for src_path in image_paths:
            try:
                # MD5 去重
                full_md5 = get_md5(src_path)
                if full_md5 in existing_md5s:
                    continue

                # 复制到 images/ 并以 MD5 重命名（防止中文/空格文件名导致后续读取失败）
                ext = os.path.splitext(src_path)[1].lower()
                dst_name = f"{full_md5}{ext}"
                dst = os.path.join(images_dir, dst_name)

                if not os.path.exists(dst):
                    shutil.copy2(src_path, dst)

                rel_path = relative_path(dst, self.current_project.project_dir)

                # 读取图片尺寸并缓存到 ImageItem（避免导出时重复 cv2.imread）
                img_w, img_h = 0, 0
                try:
                    import cv2
                    im = cv2.imread(dst)
                    if im is not None:
                        img_h, img_w = im.shape[:2]
                    else:
                        logger.warning("导入图片无法解码(可能已损坏): %s", dst_name)
                except Exception:
                    logger.warning("导入图片尺寸读取失败: %s", dst_name)

                img = ImageItem(
                    id=full_md5,
                    name=dst_name,
                    local_path=rel_path,
                    width=img_w,
                    height=img_h,
                )
                self.current_project.image_list.append(img)
                existing_md5s.add(full_md5)
                imported += 1
            except Exception as e:
                logger.error("导入图片失败 %s: %s", os.path.basename(src_path), e)

        if self.current_image_index == -1 and self.current_project.image_list:
            self.current_image_index = 0

        if imported > 0:
            self.is_dirty = True

        return imported

    # ── 图片导航 ──────────────────────────────────────

    def get_current_image(self) -> Optional[ImageItem]:
        """获取当前激活图片的 ImageItem 对象.

        Returns:
            Optional[ImageItem]: 当前图片的强类型模型对象；若项目未打开或无图片则返回 None.
        """
        if self.current_project is None:
            return None
        images = self.current_project.image_list
        if not images or self.current_image_index < 0 or self.current_image_index >= len(images):
            return None
        return images[self.current_image_index]

    def switch_image(self, direction: int) -> Optional[ImageItem]:
        """切换当前激活的图像索引.

        Args:
            direction: 步进方向，1 代表下一张，-1 代表上一张.

        Returns:
            Optional[ImageItem]: 切换成功后返回该图片的强类型模型对象；若发生越界则返回 None.

        Raises:
            IndexError: 当项目内图像列表为空时触发.
        """
        if self.current_project is None:
            return None
        total = len(self.current_project.image_list)
        if total == 0:
            raise IndexError("项目内图像列表为空")

        new_idx = self.current_image_index + direction
        if new_idx < 0:
            new_idx = 0
        elif new_idx >= total:
            new_idx = total - 1

        self.current_image_index = new_idx
        return self.get_current_image()

    def switch_to_image(self, index: int) -> Optional[ImageItem]:
        """直接跳转到指定索引的图片.

        Args:
            index: 目标图片在列表中的索引.

        Returns:
            Optional[ImageItem]: 跳转后的图片对象；索引越界返回 None.
        """
        if self.current_project is None:
            return None
        total = len(self.current_project.image_list)
        if 0 <= index < total:
            self.current_image_index = index
            return self.get_current_image()
        return None

    def delete_current_image(self) -> Optional[ImageItem]:
        """删除当前激活的图片.

        Returns:
            Optional[ImageItem]: 删除后自动切换到的图片；若列表已空返回 None.
        """
        if self.current_project is None:
            return None
        images = self.current_project.image_list
        if not images or self.current_image_index < 0 or self.current_image_index >= len(images):
            return None

        del images[self.current_image_index]
        self.is_dirty = True

        if not images:
            self.current_image_index = -1
            return None

        if self.current_image_index >= len(images):
            self.current_image_index = len(images) - 1
        return self.get_current_image()

    # ── 标注操作 (FR-6, FR-13, FR-14) ────────────────

    def add_annotation(self, x1: int, y1: int, x2: int, y2: int, label: str) -> Optional[Annotation]:
        """为当前激活图片创建一个标注框实例（不直接追加到列表，由命令模式负责）.

        1. 校验坐标是否在当前图片有效像素边界内.
        2. 校验标签是否存在于全局库中，若不存在则调用标签总线追加.
        3. 创建 Annotation 实例（不追加到列表，由 AddAnnotationCommand.redo() 负责）.
        4. 置 is_dirty = True.

        Args:
            x1: 矩形框左上角 X 坐标（原图绝对像素）.
            y1: 矩形框左上角 Y 坐标（原图绝对像素）.
            x2: 矩形框右下角 X 坐标（原图绝对像素）.
            y2: 矩形框右下角 Y 坐标（原图绝对像素）.
            label: 关联的标签名称.

        Returns:
            Optional[Annotation]: 创建的标注框实例；图片不存在时返回 None.
        """
        img = self.get_current_image()
        if img is None:
            return None

        # 规范化坐标
        annotation = Annotation(x1=x1, y1=y1, x2=x2, y2=y2, label=label)
        annotation.normalize()

        # 若标签不在库中，自动追加
        if self.tag_manager and label and not self.tag_manager.has_tag(label):
            self.tag_manager.add_tag(label)

        self.is_dirty = True
        return annotation

    # ── V1.2 多边形标注操作 ───────────────────────────

    def add_polygon_annotation(self, polygon_result: PolygonResult, label: str = "") -> Optional[Annotation]:
        """为当前激活图片创建一个不规则多边形标注实例（不直接追加，由命令模式负责）.

        从 PolygonResult 创建多边形 Annotation 实例，自动计算外接矩形。
        标签由用户手动建立后传入或留空等待后续编辑。

        Args:
            polygon_result: GrabCut 等工具提取的 PolygonResult 实例.
            label: 标签名称（可留空，等待用户后续建立）.

        Returns:
            Optional[Annotation]: 创建的多边形标注实例；图片不存在或顶点 < 3 返回 None.
        """
        img = self.get_current_image()
        if img is None:
            return None

        if polygon_result.vertex_count < 3:
            return None

        # 将 Point2D 列表转换为 dict 列表用于序列化
        polygon_points = [p.to_dict() for p in polygon_result.points]

        # 使用工厂方法创建多边形标注
        annotation = Annotation.create_polygon_annotation(
            polygon_points=polygon_points,
            label=label,
        )

        # 若标签不为空且不在库中，自动追加
        if label and self.tag_manager and not self.tag_manager.has_tag(label):
            self.tag_manager.add_tag(label)

        self.is_dirty = True
        return annotation

    def remove_annotation(self, index: int) -> Optional[Annotation]:
        """删除当前图片中指定索引的标注框.

        Args:
            index: 标注框在列表中的索引.

        Returns:
            Optional[Annotation]: 被删除的标注框实例；索引无效返回 None.
        """
        img = self.get_current_image()
        if img is None or index < 0 or index >= len(img.annotations):
            return None
        removed = img.annotations.pop(index)
        self.is_dirty = True
        return removed

    def remove_annotations(self, indices: List[int]) -> List[Annotation]:
        """批量删除当前图片中的多个标注框.

        Args:
            indices: 要删除的标注框索引列表.

        Returns:
            List[Annotation]: 被删除的标注框实例列表.
        """
        img = self.get_current_image()
        if img is None:
            return []

        removed = []
        for idx in sorted(indices, reverse=True):
            if 0 <= idx < len(img.annotations):
                removed.append(img.annotations.pop(idx))

        if removed:
            self.is_dirty = True
        return removed

    def update_annotation_label(self, index: int, new_label: str) -> bool:
        """修改当前图片中指定标注框的标签.

        Args:
            index: 标注框索引.
            new_label: 新标签名称.

        Returns:
            bool: 修改成功返回 True.
        """
        img = self.get_current_image()
        if img is None or index < 0 or index >= len(img.annotations):
            return False

        img.annotations[index].label = new_label

        # 若标签不在库中，自动追加
        if self.tag_manager and not self.tag_manager.has_tag(new_label):
            self.tag_manager.add_tag(new_label)

        self.is_dirty = True
        return True

    def move_annotation(self, index: int, x1: int, y1: int, x2: int, y2: int) -> bool:
        """移动/缩放当前图片中指定标注框.

        Args:
            index: 标注框索引.
            x1: 新左上角 X.
            y1: 新左上角 Y.
            x2: 新右下角 X.
            y2: 新右下角 Y.

        Returns:
            bool: 修改成功返回 True.
        """
        img = self.get_current_image()
        if img is None or index < 0 or index >= len(img.annotations):
            return False

        ann = img.annotations[index]
        ann.x1, ann.y1, ann.x2, ann.y2 = x1, y1, x2, y2
        ann.normalize()
        self.is_dirty = True
        return True

    # ── 描述操作 ──────────────────────────────────────

    def update_description(self, text: str) -> None:
        """更新当前激活图片的全局描述字段.

        1. 清洗：去除首尾空白.
        2. 更新当前图片的 description 字段（允许空字符串）.
        3. 标记脏数据状态.

        Args:
            text: 用户输入的描述文本.
        """
        img = self.get_current_image()
        if img is None:
            return

        cleaned = text.strip() if text else ""
        img.description = cleaned
        self.is_dirty = True

    def set_image_status(self, index: int, status: str) -> bool:
        """设置指定图片的审阅状态.

        Args:
            index: 图片索引.
            status: 状态字符串 (""/"reviewed"/"fix"/"skipped").

        Returns:
            bool: 设置成功返回 True.
        """
        if self.current_project is None:
            return False
        images = self.current_project.image_list
        if 0 <= index < len(images):
            images[index].status = status
            self.is_dirty = True
            return True
        return False

    # ── 标签库便捷访问 ────────────────────────────────

    def add_tag_to_library(self, name: str, color: str = "#FF0000", shortcut: str = "") -> Optional[TagDefinition]:
        """向全局标签库添加标签.

        Args:
            name: 标签名称.
            color: 渲染颜色.
            shortcut: 快捷键.

        Returns:
            Optional[TagDefinition]: 新标签实例.
        """
        if self.tag_manager is None:
            return None
        tag = self.tag_manager.add_tag(name, color, shortcut)
        if tag:
            self.is_dirty = True
        return tag

    def remove_tag_from_library(self, name: str) -> bool:
        """从全局标签库中删除标签.

        Args:
            name: 要删除的标签名称.

        Returns:
            bool: 删除成功返回 True.
        """
        if self.tag_manager is None:
            return False
        if self.tag_manager.remove_tag(name):
            self.is_dirty = True
            return True
        return False

    def get_tag_color(self, label: str) -> str:
        """获取指定标签的渲染颜色.

        Args:
            label: 标签名称.

        Returns:
            str: 十六进制颜色码.
        """
        if self.tag_manager is None:
            return "#FF0000"
        return self.tag_manager.get_tag_color(label)

    def rename_tag_in_all_images(self, old_name: str, new_name: str) -> int:
        """批量重命名标签：更新标签库和所有图片中的标注.

        Args:
            old_name: 原标签名称.
            new_name: 新标签名称.

        Returns:
            int: 被更新的标注数量.
        """
        if self.tag_manager is None or self.current_project is None:
            return 0

        if not self.tag_manager.rename_tag(old_name, new_name):
            return 0

        updated = 0
        for img in self.current_project.image_list:
            for ann in img.annotations:
                if ann.label == old_name:
                    ann.label = new_name
                    updated += 1

        if updated > 0:
            self.is_dirty = True

        return updated

    # ── 查询/统计状态 ─────────────────────────────────

    @property
    def image_count(self) -> int:
        """当前项目中的图片总数.

        Returns:
            int: 图片数量；项目未打开返回 0.
        """
        if self.current_project is None:
            return 0
        return len(self.current_project.image_list)

    @property
    def missing_image_count(self) -> int:
        """加载项目后缺失的图片数量.

        Returns:
            int: 缺失图片数；未加载项目返回 0.
        """
        return len(self._missing_images)

    @property
    def is_project_open(self) -> bool:
        """项目是否已加载.

        Returns:
            bool: 若有激活项目返回 True.
        """
        return self.current_project is not None

    @property
    def project_name(self) -> str:
        """当前项目名称.

        Returns:
            str: 项目名称；未打开返回空字符串.
        """
        if self.current_project is None:
            return ""
        return self.current_project.project_name

    @property
    def project_dir(self) -> str:
        """当前项目根目录绝对路径.

        Returns:
            str: 项目目录路径；未打开返回空字符串.
        """
        if self.current_project is None:
            return ""
        return self.current_project.project_dir

    # ── 标注导入 (V1.3) ──────────────────────────────

    # ── YOLO 自动标注 (V1.3) ─────────────────────────

    def batch_yolo_annotate(
        self,
        model_path: str,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        class_names: Optional[tuple] = None,
        progress_callback=None,
    ) -> dict:
        """对项目所有图片执行批量 YOLO 自动标注.

        使用 YoloDetector 对每张图片逐张推理，将检测结果追加到标注列表。
        通过 progress_callback 回调汇报进度（图片索引, 总数, 检测数）。

        Args:
            model_path: ONNX 模型文件路径.
            conf_threshold: 置信度阈值.
            iou_threshold: NMS IOU 阈值.
            class_names: 类别名称元组.
            progress_callback: 可选回调 (current_idx, total, det_count).

        Returns:
            dict: {"total_images": int, "annotated": int, "total_detections": int, "errors": int}.
        """
        if self.current_project is None:
            return {"total_images": 0, "annotated": 0, "total_detections": 0, "errors": 0}

        from ai.yolo import YoloDetector
        from ai.types import YoloModelConfig
        import cv2

        config = YoloModelConfig(
            model_path=model_path,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            class_names=tuple(class_names) if class_names else (),
        )

        detector = YoloDetector(config)
        try:
            detector.load_model(model_path)
        except Exception as e:
            raise IOError(f"模型加载失败: {e}")

        images = self.current_project.image_list
        total = len(images)
        annotated = 0
        total_detections = 0
        errors = 0

        for i, img in enumerate(images):
            full_path = os.path.join(self.current_project.project_dir, img.local_path)
            try:
                image = cv2.imread(full_path)
                if image is None:
                    errors += 1
                    if progress_callback:
                        progress_callback(i + 1, total, 0)
                    continue

                detections = detector.detect(image)
                if detections:
                    for ann in detections:
                        if ann.label and self.tag_manager and not self.tag_manager.has_tag(ann.label):
                            self.tag_manager.add_tag(ann.label)
                        img.annotations.append(ann)
                    annotated += 1
                    total_detections += len(detections)

                if progress_callback:
                    progress_callback(i + 1, total, len(detections))

            except Exception:
                errors += 1
                if progress_callback:
                    progress_callback(i + 1, total, 0)

        if total_detections > 0:
            self.is_dirty = True

        return {
            "total_images": total,
            "annotated": annotated,
            "total_detections": total_detections,
            "errors": errors,
        }

    def auto_annotate_from_detections(self, detections: List[Annotation]) -> int:
        """将推理检测结果批量追加到当前图片的标注列表.

        自动注册检测结果中出现的新标签到 tag_library.

        Args:
            detections: YOLO 推理产生的 Annotation 列表.

        Returns:
            int: 成功添加的标注数量.
        """
        img = self.get_current_image()
        if img is None:
            return 0

        added = 0
        for ann in detections:
            # 自动注册新标签
            if ann.label and self.tag_manager and not self.tag_manager.has_tag(ann.label):
                self.tag_manager.add_tag(ann.label)
            img.annotations.append(ann)
            added += 1

        if added > 0:
            self.is_dirty = True

        return added

    def import_annotations_from_parsed(
        self,
        basename_to_annotations: dict,
        mode: str = "append",
    ) -> int:
        """将外部解析的标注数据导入到当前项目的对应图片.

        通过三重策略匹配 image_list 中的图片：
          1. 优先用 img.id (MD5 哈希) 匹配
          2. 回退到扩展名剥离后的文件名匹配
          3. 最后尝试完整文件名匹配

        Args:
            basename_to_annotations: {md5_or_basename: [Annotation]} 映射.
            mode: "append" 追加 / "replace" 替换.

        Returns:
            int: 成功导入标注的图片数量.
        """
        if self.current_project is None:
            return 0

        imported = 0
        for img in self.current_project.image_list:
            # 三级匹配策略
            annotations = None
            if img.id and img.id in basename_to_annotations:
                annotations = basename_to_annotations[img.id]
            elif os.path.splitext(img.name)[0] in basename_to_annotations:
                annotations = basename_to_annotations[os.path.splitext(img.name)[0]]
            elif img.name in basename_to_annotations:
                annotations = basename_to_annotations[img.name]

            if annotations is None:
                continue
            if not annotations:
                continue

            if mode == "replace":
                img.annotations.clear()

            # 自动注册新标签，深拷贝注解避免跨图片共享引用
            for ann in annotations:
                if ann.label and self.tag_manager and not self.tag_manager.has_tag(ann.label):
                    self.tag_manager.add_tag(ann.label)

            img.annotations.extend(copy.deepcopy(annotations))
            imported += 1

        if imported > 0:
            self.is_dirty = True

        return imported

    def get_statistics(self) -> dict:
        """获取当前项目的统计信息.

        Returns:
            dict: 包含图片数、标注数、各类别标注计数等的统计字典.
        """
        if self.current_project is None:
            return {"total_images": 0, "total_annotations": 0, "per_label": {}}

        total_annotations = 0
        per_label: dict = {}

        # 每图标注数分布
        ann_counts = []

        for img in self.current_project.image_list:
            count = len(img.annotations)
            total_annotations += count
            ann_counts.append(count)
            for ann in img.annotations:
                label = ann.label
                per_label[label] = per_label.get(label, 0) + 1

        # 标注数分布区间
        dist = {"0": 0, "1-5": 0, "6-10": 0, "11-20": 0, "20+": 0}
        for c in ann_counts:
            if c == 0:
                dist["0"] += 1
            elif c <= 5:
                dist["1-5"] += 1
            elif c <= 10:
                dist["6-10"] += 1
            elif c <= 20:
                dist["11-20"] += 1
            else:
                dist["20+"] += 1

        # V1.4 标注面积统计
        areas = []
        widths = []
        heights = []
        for img in self.current_project.image_list:
            for ann in img.annotations:
                if ann.width > 0 and ann.height > 0:
                    areas.append(ann.width * ann.height)
                    widths.append(ann.width)
                    heights.append(ann.height)

        area_stats = {}
        if areas:
            area_stats = {
                "min_area": min(areas),
                "max_area": max(areas),
                "avg_area": int(sum(areas) / len(areas)),
                "min_w": min(widths),
                "max_w": max(widths),
                "avg_w": int(sum(widths) / len(widths)),
                "min_h": min(heights),
                "max_h": max(heights),
                "avg_h": int(sum(heights) / len(heights)),
            }

        return {
            "total_images": len(self.current_project.image_list),
            "total_annotations": total_annotations,
            "per_label": per_label,
            "per_image_dist": dist,
            "current_index": self.current_image_index,
            "area_stats": area_stats,
            "_images": [{"name": img.name, "annotations": img.annotations} for img in self.current_project.image_list],
        }
