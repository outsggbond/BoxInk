import os
import copy
from typing import Optional

from PySide6.QtWidgets import (
    QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
    QFileDialog, QMenuBar, QMenu, QToolBar, QStatusBar, QTabWidget,
    QApplication, QMessageBox, QLabel, QPushButton, QLineEdit,
    QComboBox, QDialog, QHeaderView, QInputDialog, QPlainTextEdit,
    QTableWidget, QTableWidgetItem, QTextEdit, QRadioButton,
    QSpinBox, QSlider, QCheckBox, QScrollArea, QFormLayout,
    QGridLayout, QDialogButtonBox, QColorDialog, QListWidget,
    QListWidgetItem, QFrame, QSizePolicy,
)
from PySide6.QtCore import Qt, Signal, QTimer, QThread
from PySide6.QtGui import (
    QAction, QKeySequence, QPixmap, QUndoStack, QKeyEvent, QCloseEvent, QColor,
    QBrush, QLinearGradient,
)

from ui.canvas import AnnotationCanvas
from ui.sidebar import ImageSidebar, TagManagementPanel, AnnotationListPanel, ImageInfoPanel, HistoryPanel, HistogramPanel, AnnotationTemplatePanel
from ui.bottom_panel import ImageDescriptionPanel
from ui.statistics_panel import StatisticsPanel
from ui.dialogs import (
    LabelInputDialog, ProjectNameDialog, ExportConfigDialog, AddTagDialog,
    ImportAnnotationsDialog, AugmentationDialog, BatchYoloDialog,
    BrightnessContrastDialog, StatisticsExportDialog, TrainingDialog,
    show_info, show_warning, show_error, confirm_delete,
)
from logic.preprocess import PreprocessWorker
from logic.dataset_validator import DatasetValidator
from ai.yolo import YoloInferenceWorker, load_class_names_from_file
from ai.augmentation import AugmentationWorker
from logic.import_service import ThumbnailWorker
from ai.types import YoloModelConfig
from ai.tiling import TilingEngine
from ai.types import TilingConfig
from logic.manager import ProjectManager
from logic.command import (
    AddAnnotationCommand, DeleteAnnotationCommand,
    MoveAnnotationCommand, EditLabelCommand,
)
from data.annotation import Annotation
from logic.export import export_all_formats
from logic.autosave import AutoSaver
from utils.file_io import validate_path_safety
from utils.app_config import AppConfig
from utils.constants import MAX_UNDO_STEPS, DEFAULT_AUTOSAVE_INTERVAL_MS, DEFAULT_WINDOW_WIDTH, DEFAULT_WINDOW_HEIGHT
from core.plugin_manager import PluginManager
from core.plugin_hooks import PluginHooks


class BoxInkMainWindow(QMainWindow):
    """BoxInk V1.3 主窗口 —— 组件总装与信号槽中枢.

    死守四层解耦 (UI-Logic-Data-Utils) 的单向流架构：
    - UI 层负责渲染和事件捕获，通过信号投递给逻辑层
    - 逻辑层负责计算和数据修改
    - Data 层作为唯一可信数据源
    - 绝对不直接在 UI 中修改标注数据
    """

    # 内部信号
    _refresh_annotations = Signal()
    _refresh_sidebar = Signal()
    _refresh_tag_panel = Signal()
    _refresh_statistics = Signal()
    _load_image_to_ui = Signal()

    def __init__(self):
        """初始化主窗口，构建所有 UI 组件并绑定信号槽."""
        super().__init__()
        self.setWindowTitle("BoxInk V1.3 — 图像标注工具")
        self.setMinimumSize(DEFAULT_WINDOW_WIDTH, DEFAULT_WINDOW_HEIGHT)

        # ── 核心管理器 ──────────────────────────────
        self._manager = ProjectManager()
        self._undo_stack = QUndoStack(self)
        self._undo_stack.setUndoLimit(MAX_UNDO_STEPS)

        # 批量操作标志 —— 批量导入/增强/切片期间不记录 Undo
        self._batch_operation_in_progress: bool = False
        self._app_config = AppConfig()
        self._selected_annotation_index: int = -1
        self._clipboard_annotation: Optional[Annotation] = None

        # ── 状态栏显示配置 (必须在 _build_menu_bar 之前) ──
        self._status_show_filename: bool = True
        self._status_show_resolution: bool = True
        self._status_show_size: bool = True
        self._status_show_annotations: bool = True
        self._status_show_labels: bool = True
        self._status_show_progress: bool = True

        # ── 构建 UI ──────────────────────────────────
        self._build_central_area()   # 必须先创建 _canvas
        self._build_menu_bar()       # 菜单引用 _canvas
        self._build_toolbar()
        self._build_status_bar()
        self._build_welcome_screen()

        # ── 插件系统 (V1.4) ───────────────────────────
        from core.app_context import AppContext
        plugin_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "plugins")
        self._app_context = AppContext(self, None)  # PluginManager 稍后设置
        self._plugin_manager = PluginManager(plugin_dir, self._app_context)
        self._app_context._plugin_manager = self._plugin_manager
        self._plugin_manager.load_all_plugins()

        # ── 自动保存 ─────────────────────────────────
        self._autosaver = AutoSaver(
            save_callback=self._on_auto_save,
            dirty_check=lambda: self._manager.is_dirty,
            interval_ms=DEFAULT_AUTOSAVE_INTERVAL_MS,
            parent=self,
        )
        self._autosaver.start()

        # ── V1.3 标注导入 Worker ────────────────────
        self._annotation_import_worker: Optional[AnnotationImportWorker] = None

        # ── V1.3 YOLO 推理 Worker ────────────────────
        self._yolo_worker: Optional[YoloInferenceWorker] = None

        # ── V1.3 预处理 Worker ──────────────────────
        self._preprocess_worker: Optional[PreprocessWorker] = None

        # ── V1.3 GrabCut 分割 ─────────────────────
        self._grabcut_engine: Optional[GrabCutEngine] = None
        self._grabcut_strokes: list = []

        # ── V1.3 数据增强 Worker ────────────────────
        self._augmentation_worker: Optional[AugmentationWorker] = None

        # ── V1.3 导出后台线程 ─────────────────────
        self._export_worker_thread: Optional[_ExportThread] = None

        # ── V1.3 缩略图 Worker ────────────────────
        self._thumbnail_worker: Optional[ThumbnailWorker] = None

        # ── 撤销栈干净状态追踪 ───────────────────────
        self._undo_stack_clean_index: int = 0

        # ── 信号槽绑定 ───────────────────────────────
        self._bind_signals()

        # ── V1.4 批量 YOLO Worker ─────────────────────
        self._batch_yolo_worker = None

        # ── V1.4 拖拽导入支持 ──────────────────────────
        self.setAcceptDrops(True)

        # ── V1.4 标注后自动切换下一张 ────────────────────
        self._auto_advance_enabled: bool = False

        # ── V1.4 自动沿用上次标签 ────────────────────────
        self._auto_apply_last_label: bool = False
        self._last_used_label: str = ""

        # ── V1.4 最近使用标签 ───────────────────────────
        self._recent_labels: list = []

        # ── V1.4 全屏模式 ───────────────────────────────
        self._is_fullscreen: bool = False

        # ── V1.4 图片缩放记忆 ───────────────────────────
        self._zoom_memory: dict = {}  # {image_index: (zoom_level, scroll_x, scroll_y)}

        # ── V1.4 标注历史版本 ───────────────────────────
        self._annotation_versions: dict = {}  # {image_index: [version1, version2, ...]}
        self._max_versions: int = 3

        # ── 初始状态 ─────────────────────────────────
        self._update_ui_state()

        # ── 延迟加载最近项目 ──────────────────────────
        self._restore_recent_projects_timer = QTimer(self)
        self._restore_recent_projects_timer.setSingleShot(True)
        self._restore_recent_projects_timer.timeout.connect(
            self._restore_recent_projects_on_startup
        )
        self._restore_recent_projects_timer.start(500)  # 延迟 500ms

    # ═══════════════════════════════════════════════════════
    #  UI 构建
    # ═══════════════════════════════════════════════════════

    def _build_menu_bar(self) -> None:
        """构建菜单栏."""
        menubar = self.menuBar()

        # ── 文件菜单 ────────────────────────────────
        file_menu = menubar.addMenu("文件(&F)")

        new_action = QAction("新建项目(&N)", self)
        new_action.setShortcut(QKeySequence("Ctrl+N"))
        new_action.triggered.connect(self._on_new_project)
        file_menu.addAction(new_action)

        open_action = QAction("打开项目(&O)", self)
        open_action.setShortcut(QKeySequence("Ctrl+O"))
        open_action.triggered.connect(self._on_open_project)
        file_menu.addAction(open_action)

        # ── 最近打开的项目 ──────────────────────────
        self._recent_menu = file_menu.addMenu("最近打开的项目(&R)")
        self._recent_menu.setToolTip("快速打开最近使用过的项目")
        self._refresh_recent_projects_menu()

        file_menu.addSeparator()

        import_action = QAction("导入图片(&I)", self)
        import_action.setShortcut(QKeySequence("Ctrl+I"))
        import_action.triggered.connect(self._on_import_images)
        file_menu.addAction(import_action)

        import_ann_action = QAction("导入标注...", self)
        import_ann_action.setToolTip("从 YOLO / VOC / COCO 格式反向导入标注数据")
        import_ann_action.triggered.connect(self._on_import_annotations)
        file_menu.addAction(import_ann_action)

        file_menu.addSeparator()

        save_action = QAction("保存项目(&S)", self)
        save_action.setShortcut(QKeySequence("Ctrl+S"))
        save_action.triggered.connect(self._on_manual_save)
        file_menu.addAction(save_action)

        backup_action = QAction("备份项目...", self)
        backup_action.setToolTip("将整个项目打包为 .zip 存档")
        backup_action.triggered.connect(self._on_backup_project)
        file_menu.addAction(backup_action)

        export_action = QAction("导出数据(&E)...", self)
        export_action.setShortcut(QKeySequence("Ctrl+E"))
        export_action.triggered.connect(self._on_export)
        file_menu.addAction(export_action)

        export_stats_action = QAction("导出统计...", self)
        export_stats_action.setToolTip("导出项目统计信息为 CSV/JSON 格式")
        export_stats_action.triggered.connect(self._on_export_statistics)
        file_menu.addAction(export_stats_action)

        export_viz_action = QAction("导出可视化图片...", self)
        export_viz_action.setToolTip("将标注框/多边形绘制到图片上并保存")
        export_viz_action.triggered.connect(self._on_export_visualization)
        file_menu.addAction(export_viz_action)

        file_menu.addSeparator()

        merge_action = QAction("合并项目...", self)
        merge_action.setToolTip("将另一个项目的标注导入到当前项目")
        merge_action.triggered.connect(self._on_merge_project)
        file_menu.addAction(merge_action)

        html_action = QAction("导出 HTML 报告...", self)
        html_action.setToolTip("生成包含统计图表和标注预览的 HTML 报告")
        html_action.triggered.connect(self._on_export_html_report)
        file_menu.addAction(html_action)

        compare_project_action = QAction("项目对比...", self)
        compare_project_action.setToolTip("对比当前项目与另一个项目的标注差异")
        compare_project_action.triggered.connect(self._on_compare_projects)
        file_menu.addAction(compare_project_action)

        file_menu.addSeparator()

        # ── 幻灯片播放 ─────────────────────────────
        self._slideshow_timer = QTimer(self)
        self._slideshow_timer.setInterval(2000)
        self._slideshow_timer.timeout.connect(self._on_slideshow_tick)
        self._slideshow_active = False
        self._slideshow_paused = False
        self._slideshow_controls = self._build_slideshow_controls()
        self._slideshow_controls.setVisible(False)

        file_menu.addSeparator()

        exit_action = QAction("退出(&Q)", self)
        exit_action.setShortcut(QKeySequence("Ctrl+Q"))
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        # ── 编辑菜单 ────────────────────────────────
        edit_menu = menubar.addMenu("编辑(&E)")

        self._undo_action = self._undo_stack.createUndoAction(self, "撤销")
        self._undo_action.setShortcut(QKeySequence("Ctrl+Z"))
        edit_menu.addAction(self._undo_action)

        self._redo_action = self._undo_stack.createRedoAction(self, "重做")
        self._redo_action.setShortcut(QKeySequence("Ctrl+Y"))
        edit_menu.addAction(self._redo_action)

        edit_menu.addSeparator()

        copy_action = QAction("复制标注框(&C)", self)
        copy_action.setShortcut(QKeySequence("Ctrl+C"))
        copy_action.triggered.connect(self._on_copy_annotations)
        edit_menu.addAction(copy_action)

        paste_action = QAction("粘贴标注框(&V)", self)
        paste_action.setShortcut(QKeySequence("Ctrl+V"))
        paste_action.triggered.connect(self._on_paste_annotations)
        edit_menu.addAction(paste_action)

        edit_menu.addSeparator()

        delete_action = QAction("删除选中框", self)
        delete_action.setShortcut(QKeySequence("Delete"))
        delete_action.triggered.connect(self._on_delete_selected)
        edit_menu.addAction(delete_action)

        edit_menu.addSeparator()

        batch_label_action = QAction("批量更改标签...", self)
        batch_label_action.setToolTip("将当前图片中所有指定标签替换为新标签")
        batch_label_action.triggered.connect(self._on_batch_change_label)
        edit_menu.addAction(batch_label_action)

        crop_action = QAction("裁剪到选中标注", self)
        crop_action.setShortcut(QKeySequence("Ctrl+Shift+X"))
        crop_action.setToolTip("将图片裁剪到当前选中标注框的区域")
        crop_action.triggered.connect(self._on_crop_to_selection)
        edit_menu.addAction(crop_action)

        auto_adjust_action = QAction("自动调整选中框", self)
        auto_adjust_action.setShortcut(QKeySequence("Ctrl+Shift+A"))
        auto_adjust_action.setToolTip("根据边缘检测自动微调选中标注框位置")
        auto_adjust_action.triggered.connect(self._on_auto_adjust_selection)
        edit_menu.addAction(auto_adjust_action)

        copy_yolo_action = QAction("复制当前标注 (YOLO)", self)
        copy_yolo_action.setShortcut(QKeySequence("Ctrl+Shift+C"))
        copy_yolo_action.setToolTip("将当前图片的标注以 YOLO 格式复制到剪贴板")
        copy_yolo_action.triggered.connect(self._on_copy_yolo_annotations)
        edit_menu.addAction(copy_yolo_action)

        paste_yolo_action = QAction("粘贴 YOLO 标注", self)
        paste_yolo_action.setShortcut(QKeySequence("Ctrl+Shift+V"))
        paste_yolo_action.setToolTip("从剪贴板粘贴 YOLO 格式标注文本")
        paste_yolo_action.triggered.connect(self._on_paste_yolo_annotations)
        edit_menu.addAction(paste_yolo_action)

        copy_voc_action = QAction("复制当前标注 (VOC)", self)
        copy_voc_action.triggered.connect(self._on_copy_voc_annotations)
        edit_menu.addAction(copy_voc_action)

        copy_coco_action = QAction("复制当前标注 (COCO)", self)
        copy_coco_action.triggered.connect(self._on_copy_coco_annotations)
        edit_menu.addAction(copy_coco_action)

        annotation_action = QAction("添加批注...", self)
        annotation_action.setShortcut(QKeySequence("Ctrl+Shift+N"))
        annotation_action.setToolTip("在图片上添加浮动批注文字")
        annotation_action.triggered.connect(self._on_add_annotation_note)
        edit_menu.addAction(annotation_action)

        edit_menu.addSeparator()

        search_ann_action = QAction("搜索标注...", self)
        search_ann_action.setShortcut(QKeySequence("Ctrl+F"))
        search_ann_action.setToolTip("搜索并高亮显示指定标签的标注")
        search_ann_action.triggered.connect(self._on_search_annotations)
        edit_menu.addAction(search_ann_action)

        group_action = QAction("分组选中标注", self)
        group_action.setShortcut(QKeySequence("Ctrl+G"))
        group_action.setToolTip("将选中的多个标注关联为一组")
        group_action.triggered.connect(self._on_group_annotations)
        edit_menu.addAction(group_action)

        paste_image_action = QAction("粘贴图片", self)
        paste_image_action.setShortcut(QKeySequence("Ctrl+Shift+I"))
        paste_image_action.setToolTip("从剪贴板粘贴图片到项目")
        paste_image_action.triggered.connect(self._on_paste_image)
        edit_menu.addAction(paste_image_action)

        # ── 视图菜单 ────────────────────────────────
        view_menu = menubar.addMenu("视图(&V)")

        zoom_fit_action = QAction("适应窗口", self)
        zoom_fit_action.setShortcut(QKeySequence("Ctrl+0"))
        zoom_fit_action.triggered.connect(self._on_zoom_fit)
        view_menu.addAction(zoom_fit_action)

        zoom_in_action = QAction("放大", self)
        zoom_in_action.setShortcut(QKeySequence("Ctrl+="))
        zoom_in_action.triggered.connect(lambda: self._canvas.scale(1.2, 1.2))
        view_menu.addAction(zoom_in_action)

        zoom_out_action = QAction("缩小", self)
        zoom_out_action.setShortcut(QKeySequence("Ctrl+-"))
        zoom_out_action.triggered.connect(lambda: self._canvas.scale(1/1.2, 1/1.2))
        view_menu.addAction(zoom_out_action)

        zoom_1to1_action = QAction("原始大小 (1:1)", self)
        zoom_1to1_action.setShortcut(QKeySequence("Ctrl+1"))
        zoom_1to1_action.triggered.connect(self._on_zoom_1to1)
        view_menu.addAction(zoom_1to1_action)

        view_menu.addSeparator()

        self._auto_advance_action = QAction("标注后自动切换下一张", self)
        self._auto_advance_action.setCheckable(True)
        self._auto_advance_action.setChecked(False)
        self._auto_advance_action.triggered.connect(self._toggle_auto_advance)
        view_menu.addAction(self._auto_advance_action)

        self._crosshair_action = QAction("十字准星", self)
        self._crosshair_action.setCheckable(True)
        self._crosshair_action.setChecked(False)
        self._crosshair_action.setShortcut(QKeySequence("C"))
        self._crosshair_action.triggered.connect(self._toggle_crosshair)
        view_menu.addAction(self._crosshair_action)

        self._auto_label_action = QAction("自动沿用上次标签", self)
        self._auto_label_action.setCheckable(True)
        self._auto_label_action.setChecked(False)
        self._auto_label_action.setToolTip("启用后新标注自动使用上一次的标签，跳过输入弹窗")
        self._auto_label_action.triggered.connect(self._toggle_auto_label)
        view_menu.addAction(self._auto_label_action)

        self._grid_action = QAction("显示网格", self)
        self._grid_action.setCheckable(True)
        self._grid_action.setChecked(False)
        self._grid_action.setShortcut(QKeySequence("G"))
        self._grid_action.triggered.connect(self._toggle_grid)
        view_menu.addAction(self._grid_action)

        view_menu.addSeparator()

        fullscreen_action = QAction("全屏模式", self)
        fullscreen_action.setShortcut(QKeySequence("F11"))
        fullscreen_action.triggered.connect(self._toggle_fullscreen)
        view_menu.addAction(fullscreen_action)

        opacity_menu = view_menu.addMenu("标注透明度")
        for opacity in [20, 40, 60, 80]:
            action = QAction(f"{opacity}%", self)
            action.setCheckable(True)
            action.setChecked(opacity == 40)
            action.triggered.connect(lambda checked=False, o=opacity: self._set_annotation_opacity(o))
            opacity_menu.addAction(action)

        status_menu = view_menu.addMenu("状态栏显示")
        status_items = [
            ("文件名", "_status_show_filename"),
            ("分辨率", "_status_show_resolution"),
            ("文件大小", "_status_show_size"),
            ("标注数", "_status_show_annotations"),
            ("标签列表", "_status_show_labels"),
            ("图片进度", "_status_show_progress"),
        ]
        for label, attr in status_items:
            action = QAction(label, self)
            action.setCheckable(True)
            action.setChecked(getattr(self, attr))
            action.triggered.connect(lambda checked, a=attr: setattr(self, a, checked))
            status_menu.addAction(action)

        compare_action = QAction("对比模式", self)
        compare_action.setShortcut(QKeySequence("Ctrl+D"))
        compare_action.setCheckable(True)
        compare_action.setChecked(False)
        compare_action.triggered.connect(self._toggle_compare_mode)
        view_menu.addAction(compare_action)

        lr_compare_action = QAction("左右对比", self)
        lr_compare_action.setShortcut(QKeySequence("Ctrl+Shift+D"))
        lr_compare_action.triggered.connect(self._toggle_lr_compare)
        view_menu.addAction(lr_compare_action)

        view_menu.addSeparator()

        slideshow_action = QAction("幻灯片播放", self)
        slideshow_action.setShortcut(QKeySequence("Ctrl+P"))
        slideshow_action.triggered.connect(self._toggle_slideshow)
        view_menu.addAction(slideshow_action)

        view_menu.addSeparator()

        rotate_menu = view_menu.addMenu("旋转视图")
        for angle in [90, 180, 270]:
            action = QAction(f"{angle}°", self)
            action.triggered.connect(lambda checked=False, a=angle: self._rotate_view(a))
            rotate_menu.addAction(action)
        rotate_menu.addSeparator()
        self._rotation_bar_action = QAction("滑动旋转条", self)
        self._rotation_bar_action.setCheckable(True)
        self._rotation_bar_action.setChecked(False)
        self._rotation_bar_action.triggered.connect(self._toggle_rotation_bar)
        rotate_menu.addAction(self._rotation_bar_action)
        custom_rotate_action = QAction("任意角度...", self)
        custom_rotate_action.triggered.connect(self._rotate_view_custom)
        rotate_menu.addAction(custom_rotate_action)
        reset_rotate = QAction("重置旋转", self)
        reset_rotate.triggered.connect(lambda: self._rotate_view(0))
        rotate_menu.addAction(reset_rotate)

        rotate_canvas_menu = view_menu.addMenu("旋转画布")
        for angle in [90, 180, 270]:
            action = QAction(f"{angle}°", self)
            action.triggered.connect(lambda checked=False, a=angle: self._canvas.rotate(a))
            rotate_canvas_menu.addAction(action)
        rotate_canvas_menu.addSeparator()
        custom_canvas_action = QAction("任意角度...", self)
        custom_canvas_action.triggered.connect(self._rotate_canvas_custom)
        rotate_canvas_menu.addAction(custom_canvas_action)
        reset_canvas = QAction("重置", self)
        reset_canvas.triggered.connect(self._canvas.resetTransform)
        rotate_canvas_menu.addAction(reset_canvas)

        self._snap_action = QAction("吸附对齐 (10px)", self)
        self._snap_action.setCheckable(True)
        self._snap_action.setChecked(False)
        self._snap_action.triggered.connect(self._toggle_snap)
        view_menu.addAction(self._snap_action)

        bg_menu = view_menu.addMenu("画布背景色")
        bg_colors = {
            "深灰": QColor(30, 30, 34),
            "浅灰": QColor(120, 120, 120),
            "白色": QColor(255, 255, 255),
            "黑色": QColor(0, 0, 0),
        }
        for name, color in bg_colors.items():
            action = QAction(name, self)
            action.triggered.connect(lambda checked=False, c=color: self._canvas.set_background_color(c))
            bg_menu.addAction(action)

        self._rounded_action = QAction("圆角标注框", self)
        self._rounded_action.setCheckable(True)
        self._rounded_action.setChecked(False)
        self._rounded_action.triggered.connect(self._toggle_rounded_corners)
        view_menu.addAction(self._rounded_action)

        self._shadow_action = QAction("标注框阴影", self)
        self._shadow_action.setCheckable(True)
        self._shadow_action.setChecked(False)
        self._shadow_action.triggered.connect(self._toggle_shadow)
        view_menu.addAction(self._shadow_action)

        self._gradient_action = QAction("渐变色标注框", self)
        self._gradient_action.setCheckable(True)
        self._gradient_action.setChecked(False)
        self._gradient_action.triggered.connect(self._toggle_gradient)
        view_menu.addAction(self._gradient_action)

        label_pos_menu = view_menu.addMenu("标签位置")
        for pos, label in [("top", "上方"), ("bottom", "下方"), ("left", "左方"), ("right", "右方")]:
            action = QAction(label, self)
            action.setCheckable(True)
            action.setChecked(pos == "top")
            action.triggered.connect(lambda checked=False, p=pos: self._canvas.set_label_position(p))
            label_pos_menu.addAction(action)

        border_menu = view_menu.addMenu("边框样式")
        for style, label in [("solid", "实线"), ("dash", "虚线"), ("dot", "点线")]:
            action = QAction(label, self)
            action.setCheckable(True)
            action.setChecked(style == "solid")
            action.triggered.connect(lambda checked=False, s=style: self._canvas.set_border_style(s))
            border_menu.addAction(action)

        fill_menu = view_menu.addMenu("填充模式")
        for mode, label in [("semi", "半透明"), ("none", "无填充"), ("full", "全填充"), ("diagonal", "对角线")]:
            action = QAction(label, self)
            action.setCheckable(True)
            action.setChecked(mode == "semi")
            action.triggered.connect(lambda checked=False, m=mode: self._canvas.set_fill_mode(m))
            fill_menu.addAction(action)

        view_menu.addSeparator()

        # V1.4 标签显示增强
        label_font_menu = view_menu.addMenu("标签字体大小")
        for size in [8, 10, 12, 14]:
            action = QAction(f"{size}px", self)
            action.setCheckable(True)
            action.setChecked(size == 10)
            action.triggered.connect(lambda checked=False, s=size: self._canvas.set_label_font_size(s))
            label_font_menu.addAction(action)

        label_alpha_menu = view_menu.addMenu("标签背景透明度")
        for alpha, label in [(120, "50%"), (180, "70%"), (220, "90%")]:
            action = QAction(label, self)
            action.setCheckable(True)
            action.setChecked(alpha == 220)
            action.triggered.connect(lambda checked=False, a=alpha: self._canvas.set_label_bg_alpha(a))
            label_alpha_menu.addAction(action)

        label_color_menu = view_menu.addMenu("标签文字颜色")
        for mode, label in [("white", "白色"), ("black", "黑色"), ("auto", "自适应")]:
            action = QAction(label, self)
            action.setCheckable(True)
            action.setChecked(mode == "white")
            action.triggered.connect(lambda checked=False, m=mode: self._canvas.set_label_text_color(m))
            label_color_menu.addAction(action)

        self._label_visible_action = QAction("显示标签文字", self)
        self._label_visible_action.setCheckable(True)
        self._label_visible_action.setChecked(True)
        self._label_visible_action.triggered.connect(lambda checked: self._canvas.set_label_visible(checked))
        view_menu.addAction(self._label_visible_action)

        # ── 工具菜单 (V1.3) ────────────────────────
        tools_menu = menubar.addMenu("工具(&T)")

        yolo_action = QAction("自动标注 (YOLO)...", self)
        yolo_action.setToolTip("使用 YOLO ONNX 模型对当前图片执行推理并自动生成标注框")
        yolo_action.triggered.connect(self._on_yolo_auto_annotate)
        tools_menu.addAction(yolo_action)

        batch_yolo_action = QAction("批量自动标注 (YOLO)...", self)
        batch_yolo_action.setToolTip("对项目中所有图片执行 YOLO 自动标注")
        batch_yolo_action.triggered.connect(self._on_batch_yolo_annotate)
        tools_menu.addAction(batch_yolo_action)

        grabcut_action = QAction("GrabCut 分割 (B)", self)
        grabcut_action.setToolTip("进入画笔模式，涂抹前景区域后自动执行 GrabCut 多边形分割")
        grabcut_action.setShortcut(QKeySequence("B"))
        grabcut_action.triggered.connect(self._toggle_brush_mode)
        tools_menu.addAction(grabcut_action)

        tools_menu.addSeparator()

        # ── 图像预处理 ─────────────────────────────
        preprocess_menu = tools_menu.addMenu("图像预处理")
        preprocess_menu.setToolTip("对当前图片执行非破坏性几何变换（同步更新标注坐标）")

        rotate_cw_action = QAction("顺时针旋转 90°", self)
        rotate_cw_action.triggered.connect(lambda: self._on_preprocess("rotate_cw"))
        preprocess_menu.addAction(rotate_cw_action)

        rotate_ccw_action = QAction("逆时针旋转 90°", self)
        rotate_ccw_action.triggered.connect(lambda: self._on_preprocess("rotate_ccw"))
        preprocess_menu.addAction(rotate_ccw_action)

        flip_h_action = QAction("水平翻转", self)
        flip_h_action.triggered.connect(lambda: self._on_preprocess("flip_h"))
        preprocess_menu.addAction(flip_h_action)

        flip_v_action = QAction("垂直翻转", self)
        flip_v_action.triggered.connect(lambda: self._on_preprocess("flip_v"))
        preprocess_menu.addAction(flip_v_action)

        preprocess_menu.addSeparator()

        brightness_action = QAction("亮度/对比度...", self)
        brightness_action.setToolTip("调节当前图片的亮度和对比度")
        brightness_action.triggered.connect(self._on_brightness_contrast)
        preprocess_menu.addAction(brightness_action)

        preprocess_menu.addSeparator()

        batch_preprocess_action = QAction("批量预处理...", self)
        batch_preprocess_action.setToolTip("对项目所有图片执行旋转/翻转操作")
        batch_preprocess_action.triggered.connect(self._on_batch_preprocess)
        preprocess_menu.addAction(batch_preprocess_action)

        preprocess_menu.addSeparator()

        filter_menu = preprocess_menu.addMenu("图片滤镜")
        filter_actions = [
            ("模糊", "blur"),
            ("锐化", "sharpen"),
            ("灰度化", "grayscale"),
            ("反色", "invert"),
        ]
        for label, op in filter_actions:
            action = QAction(label, self)
            action.triggered.connect(lambda checked=False, o=op: self._on_image_filter(o))
            filter_menu.addAction(action)

        # ── 超大图切片 ─────────────────────────────
        tiling_action = QAction("超大图切片...", self)
        tiling_action.setToolTip("对当前超大图片执行滑动窗口切片（适用于 4K/8K/遥感/医学影像）")
        tiling_action.triggered.connect(self._on_tiling)
        tools_menu.addAction(tiling_action)

        # ── 数据增强 ───────────────────────────────
        augment_action = QAction("数据增强...", self)
        augment_action.setToolTip("对项目图片执行 HSV 抖动、CLAHE 对比度增强、高斯噪声等像素级增强")
        augment_action.triggered.connect(self._on_augment)
        tools_menu.addAction(augment_action)

        tools_menu.addSeparator()

        # ── 数据集校验 ─────────────────────────────
        validate_action = QAction("数据集校验...", self)
        validate_action.setToolTip("导出前全量检查图片/标注/标签合法性")
        validate_action.triggered.connect(self._on_validate_dataset)
        tools_menu.addAction(validate_action)

        tools_menu.addSeparator()

        color_annotate_action = QAction("颜色自动标注...", self)
        color_annotate_action.setToolTip("点击图片选择颜色，自动检测并标注同色区域")
        color_annotate_action.triggered.connect(self._on_color_auto_annotate)
        tools_menu.addAction(color_annotate_action)

        batch_filter_action = QAction("批量滤镜...", self)
        batch_filter_action.setToolTip("对项目所有图片执行滤镜效果")
        batch_filter_action.triggered.connect(self._on_batch_filter)
        tools_menu.addAction(batch_filter_action)

        tools_menu.addSeparator()

        train_action = QAction("模型训练...", self)
        train_action.setToolTip("在标注数据上微调 YOLO 模型")
        train_action.triggered.connect(self._on_train_model)
        tools_menu.addAction(train_action)

        # ── 设置菜单 (V1.4) ──────────────────────────
        settings_menu = menubar.addMenu("设置(&S)")

        autosave_menu = settings_menu.addMenu("自动保存间隔")
        for interval in [1, 3, 5, 10]:
            action = QAction(f"{interval} 秒", self)
            action.setCheckable(True)
            action.setChecked(interval == 3)
            action.triggered.connect(lambda checked=False, i=interval: self._set_autosave_interval(i))
            autosave_menu.addAction(action)

        undo_menu = settings_menu.addMenu("撤销步数")
        for limit in [50, 100, 200, 500]:
            action = QAction(f"{limit} 步", self)
            action.setCheckable(True)
            action.setChecked(limit == 100)
            action.triggered.connect(lambda checked=False, l=limit: self._set_undo_limit(l))
            undo_menu.addAction(action)

        settings_menu.addSeparator()

        theme_menu = settings_menu.addMenu("主题")
        dark_theme = QAction("暗黑主题", self)
        dark_theme.setCheckable(True)
        dark_theme.setChecked(True)
        dark_theme.triggered.connect(lambda: self._apply_theme("dark"))
        theme_menu.addAction(dark_theme)
        light_theme = QAction("明亮主题", self)
        light_theme.setCheckable(True)
        light_theme.triggered.connect(lambda: self._apply_theme("light"))
        theme_menu.addAction(light_theme)

        settings_menu.addSeparator()

        save_layout_action = QAction("保存窗口布局", self)
        save_layout_action.triggered.connect(self._save_layout)
        settings_menu.addAction(save_layout_action)

        reset_layout_action = QAction("重置窗口布局", self)
        reset_layout_action.triggered.connect(self._reset_layout)
        settings_menu.addAction(reset_layout_action)

        settings_menu.addSeparator()

        font_menu = settings_menu.addMenu("字体大小")
        for size in [12, 14, 16, 18]:
            action = QAction(f"{size}px", self)
            action.setCheckable(True)
            action.setChecked(size == 12)
            action.triggered.connect(lambda checked=False, s=size: self._set_font_size(s))
            font_menu.addAction(action)

        toolbar_menu = settings_menu.addMenu("工具栏按钮")
        # 工具栏按钮配置
        self._toolbar_buttons = {
            "YOLO 自动标注": True,
            "GrabCut 分割": True,
            "导入标注": True,
            "旋转": True,
            "翻转": True,
            "切片": True,
            "校验": True,
        }
        for name, visible in self._toolbar_buttons.items():
            action = QAction(name, self)
            action.setCheckable(True)
            action.setChecked(visible)
            action.triggered.connect(lambda checked, n=name: self._toggle_toolbar_button(n, checked))
            toolbar_menu.addAction(action)

        settings_menu.addSeparator()

        validation_menu = settings_menu.addMenu("验证规则")
        min_area_action = QAction("最小标注面积...", self)
        min_area_action.triggered.connect(self._set_min_area_rule)
        validation_menu.addAction(min_area_action)
        max_area_action = QAction("最大标注面积...", self)
        max_area_action.triggered.connect(self._set_max_area_rule)
        validation_menu.addAction(max_area_action)

        settings_menu.addSeparator()

        shortcut_check_action = QAction("快捷键冲突检测", self)
        shortcut_check_action.triggered.connect(self._check_shortcut_conflicts)
        settings_menu.addAction(shortcut_check_action)

        settings_menu.addSeparator()

        plugin_action = QAction("插件管理...", self)
        plugin_action.triggered.connect(self._show_plugin_manager)
        settings_menu.addAction(plugin_action)

        compare_action = QAction("标注版本对比...", self)
        compare_action.setToolTip("对比当前图片的标注历史版本")
        compare_action.triggered.connect(self._on_compare_versions)
        settings_menu.addAction(compare_action)

        # ── 帮助菜单 ────────────────────────────────
        help_menu = menubar.addMenu("帮助(&H)")

        about_action = QAction("关于 BoxInk", self)
        about_action.triggered.connect(
            lambda: show_info("关于", "BoxInk V1.3\n图像标注与多模态描述语料制作工具\n\n技术栈: Python 3.10+ & PySide6 & OpenCV", self)
        )
        help_menu.addAction(about_action)

        help_menu.addSeparator()

        shortcuts_action = QAction("快捷键一览 (F1)", self)
        shortcuts_action.setShortcut(QKeySequence("F1"))
        shortcuts_action.triggered.connect(self._show_shortcuts_help)
        help_menu.addAction(shortcuts_action)

    def _build_toolbar(self) -> None:
        """构建工具栏."""
        toolbar = QToolBar("主工具栏")
        toolbar.setMovable(False)
        self.addToolBar(toolbar)

        toolbar.addAction("新建项目", self._on_new_project)
        toolbar.addAction("打开项目", self._on_open_project)
        toolbar.addAction("导入图片", self._on_import_images)
        toolbar.addSeparator()
        toolbar.addAction("保存", self._on_manual_save)
        toolbar.addAction("导出", self._on_export)
        toolbar.addSeparator()

        toolbar.addAction(self._undo_action)
        toolbar.addAction(self._redo_action)
        toolbar.addSeparator()

        self._yolo_toolbar_action = toolbar.addAction("YOLO 自动标注")
        self._yolo_toolbar_action.setToolTip("使用 YOLO ONNX 模型对当前图片执行推理并自动生成标注框")
        self._yolo_toolbar_action.triggered.connect(self._on_yolo_auto_annotate)
        self._yolo_toolbar_action.setEnabled(False)

        self._grabcut_toolbar_action = toolbar.addAction("GrabCut 分割")
        self._grabcut_toolbar_action.setToolTip("进入画笔模式 (B)，涂抹前景后自动分割多边形")
        self._grabcut_toolbar_action.triggered.connect(self._toggle_brush_mode)
        self._grabcut_toolbar_action.setEnabled(False)

        self._import_ann_toolbar_action = toolbar.addAction("导入标注")
        self._import_ann_toolbar_action.setToolTip("从 YOLO / VOC / COCO 格式反向导入标注数据")
        self._import_ann_toolbar_action.triggered.connect(self._on_import_annotations)
        self._import_ann_toolbar_action.setEnabled(False)

        toolbar.addSeparator()

        self._rotate_cw_btn = toolbar.addAction("↷ 90°")
        self._rotate_cw_btn.setToolTip("顺时针旋转 90°")
        self._rotate_cw_btn.triggered.connect(lambda: self._on_preprocess("rotate_cw"))
        self._rotate_cw_btn.setEnabled(False)

        self._rotate_ccw_btn = toolbar.addAction("↺ 90°")
        self._rotate_ccw_btn.setToolTip("逆时针旋转 90°")
        self._rotate_ccw_btn.triggered.connect(lambda: self._on_preprocess("rotate_ccw"))
        self._rotate_ccw_btn.setEnabled(False)

        self._flip_h_btn = toolbar.addAction("⇔ 翻转")
        self._flip_h_btn.setToolTip("水平翻转")
        self._flip_h_btn.triggered.connect(lambda: self._on_preprocess("flip_h"))
        self._flip_h_btn.setEnabled(False)

        self._flip_v_btn = toolbar.addAction("⇕ 翻转")
        self._flip_v_btn.setToolTip("垂直翻转")
        self._flip_v_btn.triggered.connect(lambda: self._on_preprocess("flip_v"))
        self._flip_v_btn.setEnabled(False)

        self._tiling_toolbar_action = toolbar.addAction("切片")
        self._tiling_toolbar_action.setToolTip("对当前超大图片执行滑动窗口切片")
        self._tiling_toolbar_action.triggered.connect(self._on_tiling)
        self._tiling_toolbar_action.setEnabled(False)

        self._validate_toolbar_action = toolbar.addAction("校验")
        self._validate_toolbar_action.setToolTip("数据集导出前全量校验")
        self._validate_toolbar_action.triggered.connect(self._on_validate_dataset)
        self._validate_toolbar_action.setEnabled(False)

    def _build_central_area(self) -> None:
        """构建中央主功能区."""
        central = QWidget()
        self.setCentralWidget(central)

        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(4, 4, 4, 4)
        main_layout.setSpacing(4)

        top_row = QHBoxLayout()
        top_row.setSpacing(4)

        self._sidebar = ImageSidebar()
        top_row.addWidget(self._sidebar)

        self._canvas = AnnotationCanvas()
        top_row.addWidget(self._canvas, stretch=1)

        right_panel = QTabWidget()
        right_panel.setMaximumWidth(300)

        self._tag_panel = TagManagementPanel()
        right_panel.addTab(self._tag_panel, "标签")

        self._annotation_list_panel = AnnotationListPanel()
        right_panel.addTab(self._annotation_list_panel, "标注")
        self._annotation_list_panel.annotation_selected.connect(self._on_annotation_list_selected)

        self._image_info_panel = ImageInfoPanel()
        right_panel.addTab(self._image_info_panel, "信息")

        self._history_panel = HistoryPanel()
        right_panel.addTab(self._history_panel, "历史")

        self._histogram_panel = HistogramPanel()
        right_panel.addTab(self._histogram_panel, "直方图")

        self._template_panel = AnnotationTemplatePanel()
        right_panel.addTab(self._template_panel, "模板")

        self._stats_panel = StatisticsPanel()
        right_panel.addTab(self._stats_panel, "统计")

        top_row.addWidget(right_panel)
        main_layout.addLayout(top_row, stretch=1)

        # ── 旋转滑动条（默认隐藏）──────────────────
        self._rotation_bar = QFrame()
        self._rotation_bar.setFrameShape(QFrame.Shape.StyledPanel)
        rb_layout = QHBoxLayout(self._rotation_bar)
        rb_layout.setContentsMargins(8, 2, 8, 2)
        rb_layout.setSpacing(8)

        rb_layout.addWidget(QLabel("旋转角度:"))

        self._rotation_slider = QSlider(Qt.Orientation.Horizontal)
        self._rotation_slider.setRange(-180, 180)
        self._rotation_slider.setValue(0)
        self._rotation_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self._rotation_slider.setTickInterval(15)
        self._rotation_slider.valueChanged.connect(self._on_rotation_slider_changed)
        rb_layout.addWidget(self._rotation_slider, stretch=1)

        self._rotation_label = QLabel("0°")
        self._rotation_label.setFixedWidth(40)
        self._rotation_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        rb_layout.addWidget(self._rotation_label)

        self._rotation_reset_btn = QPushButton("重置")
        self._rotation_reset_btn.setFixedWidth(50)
        self._rotation_reset_btn.clicked.connect(self._on_rotation_slider_reset)
        rb_layout.addWidget(self._rotation_reset_btn)

        self._rotation_bar.setVisible(False)
        main_layout.addWidget(self._rotation_bar)

        self._bottom_panel = ImageDescriptionPanel()
        main_layout.addWidget(self._bottom_panel)

    def _build_status_bar(self) -> None:
        """构建状态栏."""
        self._status_bar = QStatusBar()
        self.setStatusBar(self._status_bar)
        self._status_bar.showMessage("就绪 — 请新建或打开一个项目 (Ctrl+N / Ctrl+O)")

    def _build_slideshow_controls(self) -> QWidget:
        """构建幻灯片迷你控制条（嵌入状态栏右侧）."""
        container = QWidget()
        layout = QHBoxLayout(container)
        layout.setContentsMargins(0, 0, 8, 0)
        layout.setSpacing(4)

        lbl = QLabel("📽 幻灯片")
        lbl.setStyleSheet("color: #888; font-size: 11px;")
        layout.addWidget(lbl)

        self._btn_slideshow_pause = QPushButton("⏸")
        self._btn_slideshow_pause.setFixedSize(24, 24)
        self._btn_slideshow_pause.setToolTip("暂停 / 继续 (Ctrl+P)")
        self._btn_slideshow_pause.setStyleSheet(
            "QPushButton { border: none; font-size: 14px; }"
            "QPushButton:hover { background: rgba(255,255,255,30); border-radius: 3px; }"
        )
        self._btn_slideshow_pause.clicked.connect(self._pause_slideshow)
        layout.addWidget(self._btn_slideshow_pause)

        self._btn_slideshow_stop = QPushButton("⏹")
        self._btn_slideshow_stop.setFixedSize(24, 24)
        self._btn_slideshow_stop.setToolTip("停止播放")
        self._btn_slideshow_stop.setStyleSheet(
            "QPushButton { border: none; font-size: 14px; }"
            "QPushButton:hover { background: rgba(255,255,255,30); border-radius: 3px; }"
        )
        self._btn_slideshow_stop.clicked.connect(self._stop_slideshow)
        layout.addWidget(self._btn_slideshow_stop)

        return container

    def _build_welcome_screen(self) -> None:
        """构建欢迎屏幕（无项目时显示）."""
        self._welcome_widget = QWidget()
        welcome_layout = QVBoxLayout(self._welcome_widget)
        welcome_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        title = QLabel("BoxInk V1.4")
        title.setStyleSheet("font-size: 32px; font-weight: bold; color: #0d7377;")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        welcome_layout.addWidget(title)

        subtitle = QLabel("图像标注与多模态语料制作工具")
        subtitle.setStyleSheet("font-size: 16px; color: #888;")
        subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        welcome_layout.addWidget(subtitle)

        welcome_layout.addSpacing(30)

        tips = QLabel(
            "<table style='font-size: 13px; color: #b0b0b0;'>"
            "<tr><td style='padding: 4px 12px;'>Ctrl+N</td><td>新建项目</td></tr>"
            "<tr><td style='padding: 4px 12px;'>Ctrl+O</td><td>打开项目</td></tr>"
            "<tr><td style='padding: 4px 12px;'>F1</td><td>快捷键帮助</td></tr>"
            "<tr><td style='padding: 4px 12px;'>拖拽图片</td><td>直接导入图片</td></tr>"
            "</table>"
        )
        tips.setAlignment(Qt.AlignmentFlag.AlignCenter)
        welcome_layout.addWidget(tips)

        welcome_layout.addSpacing(20)

        recent_label = QLabel("最近打开的项目：")
        recent_label.setStyleSheet("font-size: 12px; color: #888;")
        recent_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        welcome_layout.addWidget(recent_label)

        recent_paths = self._app_config.get_recent_projects()
        if recent_paths:
            for path in recent_paths[:5]:
                name = os.path.basename(os.path.normpath(path))
                btn = QPushButton(f"  {name}  —  {path}")
                btn.setFlat(True)
                btn.setCursor(Qt.CursorShape.PointingHandCursor)
                btn.setStyleSheet(
                    "QPushButton { text-align: left; padding: 4px 8px; color: #0d7377; "
                    "font-size: 12px; border: none; }"
                    "QPushButton:hover { background: #1e1e22; }"
                )
                btn.clicked.connect(lambda checked=False, p=path: self._on_open_recent_project(p))
                welcome_layout.addWidget(btn)

        self.centralWidget().layout().addWidget(self._welcome_widget)
        self._welcome_widget.hide()

    # ═══════════════════════════════════════════════════════
    #  核心信号绑定与总线分发
    # ═══════════════════════════════════════════════════════

    def _bind_signals(self) -> None:
        """绑定全交互流的信号槽."""
        self._canvas.box_drawn.connect(self._on_box_drawn)
        self._canvas.box_selected.connect(self._on_box_selected)
        self._canvas.box_moved.connect(self._on_box_moved)
        self._canvas.box_deleted.connect(self._on_box_deleted)
        self._canvas.selection_cleared.connect(lambda: setattr(self, '_selected_annotation_index', -1))
        self._canvas.brush_strokes_completed.connect(self._on_brush_strokes_completed)
        self._canvas.annotation_context_menu.connect(self._on_annotation_context_menu)
        self._canvas.polygon_vertices_changed.connect(self._on_polygon_vertices_changed)
        self._canvas.color_picked.connect(self._on_color_picked)
        self._canvas.ellipse_drawn.connect(self._on_ellipse_drawn)
        self._canvas.arrow_drawn.connect(self._on_arrow_drawn)
        self._canvas.text_placed.connect(self._on_text_placed)
        self._canvas.line_drawn.connect(self._on_line_drawn)
        self._canvas.point_placed.connect(self._on_point_placed)
        self._canvas.multi_selection_changed.connect(self._on_multi_selection_changed)

        self._sidebar.image_selected.connect(self._on_image_selected_from_sidebar)
        self._sidebar.image_delete_requested.connect(self._on_image_delete_requested)
        self._sidebar.image_jump_requested.connect(self._on_image_jump_requested)
        self._sidebar.image_status_changed.connect(self._on_image_status_changed)
        self._sidebar.image_batch_rename.connect(self._on_batch_rename_images)
        self._bottom_panel.description_updated.connect(self._on_description_updated)

        self._tag_panel.tag_added.connect(self._on_add_tag)
        self._tag_panel.tag_color_changed.connect(self._on_tag_color_changed)
        self._tag_panel.tag_shortcut_changed.connect(self._on_tag_shortcut_changed)
        self._tag_panel.tag_clicked.connect(self._on_tag_clicked)
        self._tag_panel.tag_removed.connect(self._on_tag_removed)
        self._tag_panel.tag_renamed.connect(self._on_tag_renamed)
        self._tag_panel.tag_preset_save.connect(self._on_save_tag_preset)
        self._tag_panel.tag_preset_load.connect(self._on_load_tag_preset)

        # 挂接五个内部广播槽
        self._refresh_annotations.connect(self._on_refresh_annotations)
        self._refresh_sidebar.connect(self._on_refresh_sidebar)
        self._refresh_tag_panel.connect(self._on_refresh_tag_panel)
        self._refresh_statistics.connect(self._on_refresh_statistics)
        self._load_image_to_ui.connect(self._on_load_image_to_ui)

        self._undo_stack.indexChanged.connect(self._on_undo_stack_changed)

    def _push_undo_command(self, cmd) -> None:
        """【Bug 修复】将命令推入撤销栈（批量期间安全熔断机制）."""
        if not self._batch_operation_in_progress:
            self._undo_stack.push(cmd)  # 修复原递归调用自身的崩溃缺陷

    def _begin_batch_operation(self) -> None:
        """启动批量高能操作防护机制，防止大批量写入导致撤销栈引发 OOM 崩溃."""
        self._batch_operation_in_progress = True
        self._undo_stack.blockSignals(True)
        self._undo_stack.clear()
        self._undo_stack.blockSignals(False)
        self._undo_stack_clean_index = self._undo_stack.index()

    def _end_batch_operation(self) -> None:
        """接触批量防护锁定."""
        self._batch_operation_in_progress = False

    def _on_undo_stack_changed(self, idx: int) -> None:
        """撤销状态感知与全局脏标记双向联动."""
        self._refresh_annotations.emit()
        self._refresh_statistics.emit()
        if idx == self._undo_stack_clean_index:
            self._manager.is_dirty = False
        else:
            self._manager.is_dirty = True
        self._update_window_title()

    def _update_ui_state(self) -> None:
        """根据项目开放状态动态挂起/释放 UI 核心控制权."""
        is_open = self._manager.is_project_open
        self._yolo_toolbar_action.setEnabled(is_open)
        self._grabcut_toolbar_action.setEnabled(is_open)
        self._import_ann_toolbar_action.setEnabled(is_open)
        self._rotate_cw_btn.setEnabled(is_open)
        self._rotate_ccw_btn.setEnabled(is_open)
        self._flip_h_btn.setEnabled(is_open)
        self._flip_v_btn.setEnabled(is_open)
        self._tiling_toolbar_action.setEnabled(is_open)
        self._validate_toolbar_action.setEnabled(is_open)
        self._sidebar.setEnabled(is_open)
        self._canvas.setEnabled(is_open)
        self._tag_panel.setEnabled(is_open)
        self._bottom_panel.setEnabled(is_open)

        # V1.4 欢迎屏幕
        if hasattr(self, '_welcome_widget'):
            if is_open:
                self._welcome_widget.hide()
            else:
                self._welcome_widget.show()

    def _update_window_title(self) -> None:
        """动态刷新窗口标题状态栏."""
        if self._manager.is_project_open:
            p = self._manager.current_project
            dirty_flag = " * 正在编辑" if self._manager.is_dirty else ""
            self.setWindowTitle(f"BoxInk V1.3 - [{p.project_name}] @ {p.project_dir}{dirty_flag}")
        else:
            self.setWindowTitle("BoxInk V1.3 — 图像标注工具")

    # ═══════════════════════════════════════════════════════
    #  五个核心刷新广播的槽函数实现
    # ═══════════════════════════════════════════════════════

    def _on_refresh_annotations(self) -> None:
        """刷新画布全部标注框."""
        current_img = self._manager.get_current_image()
        if current_img:
            color_map = {t.name: t.color for t in self._manager.tag_manager.get_all_tags()} if self._manager.tag_manager else {}
            self._canvas.refresh_annotations(current_img.annotations, color_map)
            self._annotation_list_panel.refresh_annotations(current_img.annotations)

    def _on_refresh_sidebar(self) -> None:
        """刷新侧边栏图片目录索引树."""
        if self._manager.is_project_open:
            images = [img.name for img in self._manager.current_project.image_list]
            self._sidebar.populate(images)
            # 传递标注状态元数据
            for i, img in enumerate(self._manager.current_project.image_list):
                self._sidebar.set_image_meta(
                    i,
                    annotation_count=len(img.annotations),
                    has_description=bool(img.description and img.description.strip()),
                    status=getattr(img, 'status', ''),
                )
            self._sidebar.set_current_index(self._manager.current_image_index)

    def _on_refresh_tag_panel(self) -> None:
        """刷新全局标签池."""
        if self._manager.tag_manager:
            tags = self._manager.tag_manager.get_all_tags()
            self._tag_panel.refresh_tags(tags)

    def _on_refresh_statistics(self) -> None:
        """刷新计算并投喂 ECharts/Painter 统计组件."""
        if self._manager.is_project_open:
            stats = self._manager.get_statistics()
            self._stats_panel.update_statistics(stats)

    def _on_load_image_to_ui(self) -> None:
        """切图动作终点逻辑：安全拦截解构与加载图像流."""
        # V1.4 保存当前图片的缩放状态和标注版本
        if self._manager.current_image_index >= 0:
            zoom = self._canvas.zoom_level
            h_scroll = self._canvas.horizontalScrollBar().value()
            v_scroll = self._canvas.verticalScrollBar().value()
            self._zoom_memory[self._manager.current_image_index] = (zoom, h_scroll, v_scroll)

            # 保存标注版本
            img_data = self._manager.get_current_image()
            if img_data:
                import copy
                version = copy.deepcopy(img_data.annotations)
                if self._manager.current_image_index not in self._annotation_versions:
                    self._annotation_versions[self._manager.current_image_index] = []
                versions = self._annotation_versions[self._manager.current_image_index]
                versions.append(version)
                if len(versions) > self._max_versions:
                    versions.pop(0)

        # 切图时退出画笔模式和待确认多边形
        if self._canvas.is_brush_mode:
            self._canvas.set_brush_mode(False)
        if self._canvas.has_pending_polygon():
            self._canvas.cancel_pending_polygon()

        img_data = self._manager.get_current_image()
        if img_data:
            img_path = os.path.join(self._manager.current_project.project_dir, img_data.local_path)
            pixmap = QPixmap(img_path)
            if not pixmap.isNull():
                self._canvas.load_pixmap(pixmap)
                self._bottom_panel.set_description_text(img_data.description)
                self._selected_annotation_index = -1
                self._refresh_annotations.emit()
                self._refresh_statistics.emit()

                # V1.4 恢复缩放状态
                if self._manager.current_image_index in self._zoom_memory:
                    zoom, h_scroll, v_scroll = self._zoom_memory[self._manager.current_image_index]
                    self._canvas.resetTransform()
                    self._canvas.scale(zoom, zoom)
                    self._canvas.horizontalScrollBar().setValue(h_scroll)
                    self._canvas.verticalScrollBar().setValue(v_scroll)

                # 插件钩子：图片加载
                self._plugin_manager.call_hook(
                    PluginHooks.IMAGE_LOADED,
                    image_data=img_data,
                    image_path=img_path
                )
                # V1.4 文件信息显示 + 当前标签列表
                file_size = os.path.getsize(img_path) if os.path.exists(img_path) else 0
                size_str = f"{file_size / 1024:.1f}KB" if file_size < 1024*1024 else f"{file_size / (1024*1024):.1f}MB"
                labels = sorted(set(ann.label for ann in img_data.annotations if ann.label))
                labels_str = f" | 标签: {', '.join(labels)}" if labels else ""
                total_imgs = len(self._manager.current_project.image_list)
                cur_idx = self._manager.current_image_index + 1

                # V1.4 自定义状态栏
                parts = []
                if self._status_show_progress:
                    parts.append(f"[{cur_idx}/{total_imgs}]")
                if self._status_show_filename:
                    parts.append(img_data.name)
                if self._status_show_resolution:
                    parts.append(f"{pixmap.width()}x{pixmap.height()}")
                if self._status_show_size:
                    parts.append(size_str)
                if self._status_show_annotations:
                    parts.append(f"标注: {len(img_data.annotations)} 个")
                if self._status_show_labels and labels:
                    parts.append(f"标签: {', '.join(labels)}")

                self._status_bar.showMessage(" | ".join(parts))
                # 更新图片信息面板
                ann_dicts = [{"x1": a.x1, "y1": a.y1, "x2": a.x2, "y2": a.y2} for a in img_data.annotations]
                self._image_info_panel.update_info(
                    name=img_data.name,
                    width=pixmap.width(),
                    height=pixmap.height(),
                    file_size=file_size,
                    annotation_count=len(img_data.annotations),
                    description=img_data.description,
                    status=getattr(img_data, 'status', ''),
                    image_path=img_path,
                    annotations=ann_dicts,
                )
                # 更新直方图面板
                self._histogram_panel.update_histogram(img_path)
            else:
                self._status_bar.showMessage(f"错误：无法加载图片源文件 {img_data.name}")

    # ═══════════════════════════════════════════════════════
    #  项目级流程编排器 (FR-1 ~ FR-5)
    # ═══════════════════════════════════════════════════════

    def _on_new_project(self) -> None:
        """新建项目流."""
        dlg = ProjectNameDialog(self)
        if dlg.exec() != ProjectNameDialog.DialogCode.Accepted:
            return
        name = dlg.project_name()
        if not name or not validate_path_safety(name):
            show_error("错误", "项目名称为空或包含中文特殊符号、系统保留字等非法字符", self)
            return

        root_path = QFileDialog.getExistingDirectory(self, "选择项目存放根目录")
        if not root_path:
            return

        try:
            if self._manager.create_project(name, root_path):
                self._on_project_opened()
                show_info("成功", f"项目 '{name}' 已初始化完成", self)
        except IOError as e:
            show_error("创建失败", f"IO 异常：{e}", self)

    def _on_open_project(self) -> None:
        """加载项目流."""
        json_path, _ = QFileDialog.getOpenFileName(self, "选择项目配置文件", "", "JSON (*.json)")
        if json_path and self._manager.load_project(json_path):
            self._on_project_opened()
        else:
            if json_path:
                show_error("阻断", "项目配置文件损坏或不符合规范，已拒绝装载。", self)

    def _on_project_opened(self) -> None:
        """项目加载后续链式同步反应."""
        self._update_window_title()
        self._update_ui_state()
        self._undo_stack.blockSignals(True)
        self._undo_stack.clear()
        self._undo_stack.blockSignals(False)
        self._undo_stack_clean_index = self._undo_stack.index()

        self._refresh_sidebar.emit()
        self._refresh_tag_panel.emit()
        self._refresh_statistics.emit()
        self._load_image_to_ui.emit()

        p = self._manager.current_project
        if p:
            self._app_config.add_recent_project(p.project_dir)
            self._refresh_recent_projects_menu()

        # 警告缺失的图片
        if self._manager.missing_image_count > 0:
            show_warning(
                "图片缺失",
                f"项目中有 {self._manager.missing_image_count} 张图片文件缺失，"
                "可能已被移动或删除。缺失的图片在导出时会被跳过。",
                self,
            )

        # 启动缩略图生成（后台）
        self._start_thumbnail_worker()

        # 插件钩子：项目打开
        self._plugin_manager.call_hook(PluginHooks.PROJECT_OPENED, project=p)

    def _start_thumbnail_worker(self) -> None:
        """启动后台缩略图生成."""
        if not self._manager.is_project_open:
            return
        if self._thumbnail_worker is not None and self._thumbnail_worker.isRunning():
            return

        p = self._manager.current_project
        self._thumbnail_worker = ThumbnailWorker(p.image_list, p.project_dir, self)
        self._thumbnail_worker.thumbnail_ready.connect(self._on_thumbnail_ready)
        self._thumbnail_worker.start()

    def _on_thumbnail_ready(self, image_id: str, thumb_path: str) -> None:
        """缩略图生成完成 → 更新侧边栏图标."""
        if not self._manager.is_project_open:
            return
        for i, img in enumerate(self._manager.current_project.image_list):
            if img.id == image_id:
                self._sidebar.set_thumbnail(i, thumb_path)
                break

    def _on_import_images(self) -> None:
        """批量图片高速载入."""
        files, _ = QFileDialog.getOpenFileNames(self, "选择导入的外部图片", "", "Images (*.png *.jpg *.jpeg *.bmp)")
        if not files:
            return
        self._begin_batch_operation()
        count = self._manager.import_images(files)
        self._end_batch_operation()
        if count > 0:
            self._refresh_sidebar.emit()
            self._load_image_to_ui.emit()
            self._status_bar.showMessage(f"成功批量导入 {count} 张新图像资源")

    def _on_manual_save(self) -> None:
        """手动硬核保存."""
        if self._manager.is_project_open:
            self._manager.save_current_project()
            self._undo_stack_clean_index = self._undo_stack.index()
            self._update_window_title()
            self._status_bar.showMessage("项目数据已全量写入存储层。")

    def _on_auto_save(self) -> None:
        """定时器无感自动落盘."""
        if self._manager.is_project_open and self._manager.is_dirty:
            self._manager.save_current_project()
            self._undo_stack_clean_index = self._undo_stack.index()
            self._update_window_title()
            self._status_bar.showMessage("【自动保存】数据已写入 project.json")

    # ═══════════════════════════════════════════════════════
    #  画布与标签组件槽函数
    # ═══════════════════════════════════════════════════════

    def _on_box_drawn(self, x1: int, y1: int, x2: int, y2: int) -> None:
        """标准矩形绘制完成，驱动逻辑层注入命令栈."""
        # V1.4 自动沿用上次标签
        if self._auto_apply_last_label and self._last_used_label:
            label = self._last_used_label
        else:
            dlg = LabelInputDialog(
                parent=self,
                completions=self._manager.tag_manager.get_all_tag_names() if self._manager.tag_manager else [],
            )
            if dlg.exec() == LabelInputDialog.DialogCode.Accepted:
                label = dlg.label_text()
            else:
                return

        cmd = AddAnnotationCommand(
            self._manager, (x1, y1, x2, y2), label, is_polygon=False
        )
        self._push_undo_command(cmd)
        self._last_used_label = label
        self._update_recent_labels(label)
        self._history_panel.add_entry(f"绘制矩形框 ({label or '无标签'})")

        # 插件钩子：标注创建
        img = self._manager.get_current_image()
        if img and img.annotations:
            self._plugin_manager.call_hook(
                PluginHooks.ANNOTATION_CREATED,
                annotation=img.annotations[-1],
                image_data=img
            )

        self._try_auto_advance()

    def _update_recent_labels(self, label: str) -> None:
        """更新最近使用标签列表."""
        if not label:
            return
        if label in self._recent_labels:
            self._recent_labels.remove(label)
        self._recent_labels.insert(0, label)
        self._recent_labels = self._recent_labels[:5]

    def _on_annotation_list_selected(self, idx: int) -> None:
        """标注列表选中 → 画布选中."""
        self._canvas.select_annotation(idx)
        self._selected_annotation_index = idx

    def _on_multi_selection_changed(self, indices: list) -> None:
        """多选状态变化."""
        # 更新状态栏显示选中数量
        if len(indices) > 1:
            self._status_bar.showMessage(f"已选中 {len(indices)} 个标注框")

    def _on_line_drawn(self, x1: int, y1: int, x2: int, y2: int) -> None:
        """线段绘制完成，创建线段标注."""
        ann = Annotation(
            x1=min(x1,x2), y1=min(y1,y2),
            x2=max(x1,x2), y2=max(y1,y2),
            label="line", annotation_type="line"
        )
        img = self._manager.get_current_image()
        if img:
            img.annotations.append(ann)
            self._manager.is_dirty = True
            self._history_panel.add_entry(f"绘制线段 ({x1},{y1})→({x2},{y2})")
            self._refresh_annotations.emit()

    def _on_point_placed(self, x: int, y: int) -> None:
        """关键点标注完成."""
        ann = Annotation(
            x1=x-3, y1=y-3, x2=x+3, y2=y+3,
            label="point", annotation_type="point"
        )
        img = self._manager.get_current_image()
        if img:
            img.annotations.append(ann)
            self._manager.is_dirty = True
            self._history_panel.add_entry(f"添加关键点 ({x},{y})")
            self._refresh_annotations.emit()

    def _on_arrow_drawn(self, x1: int, y1: int, x2: int, y2: int) -> None:
        """箭头绘制完成，创建箭头标注（存储为矩形+类型标记）."""
        # 箭头存储为包含起点和终点的矩形
        ann = Annotation(
            x1=min(x1,x2), y1=min(y1,y2),
            x2=max(x1,x2), y2=max(y1,y2),
            label="arrow", annotation_type="arrow"
        )
        img = self._manager.get_current_image()
        if img:
            img.annotations.append(ann)
            self._manager.is_dirty = True
            self._history_panel.add_entry(f"绘制箭头 ({x1},{y1})→({x2},{y2})")
            self._refresh_annotations.emit()

    def _on_text_placed(self, x: int, y: int, text: str) -> None:
        """文字标注完成，创建文字标注."""
        ann = Annotation(
            x1=x, y1=y, x2=x+100, y2=y+20,
            label=text, annotation_type="text"
        )
        img = self._manager.get_current_image()
        if img:
            img.annotations.append(ann)
            self._manager.is_dirty = True
            self._history_panel.add_entry(f"添加文字标注: {text}")
            self._refresh_annotations.emit()

    def _on_ellipse_drawn(self, cx: float, cy: float, rx: float, ry: float) -> None:
        """椭圆绘制完成，创建椭圆标注（存储为矩形+类型标记）."""
        x1 = int(cx - rx)
        y1 = int(cy - ry)
        x2 = int(cx + rx)
        y2 = int(cy + ry)

        dlg = LabelInputDialog(
            parent=self,
            completions=self._manager.tag_manager.get_all_tag_names() if self._manager.tag_manager else [],
        )
        if dlg.exec() == LabelInputDialog.DialogCode.Accepted:
            label = dlg.label_text()
            ann = Annotation(x1=x1, y1=y1, x2=x2, y2=y2, label=label, annotation_type="ellipse")
            img = self._manager.get_current_image()
            if img:
                img.annotations.append(ann)
                self._manager.is_dirty = True
                self._update_recent_labels(label)
                self._history_panel.add_entry(f"绘制椭圆 ({label or '无标签'})")
                self._refresh_annotations.emit()
                self._refresh_statistics.emit()

    def _on_box_selected(self, idx: int) -> None:
        self._selected_annotation_index = idx
        self._annotation_list_panel.set_selected(idx)
        # 显示标注框尺寸信息
        img = self._manager.get_current_image()
        if img and 0 <= idx < len(img.annotations):
            ann = img.annotations[idx]
            w, h = ann.width, ann.height
            if ann.is_polygon:
                self._status_bar.showMessage(
                    f"选中: 多边形 ({ann.polygon_vertex_count} 顶点) | "
                    f"外接矩形: {w}×{h} | 面积: {w*h}px² | 标签: {ann.label or '无'}"
                )
            else:
                self._status_bar.showMessage(
                    f"选中: {w}×{h}px | 面积: {w*h}px² | 标签: {ann.label or '无'}"
                )

    def _on_box_moved(self, idx: int, new_x1: int, new_y1: int, new_x2: int, new_y2: int) -> None:
        img = self._manager.get_current_image()
        if not img or not (0 <= idx < len(img.annotations)):
            return
        ann = img.annotations[idx]
        old_coords = (ann.x1, ann.y1, ann.x2, ann.y2)
        new_coords = (new_x1, new_y1, new_x2, new_y2)
        if old_coords == new_coords:
            return
        cmd = MoveAnnotationCommand(self._manager, idx, old_coords, new_coords)
        self._push_undo_command(cmd)

    def _on_box_deleted(self, idx: int) -> None:
        cmd = DeleteAnnotationCommand(self._manager, idx)
        self._push_undo_command(cmd)
        self._history_panel.add_entry(f"删除标注框 #{idx+1}")

    def _on_image_selected_from_sidebar(self, idx: int) -> None:
        if self._manager.current_image_index != idx:
            self._manager.current_image_index = idx
            self._load_image_to_ui.emit()

    def _on_image_jump_requested(self, idx: int) -> None:
        """快速跳转到指定索引的图片."""
        if self._manager.switch_to_image(idx):
            self._sidebar.set_current_index(idx)
            self._load_image_to_ui.emit()

    def _on_image_status_changed(self, idx: int, status: str) -> None:
        """设置图片审阅状态."""
        self._manager.set_image_status(idx, status)
        self._refresh_sidebar.emit()

    def _show_plugin_manager(self) -> None:
        """显示插件管理对话框."""
        from PySide6.QtWidgets import QDialog, QVBoxLayout, QLabel, QTableWidget, QTableWidgetItem, QPushButton, QHBoxLayout, QHeaderView

        dlg = QDialog(self)
        dlg.setWindowTitle("插件管理")
        dlg.setMinimumSize(500, 300)

        layout = QVBoxLayout(dlg)

        layout.addWidget(QLabel("已加载的插件:"))

        # 插件列表
        table = QTableWidget()
        table.setColumnCount(4)
        table.setHorizontalHeaderLabels(["名称", "版本", "状态", "操作"])
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)

        plugins = self._plugin_manager.get_plugins()
        table.setRowCount(len(plugins))

        for i, plugin in enumerate(plugins):
            table.setItem(i, 0, QTableWidgetItem(plugin.get_name()))
            table.setItem(i, 1, QTableWidgetItem(plugin.get_version()))
            table.setItem(i, 2, QTableWidgetItem("启用" if plugin.is_enabled else "禁用"))

            btn = QPushButton("禁用" if plugin.is_enabled else "启用")
            btn.clicked.connect(lambda checked, p=plugin: self._toggle_plugin(p))
            table.setCellWidget(i, 3, btn)

        layout.addWidget(table)

        # 关闭按钮
        btn_row = QHBoxLayout()
        btn_row.addStretch()
        close_btn = QPushButton("关闭")
        close_btn.clicked.connect(dlg.accept)
        btn_row.addWidget(close_btn)
        layout.addLayout(btn_row)

        dlg.exec()

    def _toggle_plugin(self, plugin) -> None:
        """切换插件启用/禁用状态."""
        if plugin.is_enabled:
            self._plugin_manager.disable_plugin(plugin.get_name())
        else:
            self._plugin_manager.enable_plugin(plugin.get_name())

    def _on_batch_rename_images(self) -> None:
        """批量重命名图片（支持模板变量）."""
        if not self._manager.is_project_open:
            return

        from PySide6.QtWidgets import QInputDialog as _QID
        template, ok = _QID.getText(
            self, "批量重命名图片",
            "输入模板（可用变量: {index} {date} {width} {height}）:\n例如: img_{index} 或 {date}_{index}",
            QLineEdit.EchoMode.Normal, "img_{index}",
        )
        if not ok or not template.strip():
            return

        template = template.strip()
        project = self._manager.current_project
        images_dir = os.path.join(project.project_dir, "images")
        from datetime import datetime
        date_str = datetime.now().strftime("%Y%m%d")

        renamed = 0
        for i, img in enumerate(project.image_list):
            old_path = os.path.join(project.project_dir, img.local_path)
            if not os.path.exists(old_path):
                continue

            ext = os.path.splitext(img.name)[1]

            # 替换模板变量
            new_name = template.replace("{index}", f"{i+1:04d}")
            new_name = new_name.replace("{date}", date_str)
            new_name = new_name.replace("{width}", str(img.width))
            new_name = new_name.replace("{height}", str(img.height))
            new_name = f"{new_name}{ext}"

            new_path = os.path.join(images_dir, new_name)

            if old_path == new_path:
                continue

            try:
                os.rename(old_path, new_path)
                img.name = new_name
                img.local_path = f"images/{new_name}"
                renamed += 1
            except Exception:
                continue

        if renamed > 0:
            self._manager.is_dirty = True
            self._refresh_sidebar.emit()
        self._status_bar.showMessage(f"批量重命名完成: {renamed} 张图片")
        show_info("重命名完成", f"已重命名 {renamed} 张图片。", self)

    def _on_color_picked(self, r: int, g: int, b: int, hex_color: str) -> None:
        """取色器回调."""
        self._status_bar.showMessage(f"取色: RGB({r}, {g}, {b}) | {hex_color}")
        QApplication.clipboard().setText(hex_color)

    def _on_image_delete_requested(self, idx: int) -> None:
        """右键删除图片列表中的某张图片."""
        if not self._manager.is_project_open:
            return
        images = self._manager.current_project.image_list
        if idx < 0 or idx >= len(images):
            return
        name = images[idx].name
        if not confirm_delete("删除图片", f"确定从项目中移除「{name}」吗？\n（仅从项目列表移除，不会删除磁盘文件）", self):
            return
        self._manager.current_image_index = idx
        self._manager.delete_current_image()
        self._refresh_sidebar.emit()
        self._refresh_annotations.emit()
        self._refresh_statistics.emit()
        if self._manager.current_image_index >= 0:
            self._load_image_to_ui.emit()
        else:
            self._canvas.clear_annotations()
            self._bottom_panel.set_description_text("")
            self._status_bar.showMessage("项目中已无图片")

    def _on_description_updated(self, text: str) -> None:
        self._manager.update_description(text)
        self._refresh_statistics.emit()

    def _on_add_tag(self, name: str, color: str, shortcut: str = "") -> None:
        if not name.strip():
            dlg = AddTagDialog(self)
            if dlg.exec() == AddTagDialog.DialogCode.Accepted:
                name = dlg.tag_name()
                color = dlg.tag_color()
                shortcut = ""
            else:
                return
        if self._manager.tag_manager and self._manager.tag_manager.add_tag(name, color, shortcut):
            self._manager.is_dirty = True
            self._refresh_tag_panel.emit()

    def _on_tag_color_changed(self, name: str, color: str) -> None:
        if self._manager.tag_manager and self._manager.tag_manager.set_tag_color(name, color):
            self._manager.is_dirty = True
            self._refresh_annotations.emit()

    def _on_tag_shortcut_changed(self, name: str, key: str) -> None:
        if self._manager.tag_manager:
            if key:
                self._manager.tag_manager.bind_shortcut(name, key)
            else:
                self._manager.tag_manager.unbind_shortcut(name)

    def _on_tag_clicked(self, name: str) -> None:
        if self._selected_annotation_index >= 0:
            cmd = EditLabelCommand(self._manager, self._selected_annotation_index, name)
            self._push_undo_command(cmd)

    def _on_tag_removed(self, name: str) -> None:
        if confirm_delete("删除标签", f"确定删除标签 '{name}' 吗？涉及该标签的标注框将变红。", self):
            if self._manager.tag_manager and self._manager.tag_manager.remove_tag(name):
                self._manager.is_dirty = True
                self._refresh_tag_panel.emit()
                self._refresh_annotations.emit()

    def _on_tag_renamed(self, old_name: str, new_name: str) -> None:
        """批量重命名标签."""
        if not self._manager.tag_manager:
            return
        if self._manager.tag_manager.has_tag(new_name):
            show_warning("提示", f"标签 '{new_name}' 已存在，请使用其他名称。", self)
            return
        count = self._manager.rename_tag_in_all_images(old_name, new_name)
        self._refresh_tag_panel.emit()
        self._refresh_annotations.emit()
        self._refresh_statistics.emit()
        self._status_bar.showMessage(f"标签重命名: '{old_name}' → '{new_name}' (更新 {count} 个标注)")

    def _on_save_tag_preset(self) -> None:
        """保存当前标签库为预设文件."""
        if not self._manager.tag_manager or self._manager.tag_manager.tag_count == 0:
            show_warning("提示", "当前标签库为空。", self)
            return

        import json
        path, _ = QFileDialog.getSaveFileName(
            self, "保存标签预设", "tag_preset.json", "JSON (*.json)"
        )
        if not path:
            return

        tags = self._manager.tag_manager.get_all_tags()
        preset = [{"name": t.name, "color": t.color, "shortcut": t.shortcut} for t in tags]
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(preset, f, ensure_ascii=False, indent=2)
            self._status_bar.showMessage(f"标签预设已保存: {path}")
        except Exception as e:
            show_error("保存失败", str(e), self)

    def _on_load_tag_preset(self) -> None:
        """从预设文件加载标签库."""
        import json
        path, _ = QFileDialog.getOpenFileName(
            self, "加载标签预设", "", "JSON (*.json)"
        )
        if not path:
            return

        try:
            with open(path, "r", encoding="utf-8") as f:
                preset = json.load(f)
            if not isinstance(preset, list):
                show_error("格式错误", "预设文件格式不正确。", self)
                return

            added = 0
            for tag_data in preset:
                name = tag_data.get("name", "")
                color = tag_data.get("color", "#FF0000")
                shortcut = tag_data.get("shortcut", "")
                if name and self._manager.tag_manager:
                    if self._manager.tag_manager.add_tag(name, color, shortcut):
                        added += 1

            if added > 0:
                self._manager.is_dirty = True
                self._refresh_tag_panel.emit()
            self._status_bar.showMessage(f"标签预设已加载: 新增 {added} 个标签")
        except Exception as e:
            show_error("加载失败", str(e), self)

    # ═══════════════════════════════════════════════════════
    #  YOLO / 导入 / 导出 异步工作流核心调度
    # ═══════════════════════════════════════════════════════

    def _on_yolo_auto_annotate(self) -> None:
        """YOLO ONNX 自动化推理管线."""
        # 防止重复点击导致 Worker 泄漏
        if self._yolo_worker is not None and self._yolo_worker.isRunning():
            show_warning("提示", "YOLO 推理正在进行中，请等待完成。", self)
            return

        model_path, _ = QFileDialog.getOpenFileName(self, "选择 YOLO ONNX 模型文件", "", "ONNX (*.onnx)")
        if not model_path:
            return

        names_path, _ = QFileDialog.getOpenFileName(self, "选择类别名称映射文件(可选)", "", "TXT (*.txt);;Names (*.names)")
        class_names = load_class_names_from_file(names_path) if names_path else None

        img_data = self._manager.get_current_image()
        if not img_data:
            return
        full_path = os.path.join(self._manager.current_project.project_dir, img_data.local_path)

        config = YoloModelConfig(
            model_path=model_path,
            conf_threshold=0.25,
            iou_threshold=0.45,
            class_names=tuple(class_names) if class_names else (),
        )
        self._status_bar.showMessage("YOLO 神经网络后台深度推理中...")

        self._yolo_worker = YoloInferenceWorker(full_path, config)
        self._yolo_worker.detections_ready.connect(self._on_yolo_detections_ready)
        self._yolo_worker.finished.connect(self._on_yolo_inference_finished)
        self._yolo_worker.start()

    def _on_yolo_detections_ready(self, detections: list) -> None:
        """接收网络输出并将结果注入底座层.

        detections 已经是 Annotation 对象列表（由 YoloDetector.detect 生成），
        无需再次解包，直接传递给 ProjectManager.
        """
        self._begin_batch_operation()
        if detections:
            self._manager.auto_annotate_from_detections(detections)
        self._end_batch_operation()

    def _on_yolo_inference_finished(self) -> None:
        """推理线程优雅回收与通知总线."""
        self._yolo_worker = None
        self._manager.is_dirty = True
        self._refresh_annotations.emit()
        self._refresh_statistics.emit()
        self._status_bar.showMessage("YOLO 自动标注注入完成。")

    def _on_import_annotations(self) -> None:
        """从主流异构数据格式全量反向对齐导入."""
        # 防止重复点击导致 Worker 泄漏
        if self._annotation_import_worker is not None and self._annotation_import_worker.isRunning():
            show_warning("提示", "标注导入正在进行中，请等待完成。", self)
            return

        dlg = ImportAnnotationsDialog(self)
        if dlg.exec() != ImportAnnotationsDialog.DialogCode.Accepted:
            return

        self._status_bar.showMessage("正在解析标注文件...")
        self._imported_annotations_buf: dict = {}
        self._import_mode = dlg.import_mode()
        self._annotation_import_worker = AnnotationImportWorker(
            dlg.source_dir(),
            dlg.format_name(),
            self,
        )
        self._annotation_import_worker.set_mode(self._import_mode)
        self._annotation_import_worker.annotations_parsed.connect(
            self._on_import_annotation_parsed
        )
        self._annotation_import_worker.finished.connect(self._on_import_worker_finished)
        self._annotation_import_worker.start()

    def _on_import_annotation_parsed(self, basename: str, annotations: list) -> None:
        """逐文件累积解析结果."""
        self._imported_annotations_buf[basename] = annotations

    def _on_import_worker_finished(self, success_count: int, missing_count: int) -> None:
        """导入数据安全归档入库."""
        self._annotation_import_worker = None
        self._begin_batch_operation()
        self._manager.import_annotations_from_parsed(
            self._imported_annotations_buf,
            mode=getattr(self, "_import_mode", "append"),
        )
        self._end_batch_operation()
        self._manager.is_dirty = True
        self._refresh_annotations.emit()
        self._refresh_statistics.emit()
        self._status_bar.showMessage(
            f"标注逆向对齐完毕：成功挂载 {success_count} 个文件"
            + (f"，{missing_count} 个未匹配" if missing_count else "")
        )
        show_info("成功", f"已从外部异构数据中反向同步了 {success_count} 个文件的标注。", self)

    def _on_export(self) -> None:
        """高级多模态多向格式矩阵导出架构."""
        if not self._manager.is_project_open:
            show_warning("提示", "请先打开或创建一个项目。", self)
            return

        dlg = ExportConfigDialog(parent=self, project=self._manager.current_project)
        # 预填充上次导出路径
        last_dir = self._app_config.get_last_export_dir()
        if last_dir and os.path.isdir(last_dir):
            dlg.set_output_dir(last_dir)
        if dlg.exec() != ExportConfigDialog.DialogCode.Accepted:
            return

        out_dir = dlg.get_output_dir() or QFileDialog.getExistingDirectory(
            self, "选择数据导出目标根目录"
        )
        if not out_dir:
            return

        selected = dlg.get_selected_formats()
        if not selected:
            show_warning("提示", "请至少选择一种导出格式。", self)
            return

        # 使用后台线程导出，避免 UI 冻结
        self._status_bar.showMessage("正在导出数据集...")
        self._export_worker_thread = _ExportThread(
            project=self._manager.current_project,
            output_dir=out_dir,
            formats=selected,
            split_ratio=dlg.get_split_ratio(),
            copy_images=dlg.get_copy_images(),
            yolo_sub_formats=dlg.get_yolo_sub_formats(),
        )
        self._export_worker_thread.finished.connect(self._on_export_finished)
        self._export_worker_thread.error.connect(
            lambda msg: show_error("导出异常", f"导出过程中发生错误: {msg}", self)
        )
        self._export_worker_thread.start()

    def _on_export_finished(self, results: dict) -> None:
        """导出完成回调."""
        self._export_worker_thread = None

        failed = [fmt for fmt, count in results.items() if count < 0]
        if failed:
            show_error(
                "导出失败",
                f"以下格式未通过数据校验，导出已跳过：{', '.join(failed)}",
                self,
            )
            self._status_bar.showMessage("导出失败：数据校验未通过")
            return

        total = sum(v for v in results.values() if v > 0)
        self._status_bar.showMessage(f"导出成功：共导出 {total} 个样本")
        show_info("导出成功", f"数据集已成功导出，共 {total} 个样本。", self)
        # 保存导出路径
        if self._export_worker_thread:
            self._app_config.set_last_export_dir(self._export_worker_thread._output_dir)

    # ═══════════════════════════════════════════════════════
    #  图像预处理 / 数据增强 / 切片 / 校验 (V1.3 新增接入)
    # ═══════════════════════════════════════════════════════

    def _on_preprocess(self, operation: str) -> None:
        """图像预处理：旋转/翻转当前图片并同步更新标注坐标."""
        if not self._manager.is_project_open:
            show_warning("提示", "请先打开或创建一个项目。", self)
            return

        img_data = self._manager.get_current_image()
        if not img_data:
            show_warning("提示", "当前没有选中的图片。", self)
            return

        # 防止重复点击
        if self._preprocess_worker is not None and self._preprocess_worker.isRunning():
            show_warning("提示", "预处理正在进行中，请等待完成。", self)
            return

        op_names = {
            "rotate_cw": "顺时针旋转 90°",
            "rotate_ccw": "逆时针旋转 90°",
            "flip_h": "水平翻转",
            "flip_v": "垂直翻转",
        }
        op_name = op_names.get(operation, operation)

        if not confirm_delete("确认预处理", f"将对当前图片执行「{op_name}」操作，此操作会修改原图文件。继续？", self):
            return

        self._status_bar.showMessage(f"正在执行预处理: {op_name}...")
        self._preprocess_worker = PreprocessWorker(
            img_data,
            self._manager.current_project.project_dir,
            operation,
        )
        self._preprocess_worker.finished.connect(self._on_preprocess_finished)
        self._preprocess_worker.error_occurred.connect(self._on_preprocess_error)
        self._preprocess_worker.start()

    def _on_preprocess_finished(self, success: bool) -> None:
        """预处理完成回调."""
        self._preprocess_worker = None
        if success:
            self._manager.is_dirty = True
            self._load_image_to_ui.emit()
            self._refresh_statistics.emit()
            self._status_bar.showMessage("预处理完成，图片和标注坐标已同步更新。")
        else:
            self._status_bar.showMessage("预处理失败。")

    def _on_preprocess_error(self, error_msg: str) -> None:
        """预处理错误回调."""
        self._preprocess_worker = None
        show_error("预处理错误", error_msg, self)
        self._status_bar.showMessage("预处理出错。")

    def _on_tiling(self) -> None:
        """超大图切片：对当前图片执行滑动窗口切片."""
        if not self._manager.is_project_open:
            show_warning("提示", "请先打开或创建一个项目。", self)
            return

        img_data = self._manager.get_current_image()
        if not img_data:
            show_warning("提示", "当前没有选中的图片。", self)
            return

        import cv2
        img_path = os.path.join(
            self._manager.current_project.project_dir, img_data.local_path
        )
        image = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if image is None:
            show_error("错误", f"无法读取图片: {img_data.name}", self)
            return

        H, W = image.shape[:2]
        if W <= 640 and H <= 640:
            show_info("提示", f"当前图片尺寸 {W}x{H} 较小，无需切片。切片功能适用于超大图（>640px）。", self)
            return

        # 使用默认切片配置
        config = TilingConfig(window_size=640, overlap_ratio=0.2)
        engine = TilingEngine(config)

        # 收集当前图片的标注
        bboxes = []
        polygons = []
        for ann in img_data.annotations:
            if ann.is_polygon and ann.polygon_points:
                polygons.append(ann.get_polygon_point_list())
            else:
                bboxes.append((ann.x1, ann.y1, ann.x2, ann.y2))

        # 执行切片
        self._begin_batch_operation()
        tile_count = 0
        images_dir = os.path.join(self._manager.current_project.project_dir, "images")
        base_name = os.path.splitext(img_data.name)[0]

        for tile in engine.generate_tiles(image, bboxes, polygons):
            tile_name = f"{base_name}_tile_{tile.tile_index[0]}_{tile.tile_index[1]}.jpg"
            tile_path = os.path.join(images_dir, tile_name)
            cv2.imwrite(tile_path, tile.image)

            # 将切片作为新图片添加到项目
            self._manager.import_images([tile_path])

            # 为切片添加裁剪后的标注
            tile_img = self._manager.current_project.image_list[-1]
            for bx1, by1, bx2, by2 in tile.bboxes:
                ann = Annotation(x1=bx1, y1=by1, x2=bx2, y2=by2, label="")
                tile_img.annotations.append(ann)
            for poly in tile.polygons:
                # TilingEngine 返回 List[Tuple[int,int]]，需转为 List[dict] 供 Annotation 使用
                poly_dicts = [{"x": int(p[0]), "y": int(p[1])} for p in poly]
                ann = Annotation.create_polygon_annotation(poly_dicts, label="")
                tile_img.annotations.append(ann)

            tile_count += 1

        self._end_batch_operation()
        self._manager.is_dirty = True
        self._refresh_sidebar.emit()
        self._refresh_statistics.emit()
        self._status_bar.showMessage(f"切片完成: 生成 {tile_count} 个切片（{W}x{H} → 640x640）")
        show_info("切片完成", f"已将超大图切分为 {tile_count} 个 640x640 的切片。\n裁剪后的标注已同步写入每个切片。", self)

    def _on_validate_dataset(self) -> None:
        """数据集校验：导出前全量检查图片/标注/标签合法性."""
        if not self._manager.is_project_open:
            show_warning("提示", "请先打开或创建一个项目。", self)
            return

        self._status_bar.showMessage("正在执行数据集全量校验...")
        validator = DatasetValidator(self._manager.current_project)
        report = validator.validate()

        if report.is_valid:
            show_info("校验通过", "✓ 数据集校验通过，所有图片和标注均合法。\n可以安全导出。", self)
            self._status_bar.showMessage("数据集校验通过。")
        else:
            show_error(
                "校验失败",
                report.summary + "\n\n请修复以上错误后重新导出。",
                self,
            )
            self._status_bar.showMessage(f"数据集校验失败: {report.error_count} 个错误, {report.warning_count} 个警告")

    def _on_augment(self) -> None:
        """数据增强：对项目图片执行像素级增强."""
        if not self._manager.is_project_open:
            show_warning("提示", "请先打开或创建一个项目。", self)
            return

        if not self._manager.current_project.image_list:
            show_warning("提示", "项目中没有图片，请先导入图片。", self)
            return

        if self._augmentation_worker is not None and self._augmentation_worker.isRunning():
            show_warning("提示", "数据增强正在进行中，请等待完成。", self)
            return

        dlg = AugmentationDialog(self, image_count=len(self._manager.current_project.image_list))
        if dlg.exec() != AugmentationDialog.DialogCode.Accepted:
            return

        operations = dlg.get_operations()
        if not operations:
            show_warning("提示", "请至少选择一种增强操作。", self)
            return

        num_copies = dlg.get_num_copies()
        image_paths = [
            os.path.join(self._manager.current_project.project_dir, img.local_path)
            for img in self._manager.current_project.image_list
            if os.path.exists(os.path.join(self._manager.current_project.project_dir, img.local_path))
        ]

        output_dir = os.path.join(self._manager.current_project.project_dir, "images")

        self._status_bar.showMessage("正在执行数据增强...")
        self._augmentation_worker = AugmentationWorker(
            image_paths, output_dir, operations, num_copies, self
        )
        self._augmentation_worker.finished.connect(self._on_augmentation_finished)
        self._augmentation_worker.start()

    def _on_augmentation_finished(self, count: int) -> None:
        """增强完成回调."""
        self._augmentation_worker = None

        # 将增强后的图片导入项目
        output_dir = os.path.join(self._manager.current_project.project_dir, "images")
        aug_files = [
            os.path.join(output_dir, f)
            for f in os.listdir(output_dir)
            if "_aug_" in f and os.path.isfile(os.path.join(output_dir, f))
        ]

        imported = 0
        if aug_files:
            self._begin_batch_operation()
            imported = self._manager.import_images(aug_files)
            self._end_batch_operation()

        if imported > 0:
            self._refresh_sidebar.emit()
            self._refresh_statistics.emit()

        self._status_bar.showMessage(f"数据增强完成: 生成 {count} 张增强图片，{imported} 张已导入项目")
        show_info("增强完成", f"已生成 {count} 张增强图片并导入项目。", self)

    # ═══════════════════════════════════════════════════════
    #  GrabCut 半自动多边形分割
    # ═══════════════════════════════════════════════════════

    def _toggle_brush_mode(self) -> None:
        """切换画笔模式（B 键）."""
        if not self._manager.is_project_open:
            return
        if self._canvas.has_pending_polygon():
            self._canvas.cancel_pending_polygon()

        new_state = not self._canvas.is_brush_mode
        self._canvas.set_brush_mode(new_state)
        if new_state:
            self._status_bar.showMessage("🖌 画笔模式：在目标物体上涂抹标记前景区域，松开鼠标后自动分割")
        else:
            self._status_bar.showMessage("画笔模式已退出")

    def _on_brush_strokes_completed(self, strokes: list) -> None:
        """画笔涂抹完成 → 执行 GrabCut 分割."""
        img_data = self._manager.get_current_image()
        if not img_data:
            return

        img_path = os.path.join(
            self._manager.current_project.project_dir, img_data.local_path
        )

        import cv2
        image = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if image is None:
            self._status_bar.showMessage("无法读取图片，GrabCut 分割失败")
            return

        self._status_bar.showMessage("正在执行 GrabCut 分割...")
        self._grabcut_strokes = strokes

        # 同步执行（对于 640x640 级别图片，GrabCut 通常 < 1s）
        engine = GrabCutEngine()
        result = engine.segment_with_strokes(
            image, strokes, (img_data.width, img_data.height)
        )

        if result and result.is_valid:
            # 显示待确认多边形（带呼吸动画）
            points = [(p.x, p.y) for p in result.points]
            self._canvas.set_pending_polygon(points)
            self._canvas.set_brush_mode(False)
            self._status_bar.showMessage(
                f"GrabCut 分割完成（{len(points)} 个顶点）— 按 Enter 确认，Esc 取消"
            )
        else:
            self._status_bar.showMessage("GrabCut 分割失败：未找到有效轮廓，请增加涂抹面积后重试")

    def _on_confirm_pending_polygon(self) -> None:
        """Enter 键：确认 GrabCut 分割结果为多边形标注."""
        points = self._canvas.confirm_pending_polygon()
        if not points:
            return

        # 转换为 dict 格式供 Annotation 使用
        poly_dicts = [{"x": int(p[0]), "y": int(p[1])} for p in points]

        # 弹出标签输入对话框
        dlg = LabelInputDialog(
            parent=self,
            completions=self._manager.tag_manager.get_all_tag_names() if self._manager.tag_manager else [],
        )
        if dlg.exec() == LabelInputDialog.DialogCode.Accepted:
            label = dlg.label_text()
        else:
            label = ""

        cmd = AddAnnotationCommand(
            self._manager, points, label, is_polygon=True
        )
        self._push_undo_command(cmd)
        self._history_panel.add_entry(f"确认多边形 ({len(points)} 顶点, {label or '无标签'})")
        self._status_bar.showMessage(f"多边形标注已确认（{len(points)} 个顶点，标签: {label or '无'}）")
        self._try_auto_advance()

    def _on_cancel_brush_or_polygon(self) -> None:
        """Esc 键：取消画笔模式或待确认多边形."""
        if self._canvas.has_pending_polygon():
            self._canvas.cancel_pending_polygon()
            self._status_bar.showMessage("多边形已取消")
        elif self._canvas.is_brush_mode:
            self._canvas.set_brush_mode(False)
            self._status_bar.showMessage("画笔模式已退出")

    # ═══════════════════════════════════════════════════════
    #  键盘快捷键中枢 — 含文本控件焦点防御，防串键
    # ═══════════════════════════════════════════════════════

    def keyPressEvent(self, event: QKeyEvent) -> None:
        """主窗口顶级高能快捷键分发中枢 (合并版)."""
        key = event.key()
        modifiers = event.modifiers()

        # 防御机制：文本输入控件聚焦时拦截快捷键，避免串键
        from PySide6.QtWidgets import QLineEdit, QTextEdit, QPlainTextEdit
        focused = QApplication.focusWidget()
        if isinstance(focused, (QLineEdit, QTextEdit, QPlainTextEdit)):
            super().keyPressEvent(event)
            return

        if modifiers == Qt.KeyboardModifier.NoModifier:
            # ── 图片导航 A / D ─────────────────────────
            if key == Qt.Key.Key_A:
                img = self._manager.switch_image(-1)
                if img:
                    self._sidebar.set_current_index(self._manager.current_image_index)
                    self._load_image_to_ui.emit()
            elif key == Qt.Key.Key_D:
                img = self._manager.switch_image(1)
                if img:
                    self._sidebar.set_current_index(self._manager.current_image_index)
                    self._load_image_to_ui.emit()
            # ── 删除选中框 ──────────────────────────────
            elif key == Qt.Key.Key_Delete:
                self._on_delete_selected()
            # ── 1-9 快捷标签（使用快捷键绑定而非列表索引）────
            elif Qt.Key.Key_1 <= key <= Qt.Key.Key_9:
                shortcut = chr(key)
                if self._manager.tag_manager and self._selected_annotation_index >= 0:
                    tag = self._manager.tag_manager.find_by_shortcut(shortcut)
                    if tag:
                        cmd = EditLabelCommand(self._manager, self._selected_annotation_index, tag.name)
                        self._push_undo_command(cmd)
            # ── B 键：切换画笔模式（GrabCut 涂抹）──────
            elif key == Qt.Key.Key_B:
                self._toggle_brush_mode()
            # ── H 键：切换标注可见性 ─────────────────
            elif key == Qt.Key.Key_H:
                visible = self._canvas.toggle_annotations_visibility()
                mode = "显示" if visible else "隐藏"
                self._status_bar.showMessage(f"标注已{mode}")
            # ── F 键：聚焦选中标注框 ─────────────────
            elif key == Qt.Key.Key_F:
                self._canvas.focus_selected_annotation()
            # ── M 键：切换测量模式 ─────────────────
            elif key == Qt.Key.Key_M:
                self._canvas.set_measure_mode(not self._canvas.is_measure_mode)
                mode = "开启" if self._canvas.is_measure_mode else "关闭"
                self._status_bar.showMessage(f"测量模式已{mode}")
            # ── G 键：切换网格 ─────────────────────
            elif key == Qt.Key.Key_G:
                visible = self._canvas.toggle_grid()
                self._grid_action.setChecked(visible)
            # ── I 键：取色器 ─────────────────────
            elif key == Qt.Key.Key_I:
                self._canvas.set_eyedropper_mode(not self._canvas.is_eyedropper_mode)
                mode = "开启" if self._canvas.is_eyedropper_mode else "关闭"
                self._status_bar.showMessage(f"取色器已{mode}，点击图片取色")
            # ── O 键：椭圆模式 ─────────────────────
            elif key == Qt.Key.Key_O:
                self._canvas.set_ellipse_mode(not self._canvas.is_ellipse_mode)
                mode = "开启" if self._canvas.is_ellipse_mode else "关闭"
                self._status_bar.showMessage(f"椭圆模式已{mode}，拖拽绘制椭圆")
            # ── T 键：文字/箭头模式 ─────────────────
            elif key == Qt.Key.Key_T:
                if self._canvas.is_text_mode:
                    self._canvas.set_text_mode(False)
                    self._canvas.set_arrow_mode(True)
                    self._status_bar.showMessage("箭头模式已开启，拖拽绘制箭头")
                elif self._canvas.is_arrow_mode:
                    self._canvas.set_arrow_mode(False)
                    self._status_bar.showMessage("箭头模式已关闭")
                else:
                    self._canvas.set_text_mode(True)
                    self._status_bar.showMessage("文字模式已开启，点击图片添加文字")
            # ── L 键：线段模式 ─────────────────────
            elif key == Qt.Key.Key_L:
                self._canvas.set_line_mode(not self._canvas.is_line_mode)
                mode = "开启" if self._canvas.is_line_mode else "关闭"
                self._status_bar.showMessage(f"线段模式已{mode}，拖拽绘制线段")
            # ── P 键：关键点模式 ───────────────────
            elif key == Qt.Key.Key_P:
                self._canvas.set_point_mode(not self._canvas.is_point_mode)
                mode = "开启" if self._canvas.is_point_mode else "关闭"
                self._status_bar.showMessage(f"关键点模式已{mode}，点击创建关键点")
            # ── Enter：确认待确认多边形 ─────────────────
            elif key == Qt.Key.Key_Return or key == Qt.Key.Key_Enter:
                self._on_confirm_pending_polygon()
            # ── Esc：取消画笔模式或待确认多边形 ──────────
            elif key == Qt.Key.Key_Escape:
                if self._canvas.is_editing_polygon:
                    self._canvas.finish_polygon_edit(save=False)
                    self._status_bar.showMessage("多边形编辑已取消")
                elif self._canvas.is_measure_mode:
                    self._canvas.set_measure_mode(False)
                    self._status_bar.showMessage("测量模式已关闭")
                elif self._canvas.is_eyedropper_mode:
                    self._canvas.set_eyedropper_mode(False)
                    self._status_bar.showMessage("取色器已关闭")
                else:
                    self._on_cancel_brush_or_polygon()
            # ── Enter：确认多边形编辑 ─────────────
            elif key == Qt.Key.Key_Return or key == Qt.Key.Key_Enter:
                if self._canvas.is_editing_polygon:
                    self._canvas.finish_polygon_edit(save=True)
                    self._status_bar.showMessage("多边形顶点已更新")
                else:
                    self._on_confirm_pending_polygon()

        # 向上交付，防止基类原生快捷键流产（如 Ctrl+Z / Tab 等）
        super().keyPressEvent(event)

    def _on_delete_selected(self) -> None:
        """删除当前视窗中处于 Focus 状态下的标注框（支持多选批量删除）."""
        indices = self._canvas.get_selected_indices()
        if len(indices) > 1:
            # 批量删除
            if not confirm_delete("批量删除", f"确定删除选中的 {len(indices)} 个标注框吗？", self):
                return
            self._manager.remove_annotations(indices)
            self._selected_annotation_index = -1
            self._refresh_annotations.emit()
            self._refresh_statistics.emit()
            self._history_panel.add_entry(f"批量删除 {len(indices)} 个标注框")
        elif self._selected_annotation_index >= 0:
            self._on_box_deleted(self._selected_annotation_index)
            self._selected_annotation_index = -1
            self._refresh_annotations.emit()

    def _on_zoom_fit(self) -> None:
        """通知 Canvas 重置仿射变换矩阵，实现自适应缩放."""
        self._canvas.fitInView(self._canvas.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    # ═══════════════════════════════════════════════════════
    #  V1.4 新功能：批量 YOLO / 亮度对比度 / 统计导出 / 拖拽
    # ═══════════════════════════════════════════════════════

    def _on_zoom_1to1(self) -> None:
        """1:1 原始大小缩放."""
        self._canvas.resetTransform()

    def _toggle_auto_advance(self, checked: bool) -> None:
        """切换标注后自动切换下一张."""
        self._auto_advance_enabled = checked
        mode = "开启" if checked else "关闭"
        self._status_bar.showMessage(f"标注后自动切换下一张已{mode}")

    def _toggle_crosshair(self, checked: bool) -> None:
        """切换十字准星模式."""
        self._canvas.set_crosshair_mode(checked)
        mode = "开启" if checked else "关闭"
        self._status_bar.showMessage(f"十字准星已{mode}")

    def _toggle_auto_label(self, checked: bool) -> None:
        """切换自动沿用上次标签."""
        self._auto_apply_last_label = checked
        mode = "开启" if checked else "关闭"
        self._status_bar.showMessage(f"自动沿用上次标签已{mode}")

    def _toggle_grid(self, checked: bool) -> None:
        """切换网格叠加."""
        self._canvas.toggle_grid()
        mode = "显示" if checked else "隐藏"
        self._status_bar.showMessage(f"网格已{mode}")

    def _set_autosave_interval(self, seconds: int) -> None:
        """设置自动保存间隔."""
        self._autosaver.setInterval(seconds * 1000)
        self._status_bar.showMessage(f"自动保存间隔已设为 {seconds} 秒")

    def _set_undo_limit(self, limit: int) -> None:
        """设置撤销步数."""
        self._undo_stack.setUndoLimit(limit)
        self._status_bar.showMessage(f"撤销步数已设为 {limit} 步")

    def _set_annotation_opacity(self, opacity: int) -> None:
        """设置标注框透明度."""
        self._canvas.set_annotation_opacity(opacity)
        self._status_bar.showMessage(f"标注透明度已设为 {opacity}%")

    def _rotate_view(self, angle: int) -> None:
        """旋转画布视图（仅显示，不修改原图）."""
        if angle == 0:
            self._canvas.resetTransform()
        else:
            self._canvas.rotate(angle)
        self._status_bar.showMessage(f"视图已旋转 {angle}°")

    def _rotate_view_custom(self) -> None:
        """弹出对话框让用户输入任意角度旋转视图."""
        angle, ok = QInputDialog.getInt(
            self, "任意角度旋转视图", "旋转角度（度）:",
            value=0, min=-3600, max=3600, step=1,
        )
        if ok:
            if angle == 0:
                self._canvas.resetTransform()
            else:
                self._canvas.rotate(angle)
            self._status_bar.showMessage(f"视图已旋转 {angle}°")

    def _rotate_canvas_custom(self) -> None:
        """弹出对话框让用户输入任意角度旋转画布."""
        angle, ok = QInputDialog.getInt(
            self, "任意角度旋转画布", "旋转角度（度）:",
            value=0, min=-3600, max=3600, step=1,
        )
        if ok:
            if angle == 0:
                self._canvas.resetTransform()
            else:
                self._canvas.rotate(angle)
            self._status_bar.showMessage(f"画布已旋转 {angle}°")

    def _toggle_rotation_bar(self) -> None:
        """显示 / 隐藏旋转滑动条."""
        visible = not self._rotation_bar.isVisible()
        self._rotation_bar.setVisible(visible)
        self._rotation_bar_action.setChecked(visible)
        if visible:
            self._status_bar.showMessage("旋转滑动条已开启，拖动滑块调整角度")
        else:
            self._status_bar.showMessage("旋转滑动条已关闭")

    def _on_rotation_slider_changed(self, value: int) -> None:
        """滑动条角度变化时实时旋转视图."""
        self._rotation_label.setText(f"{value}°")
        self._canvas.resetTransform()
        if value != 0:
            self._canvas.rotate(value)

    def _on_rotation_slider_reset(self) -> None:
        """重置滑动条和视图旋转."""
        self._rotation_slider.setValue(0)
        self._canvas.resetTransform()
        self._status_bar.showMessage("视图旋转已重置")

    def _apply_theme(self, theme: str) -> None:
        """应用主题."""
        if theme == "dark":
            theme_path = os.path.join(os.path.dirname(__file__), "..", "resources", "themes.qss")
        else:
            # 明亮主题：使用空样式表（系统默认）
            theme_path = None

        if theme_path and os.path.exists(theme_path):
            with open(theme_path, "r", encoding="utf-8") as f:
                QApplication.instance().setStyleSheet(f.read())
        else:
            QApplication.instance().setStyleSheet("")

        self._status_bar.showMessage(f"已切换到{'暗黑' if theme == 'dark' else '明亮'}主题")

    def _toggle_snap(self, checked: bool) -> None:
        """切换吸附对齐."""
        self._canvas.set_snap_enabled(checked)
        mode = "开启" if checked else "关闭"
        self._status_bar.showMessage(f"吸附对齐已{mode}")

    def _on_crop_to_selection(self) -> None:
        """裁剪图片到选中标注框区域."""
        if self._selected_annotation_index < 0:
            show_warning("提示", "请先选中一个标注框。", self)
            return

        img_data = self._manager.get_current_image()
        if not img_data:
            return

        ann = img_data.annotations[self._selected_annotation_index]
        img_path = os.path.join(self._manager.current_project.project_dir, img_data.local_path)

        import cv2
        image = cv2.imread(img_path)
        if image is None:
            show_error("错误", "无法读取图片。", self)
            return

        # 裁剪
        x1, y1, x2, y2 = ann.x1, ann.y1, ann.x2, ann.y2
        cropped = image[y1:y2, x1:x2]

        if cropped.size == 0:
            show_error("错误", "裁剪区域无效。", self)
            return

        # 更新标注坐标
        for a in img_data.annotations:
            a.x1 -= x1
            a.y1 -= y1
            a.x2 -= x1
            a.y2 -= y1
            a.normalize()

        # 保存裁剪后的图片
        cv2.imwrite(img_path, cropped)
        img_data.width = x2 - x1
        img_data.height = y2 - y1
        self._manager.is_dirty = True
        self._load_image_to_ui.emit()
        self._history_panel.add_entry(f"裁剪图片到标注区域 ({x2-x1}x{y2-y1})")
        self._status_bar.showMessage(f"图片已裁剪到 {x2-x1}x{y2-y1}")

    def _on_batch_change_label(self) -> None:
        """批量更改当前图片中的标签."""
        img = self._manager.get_current_image()
        if not img or not img.annotations:
            show_warning("提示", "当前图片没有标注。", self)
            return

        # 获取当前图片中使用的标签
        labels_in_use = sorted(set(ann.label for ann in img.annotations if ann.label))
        if not labels_in_use:
            show_warning("提示", "当前图片没有带标签的标注。", self)
            return

        from PySide6.QtWidgets import QInputDialog as _QID
        old_label, ok = _QID.getItem(
            self, "批量更改标签", "选择要替换的标签:", labels_in_use, 0, False,
        )
        if not ok:
            return

        new_label, ok = _QID.getText(
            self, "批量更改标签", f"将「{old_label}」替换为:", QLineEdit.EchoMode.Normal, old_label,
        )
        if not ok or not new_label.strip() or new_label.strip() == old_label:
            return

        new_label = new_label.strip()
        count = 0
        for ann in img.annotations:
            if ann.label == old_label:
                ann.label = new_label
                count += 1

        if count > 0:
            if self._manager.tag_manager and not self._manager.tag_manager.has_tag(new_label):
                self._manager.tag_manager.add_tag(new_label)
            self._manager.is_dirty = True
            self._refresh_annotations.emit()
            self._refresh_tag_panel.emit()
            self._refresh_statistics.emit()
            self._status_bar.showMessage(f"批量更改: '{old_label}' → '{new_label}' ({count} 个标注)")

    def _on_annotation_context_menu(self, idx: int, global_pos) -> None:
        """标注框右键菜单."""
        from PySide6.QtWidgets import QMenu as _QMenu, QAction as _QAction
        menu = _QMenu(self)

        edit_action = _QAction("编辑标签", self)
        edit_action.triggered.connect(lambda: self._edit_annotation_label(idx))
        menu.addAction(edit_action)

        focus_action = _QAction("聚焦此框", self)
        focus_action.triggered.connect(self._canvas.focus_selected_annotation)
        menu.addAction(focus_action)

        copy_action = _QAction("复制标注", self)
        copy_action.triggered.connect(self._on_copy_annotations)
        menu.addAction(copy_action)

        menu.addSeparator()

        delete_action = _QAction("删除标注", self)
        delete_action.triggered.connect(lambda: self._on_box_deleted(idx))
        menu.addAction(delete_action)

        menu.exec(global_pos)

    def _edit_annotation_label(self, idx: int) -> None:
        """编辑指定标注框的标签."""
        img = self._manager.get_current_image()
        if not img or not (0 <= idx < len(img.annotations)):
            return
        ann = img.annotations[idx]
        dlg = LabelInputDialog(
            parent=self,
            default_text=ann.label,
            completions=self._manager.tag_manager.get_all_tag_names() if self._manager.tag_manager else [],
        )
        if dlg.exec() == LabelInputDialog.DialogCode.Accepted:
            cmd = EditLabelCommand(self._manager, idx, dlg.label_text())
            self._push_undo_command(cmd)
            self._refresh_annotations.emit()

    def _on_polygon_vertices_changed(self, ann_index: int, new_points: list) -> None:
        """多边形顶点编辑完成回调."""
        img = self._manager.get_current_image()
        if not img or not (0 <= ann_index < len(img.annotations)):
            return
        ann = img.annotations[ann_index]
        ann.polygon_points = new_points
        ann.update_bounding_box_from_polygon()
        self._manager.is_dirty = True
        self._refresh_annotations.emit()
        self._status_bar.showMessage(f"多边形顶点已更新 ({len(new_points)} 个顶点)")

    def _try_auto_advance(self) -> None:
        """如果启用了自动切换，则跳转到下一张图片."""
        if not self._auto_advance_enabled:
            return
        img = self._manager.switch_image(1)
        if img:
            self._sidebar.set_current_index(self._manager.current_image_index)
            self._load_image_to_ui.emit()

    def _on_backup_project(self) -> None:
        """备份项目：将整个项目目录打包为 .zip."""
        if not self._manager.is_project_open:
            show_warning("提示", "请先打开或创建一个项目。", self)
            return

        import zipfile
        from datetime import datetime

        default_name = f"{self._manager.project_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.zip"
        save_path, _ = QFileDialog.getSaveFileName(
            self, "保存项目备份", default_name, "ZIP (*.zip)"
        )
        if not save_path:
            return

        try:
            project_dir = self._manager.project_dir
            with zipfile.ZipFile(save_path, 'w', zipfile.ZIP_DEFLATED) as zf:
                for root, dirs, files in os.walk(project_dir):
                    for f in files:
                        file_path = os.path.join(root, f)
                        arcname = os.path.relpath(file_path, project_dir)
                        zf.write(file_path, arcname)

            size_mb = os.path.getsize(save_path) / (1024 * 1024)
            self._status_bar.showMessage(f"项目备份完成: {save_path} ({size_mb:.1f}MB)")
            show_info("备份成功", f"项目已备份到:\n{save_path}\n大小: {size_mb:.1f}MB", self)
        except Exception as e:
            show_error("备份失败", str(e), self)

    def _on_copy_yolo_annotations(self) -> None:
        """复制当前图片标注为 YOLO 格式到剪贴板."""
        img = self._manager.get_current_image()
        if not img or not img.annotations:
            show_warning("提示", "当前图片没有标注。", self)
            return

        if img.width <= 0 or img.height <= 0:
            show_warning("提示", "图片尺寸未知，无法归一化坐标。", self)
            return

        # 构建标签索引
        tag_names = []
        if self._manager.tag_manager:
            tag_names = self._manager.tag_manager.get_all_tag_names()
        tag_index = {name: i for i, name in enumerate(tag_names)}

        lines = []
        for ann in img.annotations:
            cls_id = tag_index.get(ann.label, 0)
            if ann.is_polygon and ann.polygon_points:
                pts = ann.get_polygon_point_list()
                coords = " ".join(f"{x/img.width:.6f} {y/img.height:.6f}" for x, y in pts)
                lines.append(f"{cls_id} {coords}")
            else:
                cx = (ann.x1 + ann.x2) / 2.0 / img.width
                cy = (ann.y1 + ann.y2) / 2.0 / img.height
                w = (ann.x2 - ann.x1) / img.width
                h = (ann.y2 - ann.y1) / img.height
                lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

        text = "\n".join(lines)
        QApplication.clipboard().setText(text)
        self._status_bar.showMessage(f"已复制 {len(lines)} 条 YOLO 标注到剪贴板")

    def _on_paste_image(self) -> None:
        """从剪贴板粘贴图片到项目."""
        if not self._manager.is_project_open:
            show_warning("提示", "请先打开或创建一个项目。", self)
            return

        clipboard = QApplication.clipboard()
        pixmap = clipboard.pixmap()
        if pixmap.isNull():
            show_warning("提示", "剪贴板中没有图片。", self)
            return

        from datetime import datetime

        # 保存到项目 images/ 目录
        images_dir = os.path.join(self._manager.current_project.project_dir, "images")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"clipboard_{timestamp}.png"
        save_path = os.path.join(images_dir, filename)

        pixmap.save(save_path, "PNG")

        # 导入到项目
        count = self._manager.import_images([save_path])
        if count > 0:
            self._refresh_sidebar.emit()
            self._load_image_to_ui.emit()
            self._status_bar.showMessage(f"已从剪贴板粘贴图片: {filename}")

    def _on_paste_yolo_annotations(self) -> None:
        """从剪贴板粘贴 YOLO 格式标注."""
        img = self._manager.get_current_image()
        if not img:
            show_warning("提示", "请先打开项目并选择图片。", self)
            return

        if img.width <= 0 or img.height <= 0:
            show_warning("提示", "图片尺寸未知，无法反归一化坐标。", self)
            return

        text = QApplication.clipboard().text()
        if not text or not text.strip():
            show_warning("提示", "剪贴板为空。", self)
            return

        # 获取标签名列表
        tag_names = []
        if self._manager.tag_manager:
            tag_names = self._manager.tag_manager.get_all_tag_names()

        added = 0
        self._begin_batch_operation()
        for line in text.strip().split("\n"):
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            try:
                cls_id = int(parts[0])
                coords = [float(x) for x in parts[1:]]
                label = tag_names[cls_id] if 0 <= cls_id < len(tag_names) else f"class_{cls_id}"

                if len(coords) == 4:
                    # 矩形: cx cy w h
                    cx, cy, w, h = coords
                    x1 = int((cx - w / 2) * img.width)
                    y1 = int((cy - h / 2) * img.height)
                    x2 = int((cx + w / 2) * img.width)
                    y2 = int((cy + h / 2) * img.height)
                    ann = Annotation(x1=x1, y1=y1, x2=x2, y2=y2, label=label)
                elif len(coords) >= 6 and len(coords) % 2 == 0:
                    # 多边形: x1 y1 x2 y2 ...
                    poly_points = []
                    for j in range(0, len(coords), 2):
                        poly_points.append({"x": int(coords[j] * img.width), "y": int(coords[j+1] * img.height)})
                    ann = Annotation.create_polygon_annotation(poly_points, label=label)
                else:
                    continue

                img.annotations.append(ann)
                added += 1
            except (ValueError, IndexError):
                continue

        self._end_batch_operation()
        if added > 0:
            self._manager.is_dirty = True
            self._refresh_annotations.emit()
            self._refresh_statistics.emit()
        self._status_bar.showMessage(f"已粘贴 {added} 条 YOLO 标注")

    def _toggle_fullscreen(self) -> None:
        """切换全屏模式."""
        if self._is_fullscreen:
            self.showNormal()
            self._sidebar.show()
            self._tag_panel.show()
            self._annotation_list_panel.show()
            self._stats_panel.show()
            self._bottom_panel.show()
            self._is_fullscreen = False
        else:
            self._sidebar.hide()
            self._bottom_panel.hide()
            self.showFullScreen()
            self._is_fullscreen = True

    def _toggle_compare_mode(self, checked: bool) -> None:
        """切换对比模式：显示原图备份与当前图的对比."""
        if not self._manager.is_project_open:
            return

        img_data = self._manager.get_current_image()
        if not img_data:
            return

        if checked:
            # 创建原图备份
            img_path = os.path.join(self._manager.current_project.project_dir, img_data.local_path)
            backup_dir = os.path.join(self._manager.current_project.project_dir, "cache")
            os.makedirs(backup_dir, exist_ok=True)
            backup_path = os.path.join(backup_dir, f"backup_{img_data.name}")

            if not os.path.exists(backup_path):
                import shutil
                shutil.copy2(img_path, backup_path)

            # 显示对比信息
            self._status_bar.showMessage(f"对比模式已开启 — 原图备份: cache/backup_{img_data.name}")
        else:
            self._status_bar.showMessage("对比模式已关闭")

    def _on_merge_project(self) -> None:
        """合并项目：将另一个项目的标注导入到当前项目."""
        if not self._manager.is_project_open:
            show_warning("提示", "请先打开或创建一个项目。", self)
            return

        json_path, _ = QFileDialog.getOpenFileName(
            self, "选择要合并的项目文件", "", "JSON (*.json)"
        )
        if not json_path:
            return

        from utils.json_handler import load_project
        other_project = load_project(json_path)
        if other_project is None:
            show_error("错误", "无法加载项目文件。", self)
            return

        # 按文件名匹配导入标注
        current_images = {img.name: img for img in self._manager.current_project.image_list}
        imported = 0

        for other_img in other_project.image_list:
            if other_img.name in current_images:
                current_img = current_images[other_img.name]
                for ann in other_img.annotations:
                    # 自动注册新标签
                    if ann.label and self._manager.tag_manager and not self._manager.tag_manager.has_tag(ann.label):
                        self._manager.tag_manager.add_tag(ann.label)
                    current_img.annotations.append(copy.deepcopy(ann))
                imported += 1

        if imported > 0:
            self._manager.is_dirty = True
            self._refresh_annotations.emit()
            self._refresh_statistics.emit()

        self._status_bar.showMessage(f"项目合并完成: 匹配 {imported} 张图片")
        show_info("合并完成", f"已从另一个项目合并 {imported} 张图片的标注。", self)

    def _toggle_slideshow(self) -> None:
        """切换幻灯片播放."""
        if self._slideshow_active:
            self._stop_slideshow()
        else:
            if not self._manager.is_project_open or not self._manager.current_project.image_list:
                show_warning("提示", "请先打开项目并导入图片。", self)
                return
            self._slideshow_paused = False
            self._btn_slideshow_pause.setText("⏸")
            self._slideshow_timer.start()
            self._slideshow_active = True
            self._slideshow_controls.setVisible(True)
            self._status_bar.addPermanentWidget(self._slideshow_controls)
            self._status_bar.showMessage("幻灯片播放中...")

    def _pause_slideshow(self) -> None:
        """暂停 / 继续幻灯片播放."""
        if not self._slideshow_active:
            return
        if self._slideshow_paused:
            self._slideshow_paused = False
            self._slideshow_timer.start()
            self._btn_slideshow_pause.setText("⏸")
            self._status_bar.showMessage("幻灯片继续播放...")
        else:
            self._slideshow_paused = True
            self._slideshow_timer.stop()
            self._btn_slideshow_pause.setText("▶")
            self._status_bar.showMessage("幻灯片已暂停")

    def _stop_slideshow(self) -> None:
        """停止幻灯片播放."""
        self._slideshow_timer.stop()
        self._slideshow_active = False
        self._slideshow_paused = False
        self._slideshow_controls.setVisible(False)
        self._status_bar.removePermanentWidget(self._slideshow_controls)
        self._status_bar.showMessage("幻灯片播放已停止")

    def _on_slideshow_tick(self) -> None:
        """幻灯片定时器回调."""
        img = self._manager.switch_image(1)
        if img:
            self._sidebar.set_current_index(self._manager.current_image_index)
            self._load_image_to_ui.emit()
        else:
            # 到达最后一张，停止
            self._stop_slideshow()
            self._status_bar.showMessage("幻灯片播放结束")

    def _on_export_html_report(self) -> None:
        """导出 HTML 报告."""
        if not self._manager.is_project_open:
            show_warning("提示", "请先打开或创建一个项目。", self)
            return

        save_path, _ = QFileDialog.getSaveFileName(
            self, "保存 HTML 报告", "report.html", "HTML (*.html)"
        )
        if not save_path:
            return

        stats = self._manager.get_statistics()
        project = self._manager.current_project

        html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>BoxInk 报告 - {project.project_name}</title>
<style>
body {{ font-family: Arial, sans-serif; margin: 20px; background: #f5f5f5; }}
h1 {{ color: #0d7377; }}
table {{ border-collapse: collapse; width: 100%; margin: 10px 0; }}
th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
th {{ background: #0d7377; color: white; }}
.bar {{ background: #0d7377; height: 20px; border-radius: 3px; }}
</style></head><body>
<h1>BoxInk 项目报告</h1>
<h2>{project.project_name}</h2>
<p>生成时间: {__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
<h3>概览</h3>
<table>
<tr><th>指标</th><th>值</th></tr>
<tr><td>总图片数</td><td>{stats['total_images']}</td></tr>
<tr><td>总标注数</td><td>{stats['total_annotations']}</td></tr>
</table>
<h3>标签分布</h3>
<table>
<tr><th>标签</th><th>数量</th><th>占比</th></tr>"""

        total = stats['total_annotations'] or 1
        for label, count in sorted(stats['per_label'].items(), key=lambda x: -x[1]):
            pct = count / total * 100
            html += f'<tr><td>{label}</td><td>{count}</td><td>{pct:.1f}%</td></tr>'

        html += """</table>
<h3>每图标注数分布</h3>
<table>
<tr><th>区间</th><th>图片数</th></tr>"""

        for bucket, count in stats.get('per_image_dist', {}).items():
            html += f'<tr><td>{bucket}</td><td>{count}</td></tr>'

        html += """</table>
</body></html>"""

        try:
            with open(save_path, "w", encoding="utf-8") as f:
                f.write(html)
            self._status_bar.showMessage(f"HTML 报告已导出: {save_path}")
            show_info("导出成功", f"HTML 报告已保存到:\n{save_path}", self)
        except Exception as e:
            show_error("导出失败", str(e), self)

    def _save_layout(self) -> None:
        """保存窗口布局."""
        self._app_config.set_window_size(self.width(), self.height())
        self._status_bar.showMessage("窗口布局已保存")

    def _reset_layout(self) -> None:
        """重置窗口布局."""
        self.resize(1280, 800)
        self._status_bar.showMessage("窗口布局已重置为默认")

    def _toggle_rounded_corners(self, checked: bool) -> None:
        """切换圆角标注框."""
        self._canvas.set_rounded_corners(checked)
        mode = "开启" if checked else "关闭"
        self._status_bar.showMessage(f"圆角标注框已{mode}")

    def _toggle_shadow(self, checked: bool) -> None:
        """切换标注框阴影."""
        self._canvas.set_shadow_enabled(checked)
        mode = "开启" if checked else "关闭"
        self._status_bar.showMessage(f"标注框阴影已{mode}")

    def _set_font_size(self, size: int) -> None:
        """设置全局字体大小."""
        font = QApplication.font()
        font.setPointSize(size)
        QApplication.setFont(font)
        self._status_bar.showMessage(f"字体大小已设为 {size}px")

    def _toggle_toolbar_button(self, name: str, visible: bool) -> None:
        """切换工具栏按钮可见性."""
        self._toolbar_buttons[name] = visible
        # 根据名称找到对应的按钮并隐藏
        for action in self.findChildren(QAction):
            if action.text() == name or action.toolTip() == name:
                action.setVisible(visible)

    def _check_shortcut_conflicts(self) -> None:
        """检查快捷键冲突."""
        shortcuts = {}
        conflicts = []

        for action in self.findChildren(QAction):
            shortcut = action.shortcut().toString()
            if shortcut:
                if shortcut in shortcuts:
                    conflicts.append(f"{shortcut}: {shortcuts[shortcut]} 与 {action.text()}")
                else:
                    shortcuts[shortcut] = action.text()

        if conflicts:
            msg = "发现快捷键冲突:\n\n" + "\n".join(conflicts)
            show_warning("快捷键冲突", msg, self)
        else:
            show_info("快捷键检测", "未发现快捷键冲突。", self)

    def _on_compare_versions(self) -> None:
        """对比标注历史版本."""
        idx = self._manager.current_image_index
        if idx < 0 or idx not in self._annotation_versions:
            show_info("版本对比", "当前图片没有历史版本记录。", self)
            return

        versions = self._annotation_versions[idx]
        current = self._manager.get_current_image()
        if not current:
            return

        # 创建版本选择对话框
        from PySide6.QtWidgets import QDialog, QVBoxLayout, QLabel, QComboBox, QPushButton, QHBoxLayout

        dlg = QDialog(self)
        dlg.setWindowTitle("标注版本对比")
        dlg.setMinimumWidth(300)

        layout = QVBoxLayout(dlg)
        layout.addWidget(QLabel(f"当前图片有 {len(versions)} 个历史版本:"))

        combo = QComboBox()
        for i, ver in enumerate(versions):
            combo.addItem(f"版本 {i+1}: {len(ver)} 个标注")
        layout.addWidget(combo)

        layout.addWidget(QLabel(f"\n当前: {len(current.annotations)} 个标注"))

        btn_row = QHBoxLayout()
        btn_row.addStretch()

        cancel_btn = QPushButton("取消")
        cancel_btn.clicked.connect(dlg.reject)
        btn_row.addWidget(cancel_btn)

        rollback_btn = QPushButton("回滚到选中版本")
        rollback_btn.setStyleSheet(
            "QPushButton { background-color: #a33; color: #fff; font-weight: bold; "
            "padding: 6px 24px; border-radius: 4px; }"
        )
        rollback_btn.clicked.connect(dlg.accept)
        btn_row.addWidget(rollback_btn)

        layout.addLayout(btn_row)

        if dlg.exec() == QDialog.DialogCode.Accepted:
            version_idx = combo.currentIndex()
            if 0 <= version_idx < len(versions):
                import copy
                current.annotations = copy.deepcopy(versions[version_idx])
                self._manager.is_dirty = True
                self._refresh_annotations.emit()
                self._refresh_statistics.emit()
                self._history_panel.add_entry(f"回滚到版本 {version_idx + 1}")
                self._status_bar.showMessage(f"已回滚到版本 {version_idx + 1} ({len(current.annotations)} 个标注)")

    def _on_copy_voc_annotations(self) -> None:
        """复制当前图片标注为 VOC XML 格式到剪贴板."""
        img = self._manager.get_current_image()
        if not img or not img.annotations:
            show_warning("提示", "当前图片没有标注。", self)
            return

        xml_lines = ['<annotation>']
        xml_lines.append(f'  <filename>{img.name}</filename>')
        xml_lines.append(f'  <size>')
        xml_lines.append(f'    <width>{img.width}</width>')
        xml_lines.append(f'    <height>{img.height}</height>')
        xml_lines.append(f'  </size>')

        for ann in img.annotations:
            xml_lines.append(f'  <object>')
            xml_lines.append(f'    <name>{ann.label}</name>')
            xml_lines.append(f'    <bndbox>')
            xml_lines.append(f'      <xmin>{ann.x1}</xmin>')
            xml_lines.append(f'      <ymin>{ann.y1}</ymin>')
            xml_lines.append(f'      <xmax>{ann.x2}</xmax>')
            xml_lines.append(f'      <ymax>{ann.y2}</ymax>')
            xml_lines.append(f'    </bndbox>')
            xml_lines.append(f'  </object>')

        xml_lines.append('</annotation>')
        text = "\n".join(xml_lines)
        QApplication.clipboard().setText(text)
        self._status_bar.showMessage(f"已复制 VOC XML 标注到剪贴板 ({len(img.annotations)} 个对象)")

    def _on_copy_coco_annotations(self) -> None:
        """复制当前图片标注为 COCO JSON 格式到剪贴板."""
        img = self._manager.get_current_image()
        if not img or not img.annotations:
            show_warning("提示", "当前图片没有标注。", self)
            return

        import json
        coco = {
            "images": [{"file_name": img.name, "width": img.width, "height": img.height}],
            "annotations": [],
            "categories": []
        }

        # 构建类别
        tag_names = []
        if self._manager.tag_manager:
            tag_names = self._manager.tag_manager.get_all_tag_names()
        for i, name in enumerate(tag_names):
            coco["categories"].append({"id": i + 1, "name": name})

        tag_index = {name: i + 1 for i, name in enumerate(tag_names)}

        for i, ann in enumerate(img.annotations):
            cat_id = tag_index.get(ann.label, 1)
            w = ann.x2 - ann.x1
            h = ann.y2 - ann.y1
            coco["annotations"].append({
                "id": i + 1,
                "image_id": 1,
                "category_id": cat_id,
                "bbox": [ann.x1, ann.y1, w, h],
                "area": w * h,
            })

        text = json.dumps(coco, ensure_ascii=False, indent=2)
        QApplication.clipboard().setText(text)
        self._status_bar.showMessage(f"已复制 COCO JSON 标注到剪贴板 ({len(img.annotations)} 个对象)")

    def _on_compare_projects(self) -> None:
        """对比当前项目与另一个项目."""
        if not self._manager.is_project_open:
            show_warning("提示", "请先打开或创建一个项目。", self)
            return

        json_path, _ = QFileDialog.getOpenFileName(
            self, "选择要对比的项目文件", "", "JSON (*.json)"
        )
        if not json_path:
            return

        from utils.json_handler import load_project
        other_project = load_project(json_path)
        if other_project is None:
            show_error("错误", "无法加载项目文件。", self)
            return

        current = self._manager.current_project
        current_names = {img.name for img in current.image_list}
        other_names = {img.name for img in other_project.image_list}

        common = current_names & other_names
        only_current = current_names - other_names
        only_other = other_names - current_names

        current_ann_count = sum(len(img.annotations) for img in current.image_list)
        other_ann_count = sum(len(img.annotations) for img in other_project.image_list)

        msg = f"""项目对比结果:

当前项目: {current.project_name}
  - 图片数: {len(current.image_list)}
  - 标注数: {current_ann_count}

对比项目: {other_project.project_name}
  - 图片数: {len(other_project.image_list)}
  - 标注数: {other_ann_count}

共同图片: {len(common)}
仅当前项目: {len(only_current)}
仅对比项目: {len(only_other)}"""

        show_info("项目对比", msg, self)

    def _on_color_auto_annotate(self) -> None:
        """基于颜色的自动标注."""
        img_data = self._manager.get_current_image()
        if not img_data:
            show_warning("提示", "请先打开项目并选择图片。", self)
            return

        self._status_bar.showMessage("颜色自动标注：请点击图片上要标注的颜色区域")
        # 使用取色器模式
        self._canvas.set_eyedropper_mode(True)
        self._canvas.color_picked.connect(self._on_color_picked_for_annotate)

    def _on_color_picked_for_annotate(self, r: int, g: int, b: int, hex_color: str) -> None:
        """取色后自动标注同色区域."""
        self._canvas.color_picked.disconnect(self._on_color_picked_for_annotate)
        self._canvas.set_eyedropper_mode(False)

        img_data = self._manager.get_current_image()
        if not img_data:
            return

        img_path = os.path.join(self._manager.current_project.project_dir, img_data.local_path)
        import cv2
        import numpy as np

        image = cv2.imread(img_path)
        if image is None:
            return

        # 颜色范围检测
        lower = np.array([max(0, b-30), max(0, g-30), max(0, r-30)])
        upper = np.array([min(255, b+30), min(255, g+30), min(255, r+30)])
        mask = cv2.inRange(image, lower, upper)

        # 找轮廓
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            self._status_bar.showMessage("未找到同色区域")
            return

        # 过滤小轮廓
        min_area = 100
        valid_contours = [c for c in contours if cv2.contourArea(c) >= min_area]

        if not valid_contours:
            self._status_bar.showMessage("未找到足够大的同色区域")
            return

        # 创建标注
        self._begin_batch_operation()
        for contour in valid_contours:
            x, y, w, h = cv2.boundingRect(contour)
            ann = Annotation(x1=x, y1=y, x2=x+w, y2=y+h, label="color_match")
            img_data.annotations.append(ann)

        if self._manager.tag_manager and not self._manager.tag_manager.has_tag("color_match"):
            self._manager.tag_manager.add_tag("color_match", hex_color)

        self._end_batch_operation()
        self._manager.is_dirty = True
        self._refresh_annotations.emit()
        self._refresh_statistics.emit()
        self._history_panel.add_entry(f"颜色自动标注: {len(valid_contours)} 个区域")
        self._status_bar.showMessage(f"颜色自动标注完成: {len(valid_contours)} 个区域")

    def _toggle_gradient(self, checked: bool) -> None:
        """切换渐变色标注框."""
        # 渐变色效果通过更新标注框颜色实现
        for entry in self._canvas._annotation_items:
            if isinstance(entry, EditableRectItem):
                if checked:
                    # 创建渐变色
                    from PySide6.QtGui import QLinearGradient
                    color = entry.annotation_color
                    gradient = QLinearGradient(0, 0, 100, 100)
                    gradient.setColorAt(0, QColor(color.red(), color.green(), color.blue(), 80))
                    gradient.setColorAt(1, QColor(color.red(), color.green(), color.blue(), 20))
                    entry.setBrush(QBrush(gradient))
                else:
                    color = entry.annotation_color
                    fill_color = QColor(color)
                    fill_color.setAlpha(40)
                    entry.setBrush(QBrush(fill_color))
        mode = "开启" if checked else "关闭"
        self._status_bar.showMessage(f"渐变色标注框已{mode}")

    def _on_add_annotation_note(self) -> None:
        """添加图片批注."""

    def _toggle_lr_compare(self) -> None:
        """切换左右对比模式."""
        if not self._manager.is_project_open:
            return

        img_data = self._manager.get_current_image()
        if not img_data:
            return

        # 创建原图备份
        img_path = os.path.join(self._manager.current_project.project_dir, img_data.local_path)
        backup_dir = os.path.join(self._manager.current_project.project_dir, "cache")
        os.makedirs(backup_dir, exist_ok=True)
        backup_path = os.path.join(backup_dir, f"backup_{img_data.name}")

        if not os.path.exists(backup_path):
            import shutil
            shutil.copy2(img_path, backup_path)

        # 显示对比信息
        self._status_bar.showMessage(f"左右对比模式: 原图备份已保存到 cache/backup_{img_data.name}")

    def _on_search_annotations(self) -> None:
        """搜索标注：高亮显示指定标签的标注."""
        img = self._manager.get_current_image()
        if not img or not img.annotations:
            show_warning("提示", "当前图片没有标注。", self)
            return

        from PySide6.QtWidgets import QInputDialog as _QID
        # 获取当前图片中的标签列表
        labels = sorted(set(ann.label for ann in img.annotations if ann.label))
        if not labels:
            show_warning("提示", "当前图片没有带标签的标注。", self)
            return

        label, ok = _QID.getItem(
            self, "搜索标注", "选择要搜索的标签:", labels, 0, False,
        )
        if not ok:
            return

        # 高亮显示匹配的标注
        count = 0
        for i, ann in enumerate(img.annotations):
            if ann.label == label:
                self._canvas.select_annotation(i)
                count += 1

        self._status_bar.showMessage(f"搜索完成: 找到 {count} 个 '{label}' 标注")

    def _on_group_annotations(self) -> None:
        """分组选中标注：将多个标注关联为一组."""
        indices = self._canvas.get_selected_indices()
        if len(indices) < 2:
            show_warning("提示", "请先选中至少两个标注框（Shift+点击）。", self)
            return

        img = self._manager.get_current_image()
        if not img:
            return

        # 在标注描述中记录分组信息
        group_id = f"group_{len(self._annotation_versions) + 1}"
        for idx in indices:
            if 0 <= idx < len(img.annotations):
                ann = img.annotations[idx]
                if not hasattr(ann, '_group') or not ann._group:
                    ann._group = group_id

        self._manager.is_dirty = True
        self._history_panel.add_entry(f"分组 {len(indices)} 个标注 ({group_id})")
        self._status_bar.showMessage(f"已将 {len(indices)} 个标注分为一组")

    def _on_batch_filter(self) -> None:
        """批量滤镜：对项目所有图片执行滤镜效果."""
        if not self._manager.is_project_open:
            show_warning("提示", "请先打开或创建一个项目。", self)
            return

        if not self._manager.current_project.image_list:
            show_warning("提示", "项目中没有图片。", self)
            return

        from PySide6.QtWidgets import QInputDialog as _QID
        filters = ["模糊", "锐化", "灰度化", "反色"]
        filter_name, ok = _QID.getItem(
            self, "批量滤镜", "选择滤镜:", filters, 0, False,
        )
        if not ok:
            return

        filter_map = {
            "模糊": "blur",
            "锐化": "sharpen",
            "灰度化": "grayscale",
            "反色": "invert",
        }
        operation = filter_map[filter_name]

        if not confirm_delete("确认批量滤镜", f"将对 {len(self._manager.current_project.image_list)} 张图片执行「{filter_name}」滤镜，此操作会修改原图文件。继续？", self):
            return

        import cv2
        import numpy as np

        project = self._manager.current_project
        success = 0
        errors = 0

        for img_data in project.image_list:
            img_path = os.path.join(project.project_dir, img_data.local_path)
            image = cv2.imread(img_path)
            if image is None:
                errors += 1
                continue

            if operation == "blur":
                result = cv2.GaussianBlur(image, (5, 5), 0)
            elif operation == "sharpen":
                kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
                result = cv2.filter2D(image, -1, kernel)
            elif operation == "grayscale":
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                result = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            elif operation == "invert":
                result = cv2.bitwise_not(image)
            else:
                continue

            cv2.imwrite(img_path, result)
            success += 1

        self._manager.is_dirty = True
        self._load_image_to_ui.emit()
        self._history_panel.add_entry(f"批量滤镜: {filter_name} ({success} 张)")
        self._status_bar.showMessage(f"批量滤镜完成: {success} 张成功, {errors} 张失败")
        show_info("批量滤镜完成", f"已对 {success} 张图片执行「{filter_name}」滤镜。", self)

    def _on_train_model(self) -> None:
        """模型训练：在标注数据上微调 YOLO 模型."""
        if not self._manager.is_project_open:
            show_warning("提示", "请先打开或创建一个项目。", self)
            return

        if not self._manager.current_project.image_list:
            show_warning("提示", "项目中没有图片。", self)
            return

        # 检查训练依赖
        from ai.trainer import check_training_dependencies
        is_available, missing = check_training_dependencies()
        if not is_available:
            show_warning(
                "缺少依赖",
                f"训练功能需要安装以下库:\n{', '.join(missing)}\n\n"
                f"请运行: pip install {' '.join(missing)}",
                self,
            )
            return

        dlg = TrainingDialog(self, image_count=len(self._manager.current_project.image_list))
        if dlg.exec() != TrainingDialog.DialogCode.Accepted:
            return

        model_path = dlg.get_model_path()
        if not model_path:
            show_warning("提示", "请选择预训练模型。", self)
            return

        # 检查模型文件是否存在
        if not os.path.exists(model_path):
            show_error("错误", f"模型文件不存在: {model_path}", self)
            return

        # 创建训练配置
        from ai.trainer import TrainingConfig
        config = TrainingConfig(
            epochs=dlg.get_epochs(),
            batch_size=dlg.get_batch_size(),
            learning_rate=dlg.get_learning_rate(),
            image_size=dlg.get_image_size(),
            device=dlg.get_device(),
            freeze_layers=dlg.get_freeze_layers(),
        )

        # 选择输出目录
        output_dir = QFileDialog.getExistingDirectory(self, "选择训练输出目录")
        if not output_dir:
            return

        # 启动训练线程
        self._status_bar.showMessage("模型训练中...请耐心等待")
        self._training_worker = _TrainingThread(
            project=self._manager.current_project,
            output_dir=output_dir,
            model_path=model_path,
            config=config,
            parent=self,
        )
        self._training_worker.progress.connect(self._on_training_progress)
        self._training_worker.finished.connect(self._on_training_finished)
        self._training_worker.error.connect(
            lambda msg: show_error("训练错误", msg, self)
        )
        self._training_worker.start()

    def _on_training_progress(self, epoch: int, total: int, metrics: dict) -> None:
        """训练进度回调."""
        self._status_bar.showMessage(f"训练中: {epoch}/{total} 轮")

    def _on_training_finished(self, results: dict) -> None:
        """训练完成回调."""
        self._training_worker = None
        model_path = results.get("model_path", "")
        epochs = results.get("epochs", 0)

        self._status_bar.showMessage(f"训练完成: {epochs} 轮，模型已保存")
        show_info(
            "训练完成",
            f"模型训练完成！\n\n"
            f"训练轮数: {epochs}\n"
            f"ONNX 模型: {model_path}",
            self,
        )
        self._history_panel.add_entry(f"模型训练完成 ({epochs} 轮)")

        img_data = self._manager.get_current_image()
        if not img_data:
            show_warning("提示", "请先打开项目并选择图片。", self)
            return

        from PySide6.QtWidgets import QInputDialog as _QID
        text, ok = _QID.getText(self, "添加批注", "输入批注文字:")
        if not ok or not text.strip():
            return

        # 批注存储在图片描述中
        current_desc = img_data.description or ""
        new_desc = f"{current_desc}\n[批注] {text.strip()}" if current_desc else f"[批注] {text.strip()}"
        img_data.description = new_desc.strip()
        self._manager.is_dirty = True
        self._bottom_panel.set_description_text(img_data.description)
        self._history_panel.add_entry(f"添加批注: {text.strip()}")
        self._status_bar.showMessage(f"批注已添加: {text.strip()}")

    def _set_min_area_rule(self) -> None:
        """设置最小标注面积规则."""
        from PySide6.QtWidgets import QInputDialog as _QID
        value, ok = _QID.getInt(self, "最小标注面积", "最小面积 (像素²):", 100, 1, 100000)
        if ok:
            self._validation_min_area = value
            self._status_bar.showMessage(f"最小标注面积规则已设为 {value}px²")

    def _set_max_area_rule(self) -> None:
        """设置最大标注面积规则."""
        from PySide6.QtWidgets import QInputDialog as _QID
        value, ok = _QID.getInt(self, "最大标注面积", "最大面积 (像素²):", 1000000, 100, 10000000)
        if ok:
            self._validation_max_area = value
            self._status_bar.showMessage(f"最大标注面积规则已设为 {value}px²")

    def _on_auto_adjust_selection(self) -> None:
        """自动调整选中标注框：根据边缘检测微调框位置."""
        if self._selected_annotation_index < 0:
            show_warning("提示", "请先选中一个标注框。", self)
            return

        img_data = self._manager.get_current_image()
        if not img_data:
            return

        img_path = os.path.join(self._manager.current_project.project_dir, img_data.local_path)
        import cv2
        import numpy as np

        image = cv2.imread(img_path)
        if image is None:
            return

        ann = img_data.annotations[self._selected_annotation_index]
        x1, y1, x2, y2 = ann.x1, ann.y1, ann.x2, ann.y2

        # 扩展搜索区域
        margin = 20
        sx1 = max(0, x1 - margin)
        sy1 = max(0, y1 - margin)
        sx2 = min(image.shape[1], x2 + margin)
        sy2 = min(image.shape[0], y2 + margin)

        roi = image[sy1:sy2, sx1:sx2]
        if roi.size == 0:
            return

        # 边缘检测
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)

        # 找轮廓
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return

        # 找最大轮廓的边界框
        all_points = np.vstack(contours)
        cx, cy, cw, ch = cv2.boundingRect(all_points)

        # 转换回原图坐标
        new_x1 = sx1 + cx
        new_y1 = sy1 + cy
        new_x2 = sx1 + cx + cw
        new_y2 = sy1 + cy + ch

        # 更新标注
        ann.x1, ann.y1, ann.x2, ann.y2 = new_x1, new_y1, new_x2, new_y2
        ann.normalize()
        self._manager.is_dirty = True
        self._refresh_annotations.emit()
        self._history_panel.add_entry(f"自动调整标注框 ({new_x2-new_x1}x{new_y2-new_y1})")
        self._status_bar.showMessage(f"标注框已自动调整: {new_x2-new_x1}x{new_y2-new_y1}")

    def _on_image_filter(self, operation: str) -> None:
        """应用图片滤镜."""
        img_data = self._manager.get_current_image()
        if not img_data:
            return

        img_path = os.path.join(self._manager.current_project.project_dir, img_data.local_path)
        import cv2
        import numpy as np

        image = cv2.imread(img_path)
        if image is None:
            return

        if operation == "blur":
            result = cv2.GaussianBlur(image, (5, 5), 0)
        elif operation == "sharpen":
            kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
            result = cv2.filter2D(image, -1, kernel)
        elif operation == "grayscale":
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            result = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        elif operation == "invert":
            result = cv2.bitwise_not(image)
        else:
            return

        cv2.imwrite(img_path, result)
        self._manager.is_dirty = True
        self._load_image_to_ui.emit()
        self._history_panel.add_entry(f"应用滤镜: {operation}")
        self._status_bar.showMessage(f"已应用滤镜: {operation}")

    def _on_batch_preprocess(self) -> None:
        """批量预处理：对项目所有图片执行旋转/翻转."""
        if not self._manager.is_project_open:
            show_warning("提示", "请先打开或创建一个项目。", self)
            return

        if not self._manager.current_project.image_list:
            show_warning("提示", "项目中没有图片。", self)
            return

        from PySide6.QtWidgets import QInputDialog as _QID
        operations = ["顺时针旋转 90°", "逆时针旋转 90°", "水平翻转", "垂直翻转"]
        op, ok = _QID.getItem(
            self, "批量预处理", "选择操作:", operations, 0, False,
        )
        if not ok:
            return

        op_map = {
            "顺时针旋转 90°": "rotate_cw",
            "逆时针旋转 90°": "rotate_ccw",
            "水平翻转": "flip_h",
            "垂直翻转": "flip_v",
        }
        operation = op_map[op]

        if not confirm_delete("确认批量预处理", f"将对 {len(self._manager.current_project.image_list)} 张图片执行「{op}」，此操作会修改原图文件。继续？", self):
            return

        import cv2
        project = self._manager.current_project
        success = 0
        errors = 0

        for img_data in project.image_list:
            img_path = os.path.join(project.project_dir, img_data.local_path)
            image = cv2.imread(img_path)
            if image is None:
                errors += 1
                continue

            if operation == "rotate_cw":
                result = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
            elif operation == "rotate_ccw":
                result = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
            elif operation == "flip_h":
                result = cv2.flip(image, 1)
            elif operation == "flip_v":
                result = cv2.flip(image, 0)
            else:
                continue

            cv2.imwrite(img_path, result)

            # 更新标注坐标
            h, w = result.shape[:2]
            for ann in img_data.annotations:
                if operation == "rotate_cw":
                    new_x1, new_y1 = ann.y1, w - ann.x2
                    new_x2, new_y2 = ann.y2, w - ann.x1
                    ann.x1, ann.y1, ann.x2, ann.y2 = new_x1, new_y1, new_x2, new_y2
                elif operation == "rotate_ccw":
                    new_x1, new_y1 = h - ann.y2, ann.x1
                    new_x2, new_y2 = h - ann.y1, ann.x2
                    ann.x1, ann.y1, ann.x2, ann.y2 = new_x1, new_y1, new_x2, new_y2
                elif operation == "flip_h":
                    ann.x1, ann.x2 = w - ann.x2, w - ann.x1
                elif operation == "flip_v":
                    ann.y1, ann.y2 = h - ann.y2, h - ann.y1
                ann.normalize()

            img_data.width = w
            img_data.height = h
            success += 1

        self._manager.is_dirty = True
        self._load_image_to_ui.emit()
        self._refresh_statistics.emit()
        self._status_bar.showMessage(f"批量预处理完成: {success} 张成功, {errors} 张失败")
        show_info("批量预处理完成", f"已对 {success} 张图片执行「{op}」。", self)

    def _show_shortcuts_help(self) -> None:
        """显示快捷键一览对话框."""
        shortcuts = """
<h3>快捷键一览</h3>
<table cellpadding="4" cellspacing="0" style="font-size: 13px;">
<tr><td><b>A / D</b></td><td>上一张 / 下一张图片</td></tr>
<tr><td><b>1~9</b></td><td>快捷标签赋给选中框</td></tr>
<tr><td><b>B</b></td><td>切换画笔模式 (GrabCut)</td></tr>
<tr><td><b>H</b></td><td>切换标注显示/隐藏</td></tr>
<tr><td><b>F</b></td><td>聚焦选中标注框</td></tr>
<tr><td><b>C</b></td><td>切换十字准星</td></tr>
<tr><td><b>G</b></td><td>切换网格</td></tr>
<tr><td><b>M</b></td><td>切换测量模式</td></tr>
<tr><td><b>I</b></td><td>取色器</td></tr>
<tr><td><b>Delete</b></td><td>删除选中标注</td></tr>
<tr><td><b>双击多边形</b></td><td>编辑多边形顶点</td></tr>
<tr><td><b>Ctrl+Shift+C</b></td><td>复制当前标注 (YOLO)</td></tr>
<tr><td><b>Ctrl+Shift+V</b></td><td>粘贴 YOLO 标注</td></tr>
<tr><td><b>F11</b></td><td>全屏模式</td></tr>
<tr><td><b>空格+拖拽</b></td><td>平移画布</td></tr>
<tr><td><b>O</b></td><td>椭圆模式</td></tr>
<tr><td><b>T</b></td><td>文字/箭头模式</td></tr>
<tr><td><b>L</b></td><td>线段模式</td></tr>
<tr><td><b>P</b></td><td>关键点模式</td></tr>
<tr><td><b>Shift+点击</b></td><td>多选标注</td></tr>
<tr><td><b>Ctrl+D</b></td><td>对比模式</td></tr>
<tr><td><b>Ctrl+P</b></td><td>幻灯片播放</td></tr>
<tr><td><b>Ctrl+Shift+X</b></td><td>裁剪到选中标注</td></tr>
<tr><td><b>Enter</b></td><td>确认多边形</td></tr>
<tr><td><b>Esc</b></td><td>取消画笔/多边形</td></tr>
<tr><td><b>Ctrl+Z</b></td><td>撤销</td></tr>
<tr><td><b>Ctrl+Y</b></td><td>重做</td></tr>
<tr><td><b>Ctrl+C / V</b></td><td>复制 / 粘贴标注框</td></tr>
<tr><td><b>Ctrl+N</b></td><td>新建项目</td></tr>
<tr><td><b>Ctrl+O</b></td><td>打开项目</td></tr>
<tr><td><b>Ctrl+S</b></td><td>保存项目</td></tr>
<tr><td><b>Ctrl+E</b></td><td>导出数据</td></tr>
<tr><td><b>Ctrl+I</b></td><td>导入图片</td></tr>
<tr><td><b>Ctrl+0</b></td><td>适应窗口</td></tr>
<tr><td><b>Ctrl+1</b></td><td>原始大小 (1:1)</td></tr>
<tr><td><b>Ctrl+=/-</b></td><td>放大 / 缩小</td></tr>
<tr><td><b>滚轮</b></td><td>缩放画布（以光标为中心）</td></tr>
<tr><td><b>中键拖拽</b></td><td>平移画布</td></tr>
<tr><td><b>右键标注</b></td><td>标注上下文菜单</td></tr>
<tr><td><b>F1</b></td><td>显示此帮助</td></tr>
</table>
"""
        show_info("快捷键一览", shortcuts, self)

    def _on_export_visualization(self) -> None:
        """导出标注可视化图片：将标注绘制到图片上并保存."""
        if not self._manager.is_project_open:
            show_warning("提示", "请先打开或创建一个项目。", self)
            return

        output_dir = QFileDialog.getExistingDirectory(self, "选择可视化图片保存目录")
        if not output_dir:
            return

        import cv2
        import numpy as np

        project = self._manager.current_project
        exported = 0
        color_map = {}
        if self._manager.tag_manager:
            for tag in self._manager.tag_manager.get_all_tags():
                c = tag.color.lstrip("#")
                color_map[tag.name] = (int(c[4:6], 16), int(c[2:4], 16), int(c[0:2], 16))  # RGB->BGR

        for img_data in project.image_list:
            img_path = os.path.join(project.project_dir, img_data.local_path)
            image = cv2.imread(img_path)
            if image is None:
                continue

            for ann in img_data.annotations:
                color = color_map.get(ann.label, (0, 255, 0))
                if ann.is_polygon and ann.polygon_points:
                    pts = ann.get_polygon_point_list()
                    pts_array = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
                    cv2.polylines(image, [pts_array], True, color, 2)
                else:
                    cv2.rectangle(image, (ann.x1, ann.y1), (ann.x2, ann.y2), color, 2)
                if ann.label:
                    cv2.putText(image, ann.label, (ann.x1, max(ann.y1 - 5, 15)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

            out_path = os.path.join(output_dir, f"viz_{img_data.name}")
            cv2.imwrite(out_path, image)
            exported += 1

        self._status_bar.showMessage(f"可视化导出完成: {exported} 张图片")
        show_info("导出成功", f"已导出 {exported} 张可视化标注图片到:\n{output_dir}", self)

    # ═══════════════════════════════════════════════════════

    def _on_batch_yolo_annotate(self) -> None:
        """批量 YOLO 自动标注：对项目所有图片执行推理."""
        if not self._manager.is_project_open:
            show_warning("提示", "请先打开或创建一个项目。", self)
            return

        if not self._manager.current_project.image_list:
            show_warning("提示", "项目中没有图片，请先导入图片。", self)
            return

        if self._batch_yolo_worker is not None and self._batch_yolo_worker.isRunning():
            show_warning("提示", "批量 YOLO 推理正在进行中，请等待完成。", self)
            return

        dlg = BatchYoloDialog(self, image_count=len(self._manager.current_project.image_list))
        if dlg.exec() != BatchYoloDialog.DialogCode.Accepted:
            return

        model_path = dlg.get_model_path()
        if not model_path:
            show_warning("提示", "请选择 YOLO ONNX 模型文件。", self)
            return

        from ai.yolo import load_class_names_from_file
        names_path = dlg.get_names_path()
        class_names = load_class_names_from_file(names_path) if names_path else None

        self._status_bar.showMessage("批量 YOLO 推理中...")
        self._batch_yolo_worker = _BatchYoloThread(
            manager=self._manager,
            model_path=model_path,
            conf_threshold=dlg.get_conf_threshold(),
            iou_threshold=dlg.get_iou_threshold(),
            class_names=tuple(class_names) if class_names else None,
            parent=self,
        )
        self._batch_yolo_worker.progress.connect(self._on_batch_yolo_progress)
        self._batch_yolo_worker.finished.connect(self._on_batch_yolo_finished)
        self._batch_yolo_worker.error.connect(
            lambda msg: show_error("批量标注错误", msg, self)
        )
        self._batch_yolo_worker.start()

    def _on_batch_yolo_progress(self, current: int, total: int, det_count: int) -> None:
        """批量 YOLO 进度回调."""
        self._status_bar.showMessage(f"批量 YOLO 推理中: {current}/{total} (当前图检测 {det_count} 个)")

    def _on_batch_yolo_finished(self, results: dict) -> None:
        """批量 YOLO 完成回调."""
        self._batch_yolo_worker = None
        self._manager.is_dirty = True
        self._refresh_annotations.emit()
        self._refresh_statistics.emit()
        msg = (
            f"批量 YOLO 标注完成: "
            f"处理 {results['total_images']} 张图片，"
            f"标注 {results['annotated']} 张，"
            f"共 {results['total_detections']} 个检测框"
        )
        if results['errors'] > 0:
            msg += f"，{results['errors']} 张出错"
        self._status_bar.showMessage(msg)
        show_info("批量标注完成", msg, self)

    def _on_brightness_contrast(self) -> None:
        """调节当前图片的亮度和对比度."""
        if not self._manager.is_project_open:
            show_warning("提示", "请先打开或创建一个项目。", self)
            return

        img_data = self._manager.get_current_image()
        if not img_data:
            show_warning("提示", "当前没有选中的图片。", self)
            return

        dlg = BrightnessContrastDialog(self)
        if dlg.exec() != BrightnessContrastDialog.DialogCode.Accepted:
            return

        brightness = dlg.get_brightness()
        contrast = dlg.get_contrast()
        if brightness == 0 and contrast == 0:
            return

        img_path = os.path.join(
            self._manager.current_project.project_dir, img_data.local_path
        )

        import cv2
        import numpy as np
        image = cv2.imread(img_path)
        if image is None:
            show_error("错误", f"无法读取图片: {img_data.name}", self)
            return

        # brightness: -100~+100, contrast: -100~+100
        # contrast factor: 1.0 + contrast/100 (range: 0.0 ~ 2.0)
        alpha = 1.0 + contrast / 100.0
        beta = brightness
        adjusted = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)

        cv2.imwrite(img_path, adjusted)
        self._manager.is_dirty = True
        self._load_image_to_ui.emit()
        self._status_bar.showMessage(f"亮度/对比度已调节 (亮度={brightness}, 对比度={contrast})")

    def _on_export_statistics(self) -> None:
        """导出项目统计信息为 CSV/JSON."""
        if not self._manager.is_project_open:
            show_warning("提示", "请先打开或创建一个项目。", self)
            return

        dlg = StatisticsExportDialog(self)
        if dlg.exec() != StatisticsExportDialog.DialogCode.Accepted:
            return

        output_path = dlg.get_output_path()
        if not output_path:
            show_warning("提示", "请选择保存位置。", self)
            return

        fmt = dlg.get_format()
        stats = self._manager.get_statistics()
        project = self._manager.current_project

        try:
            if fmt == "csv":
                self._export_statistics_csv(stats, project, output_path)
            else:
                self._export_statistics_json(stats, project, output_path)
            self._status_bar.showMessage(f"统计信息已导出: {output_path}")
            show_info("导出成功", f"统计信息已保存到:\n{output_path}", self)
        except Exception as e:
            show_error("导出失败", str(e), self)

    def _export_statistics_csv(self, stats: dict, project, path: str) -> None:
        """导出统计为 CSV 格式."""
        import csv
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["项目名称", project.project_name])
            writer.writerow(["总图片数", stats["total_images"]])
            writer.writerow(["总标注数", stats["total_annotations"]])
            writer.writerow([])
            writer.writerow(["标签", "数量"])
            for label, count in sorted(stats["per_label"].items(), key=lambda x: -x[1]):
                writer.writerow([label, count])
            writer.writerow([])
            writer.writerow(["标注数区间", "图片数"])
            for bucket, count in stats.get("per_image_dist", {}).items():
                writer.writerow([bucket, count])
            writer.writerow([])
            writer.writerow(["图片名", "标注数", "描述"])
            for img in project.image_list:
                writer.writerow([img.name, len(img.annotations), img.description or ""])

    def _export_statistics_json(self, stats: dict, project, path: str) -> None:
        """导出统计为 JSON 格式."""
        import json
        data = {
            "project_name": project.project_name,
            "summary": {
                "total_images": stats["total_images"],
                "total_annotations": stats["total_annotations"],
            },
            "per_label": stats["per_label"],
            "per_image_dist": stats.get("per_image_dist", {}),
            "images": [
                {
                    "name": img.name,
                    "annotation_count": len(img.annotations),
                    "description": img.description or "",
                }
                for img in project.image_list
            ],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    # ── V1.4 拖拽导入 ──────────────────────────────

    def dragEnterEvent(self, event) -> None:
        """拖拽进入事件：接受图片文件和文件夹."""
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile():
                    path = url.toLocalFile()
                    if os.path.isdir(path):
                        event.acceptProposedAction()
                        return
                    if path.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                        event.acceptProposedAction()
                        return
        event.ignore()

    def dropEvent(self, event) -> None:
        """拖拽放下事件：导入图片或文件夹."""
        if not self._manager.is_project_open:
            show_warning("提示", "请先打开或创建一个项目。", self)
            event.ignore()
            return

        paths = []
        for url in event.mimeData().urls():
            if url.isLocalFile():
                path = url.toLocalFile()
                if os.path.isdir(path):
                    # 扫描文件夹中的图片
                    for root, dirs, files in os.walk(path):
                        for f in files:
                            if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                                paths.append(os.path.join(root, f))
                elif path.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                    paths.append(path)

        if not paths:
            event.ignore()
            return

        self._begin_batch_operation()
        count = self._manager.import_images(paths)
        self._end_batch_operation()
        if count > 0:
            self._refresh_sidebar.emit()
            self._load_image_to_ui.emit()
            self._status_bar.showMessage(f"拖拽导入完成: {count} 张图片")
        event.acceptProposedAction()

    def closeEvent(self, event: QCloseEvent) -> None:
        """窗口关闭前强制优雅落盘与多线程绞杀 (合并版)."""
        if self._manager.is_project_open and self._manager.is_dirty:
            reply = QMessageBox.question(
                self, "数据未持久化",
                "当前工作区存在未保存的更改，是否在销毁上下文前强制执行物理落盘？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Yes,
            )
            if reply == QMessageBox.StandardButton.Yes:
                self._manager.save_current_project()
            elif reply == QMessageBox.StandardButton.Cancel:
                event.ignore()
                return

        # 优雅终止所有正在飞行的 AI worker 线程
        for worker in [self._yolo_worker, self._annotation_import_worker, self._preprocess_worker, self._batch_yolo_worker]:
            if worker and worker.isRunning():
                worker.quit()
                worker.wait(3000)  # 最多等待 3 秒
                if worker.isRunning():
                    worker.terminate()
                    worker.wait()

        self._autosaver.stop()
        event.accept()


    # ═══════════════════════════════════════════════════════
    #  标准基础编辑与视图变换底层分发
    # ═══════════════════════════════════════════════════════

    def _on_copy_annotations(self) -> None:
        """深拷贝选中标注框至系统级虚存剪贴板."""
        if self._selected_annotation_index >= 0:
            img_data = self._manager.get_current_image()
            if img_data and 0 <= self._selected_annotation_index < len(img_data.annotations):
                target_ann = img_data.annotations[self._selected_annotation_index]
                self._clipboard_annotation = copy.deepcopy(target_ann)
                self._status_bar.showMessage("标注元数据已封包暂存至运行时剪贴板")

    def _on_paste_annotations(self) -> None:
        """克隆暂存块中的拓扑几何模型并施加轻微像素偏移注入命令栈."""
        if self._clipboard_annotation is not None:
            ann = copy.deepcopy(self._clipboard_annotation)

            if ann.is_polygon and ann.polygon_points:
                for pt in ann.polygon_points:
                    pt["x"] = int(pt["x"]) + 15
                    pt["y"] = int(pt["y"]) + 15
                ann.update_bounding_box_from_polygon()
                geometry = ann.get_polygon_point_list()
                cmd = AddAnnotationCommand(
                    self._manager, geometry, ann.label, is_polygon=True
                )
            else:
                geometry = (
                    ann.x1 + 15, ann.y1 + 15,
                    ann.x2 + 15, ann.y2 + 15,
                )
                cmd = AddAnnotationCommand(
                    self._manager, geometry, ann.label, is_polygon=False
                )

            self._push_undo_command(cmd)
            self._refresh_annotations.emit()
            self._status_bar.showMessage("已成功反序列化并粘贴标注项")

    def _refresh_recent_projects_menu(self) -> None:
        """重新扫描全局配置文件，解构并动态刷写最近项目历史路径表."""
        self._recent_menu.clear()
        recent_paths = self._app_config.get_recent_projects()
        
        if not recent_paths:
            empty_action = QAction("暂无历史关联项目", self)
            empty_action.setEnabled(False)
            self._recent_menu.addAction(empty_action)
            return

        for path in recent_paths:
            # 提取末端叶目录名作为高可读性标题展示
            display_name = os.path.basename(os.path.normpath(path))
            action = QAction(f"{display_name} -> [{path}]", self)
            action.triggered.connect(lambda checked=False, p=path: self._on_open_recent_project(p))
            self._recent_menu.addAction(action)

    def _on_open_recent_project(self, path: str) -> None:
        """路由跳转：自历史记录中直接定位装载项目."""
        json_path = os.path.join(path, "project.json")
        if os.path.exists(json_path) and self._manager.load_project(json_path):
            self._on_project_opened()
        else:
            show_error("加载中断", f"定位失败，该项目可能已被物理删除或结构受损：\n{path}", self)
            self._app_config.remove_recent_project(path)
            self._refresh_recent_projects_menu()

    def _restore_recent_projects_on_startup(self) -> None:
        """延迟定时器回调：自动挂载上一次会话意外中断或正常退出的生命周期环境."""
        recent_paths = self._app_config.get_recent_projects()
        if recent_paths:
            latest_path = recent_paths[0]
            json_path = os.path.join(latest_path, "project.json")
            if os.path.exists(json_path) and self._manager.load_project(json_path):
                self._on_project_opened()
                self._status_bar.showMessage(f"已恢复最近工作区快照: {latest_path}")


class _ExportThread(QThread):
    """导出后台工作线程.

    将数据集导出操作移出 UI 线程，避免大数据集导出时界面冻结。

    Signals:
        finished(dict): 导出完成，携带结果字典.
        error(str): 导出异常.
    """

    finished = Signal(dict)
    error = Signal(str)

    def __init__(
        self,
        project,
        output_dir: str,
        formats: list,
        split_ratio: float,
        copy_images: bool,
        yolo_sub_formats: dict,
        parent=None,
    ):
        super().__init__(parent)
        self._project = project
        self._output_dir = output_dir
        self._formats = formats
        self._split_ratio = split_ratio
        self._copy_images = copy_images
        self._yolo_sub_formats = yolo_sub_formats

    def run(self) -> None:
        try:
            results = export_all_formats(
                project=self._project,
                output_dir=self._output_dir,
                formats=self._formats,
                split_ratio=self._split_ratio,
                copy_images=self._copy_images,
                yolo_sub_formats=self._yolo_sub_formats,
            )
            self.finished.emit(results)
        except Exception as e:
            self.error.emit(str(e))
            self.finished.emit({})


class _BatchYoloThread(QThread):
    """批量 YOLO 自动标注后台工作线程.

    Signals:
        progress(int, int, int): 进度 (当前索引, 总数, 当前图检测数).
        finished(dict): 完成，携带结果字典.
        error(str): 错误.
    """

    progress = Signal(int, int, int)
    finished = Signal(dict)
    error = Signal(str)

    def __init__(self, manager, model_path, conf_threshold, iou_threshold, class_names, parent=None):
        super().__init__(parent)
        self._manager = manager
        self._model_path = model_path
        self._conf_threshold = conf_threshold
        self._iou_threshold = iou_threshold
        self._class_names = class_names

    def run(self) -> None:
        try:
            results = self._manager.batch_yolo_annotate(
                model_path=self._model_path,
                conf_threshold=self._conf_threshold,
                iou_threshold=self._iou_threshold,
                class_names=self._class_names,
                progress_callback=lambda cur, total, det: self.progress.emit(cur, total, det),
            )
            self.finished.emit(results)
        except Exception as e:
            self.error.emit(str(e))
            self.finished.emit({"total_images": 0, "annotated": 0, "total_detections": 0, "errors": 0})


class _TrainingThread(QThread):
    """模型训练后台工作线程.

    Signals:
        progress(int, int, dict): 训练进度 (epoch, total_epochs, metrics).
        finished(dict): 训练完成，携带结果字典.
        error(str): 训练错误.
    """

    progress = Signal(int, int, dict)
    finished = Signal(dict)
    error = Signal(str)

    def __init__(self, project, output_dir, model_path, config, parent=None):
        super().__init__(parent)
        self._project = project
        self._output_dir = output_dir
        self._model_path = model_path
        self._config = config

    def run(self) -> None:
        try:
            from ai.trainer import YoloTrainer

            trainer = YoloTrainer(
                self._project,
                self._output_dir,
                self._config,
                lambda epoch, total, metrics: self.progress.emit(epoch, total, metrics or {}),
            )

            # 训练
            best_model = trainer.train(self._model_path)

            # 导出 ONNX
            onnx_path = trainer.export_onnx(best_model)

            self.finished.emit({
                "model_path": onnx_path,
                "pt_path": best_model,
                "epochs": self._config.epochs,
            })

        except Exception as e:
            self.error.emit(str(e))
            self.finished.emit({})

