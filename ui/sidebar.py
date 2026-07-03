"""侧边栏模块 —— 左侧图片列表与右侧标签管理面板.

本模块包含两个独立的 QWidget 子类，分别放置在主窗口的左右两侧：

=== ImageSidebar (左侧) ===
图片列表侧边栏（宽度 180-280px），使用 QListWidget 实现。
功能：
- populate(image_names): 批量填充图片名列表，格式为 " 序号. 文件名"，
  同步更新计数标签 "(N)"。
- set_current_index(index): 静默设置选中行（blockSignals 防止循环触发）。
- get_current_index(): 获取当前选中行号。
- image_selected 信号：用户单击切换图片时发射当前行索引。
- set_enabled(enabled): 禁用时清空列表并归零计数（未打开项目时的 UI 锁定）。
- 虚拟滚动优化：setUniformItemSizes(True) + setBatchSize(50) + ScrollPerPixel。

=== TagManagementPanel (右侧) ===
标签管理面板（宽度 180-300px），列出所有已知标签。
每行标签条目由四个子控件水平排列（统一高度 26px）：
1. 色块按钮 (22x22)：显示当前标签颜色，点击弹出 QColorDialog 修改颜色，
   发射 tag_color_changed(name, new_color)。
2. 标签名称按钮 (flat, stretch=1)：点击发射 tag_clicked(name)，用于快速
   将标签应用到画布上选中的标注框。
3. 快捷键徽章 (22x22)：显示已绑定的数字键 1-9 或 "-"（未绑定）。
   - 已绑定：青绿色背景 #0d7377 + 白色粗体数字。
   - 未绑定：深灰背景 #2a2a32 + 灰色 "-"。
   - 鼠标双击弹出 QInputDialog 编辑快捷键，只允许输入 1-9 数字，
     变更后发射 tag_shortcut_changed(name, shortcut)。
4. 删除按钮 (22x22, 红色 #a33)：点击发射 tag_removed(name)。

面板标题行包含 "+ 添加" 按钮（发射 tag_added 信号，由主窗口弹出 AddTagDialog）。

公共信号：
- tag_added(name, color, shortcut): 添加标签请求。
- tag_removed(name): 删除标签请求。
- tag_color_changed(name, new_color): 颜色变更请求。
- tag_shortcut_changed(name, shortcut): 快捷键变更请求。
- tag_clicked(name): 点击标签名（快速标注）。

标签列表放在 QScrollArea 中，所有行通过 refresh_tags(tags) 全量重建。
"""

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QListWidget, QListWidgetItem,
    QLabel, QPushButton, QColorDialog, QLineEdit, QScrollArea, QFrame,
    QSizePolicy, QInputDialog, QMenu, QComboBox,
)
from PySide6.QtCore import Signal, Qt, QTimer
from PySide6.QtGui import QColor, QAction, QPixmap, QIcon


class ImageSidebar(QWidget):
    """左侧图片列表侧边栏.

    Signals:
        image_selected: 用户选中某张图片（携带索引）.
        image_delete_requested: 请求删除当前图片（携带索引）.
    """

    image_selected = Signal(int)
    image_delete_requested = Signal(int)
    image_jump_requested = Signal(int)
    image_status_changed = Signal(int, str)  # index, status
    image_batch_rename = Signal()  # 批量重命名请求

    def __init__(self, parent=None):
        """初始化图片列表.

        Args:
            parent: 父级 QWidget.
        """
        super().__init__(parent)
        self.setMinimumWidth(180)
        self.setMaximumWidth(280)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        # 标题行
        title_row = QHBoxLayout()
        title_label = QLabel("图片列表")
        title_label.setStyleSheet("font-weight: bold; font-size: 13px; color: #ccc;")
        title_row.addWidget(title_label)

        self._count_label = QLabel("(0)")
        self._count_label.setStyleSheet("color: #888; font-size: 12px;")
        title_row.addWidget(self._count_label)
        title_row.addStretch()

        layout.addLayout(title_row)

        # 搜索框（防抖 200ms）
        self._search_box = QLineEdit()
        self._search_box.setPlaceholderText("🔍 搜索图片...")
        self._search_box.setClearButtonEnabled(True)
        self._search_box.setStyleSheet(
            "QLineEdit { padding: 4px 8px; border: 1px solid #3a3a3e; "
            "border-radius: 4px; background: #1e1e22; color: #d0d0d0; }"
        )
        self._search_box.textChanged.connect(self._on_search_text_changed)
        self._search_timer = QTimer(self)
        self._search_timer.setSingleShot(True)
        self._search_timer.setInterval(200)
        self._search_timer.timeout.connect(self._apply_filter)
        layout.addWidget(self._search_box)

        # 过滤与跳转行（V1.4）
        filter_row = QHBoxLayout()
        filter_row.setSpacing(4)

        self._filter_combo = QComboBox()
        self._filter_combo.addItems(["全部", "未标注", "已标注", "有描述", "无描述", "已审阅", "待修复", "已跳过"])
        self._filter_combo.setMaximumWidth(100)
        self._filter_combo.setStyleSheet(
            "QComboBox { padding: 2px 6px; border: 1px solid #3a3a3e; "
            "border-radius: 3px; background: #1e1e22; color: #d0d0d0; font-size: 11px; }"
        )
        self._filter_combo.currentIndexChanged.connect(self._on_filter_changed)
        filter_row.addWidget(self._filter_combo)

        jump_label = QLabel("跳转:")
        jump_label.setStyleSheet("color: #888; font-size: 11px;")
        filter_row.addWidget(jump_label)
        self._jump_input = QLineEdit()
        self._jump_input.setPlaceholderText("序号")
        self._jump_input.setMaximumWidth(60)
        self._jump_input.setStyleSheet(
            "QLineEdit { padding: 2px 6px; border: 1px solid #3a3a3e; "
            "border-radius: 3px; background: #1e1e22; color: #d0d0d0; font-size: 11px; }"
        )
        self._jump_input.returnPressed.connect(self._on_jump)
        filter_row.addWidget(self._jump_input)
        filter_row.addStretch()
        layout.addLayout(filter_row)

        # 图片列表（QListWidget with virtual scrolling support）
        self._list_widget = QListWidget()
        self._list_widget.setSelectionMode(QListWidget.SelectionMode.SingleSelection)
        self._list_widget.currentRowChanged.connect(self._on_selection_changed)
        self._list_widget.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._list_widget.customContextMenuRequested.connect(self._on_context_menu)
        # 启用虚拟滚动 / 懒加载
        self._list_widget.setUniformItemSizes(True)
        self._list_widget.setBatchSize(50)
        self._list_widget.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        layout.addWidget(self._list_widget, stretch=1)

        # 完整图片名列表（用于搜索过滤）
        self._all_image_names: list = []
        # 标注状态数据（用于按状态过滤）
        self._image_annotation_counts: list = []  # 每张图的标注数
        self._image_has_description: list = []  # 每张图是否有描述
        self._image_statuses: list = []  # 每张图的审阅状态

    def populate(self, image_names: list) -> None:
        """批量填充图片名称列表.

        Args:
            image_names: 图片文件名列表.
        """
        self._all_image_names = list(image_names)
        self._image_annotation_counts = [0] * len(image_names)
        self._image_has_description = [False] * len(image_names)
        self._image_statuses = [""] * len(image_names)
        self._search_box.clear()
        self._apply_filter()

    def set_image_meta(self, index: int, annotation_count: int, has_description: bool, status: str = "") -> None:
        """设置单张图片的元数据（标注数、描述状态、审阅状态）.

        Args:
            index: 图片索引.
            annotation_count: 标注数量.
            has_description: 是否有描述.
            status: 审阅状态.
        """
        if 0 <= index < len(self._image_annotation_counts):
            self._image_annotation_counts[index] = annotation_count
            self._image_has_description[index] = has_description
            if 0 <= index < len(self._image_statuses):
                self._image_statuses[index] = status

    def _on_filter_changed(self) -> None:
        """过滤条件变化."""
        self._apply_filter()

    def set_thumbnail(self, image_index: int, thumbnail_path: str) -> None:
        """为指定图片设置缩略图图标.

        Args:
            image_index: 图片在列表中的真实索引.
            thumbnail_path: 缩略图文件路径.
        """
        for row in range(self._list_widget.count()):
            item = self._list_widget.item(row)
            if item and item.data(Qt.ItemDataRole.UserRole) == image_index:
                pixmap = QPixmap(thumbnail_path)
                if not pixmap.isNull():
                    icon = QIcon(pixmap.scaled(24, 24, Qt.AspectRatioMode.KeepAspectRatio))
                    item.setIcon(icon)
                break

    def set_current_index(self, index: int) -> None:
        """设置当前选中的行号（不触发 selection 信号）.

        自动在过滤后的列表中查找对应的行。

        Args:
            index: 目标图片的真实索引（非过滤后索引）.
        """
        self._list_widget.blockSignals(True)
        # 在过滤后的列表中查找匹配的行
        for row in range(self._list_widget.count()):
            item = self._list_widget.item(row)
            if item and item.data(Qt.ItemDataRole.UserRole) == index:
                self._list_widget.setCurrentRow(row)
                self._list_widget.blockSignals(False)
                return
        # 未找到（可能被过滤掉了），清除选中
        self._list_widget.setCurrentRow(-1)
        self._list_widget.blockSignals(False)

    def get_current_index(self) -> int:
        """获取当前选中的真实图片索引.

        Returns:
            int: 真实图片索引（非过滤后行号）；无选中返回 -1.
        """
        item = self._list_widget.currentItem()
        if item:
            real_index = item.data(Qt.ItemDataRole.UserRole)
            if real_index is not None:
                return real_index
        return -1



    def _on_context_menu(self, pos) -> None:
        """右键菜单 —— 审阅标记 / 删除."""
        item = self._list_widget.itemAt(pos)
        if not item:
            return
        real_index = item.data(Qt.ItemDataRole.UserRole)
        if real_index is None:
            real_index = self._list_widget.row(item)

        menu = QMenu(self)

        # 批量重命名
        rename_action = QAction("批量重命名...", self)
        rename_action.triggered.connect(lambda: self._on_batch_rename_images())
        menu.addAction(rename_action)

        menu.addSeparator()

        # 审阅标记子菜单
        status_menu = menu.addMenu("审阅标记")
        current_status = self._image_statuses[real_index] if 0 <= real_index < len(self._image_statuses) else ""

        for label, status_val in [("无标记", ""), ("✅ 已审阅", "reviewed"), ("⚠️ 待修复", "fix"), ("⏭️ 已跳过", "skipped")]:
            action = QAction(label, self)
            action.setCheckable(True)
            action.setChecked(current_status == status_val)
            action.triggered.connect(lambda checked=False, idx=real_index, s=status_val: self.image_status_changed.emit(idx, s))
            status_menu.addAction(action)

        menu.addSeparator()

        delete_action = QAction("删除此图片", self)
        delete_action.triggered.connect(lambda: self.image_delete_requested.emit(real_index))
        menu.addAction(delete_action)

        menu.exec(self._list_widget.mapToGlobal(pos))

    def _on_batch_rename_images(self) -> None:
        """批量重命名图片."""
        self.image_batch_rename.emit()

    def _on_batch_rename_with_template(self) -> None:
        """带模板的批量重命名."""
        self.image_batch_rename.emit()

    def _on_jump(self) -> None:
        """快速跳转到指定序号的图片."""
        text = self._jump_input.text().strip()
        if not text:
            return
        try:
            index = int(text) - 1  # 用户输入从 1 开始，内部索引从 0 开始
            if 0 <= index < len(self._all_image_names):
                self.image_jump_requested.emit(index)
                self._jump_input.clear()
        except ValueError:
            pass

    def set_enabled(self, enabled: bool) -> None:
        """启用/禁用整个侧边栏.

        Args:
            enabled: True 启用，False 禁用（灰显遮罩）.
        """
        self.setEnabled(enabled)
        if not enabled:
            self._list_widget.clear()
            self._count_label.setText("(0)")

    def _on_search_text_changed(self, text: str) -> None:
        """搜索框文本变化 → 防抖后过滤."""
        self._search_timer.start()

    def _apply_filter(self) -> None:
        """根据搜索框文本和过滤条件过滤图片列表."""
        keyword = self._search_box.text().strip().lower()
        filter_mode = self._filter_combo.currentText()
        self._list_widget.clear()

        # 状态图标映射
        status_icons = {
            "reviewed": "✅",
            "fix": "⚠️",
            "skipped": "⏭️",
        }

        shown = 0
        for i, name in enumerate(self._all_image_names):
            # 文本过滤
            if keyword and keyword not in name.lower():
                continue
            # 状态过滤
            if filter_mode == "未标注" and i < len(self._image_annotation_counts):
                if self._image_annotation_counts[i] > 0:
                    continue
            elif filter_mode == "已标注" and i < len(self._image_annotation_counts):
                if self._image_annotation_counts[i] == 0:
                    continue
            elif filter_mode == "有描述" and i < len(self._image_has_description):
                if not self._image_has_description[i]:
                    continue
            elif filter_mode == "无描述" and i < len(self._image_has_description):
                if self._image_has_description[i]:
                    continue
            elif filter_mode == "已审阅" and i < len(self._image_statuses):
                if self._image_statuses[i] != "reviewed":
                    continue
            elif filter_mode == "待修复" and i < len(self._image_statuses):
                if self._image_statuses[i] != "fix":
                    continue
            elif filter_mode == "已跳过" and i < len(self._image_statuses):
                if self._image_statuses[i] != "skipped":
                    continue

            # 构建显示文本，包含状态图标和标注数徽章
            status_icon = ""
            if i < len(self._image_statuses) and self._image_statuses[i]:
                status_icon = status_icons.get(self._image_statuses[i], "") + " "

            badge = ""
            if i < len(self._image_annotation_counts) and self._image_annotation_counts[i] > 0:
                badge = f" [{self._image_annotation_counts[i]}]"

            item = QListWidgetItem(f"  {status_icon}{i + 1}. {name}{badge}")
            item.setData(Qt.ItemDataRole.UserRole, i)
            self._list_widget.addItem(item)
            shown += 1

        total = len(self._all_image_names)
        if keyword or filter_mode != "全部":
            self._count_label.setText(f"({shown}/{total})")
        else:
            self._count_label.setText(f"({total})")

    def _on_selection_changed(self, row: int) -> None:
        """列表选中变化 → 发射信号（映射回原始索引）.

        Args:
            row: 新选中的行号（过滤后的列表索引）.
        """
        if row >= 0:
            item = self._list_widget.item(row)
            if item:
                real_index = item.data(Qt.ItemDataRole.UserRole)
                if real_index is not None:
                    self.image_selected.emit(real_index)
                else:
                    self.image_selected.emit(row)


# ═══════════════════════════════════════════════════════════
#  标注模板面板（V1.4）
# ═══════════════════════════════════════════════════════════

class AnnotationTemplatePanel(QWidget):
    """标注模板面板 —— 保存和加载常用标注框尺寸."""

    template_selected = Signal(int, int, str)  # width, height, label

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        title_row = QHBoxLayout()
        title = QLabel("标注模板")
        title.setStyleSheet("font-weight: bold; font-size: 13px; color: #ccc;")
        title_row.addWidget(title)
        title_row.addStretch()

        add_btn = QPushButton("+ 保存当前")
        add_btn.setFixedHeight(26)
        add_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        add_btn.clicked.connect(self._on_save_template)
        title_row.addWidget(add_btn)

        layout.addLayout(title_row)

        self._list_widget = QListWidget()
        self._list_widget.setStyleSheet(
            "QListWidget { background: #1e1e22; border: 1px solid #3a3a3e; font-size: 11px; }"
            "QListWidget::item { padding: 2px 4px; color: #d0d0d0; }"
            "QListWidget::item:selected { background: #0d7377; }"
        )
        self._list_widget.itemDoubleClicked.connect(self._on_template_clicked)
        layout.addWidget(self._list_widget, stretch=1)

        self._templates = []

    def _on_save_template(self) -> None:
        """保存当前选中标注为模板."""
        from PySide6.QtWidgets import QInputDialog as _QID
        text, ok = _QID.getText(
            self, "保存模板", "输入模板名称 (如 640x640):",
            QLineEdit.EchoMode.Normal, "template"
        )
        if not ok or not text.strip():
            return
        self._templates.append({"name": text.strip(), "width": 100, "height": 100})
        self._refresh()

    def _on_template_clicked(self, item: QListWidgetItem) -> None:
        """双击模板 → 创建标注框."""
        idx = self._list_widget.row(item)
        if 0 <= idx < len(self._templates):
            t = self._templates[idx]
            self.template_selected.emit(t["width"], t["height"], t["name"])

    def _refresh(self) -> None:
        self._list_widget.clear()
        for t in self._templates:
            self._list_widget.addItem(f"{t['name']} ({t['width']}x{t['height']})")


# ═══════════════════════════════════════════════════════════
#  标签管理面板（右侧）
# ═══════════════════════════════════════════════════════════

class TagManagementPanel(QWidget):
    """右侧标签管理面板.

    列出所有已知标签，每行包含色块、可点击标签名和快捷键徽章.

    Signals:
        tag_added: 新标签添加 (name, color, shortcut).
        tag_removed: 标签删除 (name).
        tag_color_changed: 标签颜色变更 (name, new_color).
        tag_shortcut_changed: 标签快捷键变更 (name, shortcut).
        tag_clicked: 用户点击标签名 (name) —— 用于快速应用到选中标注框.
    """

    tag_added = Signal(str, str, str)
    tag_removed = Signal(str)
    tag_color_changed = Signal(str, str)
    tag_shortcut_changed = Signal(str, str)
    tag_clicked = Signal(str)
    tag_renamed = Signal(str, str)  # old_name, new_name
    tag_preset_save = Signal()  # 保存标签预设
    tag_preset_load = Signal()  # 加载标签预设

    # 行内控件统一高度
    ROW_HEIGHT = 26

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumWidth(180)
        self.setMaximumWidth(300)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        # 标题行
        title_row = QHBoxLayout()
        title_label = QLabel("标签管理")
        title_label.setStyleSheet("font-weight: bold; font-size: 13px; color: #ccc;")
        title_row.addWidget(title_label)
        title_row.addStretch()

        # 预设按钮（V1.4）
        preset_btn = QPushButton("预设")
        preset_btn.setFixedHeight(26)
        preset_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        preset_btn.setToolTip("保存/加载标签预设模板")
        preset_btn.clicked.connect(self._on_preset_menu)
        title_row.addWidget(preset_btn)

        # 排序按钮（V1.4）
        sort_btn = QPushButton("排序")
        sort_btn.setFixedHeight(26)
        sort_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        sort_btn.setToolTip("标签排序方式")
        sort_btn.clicked.connect(self._on_sort_menu)
        title_row.addWidget(sort_btn)

        add_btn = QPushButton("+ 添加")
        add_btn.setFixedHeight(26)
        add_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        add_btn.setToolTip("向标签库添加新标签")
        add_btn.clicked.connect(self._on_add_tag)
        title_row.addWidget(add_btn)

        layout.addLayout(title_row)

        # 标签列表滚动区域
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        self._tag_container = QWidget()
        self._tag_layout = QVBoxLayout(self._tag_container)
        self._tag_layout.setContentsMargins(0, 0, 0, 0)
        self._tag_layout.setSpacing(1)
        self._tag_layout.addStretch()

        scroll_area.setWidget(self._tag_container)
        layout.addWidget(scroll_area, stretch=1)

        self._tag_rows: list = []
        self._current_sort_mode: str = "default"
        self._all_tags_cache: list = []

    def refresh_tags(self, tags: list) -> None:
        """全量刷新标签列表."""
        self._all_tags_cache = list(tags)
        """全量刷新标签列表."""
        for row in self._tag_rows:
            self._tag_layout.removeWidget(row)
            row.deleteLater()
        self._tag_rows.clear()

        # 移除旧 stretch
        if self._tag_layout.count() > 0:
            item = self._tag_layout.takeAt(self._tag_layout.count() - 1)
            del item

        for tag in tags:
            row = self._create_tag_row(tag.name, tag.color, tag.shortcut)
            self._tag_layout.addWidget(row)
            self._tag_rows.append(row)

        self._tag_layout.addStretch()

    def _create_tag_row(self, name: str, color: str, shortcut: str) -> QWidget:
        """创建单行标签条目.

        布局: [色块 22px] [标签名 stretch] [快捷键 22px] [X 22px]
        所有控件统一高度 26px，居中对齐.
        """
        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(4, 1, 4, 1)
        row_layout.setSpacing(5)

        # ── 1. 色块按钮 ──────────────────────────────
        color_btn = QPushButton()
        color_btn.setFixedSize(22, 22)
        color_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        color_btn.setStyleSheet(
            f"background-color: {color};"
            "border: 1px solid #555;"
            "border-radius: 3px;"
            "padding: 0px;"
            "min-height: 0px;"
            "min-width: 0px;"
        )
        color_btn.setToolTip(f"修改「{name}」的颜色")
        color_btn.clicked.connect(
            lambda checked=False, n=name: self._on_change_color(n)
        )

        # ── 2. 标签名称 (flat 按钮，右键菜单) ──────────────
        name_btn = QPushButton(name)
        name_btn.setFlat(True)
        name_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        name_btn.setStyleSheet(
            "text-align: left; padding: 2px 4px;"
            "border: none; color: #d0d0d0; font-size: 12px;"
        )
        name_btn.setToolTip(f"将「{name}」应用到当前选中的标注框\n右键可重命名")
        name_btn.clicked.connect(
            lambda checked=False, n=name: self.tag_clicked.emit(n)
        )
        name_btn.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        name_btn.customContextMenuRequested.connect(
            lambda pos, n=name, btn=name_btn: self._on_tag_context_menu(n, btn)
        )

        # ── 3. 快捷键徽章 ────────────────────────────
        badge_text = shortcut if shortcut else "-"
        shortcut_badge = QLabel(badge_text)
        shortcut_badge.setFixedSize(22, 22)
        shortcut_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        shortcut_badge.setCursor(Qt.CursorShape.PointingHandCursor)

        if shortcut:
            shortcut_badge.setStyleSheet(
                "background-color: #0d7377; color: #fff;"
                "border-radius: 3px; font-weight: bold;"
            )
            shortcut_badge.setToolTip(
                f"快捷键「{shortcut}」— 双击可修改"
            )
        else:
            shortcut_badge.setStyleSheet(
                "background-color: #2a2a32; color: #666;"
                "border: 1px solid #3a3a3e; border-radius: 3px;"
            )
            shortcut_badge.setToolTip("双击设置 1~9 快捷键")

        # 字体: 9pt bold（在所有样式之后设置）
        f = shortcut_badge.font()
        f.setPointSize(9)
        f.setBold(True)
        shortcut_badge.setFont(f)

        shortcut_badge.mouseDoubleClickEvent = (
            lambda event, n=name, b=shortcut_badge: self._on_edit_shortcut(n, b)
        )

        # ── 4. 删除按钮 ──────────────────────────────
        delete_btn = QPushButton("X")
        delete_btn.setFixedSize(22, 22)
        delete_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        delete_btn.setStyleSheet(
            "background-color: #a33; color: #fff; border: none;"
            "border-radius: 3px; font-weight: bold; font-size: 12px;"
            "padding: 0px;"
            "min-height: 0px;"
            "min-width: 0px;"
        )
        delete_btn.setToolTip(f"删除标签「{name}」")
        delete_btn.clicked.connect(
            lambda checked=False, n=name: self.tag_removed.emit(n)
        )

        row_layout.addWidget(color_btn)
        row_layout.addWidget(name_btn, stretch=1)
        row_layout.addWidget(shortcut_badge)
        row_layout.addWidget(delete_btn)

        return row

    def _on_sort_menu(self) -> None:
        """显示标签排序菜单."""
        menu = QMenu(self)
        actions = {
            "默认顺序": "default",
            "按名称排序": "name",
            "按快捷键排序": "shortcut",
            "按颜色排序": "color",
        }
        for label, mode in actions.items():
            action = QAction(label, self)
            action.setCheckable(True)
            action.setChecked(self._current_sort_mode == mode)
            action.triggered.connect(lambda checked=False, m=mode: self._apply_sort(m))
            menu.addAction(action)
        menu.exec(QCursor.pos())

    def _on_preset_menu(self) -> None:
        """显示标签预设菜单."""
        menu = QMenu(self)
        save_action = QAction("保存当前标签为预设...", self)
        save_action.triggered.connect(lambda: self.tag_preset_save.emit())
        menu.addAction(save_action)

        load_action = QAction("加载标签预设...", self)
        load_action.triggered.connect(lambda: self.tag_preset_load.emit())
        menu.addAction(load_action)

        menu.exec(QCursor.pos())

    def _apply_sort(self, mode: str) -> None:
        """按指定模式排序标签列表."""
        self._current_sort_mode = mode
        if not self._all_tags_cache:
            return

        tags = list(self._all_tags_cache)
        if mode == "name":
            tags.sort(key=lambda t: t.name.lower())
        elif mode == "shortcut":
            tags.sort(key=lambda t: (not bool(t.shortcut), t.shortcut))
        elif mode == "color":
            tags.sort(key=lambda t: t.color)

        # 重建 UI
        for row in self._tag_rows:
            self._tag_layout.removeWidget(row)
            row.deleteLater()
        self._tag_rows.clear()

        if self._tag_layout.count() > 0:
            item = self._tag_layout.takeAt(self._tag_layout.count() - 1)
            del item

        for tag in tags:
            row = self._create_tag_row(tag.name, tag.color, tag.shortcut)
            self._tag_layout.addWidget(row)
            self._tag_rows.append(row)

        self._tag_layout.addStretch()

    def _on_tag_context_menu(self, name: str, btn: QPushButton) -> None:
        """标签名右键菜单."""
        menu = QMenu(self)
        rename_action = QAction(f"重命名「{name}」", self)
        rename_action.triggered.connect(lambda: self._on_rename_tag(name))
        menu.addAction(rename_action)

        color_action = QAction(f"修改颜色「{name}」", self)
        color_action.triggered.connect(lambda: self._on_change_color(name))
        menu.addAction(color_action)

        menu.exec(QCursor.pos())

    def _on_rename_tag(self, old_name: str) -> None:
        """重命名标签."""
        from PySide6.QtWidgets import QInputDialog as _QID
        new_name, ok = _QID.getText(
            self, f"重命名标签 — {old_name}",
            "输入新名称：",
            QLineEdit.EchoMode.Normal, old_name,
        )
        if not ok or not new_name.strip() or new_name.strip() == old_name:
            return
        self.tag_renamed.emit(old_name, new_name.strip())

    def _on_add_tag(self) -> None:
        """添加标签按钮回调."""
        self.tag_added.emit("", "#FF0000", "")

    def _on_change_color(self, name: str) -> None:
        """弹出颜色选择器修改标签颜色."""
        color_dialog = QColorDialog(self)
        # 使用原生对话框避免 Qt 自定义对话框在中文 Windows 上的编码问题
        color_dialog.setOption(QColorDialog.ColorDialogOption.DontUseNativeDialog, False)
        color_dialog.setWindowTitle(f"选择「{name}」的颜色")
        if color_dialog.exec() == QColorDialog.DialogCode.Accepted:
            new_color = color_dialog.currentColor().name()
            self.tag_color_changed.emit(name, new_color)

    def _on_edit_shortcut(self, name: str, badge: QLabel) -> None:
        """双击快捷键徽章 → 弹出输入框编辑快捷键."""
        current = badge.text()
        current = "" if current == "-" else current

        text, ok = QInputDialog.getText(
            self, f"设置快捷键 — {name}",
            "输入 1~9 数字键（留空清除）：",
            QLineEdit.EchoMode.Normal, current,
        )
        if not ok:
            return

        filtered = "".join(c for c in text.strip() if c in "123456789")
        filtered = filtered[:1] if filtered else ""

        if filtered:
            badge.setText(filtered)
            badge.setStyleSheet(
                "background-color: #0d7377; color: #fff;"
                "border-radius: 3px; font-weight: bold;"
            )
            badge.setToolTip(
                f"快捷键「{filtered}」— 双击可修改"
            )
        else:
            badge.setText("-")
            badge.setStyleSheet(
                "background-color: #2a2a32; color: #666;"
                "border: 1px solid #3a3a3e; border-radius: 3px;"
            )
            badge.setToolTip("双击设置 1~9 快捷键")

        f = badge.font()
        f.setPointSize(9)
        f.setBold(True)
        badge.setFont(f)

        self.tag_shortcut_changed.emit(name, filtered)

    def _on_shortcut_changed(self, name: str, shortcut: str) -> None:
        """快捷键输入变更（保留兼容旧逻辑）."""
        filtered = "".join(c for c in shortcut if c in "123456789")
        if filtered:
            self.tag_shortcut_changed.emit(name, filtered)


# ═══════════════════════════════════════════════════════════
#  标注列表面板（V1.4）
# ═══════════════════════════════════════════════════════════

class AnnotationListPanel(QWidget):
    """标注列表面板 —— 列出当前图片的所有标注.

    Signals:
        annotation_selected: 用户点击标注条目（携带索引）.
    """

    annotation_selected = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        title_row = QHBoxLayout()
        title = QLabel("标注列表")
        title.setStyleSheet("font-weight: bold; font-size: 13px; color: #ccc;")
        title_row.addWidget(title)
        self._count_label = QLabel("(0)")
        self._count_label.setStyleSheet("color: #888; font-size: 12px;")
        title_row.addWidget(self._count_label)
        title_row.addStretch()

        # V1.4 排序按钮
        sort_btn = QPushButton("排序")
        sort_btn.setFixedHeight(26)
        sort_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        sort_btn.clicked.connect(self._on_sort_menu)
        title_row.addWidget(sort_btn)

        layout.addLayout(title_row)

        self._list_widget = QListWidget()
        self._list_widget.setStyleSheet(
            "QListWidget { background: #1e1e22; border: 1px solid #3a3a3e; }"
            "QListWidget::item { padding: 2px 4px; color: #d0d0d0; }"
            "QListWidget::item:selected { background: #0d7377; }"
        )
        self._list_widget.currentRowChanged.connect(self._on_selection_changed)
        layout.addWidget(self._list_widget, stretch=1)

    def refresh_annotations(self, annotations: list, tag_colors: dict = None) -> None:
        """刷新标注列表."""
        self._annotations_cache = list(annotations)
        self._list_widget.blockSignals(True)
        self._list_widget.clear()
        if tag_colors is None:
            tag_colors = {}

        for i, ann in enumerate(annotations):
            if ann.is_polygon:
                text = f"  {i+1}. [{ann.polygon_vertex_count}边] {ann.label or '(无标签)'}"
            else:
                text = f"  {i+1}. {ann.width}×{ann.height} {ann.label or '(无标签)'}"
            self._list_widget.addItem(text)

        self._count_label.setText(f"({len(annotations)})")
        self._list_widget.blockSignals(False)

    def _on_sort_menu(self) -> None:
        """显示标注排序菜单."""
        from PySide6.QtWidgets import QMenu, QAction, QCursor
        menu = QMenu(self)
        actions = {
            "按位置排序": "position",
            "按大小排序": "size",
            "按标签排序": "label",
        }
        for label, mode in actions.items():
            action = QAction(label, self)
            action.triggered.connect(lambda checked=False, m=mode: self._apply_sort(m))
            menu.addAction(action)
        menu.exec(QCursor.pos())

    def _apply_sort(self, mode: str) -> None:
        """按指定模式排序标注列表."""
        if not hasattr(self, '_annotations_cache'):
            return

        annotations = list(self._annotations_cache)
        if mode == "position":
            annotations.sort(key=lambda a: (a.y1, a.x1))
        elif mode == "size":
            annotations.sort(key=lambda a: -(a.width * a.height))
        elif mode == "label":
            annotations.sort(key=lambda a: a.label)

        self._list_widget.blockSignals(True)
        self._list_widget.clear()
        for i, ann in enumerate(annotations):
            if ann.is_polygon:
                text = f"  {i+1}. [{ann.polygon_vertex_count}边] {ann.label or '(无标签)'}"
            else:
                text = f"  {i+1}. {ann.width}×{ann.height} {ann.label or '(无标签)'}"
            self._list_widget.addItem(text)
        self._list_widget.blockSignals(False)

    def set_selected(self, index: int) -> None:
        """外部设置选中."""
        self._list_widget.blockSignals(True)
        if 0 <= index < self._list_widget.count():
            self._list_widget.setCurrentRow(index)
        self._list_widget.blockSignals(False)

    def _on_selection_changed(self, row: int) -> None:
        if row >= 0:
            self.annotation_selected.emit(row)


# ═══════════════════════════════════════════════════════════
#  图片直方图面板（V1.4）
# ═══════════════════════════════════════════════════════════

class HistogramPanel(QWidget):
    """图片直方图面板 —— 显示 RGB 三通道直方图."""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        title = QLabel("直方图")
        title.setStyleSheet("font-weight: bold; font-size: 13px; color: #ccc;")
        layout.addWidget(title)

        self._canvas = _HistogramCanvas(self)
        layout.addWidget(self._canvas, stretch=1)

    def update_histogram(self, image_path: str) -> None:
        """更新直方图显示."""
        self._canvas.set_image(image_path)


class _HistogramCanvas(QWidget):
    """使用 QPainter 绘制直方图的画布."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._hist_r = [0] * 256
        self._hist_g = [0] * 256
        self._hist_b = [0] * 256
        self.setMinimumHeight(100)

    def set_image(self, image_path: str) -> None:
        """计算图片的 RGB 直方图."""
        try:
            import cv2
            import numpy as np
            image = cv2.imread(image_path)
            if image is None:
                return
            for c in range(3):
                hist = cv2.calcHist([image], [c], None, [256], [0, 256]).flatten()
                if c == 0:
                    self._hist_b = hist.tolist()
                elif c == 1:
                    self._hist_g = hist.tolist()
                else:
                    self._hist_r = hist.tolist()
            self.update()
        except Exception:
            pass

    def paintEvent(self, event) -> None:
        """绘制直方图."""
        from PySide6.QtGui import QPainter, QColor, QPen, QBrush

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        w = self.width()
        h = self.height()

        # 背景
        painter.fillRect(0, 0, w, h, QColor(40, 40, 42))

        # 归一化
        max_val = max(max(self._hist_r), max(self._hist_g), max(self._hist_b), 1)

        # 绘制三个通道
        for hist, color in [
            (self._hist_b, QColor(0, 0, 255, 80)),
            (self._hist_g, QColor(0, 255, 0, 80)),
            (self._hist_r, QColor(255, 0, 0, 80)),
        ]:
            painter.setPen(QPen(color, 1))
            painter.setBrush(QBrush(color))
            for i in range(256):
                x = int(i * w / 256)
                bar_h = int(hist[i] / max_val * h * 0.9)
                painter.drawRect(x, h - bar_h, max(1, w // 256), bar_h)

        painter.end()


# ═══════════════════════════════════════════════════════════
#  图片信息面板（V1.4）
# ═══════════════════════════════════════════════════════════

class ImageInfoPanel(QWidget):
    """图片信息面板 —— 显示当前图片的元信息."""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        title = QLabel("图片信息")
        title.setStyleSheet("font-weight: bold; font-size: 13px; color: #ccc;")
        layout.addWidget(title)

        self._info_label = QLabel("暂无图片")
        self._info_label.setStyleSheet("color: #b0b0b0; font-size: 11px;")
        self._info_label.setWordWrap(True)
        self._info_label.setAlignment(Qt.AlignmentFlag.AlignTop)
        layout.addWidget(self._info_label, stretch=1)

    def update_info(self, name: str, width: int, height: int, file_size: int,
                    annotation_count: int, description: str = "", status: str = "",
                    image_path: str = "", annotations=None):
        """更新图片信息显示."""
        size_str = f"{file_size / 1024:.1f} KB" if file_size < 1024*1024 else f"{file_size / (1024*1024):.1f} MB"
        status_map = {"": "无", "reviewed": "✅ 已审阅", "fix": "⚠️ 待修复", "skipped": "⏭️ 已跳过"}

        # V1.4 EXIF 信息
        exif_str = ""
        if image_path:
            try:
                from PIL import Image
                from PIL.ExifTags import TAGS
                img = Image.open(image_path)
                exif_data = img._getexif()
                if exif_data:
                    exif_items = []
                    for tag_id, value in exif_data.items():
                        tag_name = TAGS.get(tag_id, tag_id)
                        if tag_name in ["DateTime", "Make", "Model", "Software",
                                        "ExposureTime", "FNumber", "ISOSpeedRatings",
                                        "FocalLength", "ImageWidth", "ImageLength"]:
                            exif_items.append(f'<tr><td style="padding: 2px; color: #888;">{tag_name}:</td><td style="padding: 2px;">{value}</td></tr>')
                    if exif_items:
                        exif_str = "".join(exif_items[:8])
            except Exception:
                pass

        # V1.4 标注覆盖率
        coverage_str = ""
        if annotations and width > 0 and height > 0:
            total_ann_area = 0
            for ann in annotations:
                total_ann_area += max(0, ann.get("x2", 0) - ann.get("x1", 0)) * max(0, ann.get("y2", 0) - ann.get("y1", 0))
            img_area = width * height
            coverage = min(100.0, total_ann_area / img_area * 100) if img_area > 0 else 0
            coverage_str = f'<tr><td style="padding: 2px; color: #888;">覆盖率:</td><td style="padding: 2px;">{coverage:.1f}%</td></tr>'

        info = f"""<table style="font-size: 11px; color: #d0d0d0;">
<tr><td style="padding: 2px; color: #888;">文件名:</td><td style="padding: 2px;">{name}</td></tr>
<tr><td style="padding: 2px; color: #888;">分辨率:</td><td style="padding: 2px;">{width} × {height}</td></tr>
<tr><td style="padding: 2px; color: #888;">文件大小:</td><td style="padding: 2px;">{size_str}</td></tr>
<tr><td style="padding: 2px; color: #888;">标注数:</td><td style="padding: 2px;">{annotation_count}</td></tr>
{coverage_str}
<tr><td style="padding: 2px; color: #888;">状态:</td><td style="padding: 2px;">{status_map.get(status, status)}</td></tr>
<tr><td style="padding: 2px; color: #888;">描述:</td><td style="padding: 2px;">{description or '(无)'}</td></tr>
{exif_str}
</table>"""
        self._info_label.setText(info)


# ═══════════════════════════════════════════════════════════
#  操作历史面板（V1.4）
# ═══════════════════════════════════════════════════════════

class HistoryPanel(QWidget):
    """操作历史面板 —— 显示最近的操作记录."""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        title_row = QHBoxLayout()
        title = QLabel("操作历史")
        title.setStyleSheet("font-weight: bold; font-size: 13px; color: #ccc;")
        title_row.addWidget(title)
        self._count_label = QLabel("(0)")
        self._count_label.setStyleSheet("color: #888; font-size: 12px;")
        title_row.addWidget(self._count_label)
        title_row.addStretch()
        layout.addLayout(title_row)

        self._list_widget = QListWidget()
        self._list_widget.setStyleSheet(
            "QListWidget { background: #1e1e22; border: 1px solid #3a3a3e; font-size: 11px; }"
            "QListWidget::item { padding: 2px 4px; color: #b0b0b0; }"
            "QListWidget::item:selected { background: #0d7377; }"
        )
        layout.addWidget(self._list_widget, stretch=1)

        self._history: list = []
        self._max_history = 20

    def add_entry(self, text: str) -> None:
        """添加一条历史记录."""
        self._history.insert(0, text)
        if len(self._history) > self._max_history:
            self._history = self._history[:self._max_history]
        self._refresh()

    def _refresh(self) -> None:
        self._list_widget.clear()
        for entry in self._history:
            self._list_widget.addItem(entry)
        self._count_label.setText(f"({len(self._history)})")

    def clear_history(self) -> None:
        """清空历史."""
        self._history.clear()
        self._refresh()
