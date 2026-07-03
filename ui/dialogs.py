"""UI 弹窗与通用消息函数集合 —— 覆盖标注全生命周期的所有用户交互对话框.

本模块包含六个对话框类和四个实用函数，每个对话框各司其职：

=== LabelInputDialog ===
标注框标签输入弹窗，内嵌 QCompleter 联想补全机制。
- 输入行文本自动从 TagManager 获取候选标签做前缀/包含匹配补全。
- 已有标签快捷选择区域：以 QGridLayout 排列的可点击标签 Chip 按钮（4 列），
  点击直接填入输入框并 accept()，避免手动输入。
- 超长标签名自动截断为 "前7字符…" 显示。
- 按 Enter 确认 / Esc 跳过（事后可在标签面板补标）。

=== ProjectNameDialog ===
新建项目名称输入弹窗。简单的 QLineEdit + 确认/取消按钮，返回去空白后的项目名称。

=== ExportConfigDialog ===
专业级组合式导出配置对话框（520x580+，可滚动）。
提供四级选项组，实时预估生成文件统计：
1. 导出格式组：
   - YOLO（含 Detect 矩形框 和 Seg 多边形 独立子开关，受父 checkbox 联动启用）
   - VOC（Pascal VOC XML，含子项说明标签）
   - COCO JSON（标准 annotations.json，含 bbox + segmentation）
   - Caption（图文描述语料 captions.json）
2. 图片处理组：不导出 / 复制到 images/ 子目录。
3. 数据集划分组：QSlider 调节 train 比例 (50%-95%，默认 80%)。
4. 输出目录：只读 QLineEdit + 浏览按钮。
5. 实时预估：根据当前项目 image_list 和 annotations 计算预计生成文件数。
   使用缓存的 _total_images / _total_annotations 避免重复扫描。
6. 公共接口：get_selected_formats(), get_yolo_sub_formats(), get_copy_images(),
   get_split_ratio(), set_output_dir(), get_output_dir()。

=== AddTagDialog ===
新标签添加弹窗。QFormLayout 布局：
- 标签名称输入行。
- 颜色选择：QPushButton 色块 + QLabel 颜色码，点击弹出 QColorDialog（使用原生对话框
  避免 Qt 自定义对话框在中文 Windows 上的编码问题）。
- OK/Cancel 按钮由 QDialogButtonBox 管理。

=== ImportAnnotationsDialog ===
标注反向导入配置对话框（V1.3）。
- 源目录选择（只读 QLineEdit + 浏览）。
- 格式选择：QComboBox 支持 auto/yolo/voc/coco 四种选项。
- 导入模式：追加 / 替换 单选。
- 底部说明文字解释各格式的解析逻辑。
- 公共接口：source_dir(), format_name(), import_mode()。

=== 通用消息函数 ===
- show_info(title, message, parent): QMessageBox.information 封装。
- show_warning(title, message, parent): QMessageBox.warning 封装。
- show_error(title, message, parent): QMessageBox.critical 封装（用于
  project.json 损坏等严重错误场景）。
- confirm_delete(title, message, parent): QMessageBox.question 确认对话框，
  返回 True/False。
"""

from typing import List, Optional

from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton,
    QMessageBox, QCompleter, QComboBox, QCheckBox, QGroupBox, QFormLayout,
    QFileDialog, QColorDialog, QDialogButtonBox, QScrollArea, QGridLayout, QWidget,
    QSlider, QRadioButton, QSpinBox,
)
from PySide6.QtCore import Qt


# ═══════════════════════════════════════════════════════════
#  标签输入（含 QCompleter 自动补全）
# ═══════════════════════════════════════════════════════════

class LabelInputDialog(QDialog):
    """标注框标签输入弹窗 —— 内嵌 QCompleter 联想补全.

    联想数据源动态绑定到 ProjectConfig.tag_library.
    """

    def __init__(self, parent=None, default_text: str = "", completions: Optional[List[str]] = None):
        """初始化标签输入弹窗.

        Args:
            parent: 父级 QWidget.
            default_text: 默认标签文本.
            completions: 自动补全候选列表（来自 tag_library）.
        """
        super().__init__(parent)
        self.setWindowTitle("输入标签名称")
        self.setMinimumWidth(380)
        self.setModal(True)

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        label = QLabel("请为刚绘制的矩形框输入标签名称：")
        label.setStyleSheet("font-size: 13px; font-weight: bold;")
        layout.addWidget(label)

        self._input = QLineEdit()
        self._input.setPlaceholderText("例如：dog, cat, person, car...")
        self._input.setText(default_text)
        self._input.setStyleSheet("font-size: 14px; padding: 8px;")

        # 配置 QCompleter 自动补全
        if completions:
            completer = QCompleter(completions, self)
            completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
            completer.setFilterMode(Qt.MatchFlag.MatchContains)
            self._input.setCompleter(completer)

        self._input.selectAll()
        layout.addWidget(self._input)

        # 已有标签快捷选择区域
        if completions:
            chips_label = QLabel("或点击已有标签：")
            chips_label.setStyleSheet("color: #888; font-size: 11px; margin-top: 4px;")
            layout.addWidget(chips_label)

            chips_container = QWidget()
            chips_grid = QGridLayout(chips_container)
            chips_grid.setContentsMargins(0, 0, 0, 0)
            chips_grid.setSpacing(4)

            cols = 4
            max_chip_width = 90  # 限制单按钮最大宽度
            for i, tag_name in enumerate(completions):
                # 对过长标签做省略
                display_name = tag_name
                if len(tag_name) > 8:
                    display_name = tag_name[:7] + "…"
                chip = QPushButton(display_name)
                chip.setFlat(True)
                chip.setCursor(Qt.CursorShape.PointingHandCursor)
                chip.setMaximumWidth(max_chip_width)
                chip.setStyleSheet(
                    "font-size: 12px; padding: 3px 10px; "
                    "background-color: #353538; color: #dcdcdc; "
                    "border: 1px solid #4a4a4d; border-radius: 4px; "
                )
                chip.setToolTip(f"点击选用标签「{tag_name}」")
                chip.clicked.connect(
                    lambda checked=False, t=tag_name: self._select_chip(t)
                )
                chips_grid.addWidget(chip, i // cols, i % cols)

            # 最后一列占满余下空间，使前面列间距均匀
            chips_grid.setColumnStretch(cols - 1, 1)
            layout.addWidget(chips_container)

        # 提示标签
        hint = QLabel("提示：输入后按 Enter 确认，按 Esc 跳过（事后可在右侧标签面板标注）")
        hint.setStyleSheet("color: #888; font-size: 11px;")
        layout.addWidget(hint)

        # 按钮行
        btn_row = QHBoxLayout()
        btn_row.addStretch()

        cancel_btn = QPushButton("取消")
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(cancel_btn)

        ok_btn = QPushButton("确定")
        ok_btn.setDefault(True)
        ok_btn.clicked.connect(self.accept)
        btn_row.addWidget(ok_btn)

        layout.addLayout(btn_row)

    def _select_chip(self, tag_name: str) -> None:
        """点击标签 chip → 填入输入框并直接确认.

        Args:
            tag_name: 被点击的标签名称.
        """
        self._input.setText(tag_name)
        self.accept()

    def label_text(self) -> str:
        """获取用户输入的标签文本.

        Returns:
            str: 去除首尾空白的标签名.
        """
        return self._input.text().strip()


# ═══════════════════════════════════════════════════════════
#  项目创建
# ═══════════════════════════════════════════════════════════

class ProjectNameDialog(QDialog):
    """新建项目 —— 输入项目名称弹窗."""

    def __init__(self, parent=None):
        """初始化项目创建弹窗.

        Args:
            parent: 父级 QWidget.
        """
        super().__init__(parent)
        self.setWindowTitle("新建项目")
        self.setMinimumWidth(400)
        self.setModal(True)

        layout = QVBoxLayout(self)
        layout.setSpacing(12)

        layout.addWidget(QLabel("请输入项目名称："))
        hint = QLabel("（禁止包含中文特殊字符或系统保留字）")
        hint.setStyleSheet("color: #888; font-size: 11px;")
        layout.addWidget(hint)

        self._input = QLineEdit()
        self._input.setPlaceholderText("例如：Animals_Dataset")
        self._input.setStyleSheet("font-size: 14px; padding: 8px;")
        layout.addWidget(self._input)

        btn_row = QHBoxLayout()
        btn_row.addStretch()

        cancel_btn = QPushButton("取消")
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(cancel_btn)

        ok_btn = QPushButton("创建")
        ok_btn.setDefault(True)
        ok_btn.clicked.connect(self.accept)
        btn_row.addWidget(ok_btn)

        layout.addLayout(btn_row)

    def project_name(self) -> str:
        """获取输入的项目名称.

        Returns:
            str: 去除首尾空白的项目名称.
        """
        return self._input.text().strip()


# ═══════════════════════════════════════════════════════════
#  导出配置
# ═══════════════════════════════════════════════════════════

class ExportConfigDialog(QDialog):
    """专业级导出配置对话框.

    提供多级格式选项（含子格式）、图片处理策略、训练/验证集划分、
    实时预计生成文件统计。支持：
    - YOLO: Detect（矩形框） + Seg（多边形）独立开关
    - VOC: 标准 Pascal VOC XML
    - COCO: 标准 COCO JSON（含 bbox + segmentation）
    - Caption: 图文描述语料 JSON
    - 图片导出: 不导出 / 复制到导出目录
    - 数据集划分: 可选 train/val 比例分割
    """

    def __init__(self, parent=None, project=None):
        """初始化导出配置弹窗.

        Args:
            parent: 父级 QWidget.
            project: 当前项目配置（用于预估统计）.
        """
        super().__init__(parent)
        self._project = project
        # 缓存统计值，避免每次 _update_estimate 重复扫描
        if project is not None:
            self._total_images = len(project.image_list)
            self._total_annotations = sum(len(img.annotations) for img in project.image_list)
        else:
            self._total_images = 0
            self._total_annotations = 0
        self.setWindowTitle("导出数据集 — BoxInk")
        self.setMinimumWidth(520)
        self.setMinimumHeight(580)
        self.setModal(True)

        main_layout = QVBoxLayout(self)
        main_layout.setSpacing(12)

        # ── 滚动区域 ──────────────────────────────────
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setSpacing(12)

        # ═══════════════════════════════════════════════
        #  1. 导出格式组（含子格式选项）
        # ═══════════════════════════════════════════════
        format_group = QGroupBox("导出格式")
        format_layout = QVBoxLayout(format_group)
        format_layout.setSpacing(6)

        # ── YOLO ───────────────────────────────────────
        self._yolo_check = QCheckBox("YOLO 格式 — 归一化 .txt 标注 + classes.txt")
        self._yolo_check.setChecked(True)
        self._yolo_check.setStyleSheet("font-weight: bold;")
        self._yolo_check.toggled.connect(self._update_estimate)
        format_layout.addWidget(self._yolo_check)

        yolo_sub = QWidget()
        yolo_sub_layout = QVBoxLayout(yolo_sub)
        yolo_sub_layout.setContentsMargins(24, 0, 0, 0)
        yolo_sub_layout.setSpacing(2)
        self._yolo_detect_check = QCheckBox("YOLO Detect — 矩形框 → class cx cy w h")
        self._yolo_detect_check.setChecked(True)
        self._yolo_detect_check.toggled.connect(self._update_estimate)
        yolo_sub_layout.addWidget(self._yolo_detect_check)
        self._yolo_seg_check = QCheckBox("YOLO Seg — 多边形 → class x1 y1 x2 y2 ...")
        self._yolo_seg_check.setChecked(True)
        self._yolo_seg_check.toggled.connect(self._update_estimate)
        yolo_sub_layout.addWidget(self._yolo_seg_check)
        self._yolo_check.toggled.connect(yolo_sub.setEnabled)
        format_layout.addWidget(yolo_sub)

        # ── VOC ───────────────────────────────────────
        self._voc_check = QCheckBox("Pascal VOC 格式 — XML 标注文件 (Annotations/*.xml)")
        self._voc_check.setStyleSheet("font-weight: bold;")
        self._voc_check.toggled.connect(self._update_estimate)
        format_layout.addWidget(self._voc_check)

        voc_sub = QWidget()
        voc_sub_layout = QVBoxLayout(voc_sub)
        voc_sub_layout.setContentsMargins(24, 0, 0, 0)
        voc_sub_layout.setSpacing(2)
        voc_label = QLabel("    ├─ 生成 VOC 标准 XML（含 <bndbox>, <size>, <object>）")
        voc_label.setStyleSheet("color: #888; font-size: 11px;")
        voc_sub_layout.addWidget(voc_label)
        self._voc_check.toggled.connect(voc_sub.setEnabled)
        voc_sub.setEnabled(False)
        format_layout.addWidget(voc_sub)

        # ── COCO ──────────────────────────────────────
        self._coco_check = QCheckBox("COCO JSON 格式 — annotations.json（含 bbox + segmentation）")
        self._coco_check.setStyleSheet("font-weight: bold;")
        self._coco_check.toggled.connect(self._update_estimate)
        format_layout.addWidget(self._coco_check)

        coco_sub = QWidget()
        coco_sub_layout = QVBoxLayout(coco_sub)
        coco_sub_layout.setContentsMargins(24, 0, 0, 0)
        coco_sub_layout.setSpacing(2)
        coco_label = QLabel("    ├─ 生成 COCO 1.0 标准 JSON（images + annotations + categories）")
        coco_label.setStyleSheet("color: #888; font-size: 11px;")
        coco_sub_layout.addWidget(coco_label)
        self._coco_check.toggled.connect(coco_sub.setEnabled)
        coco_sub.setEnabled(False)
        format_layout.addWidget(coco_sub)

        # ── Caption ───────────────────────────────────
        self._caption_check = QCheckBox("图文描述语料 — captions.json（Image Captioning 训练数据）")
        self._caption_check.setStyleSheet("font-weight: bold;")
        self._caption_check.toggled.connect(self._update_estimate)
        format_layout.addWidget(self._caption_check)

        layout.addWidget(format_group)

        # ═══════════════════════════════════════════════
        #  2. 图片导出选项
        # ═══════════════════════════════════════════════
        image_group = QGroupBox("图片处理")
        image_layout = QVBoxLayout(image_group)
        image_layout.setSpacing(4)

        self._image_none_radio = QRadioButton("不导出图片（仅导出标注文件）")
        self._image_none_radio.setChecked(True)
        image_layout.addWidget(self._image_none_radio)

        self._image_copy_radio = QRadioButton("复制图片到导出目录（images/ 子目录）")
        image_layout.addWidget(self._image_copy_radio)

        layout.addWidget(image_group)

        # ═══════════════════════════════════════════════
        #  3. 数据集划分
        # ═══════════════════════════════════════════════
        split_group = QGroupBox("数据集划分")
        split_layout = QVBoxLayout(split_group)
        split_layout.setSpacing(4)

        self._split_check = QCheckBox("划分训练集 / 验证集")
        self._split_check.toggled.connect(self._on_split_toggled)
        split_layout.addWidget(self._split_check)

        split_slider_row = QHBoxLayout()
        split_slider_row.setContentsMargins(24, 0, 0, 0)
        split_slider_row.addWidget(QLabel("训练集比例:"))

        self._split_slider = QSlider(Qt.Orientation.Horizontal)
        self._split_slider.setRange(50, 95)
        self._split_slider.setValue(80)
        self._split_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self._split_slider.setTickInterval(5)
        self._split_slider.setEnabled(False)
        self._split_slider.valueChanged.connect(self._on_split_value_changed)
        split_slider_row.addWidget(self._split_slider)

        self._split_value_label = QLabel("80%")
        self._split_value_label.setStyleSheet("font-weight: bold; color: #0d7377;")
        self._split_value_label.setMinimumWidth(36)
        split_slider_row.addWidget(self._split_value_label)
        split_layout.addLayout(split_slider_row)

        layout.addWidget(split_group)

        # ═══════════════════════════════════════════════
        #  4. 输出目录
        # ═══════════════════════════════════════════════
        path_group = QGroupBox("输出目录")
        path_layout = QVBoxLayout(path_group)
        path_row = QHBoxLayout()
        self._path_input = QLineEdit()
        self._path_input.setReadOnly(True)
        self._path_input.setPlaceholderText("选择导出目标目录...")
        path_row.addWidget(self._path_input)
        browse_btn = QPushButton("浏览...")
        browse_btn.clicked.connect(self._on_browse)
        path_row.addWidget(browse_btn)
        path_layout.addLayout(path_row)
        layout.addWidget(path_group)

        # ═══════════════════════════════════════════════
        #  5. 文件名模板 (V1.4)
        # ═══════════════════════════════════════════════
        template_group = QGroupBox("文件名模板")
        template_layout = QVBoxLayout(template_group)
        self._template_input = QLineEdit()
        self._template_input.setPlaceholderText("{name} (默认使用原文件名)")
        self._template_input.setToolTip("可用变量: {name} {index} {label} {width} {height}")
        template_layout.addWidget(self._template_input)
        template_hint = QLabel("可用变量: {name} {index} {label} {width} {height}")
        template_hint.setStyleSheet("color: #888; font-size: 11px;")
        template_layout.addWidget(template_hint)
        layout.addWidget(template_group)

        # ═══════════════════════════════════════════════
        #  6. 预计生成预览
        # ═══════════════════════════════════════════════
        estimate_label = QLabel("预计生成：")
        estimate_label.setStyleSheet("font-weight: bold; margin-top: 4px;")
        layout.addWidget(estimate_label)

        self._estimate_text = QLabel()
        self._estimate_text.setStyleSheet(
            "color: #0d7377; font-size: 12px; padding: 6px 10px; "
            "background-color: #1e1e22; border-radius: 4px;"
        )
        self._estimate_text.setWordWrap(True)
        layout.addWidget(self._estimate_text)

        layout.addStretch()

        scroll.setWidget(content)
        main_layout.addWidget(scroll, stretch=1)

        # ═══════════════════════════════════════════════
        #  按钮
        # ═══════════════════════════════════════════════
        btn_row = QHBoxLayout()
        btn_row.addStretch()

        cancel_btn = QPushButton("取消")
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(cancel_btn)

        export_btn = QPushButton("开始导出")
        export_btn.setDefault(True)
        export_btn.setStyleSheet(
            "QPushButton { background-color: #0d7377; color: #fff; font-weight: bold; "
            "padding: 6px 24px; border-radius: 4px; }"
            "QPushButton:hover { background-color: #0e8a8f; }"
        )
        export_btn.clicked.connect(self.accept)
        btn_row.addWidget(export_btn)

        main_layout.addLayout(btn_row)

        # 初始预估
        self._update_estimate()

    # ── 回调 ──────────────────────────────────────────

    def _on_browse(self) -> None:
        """浏览导出目标目录."""
        dir_path = QFileDialog.getExistingDirectory(self, "选择导出目录")
        if dir_path:
            self._path_input.setText(dir_path)

    def _on_split_toggled(self, checked: bool) -> None:
        """训练/验证集划分开关."""
        self._split_slider.setEnabled(checked)
        self._update_estimate()

    def _on_split_value_changed(self, value: int) -> None:
        """划分比例滑块变更."""
        self._split_value_label.setText(f"{value}%")
        self._update_estimate()

    def _update_estimate(self) -> None:
        """实时更新预计生成文件统计（使用缓存的统计值，避免重复扫描）."""
        if self._project is None:
            self._estimate_text.setText("（打开项目后显示预估）")
            return

        total_images = self._total_images
        total_annotations = self._total_annotations

        parts = []
        file_count = 0

        # YOLO
        if self._yolo_check.isChecked():
            sub = []
            if self._yolo_detect_check.isChecked():
                sub.append("Detect")
            if self._yolo_seg_check.isChecked():
                sub.append("Seg")
            mode_str = "/".join(sub) if sub else "Detect"
            parts.append(f"• YOLO ({mode_str}): {total_images}× .txt + classes.txt")
            file_count += total_images + 1

        # VOC
        if self._voc_check.isChecked():
            parts.append(f"• VOC: {total_images}× .xml")
            file_count += total_images

        # COCO
        if self._coco_check.isChecked():
            parts.append(f"• COCO: 1× annotations.json ({total_annotations} 标注)")
            file_count += 1

        # Caption
        if self._caption_check.isChecked():
            parts.append(f"• Caption: 1× captions.json ({total_images} 条目)")
            file_count += 1

        # 图片
        if self._image_copy_radio.isChecked():
            parts.append(f"• 图片复制: {total_images} 张")
            file_count += total_images

        # 划分
        if self._split_check.isChecked():
            ratio = self._split_slider.value()
            parts.append(f"• 划分: train={ratio}% / val={100 - ratio}%")

        if not parts:
            self._estimate_text.setText("⚠ 未选择任何导出格式")
        else:
            parts.append(f"\n预计共生成 {file_count} 个文件")
            self._estimate_text.setText("\n".join(parts))

    # ── 公共接口 ──────────────────────────────────────

    def get_selected_formats(self) -> List[str]:
        """获取用户选择的导出格式列表.

        Returns:
            List[str]: 选中的格式名称列表.
        """
        formats = []
        if self._yolo_check.isChecked():
            formats.append("yolo")
        if self._voc_check.isChecked():
            formats.append("voc")
        if self._coco_check.isChecked():
            formats.append("coco")
        if self._caption_check.isChecked():
            formats.append("caption")
        return formats

    def get_yolo_sub_formats(self) -> dict:
        """获取 YOLO 子格式选项.

        Returns:
            dict: {"detect": bool, "seg": bool}.
        """
        return {
            "detect": self._yolo_detect_check.isChecked(),
            "seg": self._yolo_seg_check.isChecked(),
        }

    def get_copy_images(self) -> bool:
        """是否复制图片到导出目录.

        Returns:
            bool: True 表示复制图片.
        """
        return self._image_copy_radio.isChecked()

    def get_split_ratio(self) -> float:
        """获取训练集比例.

        Returns:
            float: 训练集比例 (0.0~1.0)；未启用划分返回 1.0（全部训练集）.
        """
        if not self._split_check.isChecked():
            return 1.0
        return self._split_slider.value() / 100.0

    def set_output_dir(self, path: str) -> None:
        """预设输出目录路径.

        Args:
            path: 建议的输出目录绝对路径.
        """
        self._path_input.setText(path)

    def get_output_dir(self) -> str:
        """获取用户选择的输出目录.

        Returns:
            str: 输出目录路径.
        """
        return self._path_input.text()

    def get_filename_template(self) -> str:
        """获取文件名模板.

        Returns:
            str: 文件名模板字符串，空字符串表示使用默认.
        """
        return self._template_input.text().strip()


# ═══════════════════════════════════════════════════════════
#  新标签添加
# ═══════════════════════════════════════════════════════════

class AddTagDialog(QDialog):
    """添加新标签弹窗.

    输入标签名称和选择颜色.
    """

    def __init__(self, parent=None, default_color: str = "#FF0000"):
        """初始化添加标签弹窗.

        Args:
            parent: 父级 QWidget.
            default_color: 默认颜色（十六进制）.
        """
        super().__init__(parent)
        self.setWindowTitle("添加新标签")
        self.setMinimumWidth(350)
        self.setModal(True)

        layout = QFormLayout(self)
        layout.setSpacing(10)

        self._name_input = QLineEdit()
        self._name_input.setPlaceholderText("例如：dog, cat, person")
        layout.addRow("标签名称：", self._name_input)

        self._color = default_color
        self._color_btn = QPushButton()
        self._color_btn.setFixedSize(40, 24)
        self._color_btn.setStyleSheet(f"background-color: {self._color}; border: 1px solid #555;")
        self._color_btn.clicked.connect(self._on_pick_color)

        color_row = QHBoxLayout()
        color_row.addWidget(self._color_btn)
        self._color_label = QLabel(self._color)
        color_row.addWidget(self._color_label)
        color_row.addStretch()
        layout.addRow("渲染颜色：", color_row)

        btn_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        btn_box.accepted.connect(self.accept)
        btn_box.rejected.connect(self.reject)
        layout.addRow(btn_box)

    def _on_pick_color(self) -> None:
        """弹出颜色选择器."""
        color_dialog = QColorDialog(self)
        # 使用原生对话框避免 Qt 自定义对话框在中文 Windows 上的编码问题
        color_dialog.setOption(QColorDialog.ColorDialogOption.DontUseNativeDialog, False)
        color_dialog.setWindowTitle("选择标签颜色")
        if color_dialog.exec() == QColorDialog.DialogCode.Accepted:
            self._color = color_dialog.currentColor().name()
            self._color_btn.setStyleSheet(
                f"background-color: {self._color}; border: 1px solid #555;"
            )
            self._color_label.setText(self._color)

    def tag_name(self) -> str:
        """获取输入的标签名称.

        Returns:
            str: 标签名.
        """
        return self._name_input.text().strip()

    def tag_color(self) -> str:
        """获取选择的颜色.

        Returns:
            str: 十六进制颜色码.
        """
        return self._color


# ═══════════════════════════════════════════════════════════
#  通用消息提示
# ═══════════════════════════════════════════════════════════

def show_info(title: str, message: str, parent=None) -> None:
    """显示信息提示框.

    Args:
        title: 弹窗标题.
        message: 信息内容.
        parent: 父级 QWidget.
    """
    QMessageBox.information(parent, title, message)


def show_warning(title: str, message: str, parent=None) -> None:
    """显示警告提示框.

    Args:
        title: 弹窗标题.
        message: 警告内容.
        parent: 父级 QWidget.
    """
    QMessageBox.warning(parent, title, message)


def show_error(title: str, message: str, parent=None) -> None:
    """显示错误提示框.

    第三章 FR-1/FR-2：若 project.json 损坏或格式不符，
    必须弹出 QMessageBox.critical.

    Args:
        title: 弹窗标题.
        message: 错误详情.
        parent: 父级 QWidget.
    """
    QMessageBox.critical(parent, title, message)


# ═══════════════════════════════════════════════════════════
#  标注导入配置对话框 (V1.3)
# ═══════════════════════════════════════════════════════════

class ImportAnnotationsDialog(QDialog):
    """标注导入配置对话框.

    选择源目录、标注格式和导入模式（追加/替换）.
    """

    def __init__(self, parent=None):
        """初始化标注导入弹窗.

        Args:
            parent: 父级 QWidget.
        """
        super().__init__(parent)
        self.setWindowTitle("导入标注数据")
        self.setMinimumWidth(480)
        self.setModal(True)

        layout = QVBoxLayout(self)
        layout.setSpacing(12)

        # ── 源目录选择 ──────────────────────────────
        layout.addWidget(QLabel("标注文件目录："))
        src_row = QHBoxLayout()
        self._src_input = QLineEdit()
        self._src_input.setReadOnly(True)
        self._src_input.setPlaceholderText("包含 labels/、Annotations/ 或 annotations.json 的目录")
        src_row.addWidget(self._src_input)
        browse_src_btn = QPushButton("浏览...")
        browse_src_btn.clicked.connect(self._on_browse_source)
        src_row.addWidget(browse_src_btn)
        layout.addLayout(src_row)

        # ── 格式选择 ────────────────────────────────
        format_group = QGroupBox("标注格式")
        format_layout = QVBoxLayout(format_group)

        self._format_combo = QComboBox()
        self._format_combo.addItem("自动检测", "auto")
        self._format_combo.addItem("YOLO (labels/*.txt)", "yolo")
        self._format_combo.addItem("Pascal VOC (Annotations/*.xml)", "voc")
        self._format_combo.addItem("COCO JSON (annotations.json)", "coco")
        format_layout.addWidget(self._format_combo)

        layout.addWidget(format_group)

        # ── 导入模式 ────────────────────────────────
        mode_group = QGroupBox("导入模式")
        mode_layout = QVBoxLayout(mode_group)

        self._append_radio = QRadioButton("追加到已有标注（保留现有标注框）")
        self._append_radio.setChecked(True)
        mode_layout.addWidget(self._append_radio)

        self._replace_radio = QRadioButton("替换已有标注（清除现有标注框）")
        mode_layout.addWidget(self._replace_radio)

        layout.addWidget(mode_group)

        # ── 说明 ────────────────────────────────────
        hint = QLabel(
            "说明：导入器会根据文件名匹配项目中的图片。\n"
            "YOLO 格式会从 labels/*.txt 反归一化坐标；\n"
            "VOC 格式会解析 Annotations/*.xml 的 <bndbox>；\n"
            "COCO 格式会解析 annotations.json 的 bbox 和 segmentation。"
        )
        hint.setStyleSheet("color: #888; font-size: 11px;")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        # ── 按钮 ────────────────────────────────────
        btn_row = QHBoxLayout()
        btn_row.addStretch()

        cancel_btn = QPushButton("取消")
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(cancel_btn)

        import_btn = QPushButton("导入")
        import_btn.setDefault(True)
        import_btn.clicked.connect(self.accept)
        btn_row.addWidget(import_btn)

        layout.addLayout(btn_row)

    def _on_browse_source(self) -> None:
        """浏览标注源目录."""
        dir_path = QFileDialog.getExistingDirectory(self, "选择标注文件所在目录")
        if dir_path:
            self._src_input.setText(dir_path)

    def source_dir(self) -> str:
        """获取选择的源目录."""
        return self._src_input.text().strip()

    def format_name(self) -> str:
        """获取选择的标注格式."""
        return self._format_combo.currentData()

    def import_mode(self) -> str:
        """获取导入模式."""
        return "replace" if self._replace_radio.isChecked() else "append"


def confirm_delete(title: str, message: str, parent=None) -> bool:
    """显示确认删除对话框.

    Args:
        title: 弹窗标题.
        message: 提示内容.
        parent: 父级 QWidget.

    Returns:
        bool: 用户点击"是"返回 True.
    """
    reply = QMessageBox.question(
        parent, title, message,
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        QMessageBox.StandardButton.No,
    )
    return reply == QMessageBox.StandardButton.Yes


# ═══════════════════════════════════════════════════════════
#  数据增强配置对话框 (V1.3)
# ═══════════════════════════════════════════════════════════

class AugmentationDialog(QDialog):
    """数据增强配置对话框.

    提供 HSV 抖动、CLAHE 对比度增强、高斯噪声三种增强操作的参数配置。
    用户可勾选启用各操作并调节参数，返回增强操作列表。
    """

    def __init__(self, parent=None, image_count: int = 0):
        """初始化数据增强对话框.

        Args:
            parent: 父级 QWidget.
            image_count: 当前项目中的图片数量（用于显示）.
        """
        super().__init__(parent)
        self.setWindowTitle("数据增强 — BoxInk")
        self.setMinimumWidth(450)
        self.setModal(True)

        layout = QVBoxLayout(self)
        layout.setSpacing(12)

        # 标题
        title = QLabel(f"对项目中的 {image_count} 张图片执行像素级数据增强")
        title.setStyleSheet("font-weight: bold; font-size: 13px;")
        layout.addWidget(title)

        # ── HSV 抖动 ────────────────────────────────
        self._hsv_check = QCheckBox("HSV 色彩抖动 — 模拟不同光照条件")
        self._hsv_check.setChecked(True)
        self._hsv_check.setStyleSheet("font-weight: bold;")
        layout.addWidget(self._hsv_check)

        hsv_params = QWidget()
        hsv_layout = QFormLayout(hsv_params)
        hsv_layout.setContentsMargins(24, 0, 0, 0)

        self._hue_slider = QSlider(Qt.Orientation.Horizontal)
        self._hue_slider.setRange(0, 30)
        self._hue_slider.setValue(10)
        self._hue_label = QLabel("10")
        self._hue_slider.valueChanged.connect(lambda v: self._hue_label.setText(str(v)))
        hue_row = QHBoxLayout()
        hue_row.addWidget(self._hue_slider)
        hue_row.addWidget(self._hue_label)
        hsv_layout.addRow("色相偏移 (±N):", hue_row)

        self._sat_slider = QSlider(Qt.Orientation.Horizontal)
        self._sat_slider.setRange(10, 30)
        self._sat_slider.setValue(20)
        self._sat_label = QLabel("1.2")
        self._sat_slider.valueChanged.connect(lambda v: self._sat_label.setText(f"{v/10:.1f}"))
        sat_row = QHBoxLayout()
        sat_row.addWidget(self._sat_slider)
        sat_row.addWidget(self._sat_label)
        hsv_layout.addRow("饱和度缩放:", sat_row)

        self._val_slider = QSlider(Qt.Orientation.Horizontal)
        self._val_slider.setRange(10, 30)
        self._val_slider.setValue(20)
        self._val_label = QLabel("1.2")
        self._val_slider.valueChanged.connect(lambda v: self._val_label.setText(f"{v/10:.1f}"))
        val_row = QHBoxLayout()
        val_row.addWidget(self._val_slider)
        val_row.addWidget(self._val_label)
        hsv_layout.addRow("明度缩放:", val_row)

        self._hsv_check.toggled.connect(hsv_params.setEnabled)
        layout.addWidget(hsv_params)

        # ── CLAHE ───────────────────────────────────
        self._clahe_check = QCheckBox("CLAHE 对比度增强 — 改善低对比度图像")
        self._clahe_check.setStyleSheet("font-weight: bold;")
        layout.addWidget(self._clahe_check)

        clahe_params = QWidget()
        clahe_params.setEnabled(False)
        clahe_layout = QFormLayout(clahe_params)
        clahe_layout.setContentsMargins(24, 0, 0, 0)

        self._clip_slider = QSlider(Qt.Orientation.Horizontal)
        self._clip_slider.setRange(10, 40)
        self._clip_slider.setValue(20)
        self._clip_label = QLabel("2.0")
        self._clip_slider.valueChanged.connect(lambda v: self._clip_label.setText(f"{v/10:.1f}"))
        clip_row = QHBoxLayout()
        clip_row.addWidget(self._clip_slider)
        clip_row.addWidget(self._clip_label)
        clahe_layout.addRow("对比度限制:", clip_row)

        self._grid_slider = QSlider(Qt.Orientation.Horizontal)
        self._grid_slider.setRange(4, 16)
        self._grid_slider.setValue(8)
        self._grid_label = QLabel("8")
        self._grid_slider.valueChanged.connect(lambda v: self._grid_label.setText(str(v)))
        grid_row = QHBoxLayout()
        grid_row.addWidget(self._grid_slider)
        grid_row.addWidget(self._grid_label)
        clahe_layout.addRow("网格大小:", grid_row)

        self._clahe_check.toggled.connect(clahe_params.setEnabled)
        layout.addWidget(clahe_params)

        # ── 高斯噪声 ────────────────────────────────
        self._noise_check = QCheckBox("高斯噪声注入 — 模拟传感器噪声")
        self._noise_check.setStyleSheet("font-weight: bold;")
        layout.addWidget(self._noise_check)

        noise_params = QWidget()
        noise_params.setEnabled(False)
        noise_layout = QFormLayout(noise_params)
        noise_layout.setContentsMargins(24, 0, 0, 0)

        self._sigma_slider = QSlider(Qt.Orientation.Horizontal)
        self._sigma_slider.setRange(5, 40)
        self._sigma_slider.setValue(15)
        self._sigma_label = QLabel("15")
        self._sigma_slider.valueChanged.connect(lambda v: self._sigma_label.setText(str(v)))
        sigma_row = QHBoxLayout()
        sigma_row.addWidget(self._sigma_slider)
        sigma_row.addWidget(self._sigma_label)
        noise_layout.addRow("噪声强度 (σ):", sigma_row)

        self._noise_check.toggled.connect(noise_params.setEnabled)
        layout.addWidget(noise_params)

        # ── 副本数量 ────────────────────────────────
        copies_row = QHBoxLayout()
        copies_row.addWidget(QLabel("每张图片生成副本数:"))
        self._copies_spin = QSpinBox()
        self._copies_spin.setRange(1, 10)
        self._copies_spin.setValue(1)
        copies_row.addWidget(self._copies_spin)
        copies_row.addStretch()
        layout.addLayout(copies_row)

        # ── 按钮 ────────────────────────────────────
        btn_row = QHBoxLayout()
        btn_row.addStretch()

        cancel_btn = QPushButton("取消")
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(cancel_btn)

        run_btn = QPushButton("开始增强")
        run_btn.setDefault(True)
        run_btn.setStyleSheet(
            "QPushButton { background-color: #0d7377; color: #fff; font-weight: bold; "
            "padding: 6px 24px; border-radius: 4px; }"
            "QPushButton:hover { background-color: #0e8a8f; }"
        )
        run_btn.clicked.connect(self.accept)
        btn_row.addWidget(run_btn)

        layout.addLayout(btn_row)

    def get_operations(self) -> list:
        """获取用户选择的增强操作列表.

        Returns:
            list: 操作字典列表.
        """
        ops = []
        if self._hsv_check.isChecked():
            ops.append({
                "type": "hsv",
                "hue_shift": self._hue_slider.value(),
                "sat_scale": self._sat_slider.value() / 10.0,
                "val_scale": self._val_slider.value() / 10.0,
            })
        if self._clahe_check.isChecked():
            ops.append({
                "type": "clahe",
                "clip_limit": self._clip_slider.value() / 10.0,
                "grid_size": self._grid_slider.value(),
            })
        if self._noise_check.isChecked():
            ops.append({
                "type": "noise",
                "sigma": self._sigma_slider.value(),
            })
        return ops

    def get_num_copies(self) -> int:
        """获取每张图片的增强副本数.

        Returns:
            int: 副本数.
        """
        return self._copies_spin.value()


# ═══════════════════════════════════════════════════════════
#  批量 YOLO 自动标注配置对话框 (V1.4)
# ═══════════════════════════════════════════════════════════

class BatchYoloDialog(QDialog):
    """批量 YOLO 自动标注配置对话框.

    配置 ONNX 模型路径、置信度阈值、IOU 阈值和类别名称文件。
    """

    def __init__(self, parent=None, image_count: int = 0):
        """初始化批量 YOLO 配置弹窗.

        Args:
            parent: 父级 QWidget.
            image_count: 当前项目中的图片数量.
        """
        super().__init__(parent)
        self.setWindowTitle("批量 YOLO 自动标注 — BoxInk")
        self.setMinimumWidth(480)
        self.setModal(True)

        layout = QVBoxLayout(self)
        layout.setSpacing(12)

        title = QLabel(f"对项目中的 {image_count} 张图片执行 YOLO 自动标注")
        title.setStyleSheet("font-weight: bold; font-size: 13px;")
        layout.addWidget(title)

        # ── 模型路径 ────────────────────────────────
        model_group = QGroupBox("模型配置")
        model_layout = QVBoxLayout(model_group)

        model_row = QHBoxLayout()
        self._model_input = QLineEdit()
        self._model_input.setPlaceholderText("选择 YOLO ONNX 模型文件...")
        model_row.addWidget(self._model_input)
        browse_btn = QPushButton("浏览...")
        browse_btn.clicked.connect(self._on_browse_model)
        model_row.addWidget(browse_btn)
        model_layout.addLayout(model_row)

        names_row = QHBoxLayout()
        self._names_input = QLineEdit()
        self._names_input.setPlaceholderText("选择类别名称文件 (可选, 每行一个类名)...")
        names_row.addWidget(self._names_input)
        browse_names_btn = QPushButton("浏览...")
        browse_names_btn.clicked.connect(self._on_browse_names)
        names_row.addWidget(browse_names_btn)
        model_layout.addLayout(names_row)

        layout.addWidget(model_group)

        # ── 推理参数 ────────────────────────────────
        params_group = QGroupBox("推理参数")
        params_layout = QFormLayout(params_group)

        self._conf_slider = QSlider(Qt.Orientation.Horizontal)
        self._conf_slider.setRange(5, 95)
        self._conf_slider.setValue(25)
        self._conf_label = QLabel("0.25")
        self._conf_slider.valueChanged.connect(lambda v: self._conf_label.setText(f"{v/100:.2f}"))
        conf_row = QHBoxLayout()
        conf_row.addWidget(self._conf_slider)
        conf_row.addWidget(self._conf_label)
        params_layout.addRow("置信度阈值:", conf_row)

        self._iou_slider = QSlider(Qt.Orientation.Horizontal)
        self._iou_slider.setRange(10, 90)
        self._iou_slider.setValue(45)
        self._iou_label = QLabel("0.45")
        self._iou_slider.valueChanged.connect(lambda v: self._iou_label.setText(f"{v/100:.2f}"))
        iou_row = QHBoxLayout()
        iou_row.addWidget(self._iou_slider)
        iou_row.addWidget(self._iou_label)
        params_layout.addRow("NMS IOU 阈值:", iou_row)

        layout.addWidget(params_group)

        # ── 说明 ────────────────────────────────────
        hint = QLabel(
            "说明：批量推理将对项目中所有图片执行 YOLO 检测，\n"
            "检测结果将追加到各图片的标注列表中（不覆盖已有标注）。\n"
            "新标签会自动注册到标签库。"
        )
        hint.setStyleSheet("color: #888; font-size: 11px;")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        # ── 按钮 ────────────────────────────────────
        btn_row = QHBoxLayout()
        btn_row.addStretch()

        cancel_btn = QPushButton("取消")
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(cancel_btn)

        run_btn = QPushButton("开始批量标注")
        run_btn.setDefault(True)
        run_btn.setStyleSheet(
            "QPushButton { background-color: #0d7377; color: #fff; font-weight: bold; "
            "padding: 6px 24px; border-radius: 4px; }"
            "QPushButton:hover { background-color: #0e8a8f; }"
        )
        run_btn.clicked.connect(self.accept)
        btn_row.addWidget(run_btn)

        layout.addLayout(btn_row)

    def _on_browse_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择 YOLO ONNX 模型", "", "ONNX (*.onnx)")
        if path:
            self._model_input.setText(path)

    def _on_browse_names(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择类别名称文件", "", "TXT (*.txt);;Names (*.names)")
        if path:
            self._names_input.setText(path)

    def get_model_path(self) -> str:
        return self._model_input.text().strip()

    def get_names_path(self) -> str:
        return self._names_input.text().strip()

    def get_conf_threshold(self) -> float:
        return self._conf_slider.value() / 100.0

    def get_iou_threshold(self) -> float:
        return self._iou_slider.value() / 100.0


# ═══════════════════════════════════════════════════════════
#  亮度/对比度调节对话框 (V1.4)
# ═══════════════════════════════════════════════════════════

class BrightnessContrastDialog(QDialog):
    """亮度/对比度调节对话框.

    提供亮度和对比度两个滑块，返回调整参数。
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("调节亮度/对比度 — BoxInk")
        self.setMinimumWidth(380)
        self.setModal(True)

        layout = QVBoxLayout(self)
        layout.setSpacing(12)

        layout.addWidget(QLabel("调节当前图片的亮度和对比度："))

        params_layout = QFormLayout()

        self._brightness_slider = QSlider(Qt.Orientation.Horizontal)
        self._brightness_slider.setRange(-100, 100)
        self._brightness_slider.setValue(0)
        self._brightness_label = QLabel("0")
        self._brightness_slider.valueChanged.connect(lambda v: self._brightness_label.setText(str(v)))
        brightness_row = QHBoxLayout()
        brightness_row.addWidget(self._brightness_slider)
        brightness_row.addWidget(self._brightness_label)
        params_layout.addRow("亮度 (-100~+100):", brightness_row)

        self._contrast_slider = QSlider(Qt.Orientation.Horizontal)
        self._contrast_slider.setRange(-100, 100)
        self._contrast_slider.setValue(0)
        self._contrast_label = QLabel("0")
        self._contrast_slider.valueChanged.connect(lambda v: self._contrast_label.setText(str(v)))
        contrast_row = QHBoxLayout()
        contrast_row.addWidget(self._contrast_slider)
        contrast_row.addWidget(self._contrast_label)
        params_layout.addRow("对比度 (-100~+100):", contrast_row)

        layout.addLayout(params_layout)

        hint = QLabel("说明：此操作会修改原图文件，标注坐标不受影响。")
        hint.setStyleSheet("color: #888; font-size: 11px;")
        layout.addWidget(hint)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        cancel_btn = QPushButton("取消")
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(cancel_btn)
        ok_btn = QPushButton("应用")
        ok_btn.setDefault(True)
        ok_btn.clicked.connect(self.accept)
        btn_row.addWidget(ok_btn)
        layout.addLayout(btn_row)

    def get_brightness(self) -> int:
        return self._brightness_slider.value()

    def get_contrast(self) -> int:
        return self._contrast_slider.value()


# ═══════════════════════════════════════════════════════════
#  统计导出对话框 (V1.4)
# ═══════════════════════════════════════════════════════════

class StatisticsExportDialog(QDialog):
    """统计导出配置对话框.

    选择导出格式（CSV/JSON）和输出路径。
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("导出统计信息 — BoxInk")
        self.setMinimumWidth(400)
        self.setModal(True)

        layout = QVBoxLayout(self)
        layout.setSpacing(12)

        layout.addWidget(QLabel("导出项目统计信息："))

        # 格式选择
        format_group = QGroupBox("导出格式")
        format_layout = QVBoxLayout(format_group)
        self._csv_radio = QRadioButton("CSV 格式（可用 Excel 打开）")
        self._csv_radio.setChecked(True)
        format_layout.addWidget(self._csv_radio)
        self._json_radio = QRadioButton("JSON 格式（结构化数据）")
        format_layout.addWidget(self._json_radio)
        layout.addWidget(format_group)

        # 输出路径
        path_row = QHBoxLayout()
        self._path_input = QLineEdit()
        self._path_input.setReadOnly(True)
        self._path_input.setPlaceholderText("选择保存位置...")
        path_row.addWidget(self._path_input)
        browse_btn = QPushButton("浏览...")
        browse_btn.clicked.connect(self._on_browse)
        path_row.addWidget(browse_btn)
        layout.addLayout(path_row)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        cancel_btn = QPushButton("取消")
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(cancel_btn)
        export_btn = QPushButton("导出")
        export_btn.setDefault(True)
        export_btn.clicked.connect(self.accept)
        btn_row.addWidget(export_btn)
        layout.addLayout(btn_row)

    def _on_browse(self) -> None:
        fmt = "CSV (*.csv)" if self._csv_radio.isChecked() else "JSON (*.json)"
        path, _ = QFileDialog.getSaveFileName(self, "保存统计文件", "", fmt)
        if path:
            self._path_input.setText(path)

    def get_output_path(self) -> str:
        return self._path_input.text().strip()

    def get_format(self) -> str:
        return "csv" if self._csv_radio.isChecked() else "json"


# ═══════════════════════════════════════════════════════════
#  模型训练配置对话框 (V1.4)
# ═══════════════════════════════════════════════════════════

class TrainingDialog(QDialog):
    """模型训练配置对话框.

    配置训练参数：预训练模型、训练轮数、批次大小、学习率等。
    """

    def __init__(self, parent=None, image_count: int = 0):
        """初始化训练配置弹窗.

        Args:
            parent: 父级 QWidget.
            image_count: 当前项目中的图片数量.
        """
        super().__init__(parent)
        self.setWindowTitle("模型训练 — BoxInk")
        self.setMinimumWidth(500)
        self.setModal(True)

        layout = QVBoxLayout(self)
        layout.setSpacing(12)

        title = QLabel(f"在 {image_count} 张图片上微调 YOLO 模型")
        title.setStyleSheet("font-weight: bold; font-size: 13px;")
        layout.addWidget(title)

        # ── 模型选择 ────────────────────────────────
        model_group = QGroupBox("预训练模型")
        model_layout = QVBoxLayout(model_group)

        model_row = QHBoxLayout()
        self._model_input = QLineEdit()
        self._model_input.setPlaceholderText("选择 YOLO 预训练模型 (.pt 文件)...")
        model_row.addWidget(self._model_input)
        browse_btn = QPushButton("浏览...")
        browse_btn.clicked.connect(self._on_browse_model)
        model_row.addWidget(browse_btn)
        model_layout.addLayout(model_row)

        # 预设模型
        preset_label = QLabel("或选择预设模型:")
        preset_label.setStyleSheet("color: #888; font-size: 11px;")
        model_layout.addWidget(preset_label)

        preset_row = QHBoxLayout()
        for model in ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt"]:
            btn = QPushButton(model)
            btn.clicked.connect(lambda checked=False, m=model: self._model_input.setText(m))
            preset_row.addWidget(btn)
        preset_row.addStretch()
        model_layout.addLayout(preset_row)

        layout.addWidget(model_group)

        # ── 训练参数 ────────────────────────────────
        params_group = QGroupBox("训练参数")
        params_layout = QFormLayout(params_group)

        self._epochs_spin = QSpinBox()
        self._epochs_spin.setRange(1, 1000)
        self._epochs_spin.setValue(50)
        params_layout.addRow("训练轮数:", self._epochs_spin)

        self._batch_spin = QSpinBox()
        self._batch_spin.setRange(1, 64)
        self._batch_spin.setValue(16)
        params_layout.addRow("批次大小:", self._batch_spin)

        self._lr_input = QLineEdit("0.01")
        params_layout.addRow("学习率:", self._lr_input)

        self._img_size_spin = QSpinBox()
        self._img_size_spin.setRange(320, 1280)
        self._img_size_spin.setValue(640)
        self._img_size_spin.setSingleStep(32)
        params_layout.addRow("图像尺寸:", self._img_size_spin)

        self._device_combo = QComboBox()
        self._device_combo.addItems(["cpu", "0", "0,1"])
        params_layout.addRow("训练设备:", self._device_combo)

        self._freeze_spin = QSpinBox()
        self._freeze_spin.setRange(0, 50)
        self._freeze_spin.setValue(10)
        self._freeze_spin.setToolTip("冻结前 N 层，仅训练后面的层（微调时推荐 10-20）")
        params_layout.addRow("冻结层数:", self._freeze_spin)

        layout.addWidget(params_group)

        # ── 说明 ────────────────────────────────────
        hint = QLabel(
            "说明：训练将在后台进行，完成后自动导出 ONNX 模型。\n"
            "首次训练需要安装 ultralytics 和 torch 库。"
        )
        hint.setStyleSheet("color: #888; font-size: 11px;")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        # ── 按钮 ────────────────────────────────────
        btn_row = QHBoxLayout()
        btn_row.addStretch()

        cancel_btn = QPushButton("取消")
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(cancel_btn)

        train_btn = QPushButton("开始训练")
        train_btn.setDefault(True)
        train_btn.setStyleSheet(
            "QPushButton { background-color: #0d7377; color: #fff; font-weight: bold; "
            "padding: 6px 24px; border-radius: 4px; }"
            "QPushButton:hover { background-color: #0e8a8f; }"
        )
        train_btn.clicked.connect(self.accept)
        btn_row.addWidget(train_btn)

        layout.addLayout(btn_row)

    def _on_browse_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择 YOLO 模型", "", "PyTorch (*.pt);;All (*)"
        )
        if path:
            self._model_input.setText(path)

    def get_model_path(self) -> str:
        return self._model_input.text().strip()

    def get_epochs(self) -> int:
        return self._epochs_spin.value()

    def get_batch_size(self) -> int:
        return self._batch_spin.value()

    def get_learning_rate(self) -> float:
        try:
            return float(self._lr_input.text())
        except ValueError:
            return 0.01

    def get_image_size(self) -> int:
        return self._img_size_spin.value()

    def get_device(self) -> str:
        return self._device_combo.currentText()

    def get_freeze_layers(self) -> int:
        return self._freeze_spin.value()
