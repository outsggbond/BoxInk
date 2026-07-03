"""AnnotationCanvas —— QGraphicsView 交互式矢量标注画布.

本模块是 BoxInk 所有可视标注交互的唯一载体：

=== AnnotationCanvas (QGraphicsView) ===
主画布类，管理 QGraphicsScene 上的所有图形项。提供以下功能：
- 图片显示：QGraphicsPixmapItem 作为底层图层 (Z=-1)
- 矩形标注框绘制：鼠标拖拽绘制 DashLine 临时框，释放后发射 box_drawn 信号
- 标注框管理：refresh_annotations() 全量重绘，支持矩形框和已确认多边形
- 选中交互：单击框体/多边形切换选中，高亮为黄色虚线 (框) 或加粗虚线 (多边形)
- 视口控制：滚轮缩放（以光标为中心）、中键拖拽平移
- Delete 键删除选中标注框，发射 box_deleted 信号

公共信号（与主窗口信号槽解耦）：
- box_drawn(x1, y1, x2, y2): 矩形框绘制完成，坐标已做边界钳制
- box_selected(index): 标注框被选中
- box_moved(index, x1, y1, x2, y2): 框体移动/缩放完成
- box_deleted(index): Delete 键删除请求
- selection_cleared(): 取消所有选中

=== EditableRectItem (QObject + QGraphicsRectItem) ===
可交互标注矩形框图形项，多重继承以支持 Qt 信号机制。包含：
- 8 个边界控制点 (handles): HandleIndex 枚举定义四角 + 四边中点布局
- 拖拽交互: 拖拽控制点进行单边/单角缩放，拖拽内部进行整体移动
- 光标联动: 根据悬停命中的控制点动态切换光标
- 信号: geometry_changed(old_rect, new_rect) —— 缩放或移动释放时发射
- 标签渲染: paint() 方法始终在框体上方绘制彩色背景标签条 + 白色文字
- 选中态: 选中时黄色虚线边框 + 8 个白色实心方块控制点

=== 标签 Chip 渲染 ===
- _create_label_chip(centroid, text): 在半透明深色药丸形背景上绘制白色文字
- _compute_polygon_interior_point(pts): 计算多边形内部可靠标注点

=== PolygonAnnotationEntry (dataclass) ===
已确认多边形标注的图形项容器，统一管理 path_item + label_chip + color 的生命周期。

=== 键盘交互 ===
- Delete/Backspace: 删除选中标注框
"""



from dataclasses import dataclass
from enum import IntEnum
from typing import Optional, List, Tuple

from PySide6.QtWidgets import (
    QGraphicsView, QGraphicsScene, QGraphicsPixmapItem,
    QGraphicsRectItem, QGraphicsItem, QGraphicsPathItem,
    QGraphicsEllipseItem, QGraphicsSimpleTextItem,
)
from PySide6.QtCore import (
    Qt, Signal, QPointF, QRectF, QRect, QPoint, QObject, QTimer,
)
from PySide6.QtGui import (
    QPixmap, QPen, QColor, QBrush, QPainter,
    QWheelEvent, QMouseEvent, QKeyEvent, QCursor,
    QFont, QFontDatabase, QPainterPath,
)
from PySide6.QtWidgets import QGraphicsDropShadowEffect
try:
    from shiboken6 import isValid
except ImportError:  # pragma: no cover
    def isValid(obj):
        return obj is not None
from utils.constants import HANDLE_SIZE, HANDLE_HALF


# ═══════════════════════════════════════════════════════════
#  控制点索引枚举
# ═══════════════════════════════════════════════════════════

class HandleIndex(IntEnum):
    """8 个控制点的索引常量.

    布局:
        (0)-------(1)-------(2)
         |                   |
        (7)     [内部]      (3)
         |                   |
        (6)-------(5)-------(4)
    """
    TOP_LEFT = 0
    TOP_CENTER = 1
    TOP_RIGHT = 2
    RIGHT_CENTER = 3
    BOTTOM_RIGHT = 4
    BOTTOM_CENTER = 5
    BOTTOM_LEFT = 6
    LEFT_CENTER = 7


# 控制点尺寸（视口物理像素）
# 使用 utils.constants.HANDLE_SIZE
# 使用 utils.constants.HANDLE_HALF


# ═══════════════════════════════════════════════════════════
#  PolygonAnnotationEntry —— 多边形标注图形项容器
# ═══════════════════════════════════════════════════════════

@dataclass
class PolygonAnnotationEntry:
    """多边形标注在画布上的图形项集合.

    替代裸元组 (path_item, chip, color)，提供命名访问。
    """
    path_item: QGraphicsPathItem
    label_chip: Optional[QGraphicsRectItem]
    color: QColor


# ═══════════════════════════════════════════════════════════
#  字体辅助
# ═══════════════════════════════════════════════════════════

def _create_cjk_font(point_size: int = 10, bold: bool = False) -> QFont:
    """创建一个支持中文渲染的字体.

    在 Windows 上按优先级尝试 Microsoft YaHei / SimHei / SimSun，
    若都不存在则回退到系统默认字体.

    Args:
        point_size: 磅值大小.
        bold: 是否加粗.

    Returns:
        QFont: 可用于中文文本渲染的字体.
    """
    # 按优先级尝试中文字体
    candidates = ["Microsoft YaHei", "SimHei", "SimSun", "Microsoft JhengHei"]
    db = QFontDatabase()
    available = set(db.families())

    family = None
    for name in candidates:
        if name in available:
            family = name
            break

    if family:
        font = QFont(family, point_size)
    else:
        font = QFont()
        font.setPointSize(max(1, point_size))

    font.setBold(bold)
    return font


# ═══════════════════════════════════════════════════════════
#  EditableRectItem —— 可编辑的矢量标注框图形项
# ═══════════════════════════════════════════════════════════

class EditableRectItem(QObject, QGraphicsRectItem):
    """自定义可交互标注框.

    多重继承 QObject + QGraphicsRectItem 以支持 Qt 信号机制.
    实现 8 个边界控制点的渲染和拖拽交互.
    支持整体移动和单边/单角缩放.

    Signals:
        geometry_changed: 框体位置/尺寸变化 (old_rect, new_rect).
        item_selected: 框体被选中.
        delete_requested: 请求删除此框.
    """

    geometry_changed = Signal(QRectF, QRectF)

    def __init__(self, rect: QRectF, label: str = "", color: QColor = QColor(0, 255, 0), parent=None):
        """初始化可编辑标注框.

        Args:
            rect: 矩形区域（场景坐标）.
            label: 标签名称.
            color: 渲染颜色.
            parent: 父级 QGraphicsItem.
        """
        QGraphicsRectItem.__init__(self, rect, parent)
        QObject.__init__(self)
        self._label = label
        self._color = color
        self._selected = False
        self._dragging = False
        self._resizing = False
        self._active_handle: int = -1
        self._drag_start_pos: QPointF = QPointF()
        self._drag_start_rect: QRectF = QRectF()

        # 外观配置
        self.setAcceptHoverEvents(True)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable, True)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges, True)
        self.setZValue(1)

        # V1.4 圆角
        self._rounded: bool = False
        self._corner_radius: int = 6

        # V1.4 标签位置
        self._label_pos: str = "top"

        # V1.4 标签显示增强
        self._label_font_size: int = 10
        self._label_bg_alpha: int = 220
        self._label_text_color: str = "white"
        self._label_visible: bool = True

        # 填充色：半透明
        fill_color = QColor(color)
        fill_color.setAlpha(40)
        self.setBrush(QBrush(fill_color))

        # 边框：实线，Alpha 220，线宽 2px
        edge_color = QColor(color)
        edge_color.setAlpha(220)
        self._normal_pen = QPen(edge_color, 2)
        self._selected_pen = QPen(QColor(255, 255, 0), 3, Qt.PenStyle.DashLine)
        self.setPen(self._normal_pen)

    # ── 属性 ──────────────────────────────────────────

    @property
    def label(self) -> str:
        return self._label

    @label.setter
    def label(self, value: str) -> None:
        self._label = value
        self.update()

    @property
    def annotation_color(self) -> QColor:
        return self._color

    @annotation_color.setter
    def annotation_color(self, value: QColor) -> None:
        self._color = value
        fill_color = QColor(value)
        fill_color.setAlpha(40)
        self.setBrush(QBrush(fill_color))
        edge_color = QColor(value)
        edge_color.setAlpha(220)
        self._normal_pen = QPen(edge_color, 2)
        if not self._selected:
            self.setPen(self._normal_pen)
        self.update()

    def set_selected(self, selected: bool) -> None:
        """设置选中状态并刷新外观."""
        self._selected = selected
        if selected:
            self.setPen(self._selected_pen)
        else:
            self.setPen(self._normal_pen)
        self.update()

    def set_rounded(self, enabled: bool, radius: int = 6) -> None:
        """设置圆角."""
        self._rounded = enabled
        self._corner_radius = radius
        self.update()

    def set_label_position(self, position: str) -> None:
        """设置标签位置."""
        self._label_pos = position
        self.update()

    # ── 控制点位置计算 ─────────────────────────────────

    def get_handle_rect(self, handle_index: int) -> QRectF:
        """获取指定控制点在场景坐标中的矩形区域.

        Args:
            handle_index: 控制点索引 (HandleIndex).

        Returns:
            QRectF: 控制点的场景坐标矩形.
        """
        r = self.rect()
        # 将控制点尺寸从视口映射到场景
        view = self.scene().views()[0] if self.scene() and len(self.scene().views()) > 0 else None
        if view:
            # 取视口 8x8 像素的矩形映射到场景坐标
            view_rect = QRect(0, 0, HANDLE_SIZE, HANDLE_SIZE)
            scene_rect = view.mapToScene(view_rect).boundingRect()
            hs_w = scene_rect.width() / 2
            hs_h = scene_rect.height() / 2
        else:
            hs_w = HANDLE_HALF
            hs_h = HANDLE_HALF

        positions = {
            HandleIndex.TOP_LEFT: r.topLeft(),
            HandleIndex.TOP_CENTER: QPointF(r.center().x(), r.top()),
            HandleIndex.TOP_RIGHT: r.topRight(),
            HandleIndex.RIGHT_CENTER: QPointF(r.right(), r.center().y()),
            HandleIndex.BOTTOM_RIGHT: r.bottomRight(),
            HandleIndex.BOTTOM_CENTER: QPointF(r.center().x(), r.bottom()),
            HandleIndex.BOTTOM_LEFT: r.bottomLeft(),
            HandleIndex.LEFT_CENTER: QPointF(r.left(), r.center().y()),
        }

        pos = positions.get(handle_index, r.topLeft())
        return QRectF(pos.x() - hs_w, pos.y() - hs_h, hs_w * 2, hs_h * 2)

    def get_handle_at(self, scene_pos: QPointF) -> int:
        """检测场景坐标点命中了哪个控制点.

        Args:
            scene_pos: 场景坐标点.

        Returns:
            int: 命中的控制点索引；未命中返回 -1.
        """
        for i in range(8):
            hr = self.get_handle_rect(i)
            if hr.contains(scene_pos):
                return i
        return -1

    # ── 光标映射 ──────────────────────────────────────

    @staticmethod
    def cursor_for_handle(handle_index: int) -> QCursor:
        """返回指定控制点对应的光标形态.

        第三章 FR-6/FR-13/FR-14 中的光标联动规范:
        - 左上/右下 → SizeBDiagCursor
        - 左下/右上 → SizeFDiagCursor
        - 左右中心 → SizeHorCursor
        - 上下中心 → SizeVerCursor
        - 内部 → SizeAllCursor

        Args:
            handle_index: HandleIndex 值.

        Returns:
            QCursor: 对应的光标对象.
        """
        cursors = {
            HandleIndex.TOP_LEFT: Qt.CursorShape.SizeBDiagCursor,
            HandleIndex.BOTTOM_RIGHT: Qt.CursorShape.SizeBDiagCursor,
            HandleIndex.TOP_RIGHT: Qt.CursorShape.SizeFDiagCursor,
            HandleIndex.BOTTOM_LEFT: Qt.CursorShape.SizeFDiagCursor,
            HandleIndex.LEFT_CENTER: Qt.CursorShape.SizeHorCursor,
            HandleIndex.RIGHT_CENTER: Qt.CursorShape.SizeHorCursor,
            HandleIndex.TOP_CENTER: Qt.CursorShape.SizeVerCursor,
            HandleIndex.BOTTOM_CENTER: Qt.CursorShape.SizeVerCursor,
        }
        return QCursor(cursors.get(handle_index, Qt.CursorShape.ArrowCursor))

    # ── 碰撞检测 ──────────────────────────────────────

    def contains_point(self, scene_pos: QPointF) -> bool:
        """判断场景坐标是否在框体内部.

        Args:
            scene_pos: 场景坐标.

        Returns:
            bool: 在内部返回 True.
        """
        return self.rect().contains(scene_pos)

    # ── 鼠标事件 ──────────────────────────────────────

    def hoverMoveEvent(self, event) -> None:
        """鼠标悬停时动态切换光标形态."""
        if not self._selected:
            super().hoverMoveEvent(event)
            return

        pos = event.pos()
        handle = self.get_handle_at(pos)

        if handle >= 0:
            self.setCursor(self.cursor_for_handle(handle))
        elif self.contains_point(pos):
            self.setCursor(QCursor(Qt.CursorShape.SizeAllCursor))
        else:
            self.setCursor(QCursor(Qt.CursorShape.ArrowCursor))

        super().hoverMoveEvent(event)

    def mousePressEvent(self, event) -> None:
        """鼠标按下：开始拖拽或缩放."""
        if event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return

        pos = event.pos()

        if self._selected:
            handle = self.get_handle_at(pos)
            if handle >= 0:
                # 开始缩放
                self._resizing = True
                self._active_handle = handle
                self._drag_start_pos = pos
                self._drag_start_rect = self.rect()
                event.accept()
                return

        if self.contains_point(pos):
            # 开始整体拖拽
            self._dragging = True
            self._drag_start_pos = pos
            self._drag_start_rect = self.rect()
            event.accept()
            return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        """鼠标移动：拖拽框体或缩放边缘."""
        if self._dragging:
            delta = event.pos() - self._drag_start_pos
            new_rect = self._drag_start_rect.translated(delta)
            self.setRect(new_rect)
            event.accept()
            return

        if self._resizing and self._active_handle >= 0:
            new_rect = self._compute_resize_rect(event.pos())
            if new_rect:
                self.setRect(new_rect.normalized())
            event.accept()
            return

        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        """鼠标释放：完成拖拽或缩放，发射信号."""
        if event.button() != Qt.MouseButton.LeftButton:
            super().mouseReleaseEvent(event)
            return

        if self._dragging or self._resizing:
            old_rect = self._drag_start_rect
            new_rect = self.rect().normalized()

            # 确保最小尺寸
            if new_rect.width() < 5:
                new_rect.setWidth(5)
            if new_rect.height() < 5:
                new_rect.setHeight(5)

            self.setRect(new_rect)

            if old_rect != new_rect:
                self.geometry_changed.emit(old_rect, new_rect)

        self._dragging = False
        self._resizing = False
        self._active_handle = -1
        super().mouseReleaseEvent(event)

    def _compute_resize_rect(self, current_pos: QPointF) -> QRectF:
        """根据当前鼠标位置和活动控制点计算新的矩形.

        Args:
            current_pos: 当前鼠标位置（场景坐标）.

        Returns:
            QRectF: 新的矩形区域.
        """
        r = QRectF(self._drag_start_rect)
        h = self._active_handle

        # 左上角 (0)
        if h == HandleIndex.TOP_LEFT:
            r.setTopLeft(current_pos)
        # 上中 (1)
        elif h == HandleIndex.TOP_CENTER:
            r.setTop(current_pos.y())
        # 右上 (2)
        elif h == HandleIndex.TOP_RIGHT:
            r.setTopRight(current_pos)
        # 右中 (3)
        elif h == HandleIndex.RIGHT_CENTER:
            r.setRight(current_pos.x())
        # 右下 (4)
        elif h == HandleIndex.BOTTOM_RIGHT:
            r.setBottomRight(current_pos)
        # 下中 (5)
        elif h == HandleIndex.BOTTOM_CENTER:
            r.setBottom(current_pos.y())
        # 左下 (6)
        elif h == HandleIndex.BOTTOM_LEFT:
            r.setBottomLeft(current_pos)
        # 左中 (7)
        elif h == HandleIndex.LEFT_CENTER:
            r.setLeft(current_pos.x())

        return r

    # ── 绘制 ──────────────────────────────────────────

    def paint(self, painter: QPainter, option, widget=None) -> None:
        """绘制框体、标签和控制点.

        标签始终可见；8 个控制点仅在选中状态下绘制.
        """
        # V1.4 圆角绘制
        if self._rounded:
            r = self.rect()
            painter.setPen(self._selected_pen if self._selected else self._normal_pen)
            fill_color = QColor(self._color)
            fill_color.setAlpha(40)
            painter.setBrush(QBrush(fill_color))
            painter.drawRoundedRect(r, self._corner_radius, self._corner_radius)
        else:
            # 绘制矩形本体（半透明填充 + 实色边框）
            super().paint(painter, option, widget)

        r = self.rect()

        # ── 标签背景条和文本 ────────────────────────
        if self._label and self._label_visible:
            font = _create_cjk_font(self._label_font_size, bold=True)
            painter.setFont(font)
            fm = painter.fontMetrics()
            text = f" {self._label} "

            # V1.4 自动换行：标签文字超过框宽时截断
            max_width = r.width() - 4
            if fm.horizontalAdvance(text) > max_width and max_width > 20:
                # 截断文字
                truncated = ""
                for ch in text:
                    if fm.horizontalAdvance(truncated + ch) > max_width:
                        break
                    truncated += ch
                text = truncated + "…"

            text_width = fm.horizontalAdvance(text)
            text_height = fm.height()

            # V1.4 根据标签位置计算位置
            if self._label_pos == "bottom":
                label_y = r.bottom() + 2
                if label_y + text_height > 9999:
                    label_y = r.bottom() - text_height - 2
            elif self._label_pos == "left":
                label_x = r.left() - text_width - 4
                label_y = r.top()
                if label_x < 0:
                    label_x = r.left() + 2
                label_rect = QRectF(label_x, label_y, text_width + 4, text_height + 2)
            elif self._label_pos == "right":
                label_x = r.right() + 2
                label_y = r.top()
                label_rect = QRectF(label_x, label_y, text_width + 4, text_height + 2)
            else:  # top (default)
                label_y = r.top() - text_height - 2
                if label_y < 0:
                    label_y = r.top() + 2
                label_rect = QRectF(r.left(), label_y, text_width + 4, text_height + 2)

            if self._label_pos in ("top", "bottom"):
                label_rect = QRectF(r.left(), label_y, text_width + 4, text_height + 2)

            # V1.4 标签背景透明度
            bg_color = QColor(self._color)
            bg_color.setAlpha(self._label_bg_alpha)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(bg_color))
            painter.drawRect(label_rect)

            # V1.4 标签文字颜色
            if self._label_text_color == "black":
                text_color = QColor(0, 0, 0)
            elif self._label_text_color == "auto":
                # 根据背景色自动选择文字颜色
                brightness = (bg_color.red() * 299 + bg_color.green() * 587 + bg_color.blue() * 114) / 1000
                text_color = QColor(0, 0, 0) if brightness > 128 else QColor(255, 255, 255)
            else:
                text_color = QColor(255, 255, 255)
            painter.setPen(QPen(text_color))
            painter.drawText(label_rect, Qt.AlignmentFlag.AlignCenter, text)

        # ── 控制点方块（仅选中时绘制）──────────────────
        if self._selected:
            painter.setPen(QPen(QColor(255, 255, 0), 1))
            painter.setBrush(QBrush(QColor(255, 255, 255)))

            for i in range(8):
                hr = self.get_handle_rect(i)
                painter.drawRect(hr)


# ═══════════════════════════════════════════════════════════
#  AnnotationCanvas —— 主画布
# ═══════════════════════════════════════════════════════════

class AnnotationCanvas(QGraphicsView):
    """继承 QGraphicsView，实现交互式矢量标注画布.

    功能：
    - 图片显示（QGraphicsPixmapItem 作为底层）
    - 鼠标拖拽绘制矩形标注框
    - EditableRectItem 的选中、移动、缩放
    - 滚轮缩放（以鼠标光标为中心）
    - 中键拖拽平移
    - 通过 Qt Signal 与逻辑层完全解耦

    Signals:
        box_drawn: 框体绘制完成 (x1, y1, x2, y2) —— 绝对像素坐标.
        box_selected: 选中某个标注框 (index).
        box_moved: 框体移动/缩放完成 (index, x1, y1, x2, y2).
        box_deleted: 请求删除框体 (index).
        selection_cleared: 取消所有选中.
    """

    box_drawn = Signal(int, int, int, int)
    box_selected = Signal(int)
    box_moved = Signal(int, int, int, int, int)
    box_deleted = Signal(int)
    selection_cleared = Signal()
    brush_strokes_completed = Signal(list)  # List[List[Tuple[int,int]]]
    annotation_context_menu = Signal(int, object)  # index, QPoint
    color_picked = Signal(int, int, int, str)  # r, g, b, hex
    multi_selection_changed = Signal(list)  # selected indices
    ellipse_drawn = Signal(float, float, float, float)  # cx, cy, rx, ry
    arrow_drawn = Signal(int, int, int, int)  # x1, y1, x2, y2
    text_placed = Signal(int, int, str)  # x, y, text
    line_drawn = Signal(int, int, int, int)  # x1, y1, x2, y2
    point_placed = Signal(int, int)  # x, y

    def __init__(self, parent=None):
        """初始化画布."""
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)

        # 图层
        self._pixmap_item: Optional[QGraphicsPixmapItem] = None
        self._image_size: Tuple[int, int] = (0, 0)

        # 已确认的标注框图形项
        self._annotation_items: List[EditableRectItem] = []

        # 当前选中的标注框索引
        self._selected_index: int = -1
        # V1.4 多选
        self._selected_indices: set = set()

        # 临时绘制状态（新框拖拽中）
        self._drawing: bool = False
        self._draw_start: QPointF = QPointF()
        self._draw_rect: Optional[QGraphicsRectItem] = None

        # 视口配置
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.NoAnchor)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.NoAnchor)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        # 中键拖拽
        self._panning: bool = False
        self._pan_start: QPoint = QPoint()

        # 画笔模式（GrabCut 涂抹）
        self._brush_mode: bool = False
        self._brush_strokes: List[List[Tuple[int, int]]] = []
        self._current_stroke: List[Tuple[int, int]] = []
        self._brush_drawing: bool = False
        self._brush_items: List = []  # 画笔笔迹图形项（用于清除）

        # GrabCut 待确认多边形
        self._pending_polygon: Optional[List[Tuple[int, int]]] = None
        self._pending_polygon_item: Optional[QGraphicsPathItem] = None
        self._pending_breathing: bool = False
        self._breath_timer: Optional[QTimer] = None
        self._breath_phase: float = 0.0

        # 画笔
        self._drawing_pen = QPen(QColor(255, 0, 0), 2, Qt.PenStyle.DashLine)

        # V1.4 标注可见性
        self._annotations_visible: bool = True

        # V1.4 十字准星
        self._crosshair_mode: bool = False
        self._crosshair_h: Optional = None
        self._crosshair_v: Optional = None

        # V1.4 网格叠加
        self._grid_visible: bool = False
        self._grid_items: list = []
        # V1.4 像素级网格
        self._pixel_grid_visible: bool = False
        self._pixel_grid_items: list = []
        # V1.4 吸附对齐
        self._snap_enabled: bool = False
        self._snap_size: int = 10  # 吸附网格大小

        # V1.4 画布背景色
        self._background_color: QColor = QColor(30, 30, 34)
        self.setBackgroundBrush(QBrush(self._background_color))

        # V1.4 圆角标注框
        self._rounded_corners: bool = False
        self._corner_radius: int = 6

        # V1.4 标注框阴影
        self._shadow_enabled: bool = False

        # V1.4 标签位置
        self._label_position: str = "top"  # top/bottom/left/right

        # V1.4 边框样式
        self._border_style: str = "solid"  # solid/dash/dot

        # V1.4 填充模式
        self._fill_mode: str = "semi"  # semi/none/full/diagonal

        # V1.4 标签显示增强
        self._label_font_size: int = 10
        self._label_bg_alpha: int = 220
        self._label_text_color: str = "white"  # white/black/auto
        self._label_visible: bool = True

        # V1.4 多边形顶点编辑
        self._editing_polygon: bool = False
        self._editing_polygon_index: int = -1
        self._editing_vertex_handles: list = []
        self._editing_dragging_handle: int = -1
        self._editing_original_points: list = []

        # V1.4 测量工具
        self._measure_mode: bool = False
        self._measure_drawing: bool = False
        self._measure_start: Optional[QPointF] = None
        self._measure_line: Optional = None
        self._measure_label: Optional = None
        self._measure_items: list = []

        # V1.4 取色器
        self._eyedropper_mode: bool = False

        # V1.4 空格键平移
        self._space_held: bool = False
        self._space_panning: bool = False
        self._space_pan_start: QPoint = QPoint()

        # V1.4 椭圆模式
        self._ellipse_mode: bool = False
        self._ellipse_drawing: bool = False
        self._ellipse_start: QPointF = QPointF()
        self._ellipse_item: Optional[QGraphicsEllipseItem] = None

        # V1.4 标注透明度
        self._annotation_opacity: int = 40  # 0-100

        # V1.4 箭头模式
        self._arrow_mode: bool = False
        self._arrow_drawing: bool = False
        self._arrow_start: QPointF = QPointF()
        self._arrow_items: list = []

        # V1.4 文字模式
        self._text_mode: bool = False

        # V1.4 线段模式
        self._line_mode: bool = False
        self._line_drawing: bool = False
        self._line_start: QPointF = QPointF()
        self._line_items: list = []

        # V1.4 关键点模式
        self._point_mode: bool = False

    # ── 图片加载 ──────────────────────────────────────

    def load_pixmap(self, pixmap: QPixmap) -> None:
        """加载新图片并清除旧标注.

        Args:
            pixmap: 要显示的 QPixmap.
        """
        self._scene.clear()
        self._annotation_items.clear()
        self._selected_index = -1

        self._pixmap_item = QGraphicsPixmapItem(pixmap)
        self._pixmap_item.setZValue(-1)
        self._scene.addItem(self._pixmap_item)

        self._image_size = (pixmap.width(), pixmap.height())
        self._scene.setSceneRect(QRectF(0, 0, pixmap.width(), pixmap.height()))

        # 自适应缩放
        self.fitInView(self._scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    @property
    def image_size(self) -> Tuple[int, int]:
        """当前图片尺寸 (width, height)."""
        return self._image_size

    # ── 标注框渲染 ────────────────────────────────────

    def draw_annotation(self, x1: int, y1: int, x2: int, y2: int, label: str, color: QColor = QColor(0, 255, 0)) -> EditableRectItem:
        """在画布上创建一个标注框图形项.

        Args:
            x1: 左上角 X.
            y1: 左上角 Y.
            x2: 右下角 X.
            y2: 右下角 Y.
            label: 标签名称.
            color: 渲染颜色.

        Returns:
            EditableRectItem: 创建的图形项.
        """
        rect = QRectF(x1, y1, x2 - x1, y2 - y1)
        item = EditableRectItem(rect, label, color)
        self._scene.addItem(item)
        self._annotation_items.append(item)

        # 连接信号
        index = len(self._annotation_items) - 1
        item.geometry_changed.connect(
            lambda old, new, idx=index: self._on_item_geometry_changed(idx, old, new)
        )

        return item

    def clear_annotations(self) -> None:
        """清除画布上所有标注框图形."""
        for entry in self._annotation_items:
            if isinstance(entry, PolygonAnnotationEntry):
                if entry.path_item is not None:
                    self._scene.removeItem(entry.path_item)
                if entry.label_chip is not None:
                    self._scene.removeItem(entry.label_chip)
            else:
                self._scene.removeItem(entry)
        self._annotation_items.clear()
        self._selected_index = -1

    def refresh_annotations(self, annotations: list, tag_colors: dict = None) -> None:
        """根据数据模型全量刷新标注框显示.

        V1.2: 支持多边形标注渲染.

        Args:
            annotations: Annotation 数据列表.
            tag_colors: 标签名到 QColor 的映射字典.
        """
        # 保存当前选中索引（重建后恢复）
        saved_index = self._selected_index
        self.clear_annotations()
        if tag_colors is None:
            tag_colors = {}

        for ann in annotations:
            color = tag_colors.get(ann.label, QColor(0, 255, 0))
            if ann.is_polygon:
                self._draw_polygon_annotation(ann, color)
            else:
                self.draw_annotation(ann.x1, ann.y1, ann.x2, ann.y2, ann.label, color)

        # 恢复选中状态
        if 0 <= saved_index < len(self._annotation_items):
            self.select_annotation(saved_index)

    def _draw_polygon_annotation(self, ann, color: QColor) -> None:
        """在画布上渲染一个已确认的多边形标注（含标签文字）.

        Args:
            ann: Annotation 实例（is_polygon == True）.
            color: 渲染颜色.
        """
        pts = ann.get_polygon_point_list()
        if len(pts) < 3:
            return

        # 构建 QPainterPath
        poly_path = QPainterPath()
        poly_path.moveTo(QPointF(pts[0][0], pts[0][1]))
        for pt in pts[1:]:
            poly_path.lineTo(QPointF(pt[0], pt[1]))
        poly_path.closeSubpath()

        item = QGraphicsPathItem(poly_path)
        pen_color = QColor(color)
        pen_color.setAlpha(220)
        item.setPen(QPen(pen_color, 2))
        fill_color = QColor(color)
        fill_color.setAlpha(40)
        item.setBrush(QBrush(fill_color))
        item.setZValue(1)
        self._scene.addItem(item)

        # 显示标签文字（确保在多边形内部），chip 作为 item 的兄弟节点
        chip = None
        if ann.label:
            label_pos = self._compute_polygon_interior_point(pts)
            chip = self._create_label_chip(label_pos, ann.label)
            chip.setZValue(2)
            self._scene.addItem(chip)

        # 存储 PolygonAnnotationEntry 以便统一管理生命周期
        self._annotation_items.append(PolygonAnnotationEntry(
            path_item=item, label_chip=chip, color=QColor(color)
        ))

    def select_annotation(self, index: int) -> None:
        """高亮选中第 index 个标注框.

        Args:
            index: 标注框在列表中的索引.
        """
        self._deselect_all()
        if 0 <= index < len(self._annotation_items):
            entry = self._annotation_items[index]
            if isinstance(entry, PolygonAnnotationEntry):
                if entry.path_item is not None:
                    pen = entry.path_item.pen()
                    pen.setWidth(4)
                    pen.setColor(QColor(255, 255, 0))
                    pen.setStyle(Qt.PenStyle.DashLine)
                    entry.path_item.setPen(pen)
            elif isinstance(entry, EditableRectItem):
                entry.set_selected(True)
            self._selected_index = index
            self.box_selected.emit(index)

    def get_selected_index(self) -> int:
        """获取当前选中的标注框索引.

        Returns:
            int: 索引，-1 表示无选中.
        """
        return self._selected_index

    def update_annotation_rect(self, index: int, x1: int, y1: int, x2: int, y2: int) -> None:
        """更新指定标注框的矩形位置（由逻辑层驱动）.

        Args:
            index: 标注框索引.
            x1: 新左上角 X.
            y1: 新左上角 Y.
            x2: 新右下角 X.
            y2: 新右下角 Y.
        """
        if 0 <= index < len(self._annotation_items):
            entry = self._annotation_items[index]
            if isinstance(entry, EditableRectItem):
                rect = QRectF(x1, y1, x2 - x1, y2 - y1)
                entry.setRect(rect)

    def _deselect_all(self) -> None:
        """取消所有标注框的选中状态."""
        for entry in self._annotation_items:
            if isinstance(entry, PolygonAnnotationEntry):
                if entry.path_item is not None:
                    pen = entry.path_item.pen()
                    pen.setWidth(2)
                    pen.setStyle(Qt.PenStyle.SolidLine)
                    pen.setColor(QColor(entry.color))
                    entry.path_item.setPen(pen)
            elif isinstance(entry, EditableRectItem):
                entry.set_selected(False)
        if self._selected_index >= 0:
            self._selected_index = -1
            self.selection_cleared.emit()
        self._selected_indices.clear()

    def _on_item_geometry_changed(self, index: int, old_rect: QRectF, new_rect: QRectF) -> None:
        """EditableRectItem 的几何变化回调 → 发射 box_moved 信号.

        Args:
            index: 发生变化的框体索引.
            old_rect: 旧矩形.
            new_rect: 新矩形.
        """
        nr = new_rect.normalized()
        x1 = max(0, min(int(nr.left()), self._image_size[0] - 1))
        y1 = max(0, min(int(nr.top()), self._image_size[1] - 1))
        x2 = max(0, min(int(nr.right()), self._image_size[0] - 1))
        y2 = max(0, min(int(nr.bottom()), self._image_size[1] - 1))

        # 确保 x1 < x2, y1 < y2
        if x1 > x2:
            x1, x2 = x2, x1
        if y1 > y2:
            y1, y2 = y2, y1

        self.box_moved.emit(index, x1, y1, x2, y2)

    # ── 新框绘制（鼠标事件）───────────────────────────

    def mousePressEvent(self, event: QMouseEvent) -> None:
        """鼠标按下处理."""
        # 中键拖拽平移
        if event.button() == Qt.MouseButton.MiddleButton:
            self._panning = True
            self._pan_start = event.pos()
            self.setCursor(QCursor(Qt.CursorShape.ClosedHandCursor))
            event.accept()
            return

        # V1.4 空格键+左键平移
        if self._space_held and event.button() == Qt.MouseButton.LeftButton:
            self._space_panning = True
            self._space_pan_start = event.pos()
            self.setCursor(QCursor(Qt.CursorShape.ClosedHandCursor))
            event.accept()
            return

        # V1.4 右键菜单
        if event.button() == Qt.MouseButton.RightButton:
            scene_pos = self.mapToScene(event.pos())
            for i, entry in enumerate(self._annotation_items):
                hit = False
                if isinstance(entry, PolygonAnnotationEntry):
                    if entry.path_item is not None and entry.path_item.contains(scene_pos):
                        hit = True
                elif isinstance(entry, EditableRectItem):
                    if entry.contains_point(scene_pos):
                        hit = True
                if hit:
                    self.select_annotation(i)
                    self.annotation_context_menu.emit(i, event.globalPos())
                    event.accept()
                    return
            super().mousePressEvent(event)
            return

        # ── 画笔模式：开始涂抹 ─────────────────────
        if self._brush_mode and event.button() == Qt.MouseButton.LeftButton:
            scene_pos = self.mapToScene(event.pos())
            self._brush_drawing = True
            self._current_stroke = [(int(scene_pos.x()), int(scene_pos.y()))]
            event.accept()
            return

        # ── 测量模式：开始画线 ─────────────────────
        if self._measure_mode and event.button() == Qt.MouseButton.LeftButton:
            scene_pos = self.mapToScene(event.pos())
            self._measure_drawing = True
            self._measure_start = scene_pos
            self._clear_measure()
            event.accept()
            return

        # ── 椭圆模式 ─────────────────────────────
        if self._ellipse_mode and event.button() == Qt.MouseButton.LeftButton:
            scene_pos = self.mapToScene(event.pos())
            self._ellipse_drawing = True
            self._ellipse_start = scene_pos
            self._ellipse_item = QGraphicsEllipseItem()
            self._ellipse_item.setPen(QPen(QColor(0, 255, 0), 2, Qt.PenStyle.DashLine))
            self._ellipse_item.setZValue(0)
            self._scene.addItem(self._ellipse_item)
            event.accept()
            return

        # ── 箭头模式 ─────────────────────────────
        if self._arrow_mode and event.button() == Qt.MouseButton.LeftButton:
            scene_pos = self.mapToScene(event.pos())
            self._arrow_drawing = True
            self._arrow_start = scene_pos
            self._clear_arrow_items()
            event.accept()
            return

        # ── 线段模式 ─────────────────────────────
        if self._line_mode and event.button() == Qt.MouseButton.LeftButton:
            scene_pos = self.mapToScene(event.pos())
            self._line_drawing = True
            self._line_start = scene_pos
            self._clear_line_items()
            event.accept()
            return

        # ── 关键点模式 ───────────────────────────
        if self._point_mode and event.button() == Qt.MouseButton.LeftButton:
            scene_pos = self.mapToScene(event.pos())
            self.point_placed.emit(int(scene_pos.x()), int(scene_pos.y()))
            event.accept()
            return

        # ── 文字模式 ─────────────────────────────
        if self._text_mode and event.button() == Qt.MouseButton.LeftButton:
            scene_pos = self.mapToScene(event.pos())
            from PySide6.QtWidgets import QInputDialog as _QID
            text, ok = _QID.getText(None, "文字标注", "输入文字:")
            if ok and text.strip():
                self.text_placed.emit(int(scene_pos.x()), int(scene_pos.y()), text.strip())
            event.accept()
            return

        # ── 取色器模式 ────────────────────────────
        if self._eyedropper_mode and event.button() == Qt.MouseButton.LeftButton:
            scene_pos = self.mapToScene(event.pos())
            x, y = int(scene_pos.x()), int(scene_pos.y())
            if self._pixmap_item is not None:
                pixmap = self._pixmap_item.pixmap()
                if 0 <= x < pixmap.width() and 0 <= y < pixmap.height():
                    pixel = pixmap.toImage().pixelColor(x, y)
                    r, g, b = pixel.red(), pixel.green(), pixel.blue()
                    hex_color = f"#{r:02X}{g:02X}{b:02X}"
                    self.color_picked.emit(r, g, b, hex_color)
            event.accept()
            return

        # ── 多边形顶点编辑：拖拽顶点 ──────────────
        if self._editing_polygon and event.button() == Qt.MouseButton.LeftButton:
            scene_pos = self.mapToScene(event.pos())
            for i, handle in enumerate(self._editing_vertex_handles):
                if handle.contains(handle.mapFromScene(scene_pos)):
                    self._editing_dragging_handle = i
                    event.accept()
                    return

        if event.button() == Qt.MouseButton.LeftButton:
            scene_pos = self.mapToScene(event.pos())

            # 检查是否点击了已有标注框
            clicked_item = None
            clicked_idx = -1
            for i, entry in enumerate(self._annotation_items):
                if isinstance(entry, PolygonAnnotationEntry):
                    if entry.path_item is not None and entry.path_item.contains(scene_pos):
                        clicked_item = entry.path_item
                        clicked_idx = i
                        break
                elif isinstance(entry, EditableRectItem):
                    if entry.contains_point(scene_pos) or entry.get_handle_at(scene_pos) >= 0:
                        clicked_item = entry
                        clicked_idx = i
                        break

            if clicked_item is not None:
                # V1.4 Shift+点击多选
                if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                    if clicked_idx in self._selected_indices:
                        self._selected_indices.discard(clicked_idx)
                    else:
                        self._selected_indices.add(clicked_idx)
                    self._update_multi_selection()
                    event.accept()
                    return

                self._deselect_all()
                self._selected_index = clicked_idx
                self._selected_indices = {clicked_idx}
                # 重新触发选中效果
                self.select_annotation(clicked_idx)
                if isinstance(clicked_item, EditableRectItem):
                    super().mousePressEvent(event)
                else:
                    event.accept()
                return

            # 点击空白区域 → 取消选中
            self._deselect_all()

            # 开始绘制新框
            self._drawing = True
            self._draw_start = scene_pos
            self._draw_rect = QGraphicsRectItem()
            self._draw_rect.setPen(self._drawing_pen)
            self._draw_rect.setZValue(0)
            self._scene.addItem(self._draw_rect)
            self.setCursor(QCursor(Qt.CursorShape.CrossCursor))
            event.accept()
            return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        """鼠标移动处理."""
        # ── 画笔模式：绘制笔迹 ─────────────────────
        if self._brush_drawing and self._brush_mode:
            scene_pos = self.mapToScene(event.pos())
            x, y = int(scene_pos.x()), int(scene_pos.y())
            if self._current_stroke:
                # 绘制线段到场景
                px, py = self._current_stroke[-1]
                line = self._scene.addLine(
                    px, py, x, y,
                    QPen(QColor(255, 50, 50, 180), 16, Qt.PenStyle.SolidLine)
                )
                line.setZValue(5)
                self._brush_items.append(line)
            self._current_stroke.append((x, y))
            event.accept()
            return

        # V1.4 十字准星更新
        if self._crosshair_mode:
            scene_pos = self.mapToScene(event.pos())
            self._update_crosshair(scene_pos)

        # ── 多边形顶点拖拽 ──────────────────────
        if self._editing_polygon and self._editing_dragging_handle >= 0:
            scene_pos = self.mapToScene(event.pos())
            handle = self._editing_vertex_handles[self._editing_dragging_handle]
            handle.setPos(scene_pos.x() - 5, scene_pos.y() - 5)
            event.accept()
            return

        # ── 椭圆绘制 ─────────────────────────────
        if self._ellipse_drawing and self._ellipse_item is not None:
            scene_pos = self.mapToScene(event.pos())
            x1, y1 = self._ellipse_start.x(), self._ellipse_start.y()
            x2, y2 = scene_pos.x(), scene_pos.y()
            rect = QRectF(min(x1,x2), min(y1,y2), abs(x2-x1), abs(y2-y1))
            self._ellipse_item.setRect(rect)
            event.accept()
            return

        # ── 箭头绘制 ─────────────────────────────
        if self._arrow_drawing and self._arrow_start is not None:
            scene_pos = self.mapToScene(event.pos())
            self._clear_arrow_items()
            pen = QPen(QColor(255, 200, 0), 2, Qt.PenStyle.SolidLine)
            line = self._scene.addLine(
                self._arrow_start.x(), self._arrow_start.y(),
                scene_pos.x(), scene_pos.y(), pen
            )
            line.setZValue(12)
            self._arrow_items.append(line)

            # 箭头头部
            import math
            angle = math.atan2(scene_pos.y() - self._arrow_start.y(), scene_pos.x() - self._arrow_start.x())
            arrow_len = 15
            arrow_angle = math.pi / 6
            ax1 = scene_pos.x() - arrow_len * math.cos(angle - arrow_angle)
            ay1 = scene_pos.y() - arrow_len * math.sin(angle - arrow_angle)
            ax2 = scene_pos.x() - arrow_len * math.cos(angle + arrow_angle)
            ay2 = scene_pos.y() - arrow_len * math.sin(angle + arrow_angle)
            head1 = self._scene.addLine(scene_pos.x(), scene_pos.y(), ax1, ay1, pen)
            head2 = self._scene.addLine(scene_pos.x(), scene_pos.y(), ax2, ay2, pen)
            head1.setZValue(12)
            head2.setZValue(12)
            self._arrow_items.extend([head1, head2])

            event.accept()
            return

        # ── 线段绘制 ─────────────────────────────
        if self._line_drawing and self._line_start is not None:
            scene_pos = self.mapToScene(event.pos())
            self._clear_line_items()
            pen = QPen(QColor(0, 200, 255), 2, Qt.PenStyle.SolidLine)
            line = self._scene.addLine(
                self._line_start.x(), self._line_start.y(),
                scene_pos.x(), scene_pos.y(), pen
            )
            line.setZValue(12)
            self._line_items.append(line)
            event.accept()
            return

        # ── 测量模式：更新测量线 ─────────────────
        if self._measure_drawing and self._measure_start is not None:
            scene_pos = self.mapToScene(event.pos())
            # 清除旧的测量图形
            for item in self._measure_items:
                if item.scene():
                    self._scene.removeItem(item)
            self._measure_items.clear()

            pen = QPen(QColor(0, 255, 255), 2, Qt.PenStyle.DashLine)
            line = self._scene.addLine(
                self._measure_start.x(), self._measure_start.y(),
                scene_pos.x(), scene_pos.y(), pen
            )
            line.setZValue(12)
            self._measure_items.append(line)

            # 计算距离
            import math
            dx = scene_pos.x() - self._measure_start.x()
            dy = scene_pos.y() - self._measure_start.y()
            dist = math.sqrt(dx * dx + dy * dy)

            mid_x = (self._measure_start.x() + scene_pos.x()) / 2
            mid_y = (self._measure_start.y() + scene_pos.y()) / 2
            label = _create_cjk_font(10, bold=True)
            text_item = self._scene.addText(f"{dist:.1f}px", label)
            text_item.setPos(mid_x + 10, mid_y - 20)
            text_item.setDefaultTextColor(QColor(0, 255, 255))
            text_item.setZValue(13)
            self._measure_items.append(text_item)

            event.accept()
            return

        # V1.4 空格键平移
        if self._space_panning:
            delta = event.pos() - self._space_pan_start
            self._space_pan_start = event.pos()
            self.horizontalScrollBar().setValue(
                self.horizontalScrollBar().value() - int(delta.x())
            )
            self.verticalScrollBar().setValue(
                self.verticalScrollBar().value() - int(delta.y())
            )
            event.accept()
            return

        if self._panning:
            delta = event.pos() - self._pan_start
            self._pan_start = event.pos()
            self.horizontalScrollBar().setValue(
                self.horizontalScrollBar().value() - int(delta.x())
            )
            self.verticalScrollBar().setValue(
                self.verticalScrollBar().value() - int(delta.y())
            )
            event.accept()
            return

        if self._drawing and self._draw_rect is not None:
            scene_pos = self.mapToScene(event.pos())
            rect = QRectF(self._draw_start, scene_pos).normalized()
            self._draw_rect.setRect(rect)
            event.accept()
            return

        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        """鼠标释放处理."""
        # ── 画笔模式：完成一笔 ─────────────────────
        if self._brush_drawing and event.button() == Qt.MouseButton.LeftButton:
            self._brush_drawing = False
            if len(self._current_stroke) >= 2:
                self._brush_strokes.append(self._current_stroke.copy())
            self._current_stroke.clear()
            # 发射信号通知主窗口执行 GrabCut
            if self._brush_strokes:
                self.brush_strokes_completed.emit(self._brush_strokes)
            event.accept()
            return

        # ── 椭圆绘制完成 ────────────────────────
        if self._ellipse_drawing and event.button() == Qt.MouseButton.LeftButton:
            self._ellipse_drawing = False
            if self._ellipse_item is not None:
                rect = self._ellipse_item.rect()
                if rect.width() >= 5 and rect.height() >= 5:
                    cx = rect.center().x()
                    cy = rect.center().y()
                    rx = rect.width() / 2
                    ry = rect.height() / 2
                    self.ellipse_drawn.emit(cx, cy, rx, ry)
                self._scene.removeItem(self._ellipse_item)
                self._ellipse_item = None
            event.accept()
            return

        # ── 箭头绘制完成 ────────────────────────
        if self._arrow_drawing and event.button() == Qt.MouseButton.LeftButton:
            self._arrow_drawing = False
            scene_pos = self.mapToScene(event.pos())
            x1, y1 = int(self._arrow_start.x()), int(self._arrow_start.y())
            x2, y2 = int(scene_pos.x()), int(scene_pos.y())
            if abs(x2 - x1) >= 5 or abs(y2 - y1) >= 5:
                self.arrow_drawn.emit(x1, y1, x2, y2)
            self._clear_arrow_items()
            event.accept()
            return

        # ── 线段绘制完成 ────────────────────────
        if self._line_drawing and event.button() == Qt.MouseButton.LeftButton:
            self._line_drawing = False
            scene_pos = self.mapToScene(event.pos())
            x1, y1 = int(self._line_start.x()), int(self._line_start.y())
            x2, y2 = int(scene_pos.x()), int(scene_pos.y())
            if abs(x2 - x1) >= 5 or abs(y2 - y1) >= 5:
                self.line_drawn.emit(x1, y1, x2, y2)
            self._clear_line_items()
            event.accept()
            return

        # ── 多边形顶点释放 ──────────────────────
        if self._editing_polygon and self._editing_dragging_handle >= 0:
            self._editing_dragging_handle = -1
            event.accept()
            return

        # ── 测量模式完成 ────────────────────────
        if self._measure_drawing and event.button() == Qt.MouseButton.LeftButton:
            self._measure_drawing = False
            event.accept()
            return

        # V1.4 空格键平移结束
        if self._space_panning and event.button() == Qt.MouseButton.LeftButton:
            self._space_panning = False
            if self._space_held:
                self.setCursor(QCursor(Qt.CursorShape.OpenHandCursor))
            else:
                self.setCursor(QCursor(Qt.CursorShape.ArrowCursor))
            event.accept()
            return

        if event.button() == Qt.MouseButton.MiddleButton:
            self._panning = False
            self.setCursor(QCursor(Qt.CursorShape.ArrowCursor))
            event.accept()
            return

        if event.button() == Qt.MouseButton.LeftButton and self._drawing:
            self._drawing = False
            self.setCursor(QCursor(Qt.CursorShape.ArrowCursor))

            if self._draw_rect is not None:
                rect = self._draw_rect.rect().normalized()
                self._scene.removeItem(self._draw_rect)
                self._draw_rect = None

                # 边界限定公式（第三章）：
                # x_bounded = max(0, min(int(x), W_img - 1))
                # y_bounded = max(0, min(int(y), H_img - 1))
                x1 = max(0, min(int(rect.left()), self._image_size[0] - 1))
                y1 = max(0, min(int(rect.top()), self._image_size[1] - 1))
                x2 = max(0, min(int(rect.right()), self._image_size[0] - 1))
                y2 = max(0, min(int(rect.bottom()), self._image_size[1] - 1))

                # V1.4 吸附对齐
                x1, y1 = self.snap_to_grid(x1, y1)
                x2, y2 = self.snap_to_grid(x2, y2)

                # 确保 x1 < x2, y1 < y2
                if x1 > x2:
                    x1, x2 = x2, x1
                if y1 > y2:
                    y1, y2 = y2, y1

                # 最小尺寸过滤（防止误触）
                if abs(x2 - x1) >= 5 and abs(y2 - y1) >= 5:
                    self.box_drawn.emit(x1, y1, x2, y2)

            event.accept()
            return

        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        """双击已有框 → 标签编辑或多边形顶点编辑."""
        if event.button() == Qt.MouseButton.LeftButton:
            scene_pos = self.mapToScene(event.pos())
            for i, entry in enumerate(self._annotation_items):
                if isinstance(entry, PolygonAnnotationEntry):
                    if entry.path_item is not None and entry.path_item.contains(scene_pos):
                        self.select_annotation(i)
                        # V1.4 双击多边形进入顶点编辑
                        self.start_polygon_edit(i)
                        break
                elif isinstance(entry, EditableRectItem):
                    if entry.contains_point(scene_pos):
                        self.select_annotation(i)
                        break
        super().mouseDoubleClickEvent(event)

    # ── 滚轮缩放 ─────────────────────────────────────

    def wheelEvent(self, event: QWheelEvent) -> None:
        """滚轮缩放（以鼠标光标为中心）."""
        factor = 1.1
        if event.angleDelta().y() < 0:
            factor = 1.0 / factor

        old_pos = self.mapToScene(event.position().toPoint())
        self.scale(factor, factor)
        new_pos = self.mapToScene(event.position().toPoint())
        delta = new_pos - old_pos
        self.translate(delta.x(), delta.y())

        # V1.4 像素级网格自动更新
        self.update_pixel_grid()

        event.accept()

    # ── 键盘事件 ─────────────────────────────────────

    def keyPressEvent(self, event: QKeyEvent) -> None:
        """键盘事件：Delete 删除选中框，空格键平移."""
        if event.key() == Qt.Key.Key_Delete or event.key() == Qt.Key.Key_Backspace:
            if self._selected_index >= 0:
                idx = self._selected_index
                self.box_deleted.emit(idx)
                event.accept()
                return

        # V1.4 空格键平移
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._space_held = True
            self.setCursor(QCursor(Qt.CursorShape.OpenHandCursor))
            event.accept()
            return

        super().keyPressEvent(event)

    def keyReleaseEvent(self, event: QKeyEvent) -> None:
        """键盘释放事件：空格键结束平移."""
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._space_held = False
            if self._space_panning:
                self._space_panning = False
            self.setCursor(QCursor(Qt.CursorShape.ArrowCursor))
            event.accept()
            return
        super().keyReleaseEvent(event)

    # ── 多边形辅助方法 ──────────────────────────────

    @staticmethod
    def _compute_polygon_interior_point(pts: List[Tuple[int, int]]) -> QPointF:
        """计算多边形内部的一个可靠标注点（委托 utils.geometry）.

        Args:
            pts: [(x, y), ...] 多边形顶点列表（至少 3 个点）.

        Returns:
            QPointF: 多边形内部的一个可靠点.
        """
        from utils.geometry import compute_polygon_interior_point
        cx, cy = compute_polygon_interior_point(pts)
        return QPointF(cx, cy)

    @staticmethod
    def _create_label_chip(centroid: QPointF, text: str) -> QGraphicsRectItem:
        """在多边形几何中心上方创建标签（半透明暗底 + 白色文字 + 投影）.

        使用半透明深色药丸形背景确保文字在任何图像内容上都可读，
        附加投影阴影让标签从背景中浮起。圆角效果通过样式模拟.

        Args:
            centroid: 几何中心点（场景坐标）.
            text: 标签文字（如 "?"）.

        Returns:
            QGraphicsRectItem: 标签背景图形项（文字为其子项），一次 addItem 即可.
        """
        font = _create_cjk_font(10, bold=True)
        from PySide6.QtGui import QFontMetrics
        fm = QFontMetrics(font)
        text_w = fm.horizontalAdvance(text)
        text_h = fm.height()
        pad_x, pad_y = 6, 4

        bg_w = text_w + pad_x * 2
        bg_h = text_h + pad_y * 2

        # 背景左上角：文字居中于几何中心点（框内）
        bg_x = centroid.x() - bg_w / 2.0
        bg_y = centroid.y() - bg_h / 2.0

        # 半透明深色背景
        bg = QGraphicsRectItem(0, 0, bg_w, bg_h)
        bg.setPos(bg_x, bg_y)
        bg.setBrush(QBrush(QColor(20, 20, 20, 180)))  # 深色半透明
        bg.setPen(QPen(QColor(80, 80, 80, 120), 1))   # 细边框
        bg.setZValue(11)

        # 投影阴影效果
        shadow = QGraphicsDropShadowEffect()
        shadow.setBlurRadius(8)
        shadow.setOffset(1, 2)
        shadow.setColor(QColor(0, 0, 0, 160))
        bg.setGraphicsEffect(shadow)

        # 白色文字居中（基线 = pad_y + ascent）
        text_item = QGraphicsSimpleTextItem(text, bg)
        text_item.setFont(font)
        text_item.setBrush(QBrush(QColor(255, 255, 255)))
        text_item.setPos(pad_x, pad_y + fm.ascent())
        text_item.setZValue(0.1)

        return bg

    # ── 画笔模式（GrabCut 涂抹）──────────────────────

    def set_brush_mode(self, enabled: bool) -> None:
        """切换画笔模式.

        Args:
            enabled: True 进入画笔模式，False 退出.
        """
        self._brush_mode = enabled
        if enabled:
            self.setCursor(QCursor(Qt.CursorShape.CrossCursor))
            self._brush_strokes.clear()
            self._clear_brush_items()
        else:
            self.setCursor(QCursor(Qt.CursorShape.ArrowCursor))
            self._clear_brush_strokes()

    @property
    def is_brush_mode(self) -> bool:
        """是否处于画笔模式."""
        return self._brush_mode

    def get_brush_strokes(self) -> List[List[Tuple[int, int]]]:
        """获取所有画笔笔迹坐标.

        Returns:
            List[List[Tuple[int, int]]]: 笔迹列表.
        """
        return self._brush_strokes

    def _clear_brush_items(self) -> None:
        """清除画布上的笔迹图形项."""
        for item in self._brush_items:
            if item.scene():
                self._scene.removeItem(item)
        self._brush_items.clear()

    def _clear_brush_strokes(self) -> None:
        """清除所有笔迹数据和图形."""
        self._brush_strokes.clear()
        self._current_stroke.clear()
        self._clear_brush_items()

    def set_pending_polygon(self, points: List[Tuple[int, int]]) -> None:
        """显示 GrabCut 分割结果（待确认多边形，带呼吸动画）.

        Args:
            points: 多边形顶点列表 [(x, y), ...].
        """
        self.cancel_pending_polygon()
        if not points or len(points) < 3:
            return

        self._pending_polygon = points

        # 构建 QPainterPath
        path = QPainterPath()
        path.moveTo(QPointF(points[0][0], points[0][1]))
        for pt in points[1:]:
            path.lineTo(QPointF(pt[0], pt[1]))
        path.closeSubpath()

        item = QGraphicsPathItem(path)
        item.setPen(QPen(QColor(0, 255, 0), 2, Qt.PenStyle.DashLine))
        fill = QColor(0, 255, 0, 30)
        item.setBrush(QBrush(fill))
        item.setZValue(3)
        self._scene.addItem(item)
        self._pending_polygon_item = item

        # 启动呼吸动画
        self._start_breathing_animation()

    def confirm_pending_polygon(self) -> Optional[List[Tuple[int, int]]]:
        """确认待确认多边形，返回顶点列表.

        Returns:
            Optional[List[Tuple[int, int]]]: 多边形顶点；无待确认项返回 None.
        """
        if self._pending_polygon is None:
            return None

        points = self._pending_polygon
        self.cancel_pending_polygon()
        return points

    def cancel_pending_polygon(self) -> None:
        """取消待确认多边形."""
        self._stop_breathing_animation()
        if self._pending_polygon_item is not None:
            if self._pending_polygon_item.scene():
                self._scene.removeItem(self._pending_polygon_item)
            self._pending_polygon_item = None
        self._pending_polygon = None

    def has_pending_polygon(self) -> bool:
        """是否有待确认的多边形."""
        return self._pending_polygon is not None

    def _start_breathing_animation(self) -> None:
        """启动多边形呼吸动画（线宽/透明度周期变化）."""
        self._stop_breathing_animation()
        self._breath_phase = 0.0
        self._breath_timer = QTimer(self)
        self._breath_timer.setInterval(50)  # 20fps
        self._breath_timer.timeout.connect(self._update_breathing)
        self._breath_timer.start()

    def _stop_breathing_animation(self) -> None:
        """停止呼吸动画."""
        if self._breath_timer is not None:
            self._breath_timer.stop()
            self._breath_timer = None

    def _update_breathing(self) -> None:
        """更新呼吸动画帧."""
        if self._pending_polygon_item is None:
            self._stop_breathing_animation()
            return

        self._breath_phase += 0.1
        # 正弦波：线宽 2~4，透明度 30~80
        import math
        t = (math.sin(self._breath_phase) + 1) / 2  # 0~1
        width = 2 + t * 2
        alpha = int(30 + t * 50)

        pen = self._pending_polygon_item.pen()
        pen.setWidthF(width)
        self._pending_polygon_item.setPen(pen)

        fill = QColor(0, 255, 0, alpha)
        self._pending_polygon_item.setBrush(QBrush(fill))

    # ── V1.4 标注可见性切换 ─────────────────────────

    def toggle_annotations_visibility(self) -> bool:
        """切换标注显示/隐藏.

        Returns:
            bool: 切换后的可见状态.
        """
        self._annotations_visible = not self._annotations_visible
        for entry in self._annotation_items:
            if isinstance(entry, PolygonAnnotationEntry):
                if entry.path_item is not None:
                    entry.path_item.setVisible(self._annotations_visible)
                if entry.label_chip is not None:
                    entry.label_chip.setVisible(self._annotations_visible)
            else:
                entry.setVisible(self._annotations_visible)
        return self._annotations_visible

    @property
    def annotations_visible(self) -> bool:
        """标注是否可见."""
        return self._annotations_visible

    # ── V1.4 十字准星 ────────────────────────────────

    def set_crosshair_mode(self, enabled: bool) -> None:
        """切换十字准星模式."""
        self._crosshair_mode = enabled
        if not enabled:
            self._remove_crosshair()

    @property
    def is_crosshair_mode(self) -> bool:
        return self._crosshair_mode

    # ── V1.4 网格叠加 ────────────────────────────────

    def toggle_grid(self) -> bool:
        """切换网格叠加显示.

        Returns:
            bool: 切换后的可见状态.
        """
        self._grid_visible = not self._grid_visible
        if self._grid_visible:
            self._draw_grid()
        else:
            self._remove_grid()
        return self._grid_visible

    def _draw_grid(self) -> None:
        """绘制网格线."""
        self._remove_grid()
        pen = QPen(QColor(255, 255, 255, 30), 1, Qt.PenStyle.DotLine)
        w, h = self._image_size
        if w == 0 or h == 0:
            return
        step = 100  # 每 100 像素一条线
        for x in range(0, w, step):
            line = self._scene.addLine(x, 0, x, h, pen)
            line.setZValue(8)
            self._grid_items.append(line)
        for y in range(0, h, step):
            line = self._scene.addLine(0, y, w, y, pen)
            line.setZValue(8)
            self._grid_items.append(line)

    def _remove_grid(self) -> None:
        """移除网格线."""
        for item in self._grid_items:
            if item.scene():
                self._scene.removeItem(item)
        self._grid_items.clear()

    @property
    def is_grid_visible(self) -> bool:
        return self._grid_visible

    # ── V1.4 像素级网格 ──────────────────────────────

    def update_pixel_grid(self) -> None:
        """根据缩放级别自动显示/隐藏像素级网格."""
        zoom = self.zoom_level
        if zoom >= 8.0 and not self._pixel_grid_visible:
            self._draw_pixel_grid()
            self._pixel_grid_visible = True
        elif zoom < 8.0 and self._pixel_grid_visible:
            self._remove_pixel_grid()
            self._pixel_grid_visible = False

    def _draw_pixel_grid(self) -> None:
        """绘制像素级网格."""
        self._remove_pixel_grid()
        pen = QPen(QColor(255, 255, 255, 15), 1, Qt.PenStyle.SolidLine)
        w, h = self._image_size
        if w == 0 or h == 0:
            return
        # 限制绘制范围避免过多线条
        max_lines = 200
        step_x = max(1, w // max_lines)
        step_y = max(1, h // max_lines)
        for x in range(0, w + 1, step_x):
            line = self._scene.addLine(x, 0, x, h, pen)
            line.setZValue(7)
            self._pixel_grid_items.append(line)
        for y in range(0, h + 1, step_y):
            line = self._scene.addLine(0, y, w, y, pen)
            line.setZValue(7)
            self._pixel_grid_items.append(line)

    def _remove_pixel_grid(self) -> None:
        """移除像素级网格."""
        for item in self._pixel_grid_items:
            if item.scene():
                self._scene.removeItem(item)
        self._pixel_grid_items.clear()

    # ── V1.4 吸附对齐 ────────────────────────────────

    def snap_to_grid(self, x: int, y: int) -> tuple:
        """将坐标吸附到最近的网格点.

        Args:
            x, y: 原始坐标.

        Returns:
            tuple: 吸附后的坐标.
        """
        if not self._snap_enabled:
            return (x, y)
        s = self._snap_size
        return (round(x / s) * s, round(y / s) * s)

    def set_snap_enabled(self, enabled: bool) -> None:
        """启用/禁用吸附对齐."""
        self._snap_enabled = enabled

    @property
    def is_snap_enabled(self) -> bool:
        return self._snap_enabled

    # ── V1.4 画布背景色 ──────────────────────────────

    def set_background_color(self, color: QColor) -> None:
        """设置画布背景色."""
        self._background_color = color
        self.setBackgroundBrush(QBrush(color))

    # ── V1.4 圆角标注框 ──────────────────────────────

    def set_rounded_corners(self, enabled: bool) -> None:
        """切换圆角标注框."""
        self._rounded_corners = enabled
        for entry in self._annotation_items:
            if isinstance(entry, EditableRectItem):
                entry.set_rounded(enabled, self._corner_radius)

    @property
    def is_rounded_corners(self) -> bool:
        return self._rounded_corners

    # ── V1.4 标注框阴影 ──────────────────────────────

    def set_shadow_enabled(self, enabled: bool) -> None:
        """切换标注框阴影."""
        self._shadow_enabled = enabled
        for entry in self._annotation_items:
            if isinstance(entry, EditableRectItem):
                if enabled:
                    shadow = QGraphicsDropShadowEffect()
                    shadow.setBlurRadius(8)
                    shadow.setOffset(2, 2)
                    shadow.setColor(QColor(0, 0, 0, 120))
                    entry.setGraphicsEffect(shadow)
                else:
                    entry.setGraphicsEffect(None)

    # ── V1.4 标签位置 ────────────────────────────────

    def set_label_position(self, position: str) -> None:
        """设置标签位置."""
        self._label_position = position
        for entry in self._annotation_items:
            if isinstance(entry, EditableRectItem):
                entry.set_label_position(position)
        self._refresh_all_annotations()

    def _refresh_all_annotations(self) -> None:
        """刷新所有标注的显示."""
        for entry in self._annotation_items:
            if isinstance(entry, EditableRectItem):
                entry.update()

    # ── V1.4 边框样式 ────────────────────────────────

    def set_border_style(self, style: str) -> None:
        """设置边框样式."""
        self._border_style = style
        for entry in self._annotation_items:
            if isinstance(entry, EditableRectItem):
                pen = entry._normal_pen
                if style == "dash":
                    pen.setStyle(Qt.PenStyle.DashLine)
                elif style == "dot":
                    pen.setStyle(Qt.PenStyle.DotLine)
                else:
                    pen.setStyle(Qt.PenStyle.SolidLine)
                entry._normal_pen = pen
                if not entry._selected:
                    entry.setPen(pen)
                entry.update()

    # ── V1.4 填充模式 ────────────────────────────────

    def set_fill_mode(self, mode: str) -> None:
        """设置填充模式."""
        self._fill_mode = mode
        for entry in self._annotation_items:
            if isinstance(entry, EditableRectItem):
                color = entry.annotation_color
                if mode == "none":
                    entry.setBrush(QBrush(Qt.BrushStyle.NoBrush))
                elif mode == "full":
                    fill = QColor(color)
                    fill.setAlpha(120)
                    entry.setBrush(QBrush(fill))
                elif mode == "diagonal":
                    from PySide6.QtGui import QBrush
                    entry.setBrush(QBrush(color, Qt.BrushStyle.DiagCrossPattern))
                else:  # semi
                    fill = QColor(color)
                    fill.setAlpha(40)
                    entry.setBrush(QBrush(fill))
                entry.update()

    # ── V1.4 标签显示增强 ────────────────────────────

    def set_label_font_size(self, size: int) -> None:
        """设置标签字体大小."""
        self._label_font_size = size
        for entry in self._annotation_items:
            if isinstance(entry, EditableRectItem):
                entry._label_font_size = size
                entry.update()

    def set_label_bg_alpha(self, alpha: int) -> None:
        """设置标签背景透明度."""
        self._label_bg_alpha = alpha
        for entry in self._annotation_items:
            if isinstance(entry, EditableRectItem):
                entry._label_bg_alpha = alpha
                entry.update()

    def set_label_text_color(self, color_mode: str) -> None:
        """设置标签文字颜色."""
        self._label_text_color = color_mode
        for entry in self._annotation_items:
            if isinstance(entry, EditableRectItem):
                entry._label_text_color = color_mode
                entry.update()

    def set_label_visible(self, visible: bool) -> None:
        """切换标签文字显示."""
        self._label_visible = visible
        for entry in self._annotation_items:
            if isinstance(entry, EditableRectItem):
                entry._label_visible = visible
                entry.update()

    # ── V1.4 多边形顶点编辑 ─────────────────────────

    polygon_vertices_changed = Signal(int, list)  # annotation_index, new_points

    def start_polygon_edit(self, index: int) -> None:
        """进入多边形顶点编辑模式.

        Args:
            index: 标注索引.
        """
        if index < 0 or index >= len(self._annotation_items):
            return
        entry = self._annotation_items[index]
        if not isinstance(entry, PolygonAnnotationEntry):
            return

        self._editing_polygon = True
        self._editing_polygon_index = index
        self._editing_vertex_handles.clear()

        # 获取多边形顶点（从 path_item 的 path 中提取）
        path = entry.path_item.path()
        points = []
        for i in range(path.elementCount()):
            elem = path.elementAt(i)
            if elem.type == QPainterPath.ElementType.LineToElement or elem.type == QPainterPath.ElementType.MoveToElement:
                points.append((int(elem.x), int(elem.y)))
        if len(points) < 3:
            self._editing_polygon = False
            return

        self._editing_original_points = points

        # 创建可拖拽的顶点控制点
        handle_pen = QPen(QColor(255, 255, 0), 1)
        handle_brush = QBrush(QColor(255, 255, 255))
        for i, (px, py) in enumerate(points):
            handle = QGraphicsEllipseItem(px - 5, py - 5, 10, 10)
            handle.setPen(handle_pen)
            handle.setBrush(handle_brush)
            handle.setZValue(15)
            handle.setAcceptHoverEvents(True)
            self._scene.addItem(handle)
            self._editing_vertex_handles.append(handle)

        self.select_annotation(index)

    def finish_polygon_edit(self, save: bool = True) -> None:
        """完成多边形顶点编辑.

        Args:
            save: True 保存修改，False 取消.
        """
        if not self._editing_polygon:
            return

        if save:
            new_points = []
            for handle in self._editing_vertex_handles:
                r = handle.rect()
                cx = int(handle.pos().x() + r.x() + 5)
                cy = int(handle.pos().y() + r.y() + 5)
                new_points.append({"x": cx, "y": cy})
            self.polygon_vertices_changed.emit(self._editing_polygon_index, new_points)

        # 清理控制点
        for handle in self._editing_vertex_handles:
            if handle.scene():
                self._scene.removeItem(handle)
        self._editing_vertex_handles.clear()
        self._editing_polygon = False
        self._editing_polygon_index = -1
        self._editing_original_points = []

    @property
    def is_editing_polygon(self) -> bool:
        return self._editing_polygon

    # ── V1.4 测量工具 ────────────────────────────────

    def set_measure_mode(self, enabled: bool) -> None:
        """切换测量模式."""
        self._measure_mode = enabled
        if not enabled:
            self._clear_measure()

    @property
    def is_measure_mode(self) -> bool:
        return self._measure_mode

    def _clear_measure(self) -> None:
        """清除测量图形."""
        for item in self._measure_items:
            if item.scene():
                self._scene.removeItem(item)
        self._measure_items.clear()
        self._measure_line = None
        self._measure_label = None
        self._measure_drawing = False

    # ── V1.4 取色器 ────────────────────────────────

    def set_eyedropper_mode(self, enabled: bool) -> None:
        """切换取色器模式."""
        self._eyedropper_mode = enabled
        if enabled:
            self.setCursor(QCursor(Qt.CursorShape.CrossCursor))
        else:
            self.setCursor(QCursor(Qt.CursorShape.ArrowCursor))

    @property
    def is_eyedropper_mode(self) -> bool:
        return self._eyedropper_mode

    # ── V1.4 缩放倍率 ────────────────────────────────

    @property
    def zoom_level(self) -> float:
        """当前缩放倍率 (1.0 = 100%)."""
        return self.transform().m11()

    # ── V1.4 椭圆模式 ────────────────────────────────

    def set_ellipse_mode(self, enabled: bool) -> None:
        """切换椭圆绘制模式."""
        self._ellipse_mode = enabled
        if enabled:
            self.setCursor(QCursor(Qt.CursorShape.CrossCursor))
        else:
            self.setCursor(QCursor(Qt.CursorShape.ArrowCursor))

    @property
    def is_ellipse_mode(self) -> bool:
        return self._ellipse_mode

    # ── V1.4 标注透明度 ────────────────────────────────

    def set_annotation_opacity(self, opacity: int) -> None:
        """设置标注框填充透明度.

        Args:
            opacity: 透明度 0-100.
        """
        self._annotation_opacity = max(0, min(100, opacity))
        # 更新已有标注框的透明度
        for entry in self._annotation_items:
            if isinstance(entry, EditableRectItem):
                color = entry.annotation_color
                fill_color = QColor(color)
                fill_color.setAlpha(int(self._annotation_opacity * 255 / 100))
                entry.setBrush(QBrush(fill_color))

    # ── V1.4 箭头模式 ────────────────────────────────

    def set_arrow_mode(self, enabled: bool) -> None:
        """切换箭头绘制模式."""
        self._arrow_mode = enabled
        if enabled:
            self.setCursor(QCursor(Qt.CursorShape.CrossCursor))
        else:
            self.setCursor(QCursor(Qt.CursorShape.ArrowCursor))

    @property
    def is_arrow_mode(self) -> bool:
        return self._arrow_mode

    def _clear_arrow_items(self) -> None:
        """清除临时箭头图形."""
        for item in self._arrow_items:
            if item.scene():
                self._scene.removeItem(item)
        self._arrow_items.clear()

    # ── V1.4 文字模式 ────────────────────────────────

    def set_text_mode(self, enabled: bool) -> None:
        """切换文字标注模式."""
        self._text_mode = enabled
        if enabled:
            self.setCursor(QCursor(Qt.CursorShape.IBeamCursor))
        else:
            self.setCursor(QCursor(Qt.CursorShape.ArrowCursor))

    @property
    def is_text_mode(self) -> bool:
        return self._text_mode

    # ── V1.4 线段模式 ────────────────────────────────

    def set_line_mode(self, enabled: bool) -> None:
        """切换线段绘制模式."""
        self._line_mode = enabled
        if enabled:
            self.setCursor(QCursor(Qt.CursorShape.CrossCursor))
        else:
            self.setCursor(QCursor(Qt.CursorShape.ArrowCursor))

    @property
    def is_line_mode(self) -> bool:
        return self._line_mode

    def _clear_line_items(self) -> None:
        """清除临时线段图形."""
        for item in self._line_items:
            if item.scene():
                self._scene.removeItem(item)
        self._line_items.clear()

    # ── V1.4 关键点模式 ──────────────────────────────

    def set_point_mode(self, enabled: bool) -> None:
        """切换关键点标注模式."""
        self._point_mode = enabled
        if enabled:
            self.setCursor(QCursor(Qt.CursorShape.CrossCursor))
        else:
            self.setCursor(QCursor(Qt.CursorShape.ArrowCursor))

    @property
    def is_point_mode(self) -> bool:
        return self._point_mode

    def _update_crosshair(self, scene_pos: QPointF) -> None:
        """更新十字准星位置."""
        if not self._crosshair_mode:
            return
        self._remove_crosshair()
        pen = QPen(QColor(255, 255, 255, 100), 1, Qt.PenStyle.DotLine)
        scene_rect = self._scene.sceneRect()
        self._crosshair_h = self._scene.addLine(
            scene_rect.left(), scene_pos.y(), scene_rect.right(), scene_pos.y(), pen
        )
        self._crosshair_h.setZValue(10)
        self._crosshair_v = self._scene.addLine(
            scene_pos.x(), scene_rect.top(), scene_pos.x(), scene_rect.bottom(), pen
        )
        self._crosshair_v.setZValue(10)

    def _remove_crosshair(self) -> None:
        """移除十字准星，避免访问已销毁的 C++ 对象."""
        for attr in ("_crosshair_h", "_crosshair_v"):
            item = getattr(self, attr, None)
            if item is not None:
                try:
                    if isValid(item) and item.scene() is not None:
                        item.scene().removeItem(item)
                except RuntimeError:
                    pass
                finally:
                    setattr(self, attr, None)

    # ── V1.4 聚焦选中标注框 ─────────────────────────

    def get_selected_indices(self) -> list:
        """获取所有选中的标注索引."""
        return sorted(self._selected_indices)

    def _update_multi_selection(self) -> None:
        """更新多选状态的视觉效果."""
        for i, entry in enumerate(self._annotation_items):
            if i in self._selected_indices:
                if isinstance(entry, PolygonAnnotationEntry):
                    if entry.path_item is not None:
                        pen = entry.path_item.pen()
                        pen.setWidth(4)
                        pen.setColor(QColor(255, 255, 0))
                        pen.setStyle(Qt.PenStyle.DashLine)
                        entry.path_item.setPen(pen)
                elif isinstance(entry, EditableRectItem):
                    entry.set_selected(True)
            else:
                if isinstance(entry, PolygonAnnotationEntry):
                    if entry.path_item is not None:
                        pen = entry.path_item.pen()
                        pen.setWidth(2)
                        pen.setStyle(Qt.PenStyle.SolidLine)
                        pen.setColor(QColor(entry.color))
                        entry.path_item.setPen(pen)
                elif isinstance(entry, EditableRectItem):
                    entry.set_selected(False)
        self.multi_selection_changed.emit(list(self._selected_indices))

    def focus_selected_annotation(self) -> None:
        """将视图缩放并居中到当前选中的标注框."""
        if self._selected_index < 0 or self._selected_index >= len(self._annotation_items):
            return
        entry = self._annotation_items[self._selected_index]
        if isinstance(entry, PolygonAnnotationEntry):
            if entry.path_item is not None:
                self.fitInView(entry.path_item.boundingRect(), Qt.AspectRatioMode.KeepAspectRatio)
        elif isinstance(entry, EditableRectItem):
            self.fitInView(entry.rect(), Qt.AspectRatioMode.KeepAspectRatio)
