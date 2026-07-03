"""统计面板 —— 基于纯 QPainter 的轻量级类别分布与标注进度可视化组件.

StatisticsPanel 是一个纯手绘数据可视化面板，不依赖任何第三方绘图库
（matplotlib/pyqtgraph 等），完全使用 QPainter + QWidget 实现。

=== 布局结构 ===
- 外层 StatisticsPanel(QWidget): 包含标题 QLabel + _StatsCanvas 子控件。
  update_statistics(stats) 方法接收来自 ProjectManager.get_statistics() 的
  数据字典并传递给 _StatsCanvas 触发 repaint。
- 内层 _StatsCanvas(QWidget): 重写 paintEvent() 进行实际绘制。

=== 统计数据字典格式 ===
{
    "total_images": int,      # 项目总图片数
    "total_annotations": int, # 项目总标注数
    "per_label": {str: int},  # 每个标签类别的标注数量，如 {"dog": 42, "cat": 15}
    "current_index": int,     # 当前图片索引 (-1 表示无)
}

=== 绘制内容 ===
1. 标题行（左上）：显示 "总图片: N   |   总标注: M"，灰色文字。
2. 彩色条形图：
   - 每个标签类别一行（按标注数降序排列）。
   - 左侧显示标签名（最多 12 字符，超出截断为 "…"，右对齐，MARGIN_LEFT=120px）。
   - 条形宽度与最大标注数成比例缩放（最小值 4px）。
   - 条形颜色从预设 8 色列表中循环选取（绿/橙/蓝/紫/红/青/黄/棕）。
   - 条形右侧标注具体数值。
   - 条形高度 BAR_HEIGHT=22px，行间距 BAR_GAP=6px。
3. 空状态提示：无数据时居中显示 "暂无数据"，无标签时显示 "尚未创建任何标注"。
4. 背景色：深灰色 #28282a。

=== 视觉样式 ===
- 所有条形使用圆角矩形绘制 (drawRoundedRect, radius=3)。
- 条形边框颜色为填充色的 darker(120) 以增强立体感。
- 标签名文字颜色 #dcdcdc，数值文字颜色 #b4b4b4。
- 抗锯齿渲染开启 (QPainter.Antialiasing)。
"""

from PySide6.QtWidgets import QWidget, QVBoxLayout, QLabel
from PySide6.QtCore import Qt, QRectF
from PySide6.QtGui import (
    QPainter, QColor, QPen, QBrush, QFont, QPaintEvent,
)


class StatisticsPanel(QWidget):
    """轻量级数据统计可视化面板.

    显示：
    - 总图片数 & 总标注数
    - 每类标签的标注数量和占比条形图
    - 当前进度（已标注图片数 / 总图片数）
    """

    BAR_HEIGHT = 22
    BAR_GAP = 6
    MARGIN_LEFT = 120
    MARGIN_RIGHT = 40
    MARGIN_TOP = 10

    def __init__(self, parent=None):
        """初始化统计面板.

        Args:
            parent: 父级 QWidget.
        """
        super().__init__(parent)
        self.setMinimumWidth(200)

        self._stats: dict = {
            "total_images": 0,
            "total_annotations": 0,
            "per_label": {},
            "current_index": -1,
        }

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 4)

        title = QLabel("数据统计")
        title.setStyleSheet("font-weight: bold; font-size: 13px;")
        layout.addWidget(title)

        self._canvas = _StatsCanvas(self)
        layout.addWidget(self._canvas, stretch=1)

    def update_statistics(self, stats: dict) -> None:
        """更新统计数据并刷新显示.

        Args:
            stats: 来自 ProjectManager.get_statistics() 的统计数据字典.
        """
        self._stats = stats
        self._canvas.set_data(stats)
        self._canvas.update()


class _StatsCanvas(QWidget):
    """使用 QPainter 绘制统计图表的内置画布."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._data: dict = {}
        self.setMinimumHeight(150)

    def set_data(self, data: dict) -> None:
        """设置要渲染的统计数据.

        Args:
            data: 统计数据字典.
        """
        self._data = data

    def paintEvent(self, event: QPaintEvent) -> None:
        """QPainter 绘制统计图表.

        Args:
            event: 绘制事件.
        """
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        w = self.width()
        h = self.height()

        # 背景
        painter.fillRect(0, 0, w, h, QColor(40, 40, 42))

        if not self._data or not self._data.get("per_label"):
            painter.setPen(QPen(QColor(150, 150, 150)))
            painter.setFont(QFont())
            painter.drawText(
                QRectF(0, 0, w, h),
                Qt.AlignmentFlag.AlignCenter,
                "暂无数据",
            )
            painter.end()
            return

        # 计算最大标注数
        per_label: dict = self._data.get("per_label", {})
        max_count = max(per_label.values()) if per_label else 1
        total_images = self._data.get("total_images", 0)
        total_annotations = self._data.get("total_annotations", 0)

        # 条形图可用宽度
        bar_area_width = w - StatisticsPanel.MARGIN_LEFT - StatisticsPanel.MARGIN_RIGHT
        if bar_area_width < 50:
            bar_area_width = 50

        # 颜色列表
        colors = [
            QColor(0, 200, 83),    # 绿
            QColor(255, 152, 0),   # 橙
            QColor(33, 150, 243),  # 蓝
            QColor(156, 39, 176),  # 紫
            QColor(244, 67, 54),   # 红
            QColor(0, 188, 212),   # 青
            QColor(255, 235, 59),  # 黄
            QColor(121, 85, 72),   # 棕
        ]

        font = QFont()
        font.setPointSize(10)
        painter.setFont(font)

        # 标题
        y_pos = StatisticsPanel.MARGIN_TOP + 15
        painter.setPen(QPen(QColor(200, 200, 200)))
        painter.drawText(
            10, y_pos,
            f"总图片: {total_images}   |   总标注: {total_annotations}"
        )
        y_pos += 20

        # 标注进度条（V1.4）
        annotated_images = sum(1 for img_data in self._data.get("_images", []) if len(img_data.get("annotations", [])) > 0) if "_images" in self._data else 0
        if total_images > 0 and "_images" in self._data:
            progress_pct = annotated_images / total_images
            bar_full_w = w - 20
            bar_h = 10
            bar_rect = QRectF(10, y_pos, bar_full_w, bar_h)
            painter.setPen(QPen(QColor(60, 60, 60), 1))
            painter.setBrush(QBrush(QColor(60, 60, 60)))
            painter.drawRoundedRect(bar_rect, 3, 3)

            fill_w = int(bar_full_w * progress_pct)
            if fill_w > 0:
                fill_rect = QRectF(10, y_pos, fill_w, bar_h)
                painter.setBrush(QBrush(QColor(13, 115, 119)))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawRoundedRect(fill_rect, 3, 3)

            painter.setPen(QPen(QColor(200, 200, 200)))
            font.setPointSize(8)
            painter.setFont(font)
            painter.drawText(
                10, y_pos + bar_h + 2, bar_full_w, 14,
                Qt.AlignmentFlag.AlignCenter,
                f"已标注: {annotated_images}/{total_images} ({progress_pct*100:.0f}%)"
            )
            font.setPointSize(10)
            painter.setFont(font)
            y_pos += bar_h + 18

        y_pos += 5

        # 绘制每个类别的条形图
        sorted_labels = sorted(per_label.keys(), key=lambda k: per_label[k], reverse=True)

        for i, label in enumerate(sorted_labels):
            count = per_label[label]
            color = colors[i % len(colors)]
            bar_y = y_pos + i * (StatisticsPanel.BAR_HEIGHT + StatisticsPanel.BAR_GAP)

            if bar_y > h - 10:
                break

            # 标签名（左侧）
            painter.setPen(QPen(QColor(220, 220, 220)))
            display_label = label if len(label) <= 12 else label[:11] + "…"
            painter.drawText(
                4, bar_y, StatisticsPanel.MARGIN_LEFT - 10, StatisticsPanel.BAR_HEIGHT,
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                display_label,
            )

            # 条形图
            bar_width = int((count / max_count) * bar_area_width)
            if bar_width < 4:
                bar_width = 4

            bar_rect = QRectF(StatisticsPanel.MARGIN_LEFT, bar_y + 2, bar_width, StatisticsPanel.BAR_HEIGHT - 4)
            painter.setPen(QPen(color.darker(120), 1))
            painter.setBrush(QBrush(color))
            painter.drawRoundedRect(bar_rect, 3, 3)

            # 数值 + 百分比（条形图右侧）(V1.4)
            pct = (count / total_annotations * 100) if total_annotations > 0 else 0
            painter.setPen(QPen(QColor(180, 180, 180)))
            painter.drawText(
                StatisticsPanel.MARGIN_LEFT + bar_width + 6,
                bar_y, 80, StatisticsPanel.BAR_HEIGHT,
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                f"{count} ({pct:.0f}%)",
            )

            y_pos = bar_y + StatisticsPanel.BAR_HEIGHT + StatisticsPanel.BAR_GAP

        # 无数据时的提示
        if not sorted_labels:
            painter.setPen(QPen(QColor(150, 150, 150)))
            painter.drawText(
                QRectF(0, y_pos, w, 30),
                Qt.AlignmentFlag.AlignCenter,
                "尚未创建任何标注",
            )

        # ── 标注尺寸统计 (V1.4) ─────────────────────
        area_stats = self._data.get("area_stats", {})
        if area_stats and y_pos + 70 < h:
            y_pos += 10
            painter.setPen(QPen(QColor(200, 200, 200)))
            font_stats = QFont()
            font_stats.setPointSize(9)
            painter.setFont(font_stats)
            painter.drawText(10, y_pos, "标注尺寸统计:")
            y_pos += 16

            stats_lines = [
                f"宽度: {area_stats['min_w']}~{area_stats['max_w']}px (平均 {area_stats['avg_w']}px)",
                f"高度: {area_stats['min_h']}~{area_stats['max_h']}px (平均 {area_stats['avg_h']}px)",
                f"面积: {area_stats['min_area']}~{area_stats['max_area']}px² (平均 {area_stats['avg_area']}px²)",
            ]
            for line in stats_lines:
                if y_pos + 14 > h - 5:
                    break
                painter.setPen(QPen(QColor(160, 160, 160)))
                painter.drawText(16, y_pos, line)
                y_pos += 14

        # ── 标签分布饼图 (V1.4) ─────────────────────
        if sorted_labels and total_annotations > 0 and y_pos + 100 < h:
            y_pos += 10
            painter.setPen(QPen(QColor(200, 200, 200)))
            font_pie = QFont()
            font_pie.setPointSize(9)
            painter.setFont(font_pie)
            painter.drawText(10, y_pos, "标签分布:")
            y_pos += 16

            pie_size = min(80, h - y_pos - 20)
            if pie_size > 30:
                pie_colors = [
                    QColor(0, 200, 83), QColor(255, 152, 0), QColor(33, 150, 243),
                    QColor(156, 39, 176), QColor(244, 67, 54), QColor(0, 188, 212),
                    QColor(255, 235, 59), QColor(121, 85, 72),
                ]
                pie_rect = QRectF(20, y_pos, pie_size, pie_size)
                start_angle = 0
                for i, label in enumerate(sorted_labels[:8]):
                    count = per_label[label]
                    span = int(360 * 16 * count / total_annotations)
                    color = pie_colors[i % len(pie_colors)]
                    painter.setBrush(QBrush(color))
                    painter.setPen(QPen(QColor(40, 40, 42), 1))
                    painter.drawPie(pie_rect, start_angle, span)

                    # 图例
                    legend_x = 20 + pie_size + 10
                    legend_y = y_pos + i * 14
                    if legend_y + 14 < h:
                        painter.fillRect(legend_x, legend_y + 2, 8, 8, color)
                        painter.setPen(QPen(QColor(180, 180, 180)))
                        display = label if len(label) <= 8 else label[:7] + "…"
                        painter.drawText(legend_x + 12, legend_y, f"{display} ({count})")

                    start_angle += span

                y_pos += pie_size + 10

        # ── 每图标注数分布 ─────────────────────────
        per_image_dist = self._data.get("per_image_dist", {})
        if per_image_dist and y_pos + 80 < h:
            y_pos += 15
            painter.setPen(QPen(QColor(200, 200, 200)))
            font = QFont()
            font.setPointSize(10)
            painter.setFont(font)
            painter.drawText(10, y_pos, "每图标注数分布:")
            y_pos += 20

            dist_colors = [
                QColor(100, 100, 100),  # 0: 灰
                QColor(0, 200, 83),     # 1-5: 绿
                QColor(33, 150, 243),   # 6-10: 蓝
                QColor(255, 152, 0),    # 11-20: 橙
                QColor(244, 67, 54),    # 20+: 红
            ]
            max_dist = max(per_image_dist.values()) if per_image_dist else 1

            for i, (bucket, count) in enumerate(per_image_dist.items()):
                if y_pos + StatisticsPanel.BAR_HEIGHT > h - 5:
                    break
                color = dist_colors[i % len(dist_colors)]

                # 标签名
                painter.setPen(QPen(QColor(180, 180, 180)))
                painter.drawText(
                    4, y_pos, StatisticsPanel.MARGIN_LEFT - 10, StatisticsPanel.BAR_HEIGHT,
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                    bucket,
                )

                # 条形
                bar_w = int((count / max_dist) * bar_area_width) if max_dist > 0 else 0
                if bar_w < 4 and count > 0:
                    bar_w = 4
                bar_rect = QRectF(StatisticsPanel.MARGIN_LEFT, y_pos + 2, bar_w, StatisticsPanel.BAR_HEIGHT - 4)
                painter.setPen(QPen(color.darker(120), 1))
                painter.setBrush(QBrush(color))
                painter.drawRoundedRect(bar_rect, 3, 3)

                # 数值
                painter.setPen(QPen(QColor(180, 180, 180)))
                painter.drawText(
                    StatisticsPanel.MARGIN_LEFT + bar_w + 6, y_pos, 50, StatisticsPanel.BAR_HEIGHT,
                    Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                    f"{count} 张",
                )
                y_pos += StatisticsPanel.BAR_HEIGHT + StatisticsPanel.BAR_GAP

        painter.end()
