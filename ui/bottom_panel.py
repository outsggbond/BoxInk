"""底部描述面板 —— 图片全局语义描述输入组件（含 400ms 防抖机制）.

ImageDescriptionPanel 是一个紧凑的 QWidget 面板（最大高度 120px），放置在
主窗口底部。它允许用户为当前图片输入全局自然语言描述文本，用于
Image Captioning 训练语料制作。

核心机制：
- 400ms 防抖：用户每次按键都会重置 QTimer（singleShot=400ms），
  只有停止输入 400ms 后才会发射 description_updated(str) 信号。
  这避免了高频信号触发不必要的自动保存和数据写入。
- 信号阻断：切换图片时 set_description_text(text) 使用 blockSignals(True)
  设置文本，防止内容变化触发防抖定时器 —— 避免切图时误将旧描述写回。
- 文本变化回调 _on_text_changed() 启动防抖定时器。
- 定时器超时回调 _emit_description() 读取 toPlainText().strip() 并发射信号。

公共接口：
- set_description_text(text): 外部设置文本（切图时由主窗口调用），
  临时阻塞信号防止循环触发。
- get_text(): 获取当前文本内容（去前后空白）。
- description_updated 信号 (str): 防抖完成后发射，连接到主窗口的
  _on_description_updated() 写入数据层并标记脏数据。
"""

from PySide6.QtWidgets import QWidget, QVBoxLayout, QLabel, QTextEdit
from PySide6.QtCore import Signal, QTimer


class ImageDescriptionPanel(QWidget):
    """
    底部描述输入面板。
    400ms 防抖：用户停止输入 400ms 后才发射 description_updated 信号。
    """

    description_updated = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMaximumHeight(120)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 4)

        label = QLabel("📝 图片全局语义描述：")
        label.setStyleSheet("font-weight: bold; font-size: 12px;")
        layout.addWidget(label)

        self._text_edit = QTextEdit()
        self._text_edit.setPlaceholderText("请输入对该图片的全局描述（例如：白色的狗，正在跑着...）")
        self._text_edit.setMaximumHeight(70)
        layout.addWidget(self._text_edit)

        # 防抖定时器
        self._debounce_timer = QTimer(self)
        self._debounce_timer.setSingleShot(True)
        self._debounce_timer.setInterval(400)  # 400ms 防抖
        self._debounce_timer.timeout.connect(self._emit_description)

        # 绑定文本变化
        self._text_edit.textChanged.connect(self._on_text_changed)

    def _on_text_changed(self):
        """文本改变时重置防抖定时器"""
        self._debounce_timer.start()

    def _emit_description(self):
        """防抖定时器超时，发射更新信号"""
        text = self._text_edit.toPlainText().strip()
        self.description_updated.emit(text)

    def set_description_text(self, text: str):
        """
        切换图片时更新输入框内容。
        临时阻塞信号防止触发防抖更新。
        """
        self._text_edit.blockSignals(True)
        self._text_edit.setPlainText(text if text else "")
        self._text_edit.blockSignals(False)

    def get_text(self) -> str:
        """获取当前文本输入框内容（去前后空白）"""
        return self._text_edit.toPlainText().strip()
