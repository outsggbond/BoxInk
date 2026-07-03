"""BoxInk 全局常量定义.

本模块定义项目中使用的全局常量，避免魔法数字散布在代码中。

**使用方式**：
    from utils.constants import MAX_UNDO_STEPS, DEFAULT_CONF_THRESHOLD

**分类**：
    - UI 相关常量
    - 标注相关常量
    - AI 推理相关常量
    - 导出相关常量
    - 自动保存相关常量
"""


# ═══════════════════════════════════════════════════════════
#  UI 常量
# ═══════════════════════════════════════════════════════════

# 窗口默认尺寸
DEFAULT_WINDOW_WIDTH = 1280
DEFAULT_WINDOW_HEIGHT = 800

# 标注框控制点大小 (像素)
HANDLE_SIZE = 8
HANDLE_HALF = HANDLE_SIZE // 2

# 标注框最小尺寸 (像素)
MIN_ANNOTATION_SIZE = 5

# 画笔笔迹宽度 (像素)
BRUSH_STROKE_WIDTH = 16

# 十字准星透明度
CROSSHAIR_ALPHA = 100

# 网格线间距 (像素)
GRID_STEP = 100

# 像素级网格触发缩放倍率
PIXEL_GRID_ZOOM_THRESHOLD = 8.0

# 吸附对齐网格大小 (像素)
SNAP_GRID_SIZE = 10

# 标签字体大小 (磅)
DEFAULT_LABEL_FONT_SIZE = 10

# 标签背景透明度 (0-255)
DEFAULT_LABEL_BG_ALPHA = 220

# 标注框填充透明度 (0-255)
DEFAULT_ANNOTATION_FILL_ALPHA = 40

# 控制点圆角半量
CORNER_RADIUS = 6


# ═══════════════════════════════════════════════════════════
#  标注相关常量
# ═══════════════════════════════════════════════════════════

# 最大撤销步数
MAX_UNDO_STEPS = 100

# 最近使用标签数量
MAX_RECENT_LABELS = 5

# 操作历史记录数量
MAX_HISTORY_ENTRIES = 20

# 标注版本历史数量
MAX_ANNOTATION_VERSIONS = 3

# 最近项目数量
MAX_RECENT_PROJECTS = 10


# ═══════════════════════════════════════════════════════════
#  AI 推理相关常量
# ═══════════════════════════════════════════════════════════

# YOLO 默认置信度阈值
DEFAULT_CONF_THRESHOLD = 0.25

# YOLO 默认 IOU 阈值 (NMS)
DEFAULT_IOU_THRESHOLD = 0.45

# YOLO 默认输入尺寸
DEFAULT_INPUT_SIZE = 640

# GrabCut 最小涂抹面积
MIN_GRABCT_AREA = 100

# 颜色自动标注颜色容差
COLOR_TOLERANCE = 30

# 颜色自动标注最小轮廓面积
MIN_COLOR_CONTOUR_AREA = 100


# ═══════════════════════════════════════════════════════════
#  导出相关常量
# ═══════════════════════════════════════════════════════════

# 默认标签名 (空标签时使用)
DEFAULT_LABEL = "unknown"

# COCO 标注 ID 起始值
COCO_ANNOTATION_ID_START = 1

# VOC XML 缩进
VOC_XML_INDENT = "  "

# 训练集比例范围
MIN_SPLIT_RATIO = 0.5
MAX_SPLIT_RATIO = 0.95
DEFAULT_SPLIT_RATIO = 0.8


# ═══════════════════════════════════════════════════════════
#  自动保存相关常量
# ═══════════════════════════════════════════════════════════

# 默认自动保存间隔 (毫秒)
DEFAULT_AUTOSAVE_INTERVAL_MS = 3000

# 缩略图尺寸 (像素)
THUMBNAIL_SIZE = 24

# 缩略图生成延迟 (毫秒)
THUMBNAIL_DELAY_MS = 500


# ═══════════════════════════════════════════════════════════
#  文件相关常量
# ═══════════════════════════════════════════════════════════

# 支持的图片格式
SUPPORTED_IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp")

# 项目配置文件名
PROJECT_CONFIG_FILENAME = "project.json"

# 标签库文件名
TAG_LIBRARY_FILENAME = "tag_library.json"


# ═══════════════════════════════════════════════════════════
#  统计相关常量
# ═══════════════════════════════════════════════════════════

# 条形图高度 (像素)
BAR_HEIGHT = 22

# 条形图间距 (像素)
BAR_GAP = 6

# 条形图左侧边距 (像素)
MARGIN_LEFT = 120

# 条形图右侧边距 (像素)
MARGIN_RIGHT = 40

# 条形图顶部边距 (像素)
MARGIN_TOP = 10

# 饼图大小 (像素)
PIE_SIZE = 80


# ═══════════════════════════════════════════════════════════
#  测量相关常量
# ═══════════════════════════════════════════════════════════

# 测量线颜色
MEASURE_LINE_COLOR = (0, 255, 255)  # 青色

# 箭头长度 (像素)
ARROW_LENGTH = 15

# 箭头角度 (弧度)
ARROW_ANGLE = 3.14159 / 6  # 30度


# ═══════════════════════════════════════════════════════════
#  验证相关常量
# ═══════════════════════════════════════════════════════════

# 最小标注面积 (像素²)
MIN_ANNOTATION_AREA = 1.0

# 最大重叠 IOU 阈值
MAX_OVERLAP_IOU = 0.8
