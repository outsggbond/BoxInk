"""AI 扩展层 —— 标准解耦接口.

供后续自动化标注与语义提炼无缝挂载，包含：
- yolo.py: 预留接口 —— YOLO 目标检测推理
- caption.py: 预留接口 —— VLM 语义描述生成

V1.2 新增模块：
- types.py: 强类型容器 —— Point2D, PolygonResult, TilingConfig, LetterboxResult
- letterbox.py: Letterbox 智能缩放 —— 保持宽高比 + 仿射变换矩阵
- tiling.py: 高分辨率切片引擎 —— 滑动窗口 + Sutherland-Hodgman 多边形裁剪
"""
