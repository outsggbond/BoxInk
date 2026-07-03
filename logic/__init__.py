"""逻辑层 —— 业务状态机与核心调度层.

处理命令分发与业务流转，包含：
- manager.py: 状态管理器 (ProjectManager)
- command.py: 命令模式实现 (Undo/Redo)
- export.py: 多格式导出器 (YOLO/VOC/COCO)
- tag_manager.py: 标签总线
- autosave.py: 定时器持久化服务
- preprocess.py: 图像预处理管线 —— 旋转/镜像 + 标注坐标同步
- quality.py: 标注质量检测引擎 —— 自动扫描异常标注生成 QA 报告
"""
