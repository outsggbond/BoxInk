"""数据层 —— 强类型实体模型.

作为内存中唯一可信数据源 (Single Source of Truth)，包含：
- project.py: 项目配置模型
- image.py: 图像元数据模型
- annotation.py: 矢量标注框模型（V1.2: 支持多边形 polygon_points）
- tag.py: 标签定义模型
- dataset_compiler.py: V1.2 数据集编译器 —— YOLO 分割 / 掩膜导出
"""
