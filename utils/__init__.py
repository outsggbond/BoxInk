"""工具层 —— 纯高内聚无状态函数集.

禁止调用业务层逻辑，包含：
- file_io.py: 磁盘操作
- json_handler.py: JSON 序列化/反序列化
- geometry.py: 几何数学库 —— 旋转、翻转、Letterbox、IoU、多边形面积/质心/掩膜
- image_utils.py: 图像算法工具
- app_config.py: 全局应用配置管理
"""
