"""图文描述自动生成接口 —— 多模态模型预留集成点.

为 BoxInk 图像标注工作流提供自然语言描述自动生成能力。当前为预留模块，
后续可在此集成多模态视觉语言模型 (VLM) 或图文描述模型。

计划支持的模型方向：
    - BLIP-2 / BLIP-3: Salesforce 图文理解模型
    - LLaVA / LLaVA-NeXT: 多模态对话模型
    - GIT: Microsoft 生成式图文 Transformer
    - Qwen-VL: 通义千问视觉语言模型

预期接口:
    def generate_caption(image: np.ndarray) → str
        输入 BGR 图像，返回自然语言描述字符串。

    def batch_generate(images: List[np.ndarray]) → List[str]
        批量生成描述，支持 GPU 批处理加速。

预期集成点:
    - 自动填充 ImageItem.description 字段
    - 辅助标注人员理解图像内容
    - 为图像检索和索引提供语义标签
"""

# 后续可在此实现：
# - 加载 BLIP / LLaVA 等多模态模型
# - 对图片生成自然语言描述
# - 自动填充 ImageItem.description
