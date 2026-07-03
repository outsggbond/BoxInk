# BoxInk

**本地化图像标注与多模态语料制作工具**

> 从原始图片到标准训练数据的一站式本地化工作台。数据全程不出本机。

---

## 功能特性

### 标注

- **矩形框标注** — 鼠标拖拽绘制，8 控制点缩放/移动
- **多边形标注** — GrabCut 半自动分割 + 手动顶点编辑，闭合后自动确认
- **椭圆标注** — 拖拽绘制椭圆标注框
- **箭头标注** — 拖拽绘制带箭头的线段
- **线段标注** — 拖拽绘制线段
- **关键点标注** — 点击创建关键点
- **文字标注** — 点击图片添加文字标注
- **AI 自动标注** — 加载 YOLO ONNX 模型，一键推理生成标注框
- **批量自动标注** — 对项目所有图片执行 YOLO 推理
- **颜色自动标注** — 点击图片选择颜色，自动标注同色区域
- **标签管理** — 彩色标签 Chip 直觉式切换，1~9 数字键快速赋值

### 导出

| 格式 | 用途 |
|------|------|
| YOLO Detect / Seg | 目标检测 / 实例分割训练 |
| Pascal VOC XML | 经典目标检测格式 |
| COCO JSON | 通用视觉数据集格式 |
| Caption JSON | 多模态大模型图文对齐语料 |
| HTML 报告 | 可视化统计报告 |
| 可视化图片 | 标注框绘制到图片上 |

- 导出前 **全量校验**：畸形框、越界坐标、自交多边形、空标签一网打尽
- 支持 **反向导入**：从 YOLO / VOC / COCO 格式加载已有标注
- 支持 **复制到剪贴板**：YOLO / VOC / COCO 格式

### 数据处理

- **数据增强** — 翻转、旋转、HSV 抖动、CLAHE、高斯噪声
- **超大图切片** — 滑动窗口切片 + 标注自动裁剪映射
- **图文描述** — 每张图片关联自然语言描述语料
- **亮度/对比度** — 调节图片亮度和对比度
- **图片滤镜** — 模糊、锐化、灰度化、反色
- **智能裁剪** — 裁剪图片到选中标注框区域
- **批量预处理** — 对所有图片执行旋转/翻转

### 模型训练

- **YOLO 微调** — 在标注数据上微调预训练 YOLO 模型
- **自动数据准备** — 自动转换标注为 YOLO 训练格式
- **ONNX 导出** — 训练完成后自动导出 ONNX 模型

### 画布交互

- **十字准星** — 精确标注辅助
- **网格叠加** — 参考网格线
- **像素级网格** — 高倍缩放时自动显示
- **测量工具** — 测量两点间像素距离
- **取色器** — 获取图片像素颜色
- **吸附对齐** — 标注框自动吸附到网格
- **圆角/阴影/渐变** — 标注框视觉效果
- **标签位置** — 上方/下方/左方/右方可调
- **多选标注** — Shift+点击选中多个标注
- **多边形顶点编辑** — 双击多边形编辑顶点

### 工程能力

- **撤销 / 重做** — 100 步 Undo 栈，Command Pattern 保证可逆
- **自动保存** — 可配置间隔无感落盘，原子性写入
- **全链路绝对坐标** — 仅导出时归一化，杜绝坐标系混乱
- **插件架构** — 支持第三方插件扩展
- **标签预设** — 保存/加载标签库模板
- **项目备份** — 一键打包为 .zip
- **项目合并** — 合并两个项目的标注
- **项目对比** — 对比两个项目的差异

---

## 快速开始

### 环境要求

- Python 3.10+
- Windows / macOS / Linux

### 安装

```bash
git clone https://github.com/yourusername/BoxInk.git
cd BoxInk
pip install -r requirements.txt
```

### 运行

```bash
python main.py
```

启动后打开项目目录（含 `images/` 子文件夹），即可开始标注。

### 可选依赖

```bash
# AI 自动标注
pip install onnxruntime

# 图片头信息快速读取
pip install Pillow

# 模型训练
pip install ultralytics torch
```

---

## 快捷键

| 快捷键 | 功能 |
|--------|------|
| `A` / `D` | 上一张 / 下一张图片 |
| `1`~`9` | 快捷标签赋给选中框 |
| `B` | 切换画笔模式 (GrabCut) |
| `H` | 隐藏/显示标注 |
| `F` | 聚焦选中标注框 |
| `C` | 十字准星 |
| `G` | 网格 |
| `M` | 测量模式 |
| `I` | 取色器 |
| `O` | 椭圆模式 |
| `T` | 文字/箭头模式 |
| `L` | 线段模式 |
| `P` | 关键点模式 |
| `Delete` | 删除选中标注 |
| `Enter` | 确认多边形 |
| `Esc` | 取消 |
| `Ctrl+Z` | 撤销 |
| `Ctrl+Y` | 重做 |
| `Ctrl+C` / `V` | 复制 / 粘贴标注框 |
| `Ctrl+Shift+C` | 复制当前标注 (YOLO) |
| `Ctrl+Shift+V` | 粘贴 YOLO 标注 |
| `Ctrl+N` | 新建项目 |
| `Ctrl+O` | 打开项目 |
| `Ctrl+S` | 保存项目 |
| `Ctrl+E` | 导出数据 |
| `Ctrl+I` | 导入图片 |
| `Ctrl+F` | 搜索标注 |
| `Ctrl+G` | 分组标注 |
| `Ctrl+D` | 对比模式 |
| `Ctrl+P` | 幻灯片播放 |
| `Ctrl+0` | 适应窗口 |
| `Ctrl+1` | 原始大小 (1:1) |
| `Ctrl+=` / `-` | 放大 / 缩小 |
| `Ctrl+Shift+X` | 裁剪到选中标注 |
| `Ctrl+Shift+A` | 自动调整选中框 |
| `Ctrl+Shift+N` | 添加批注 |
| `F1` | 快捷键帮助 |
| `F11` | 全屏模式 |
| `空格+拖拽` | 平移画布 |
| `Shift+点击` | 多选标注 |
| `滚轮` | 缩放画布（以光标为中心） |
| `中键拖拽` | 平移画布 |
| `双击多边形` | 编辑顶点 |
| `右键标注` | 上下文菜单 |

---

## 项目结构

```
BoxInk/
├── main.py                  # 程序入口
├── requirements.txt         # 依赖声明
├── core/                    # 插件架构核心
│   ├── plugin_base.py       # 插件基类
│   ├── plugin_manager.py    # 插件管理器
│   ├── plugin_hooks.py      # 钩子定义
│   └── app_context.py       # 应用上下文
├── plugins/                 # 插件目录
│   ├── example_plugin.py    # 示例插件
│   └── plugin_config.json   # 插件配置
├── resources/
│   └── themes.qss           # 暗黑工业风主题样式
├── ui/                      # UI 层 — PySide6 渲染与事件捕获
│   ├── main_window.py       # 主窗口中枢（信号槽枢纽）
│   ├── canvas.py            # 标注画布（矩形 + 多边形 + GrabCut 状态机）
│   ├── sidebar.py           # 图片列表 + 标签管理面板
│   ├── bottom_panel.py      # 底部信息面板
│   ├── statistics_panel.py  # 统计面板
│   └── dialogs.py           # 对话框集合
├── logic/                   # 逻辑层 — 业务计算与流程编排
│   ├── manager.py           # ProjectManager（项目状态核心）
│   ├── command.py           # QUndoCommand 撤销/重做命令
│   ├── export.py            # 四格式导出器（YOLO/VOC/COCO/Caption）
│   ├── import_annotations.py# 反向导入
│   ├── import_service.py    # 导入服务
│   ├── preprocess.py        # 数据增强管线
│   ├── quality.py           # 质量检查
│   ├── dataset_validator.py # 导出前全量校验
│   ├── tag_manager.py       # 标签管理
│   └── autosave.py          # 自动保存守护
├── data/                    # 数据层 — dataclass 模型与序列化
│   ├── project.py           # ProjectConfig
│   ├── image.py             # ImageItem
│   ├── annotation.py        # Annotation（矩形 + 多边形双模式）
│   ├── tag.py               # TagDefinition
│   └── dataset_compiler.py  # 数据集编译器
├── ai/                      # AI 模块
│   ├── yolo.py              # YOLO ONNX 推理
│   ├── caption.py           # 图文描述
│   ├── augmentation.py      # 数据增强
│   ├── tiling.py            # 超大图切片
│   ├── letterbox.py         # Letterbox 预处理
│   ├── grabcut.py           # GrabCut 分割
│   ├── polygon_utils.py     # 多边形工具
│   └── trainer.py           # YOLO 模型训练
└── utils/                   # 工具层 — 纯函数
    ├── file_io.py           # 文件读写
    ├── geometry.py          # 坐标变换与几何计算
    ├── image_utils.py       # 图像工具
    ├── json_handler.py      # JSON 读写（原子性）
    ├── app_config.py        # 全局配置与最近项目
    ├── logger.py            # 统一日志模块
    └── constants.py         # 全局常量定义
```

---

## 架构设计

```
┌─────────────────────────────────────────────┐
│  UI Layer (PySide6)                         │
│  Canvas · Sidebar · Dialogs · MainWindow    │
│  职责：渲染、事件捕获、信号发射              │
├─────────────────────────────────────────────┤
│  Logic Layer (纯 Python)                    │
│  Manager · Export · Import · Validator      │
│  职责：业务计算、数据修改、流程编排          │
│  禁止：import PySide6                       │
├─────────────────────────────────────────────┤
│  Data Layer (dataclass)                     │
│  ProjectConfig · ImageItem · Annotation     │
│  职责：数据模型定义、JSON 序列化             │
│  禁止：Qt 依赖、业务逻辑                    │
├─────────────────────────────────────────────┤
│  Utils Layer (纯函数)                       │
│  file_io · geometry · json_handler          │
│  职责：通用工具、坐标变换、文件操作          │
│  禁止：业务逻辑、UI 依赖                    │
├─────────────────────────────────────────────┤
│  AI Layer                                   │
│  YOLO · GrabCut · Augmentation · Trainer    │
│  职责：模型推理、数据增强、模型训练          │
├─────────────────────────────────────────────┤
│  Core Layer (插件架构)                       │
│  PluginManager · PluginBase · AppContext     │
│  职责：插件加载、钩子管理、扩展点            │
└─────────────────────────────────────────────┘
        单向依赖：UI → Logic → Data → Utils
```

**核心约束**：
- UI 层绝不直接修改 Data 层，所有变更经由 Logic 层的 QUndoCommand
- 5 条内部刷新信号驱动全部 UI 更新
- Worker 线程禁止直接修改 UI 或 Data，统一通过信号槽通信
- 插件通过钩子机制扩展功能，不直接修改核心代码

---

## 插件开发

### 创建插件

```python
# plugins/my_plugin.py
from core.plugin_base import PluginBase
from core.plugin_hooks import PluginHooks

class MyPlugin(PluginBase):
    def get_name(self):
        return "我的插件"

    def get_version(self):
        return "1.0.0"

    def get_description(self):
        return "插件描述"

    def on_load(self, ctx):
        self._ctx = ctx
        ctx.register_hook(PluginHooks.IMAGE_LOADED, self._on_image)

    def _on_image(self, image_data, **kwargs):
        self._ctx.show_status_message(f"加载: {image_data.name}")
```

### 可用钩子

| 钩子 | 触发时机 |
|------|----------|
| `PROJECT_OPENED` | 项目打开后 |
| `PROJECT_SAVED` | 项目保存后 |
| `IMAGE_LOADED` | 图片加载后 |
| `IMAGE_CHANGED` | 图片切换后 |
| `ANNOTATION_CREATED` | 标注创建后 |
| `ANNOTATION_MODIFIED` | 标注修改后 |
| `ANNOTATION_DELETED` | 标注删除后 |
| `BEFORE_EXPORT` | 导出前 |
| `AFTER_EXPORT` | 导出后 |

---

## 与同类工具对比

| 特性 | BoxInk | LabelImg | CVAT | Roboflow |
|------|--------|----------|------|----------|
| 部署方式 | 本地桌面 | 本地桌面 | 本地/服务器 | 云端 SaaS |
| 多边形标注 | ✅ | ✅ | ✅ | ✅ |
| AI 自动标注 | ✅ YOLO ONNX | ❌ | ✅ | ✅ |
| 模型训练 | ✅ YOLO 微调 | ❌ | ❌ | ✅ |
| 数据增强 | ✅ 内置 | ❌ | ❌ | ✅ |
| 超大图切片 | ✅ 内置 | ❌ | 部分 | ❌ |
| 图文描述 | ✅ | ❌ | ❌ | ❌ |
| 导出前校验 | ✅ 全量 | ❌ | ❌ | 部分 |
| 多格式导出 | 4 种 | 2 种 | 多种 | 多种 |
| 数据隐私 | 完全本地 | 完全本地 | 可本地 | 云端 |
| 插件架构 | ✅ | ❌ | ❌ | ❌ |
| 标注统计 | ✅ 丰富 | ❌ | 部分 | ✅ |

---

## 技术栈

| 依赖 | 用途 |
|------|------|
| PySide6 ≥ 6.5 | Qt 6 桌面 UI 框架 |
| OpenCV ≥ 4.8 | 图像读写、GrabCut 分割、掩膜生成 |
| NumPy ≥ 1.24 | 数值计算、数组操作 |
| ONNX Runtime | YOLO ONNX 模型推理（可选） |
| Pillow | 图片头信息快速读取（可选） |
| Ultralytics | YOLO 模型训练（可选） |
| PyTorch | 深度学习框架（可选） |

---

## 许可证

MIT License

---

## 贡献

欢迎提交 Issue 和 Pull Request！

---
