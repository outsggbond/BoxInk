"""YOLO 模型训练模块 —— 支持微调预训练模型.

本模块提供 YOLO 模型的微调训练能力，允许用户在标注数据上
继续训练预训练模型，提高特定场景下的检测精度。

**训练流程**：
    1. 数据准备：将 BoxInk 标注转换为 YOLO 训练格式
    2. 配置生成：生成 dataset.yaml 配置文件
    3. 模型加载：加载预训练 YOLO 模型
    4. 微调训练：在标注数据上继续训练
    5. 模型导出：导出训练后的 ONNX 模型

**依赖**：
    - ultralytics: YOLO 训练框架
    - torch: PyTorch 深度学习框架

**使用示例**：
    from ai.trainer import YoloTrainer

    trainer = YoloTrainer(project_config, output_dir)
    trainer.prepare_dataset()
    trainer.train(model_path, epochs=50)
    trainer.export_onnx()
"""

import os
import shutil
from typing import Optional, Callable
from dataclasses import dataclass

from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class TrainingConfig:
    """训练配置.

    Attributes:
        epochs: 训练轮数.
        batch_size: 批次大小.
        learning_rate: 学习率.
        image_size: 输入图像尺寸.
        device: 训练设备 ('cpu', '0', '0,1' 等).
        workers: 数据加载线程数.
        patience: 早停耐心值 (无改善的轮数).
        save_period: 每 N 轮保存一次检查点.
        augment: 是否启用数据增强.
        freeze_layers: 冻结前 N 层 (微调时使用).
    """
    epochs: int = 50
    batch_size: int = 16
    learning_rate: float = 0.01
    image_size: int = 640
    device: str = "cpu"
    workers: int = 4
    patience: int = 20
    save_period: int = 10
    augment: bool = True
    freeze_layers: int = 10


class YoloTrainer:
    """YOLO 模型训练器.

    管理整个训练流程，包括数据准备、训练执行和模型导出。

    Attributes:
        _project: 项目配置.
        _output_dir: 输出目录.
        _config: 训练配置.
        _progress_callback: 进度回调.
    """

    def __init__(
        self,
        project,
        output_dir: str,
        config: Optional[TrainingConfig] = None,
        progress_callback: Optional[Callable] = None,
    ):
        """初始化训练器.

        Args:
            project: ProjectConfig 项目配置.
            output_dir: 输出目录.
            config: 训练配置.
            progress_callback: 进度回调 (epoch, total_epochs, metrics).
        """
        self._project = project
        self._output_dir = output_dir
        self._config = config or TrainingConfig()
        self._progress_callback = progress_callback

        # 创建输出目录
        self._dataset_dir = os.path.join(output_dir, "dataset")
        self._runs_dir = os.path.join(output_dir, "runs")

    def prepare_dataset(self) -> str:
        """准备训练数据集.

        将 BoxInk 标注转换为 YOLO 训练格式：
        - images/: 图片文件
        - labels/: 标注文件 (YOLO 格式)
        - dataset.yaml: 数据集配置

        Returns:
            str: dataset.yaml 文件路径.
        """
        logger.info("准备训练数据集...")

        # 创建目录结构
        for split in ["train", "val"]:
            os.makedirs(os.path.join(self._dataset_dir, split, "images"), exist_ok=True)
            os.makedirs(os.path.join(self._dataset_dir, split, "labels"), exist_ok=True)

        # 获取标签列表
        tags = [tag.name for tag in self._project.tag_library]
        if not tags:
            # 自动从标注中收集标签
            for img in self._project.image_list:
                for ann in img.annotations:
                    if ann.label and ann.label not in tags:
                        tags.append(ann.label)

        # 构建标签索引
        tag_to_idx = {tag: idx for idx, tag in enumerate(tags)}

        # 划分训练集和验证集 (80/20)
        total = len(self._project.image_list)
        train_count = int(total * 0.8)

        train_images = self._project.image_list[:train_count]
        val_images = self._project.image_list[train_count:]

        # 处理图片和标注
        for split, images in [("train", train_images), ("val", val_images)]:
            for img_data in images:
                if not img_data.annotations:
                    continue

                # 复制图片
                src_img = os.path.join(self._project.project_dir, img_data.local_path)
                if not os.path.exists(src_img):
                    continue

                dst_img = os.path.join(
                    self._dataset_dir, split, "images", img_data.name
                )
                shutil.copy2(src_img, dst_img)

                # 生成 YOLO 标注文件
                label_name = os.path.splitext(img_data.name)[0] + ".txt"
                label_path = os.path.join(
                    self._dataset_dir, split, "labels", label_name
                )

                self._write_yolo_label(img_data, tag_to_idx, label_path)

        # 生成 dataset.yaml
        yaml_path = os.path.join(self._dataset_dir, "dataset.yaml")
        self._write_dataset_yaml(tags, yaml_path)

        logger.info("数据集准备完成: %s", self._dataset_dir)
        return yaml_path

    def _write_yolo_label(self, img_data, tag_to_idx: dict, label_path: str) -> None:
        """写入 YOLO 格式标注文件.

        Args:
            img_data: ImageItem 图片数据.
            tag_to_idx: 标签到索引的映射.
            label_path: 输出文件路径.
        """
        if img_data.width <= 0 or img_data.height <= 0:
            return

        lines = []
        for ann in img_data.annotations:
            if not ann.label or ann.label not in tag_to_idx:
                continue

            cls_id = tag_to_idx[ann.label]
            w = img_data.width
            h = img_data.height

            if ann.is_polygon and ann.polygon_points:
                # 多边形格式: class x1 y1 x2 y2 ...
                pts = ann.get_polygon_point_list()
                coords = " ".join(
                    f"{x/w:.6f} {y/h:.6f}" for x, y in pts
                )
                lines.append(f"{cls_id} {coords}")
            else:
                # 矩形格式: class cx cy w h
                cx = (ann.x1 + ann.x2) / 2.0 / w
                cy = (ann.y1 + ann.y2) / 2.0 / h
                bw = (ann.x2 - ann.x1) / w
                bh = (ann.y2 - ann.y1) / h
                lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

        with open(label_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

    def _write_dataset_yaml(self, tags: list, yaml_path: str) -> None:
        """写入 dataset.yaml 配置文件.

        Args:
            tags: 标签列表.
            yaml_path: 输出文件路径.
        """
        abs_dataset = os.path.abspath(self._dataset_dir)
        yaml_content = f"""# BoxInk 自动生成的训练配置
path: {abs_dataset}
train: train/images
val: val/images

nc: {len(tags)}
names: {tags}
"""
        with open(yaml_path, "w", encoding="utf-8") as f:
            f.write(yaml_content)

    def train(self, model_path: str) -> str:
        """执行训练.

        Args:
            model_path: 预训练模型路径 (YOLO .pt 文件).

        Returns:
            str: 训练后的最佳模型路径.

        Raises:
            ImportError: ultralytics 未安装.
            RuntimeError: 训练失败.
        """
        try:
            from ultralytics import YOLO
        except ImportError:
            raise ImportError(
                "训练功能需要安装 ultralytics 库。\n"
                "请运行: pip install ultralytics torch"
            )

        logger.info("开始训练...")

        # 准备数据集
        yaml_path = self.prepare_dataset()

        # 加载模型
        model = YOLO(model_path)

        # 训练参数
        train_args = {
            "data": yaml_path,
            "epochs": self._config.epochs,
            "batch": self._config.batch_size,
            "lr0": self._config.learning_rate,
            "imgsz": self._config.image_size,
            "device": self._config.device,
            "workers": self._config.workers,
            "patience": self._config.patience,
            "save_period": self._config.save_period,
            "project": self._runs_dir,
            "name": "boxink_train",
            "exist_ok": True,
        }

        # 冻结层 (微调时)
        if self._config.freeze_layers > 0:
            train_args["freeze"] = self._config.freeze_layers

        # 执行训练
        try:
            results = model.train(**train_args)

            # 获取最佳模型路径
            best_model = os.path.join(
                self._runs_dir, "boxink_train", "weights", "best.pt"
            )

            if os.path.exists(best_model):
                logger.info("训练完成，最佳模型: %s", best_model)
                return best_model
            else:
                raise RuntimeError("训练完成但未找到最佳模型文件")

        except Exception as e:
            logger.error("训练失败: %s", e)
            raise RuntimeError(f"训练失败: {e}")

    def export_onnx(self, model_path: str, output_path: Optional[str] = None) -> str:
        """导出 ONNX 模型.

        Args:
            model_path: PyTorch 模型路径 (.pt).
            output_path: ONNX 输出路径.

        Returns:
            str: ONNX 模型路径.
        """
        try:
            from ultralytics import YOLO
        except ImportError:
            raise ImportError("导出功能需要安装 ultralytics 库")

        if output_path is None:
            output_path = os.path.join(
                self._output_dir,
                "boxink_model.onnx"
            )

        logger.info("导出 ONNX 模型: %s", output_path)

        model = YOLO(model_path)
        model.export(format="onnx", imgsz=self._config.image_size)

        # ultralytics 导出的文件名
        default_export = model_path.replace(".pt", ".onnx")
        if os.path.exists(default_export) and default_export != output_path:
            shutil.move(default_export, output_path)

        logger.info("ONNX 模型导出完成: %s", output_path)
        return output_path


class TrainingWorker:
    """训练后台工作线程.

    Signals:
        progress: 训练进度 (epoch, total_epochs, metrics_dict).
        finished: 训练完成 (model_path).
        error: 训练错误 (error_message).
    """

    def __init__(
        self,
        project,
        output_dir: str,
        model_path: str,
        config: TrainingConfig,
    ):
        """初始化训练工作线程.

        Args:
            project: 项目配置.
            output_dir: 输出目录.
            model_path: 预训练模型路径.
            config: 训练配置.
        """
        self._project = project
        self._output_dir = output_dir
        self._model_path = model_path
        self._config = config
        self._is_cancelled = False

    def run(self) -> dict:
        """执行训练 (同步).

        Returns:
            dict: 训练结果 {"model_path": str, "epochs": int, "best_map": float}.
        """
        from PySide6.QtCore import Signal

        # 创建进度回调
        def progress_callback(epoch, total, metrics):
            if hasattr(self, 'progress'):
                self.progress.emit(epoch, total, metrics or {})

        try:
            trainer = YoloTrainer(
                self._project,
                self._output_dir,
                self._config,
                progress_callback,
            )

            # 训练
            best_model = trainer.train(self._model_path)

            # 导出 ONNX
            onnx_path = trainer.export_onnx(best_model)

            return {
                "model_path": onnx_path,
                "pt_path": best_model,
                "epochs": self._config.epochs,
            }

        except Exception as e:
            raise RuntimeError(f"训练失败: {e}")

    def cancel(self) -> None:
        """取消训练."""
        self._is_cancelled = True


def check_training_dependencies() -> tuple:
    """检查训练依赖是否安装.

    Returns:
        tuple: (is_available, missing_packages)
    """
    missing = []

    try:
        import torch
    except ImportError:
        missing.append("torch")

    try:
        import ultralytics
    except ImportError:
        missing.append("ultralytics")

    return (len(missing) == 0, missing)
