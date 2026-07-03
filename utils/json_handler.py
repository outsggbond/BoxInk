"""项目序列化引擎 —— DataClass 与 JSON 的高性能嵌套互转.

实现 ProjectConfig 及其嵌套的 ImageItem、Annotation、TagDefinition 等
dataclass 对象与标准 JSON 之间的无损序列化和反序列化。序列化结果保持
缩进规范的 JSON 文本，反序列化结果维持原有的强类型 dataclass 实例。

核心函数：
    save_project(project, json_path)
        将 ProjectConfig 对象无损序列化为 JSON 文件。
        使用原子性写入策略：
        1. 将数据写入 .tmp 临时文件
        2. fsync 强制刷盘
        3. 校验写入字节完整性
        4. os.replace() 原子性覆盖原文件（防止崩溃导致数据损坏）

    load_project(json_path) → Optional[ProjectConfig]
        从 JSON 文件反序列化为完整的 ProjectConfig 嵌套对象。
        所有子对象保持其 dataclass 类型，而非散装 dict。
        容错：文件不存在/损坏/格式不符均返回 None。

辅助序列化函数：
    annotation_to_json(annotation) → str
        单个 Annotation → JSON 字符串
    annotation_from_json(json_str) → Optional[Annotation]
        JSON 字符串 → Annotation 实例

    tag_library_to_json(tags) → str
        TagDefinition 列表 → 格式化 JSON 字符串
    tag_library_from_json(json_str) → list
        JSON 字符串 → TagDefinition 列表

设计原则：
    - 所有 dataclass 通过自身的 to_dict()/from_dict() 完成序列化契约
    - 绝对禁止跨层直接传递散装 dict
    - 异常安全：任何环节失败均不破坏现有文件
"""

import json
import os
from typing import Optional

from data.project import ProjectConfig
from data.image import ImageItem
from data.annotation import Annotation
from data.tag import TagDefinition


def save_project(project: ProjectConfig, json_path: str) -> None:
    """将 ProjectConfig 对象无损序列化为缩进规范的 JSON 文件.

    使用原子性写入策略：先将数据写入 .tmp 临时文件，校验写入完整性后，
    通过 os.replace() 瞬间覆盖原文件，防止写入过程中程序崩溃导致原文件损坏.

    Args:
        project: 完整的 ProjectConfig 强类型对象.
        json_path: 目标 JSON 文件的绝对路径.

    Raises:
        IOError: 当目标目录不可写或磁盘空间不足时触发.
    """
    data = project.to_dict()
    dir_path = os.path.dirname(json_path)

    if dir_path:
        os.makedirs(dir_path, exist_ok=True)

    json_text = json.dumps(data, ensure_ascii=False, indent=2)

    # 原子性写入：先写 .tmp，校验后替换
    tmp_path = json_path + ".tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            f.write(json_text)
            f.flush()
            os.fsync(f.fileno())

        # 校验写入完整性
        with open(tmp_path, "r", encoding="utf-8") as f:
            verified = f.read()
        if len(verified) != len(json_text):
            raise IOError(f"JSON 写入校验失败: 预期 {len(json_text)} 字节, 实际 {len(verified)} 字节")

        os.replace(tmp_path, json_path)
    except Exception:
        # 清理残留的临时文件
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def load_project(json_path: str) -> Optional[ProjectConfig]:
    """从 JSON 文件读取并反序列化为完整的 ProjectConfig 嵌套对象.

    所有子对象（ImageItem, Annotation, TagDefinition）保持其 dataclass 类型，
    而非散装 dict. 若文件损坏或格式不符，返回 None.

    Args:
        json_path: JSON 文件的绝对路径.

    Returns:
        Optional[ProjectConfig]: 反序列化后的强类型项目配置对象；
            若文件不存在或格式损坏则返回 None.
    """
    if not os.path.exists(json_path):
        return None

    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError, UnicodeDecodeError):
        return None

    if not isinstance(data, dict):
        return None

    # 确保 project_dir 已记录
    if "project_dir" not in data or not data["project_dir"]:
        data["project_dir"] = os.path.dirname(json_path)

    try:
        project = ProjectConfig.from_dict(data)
    except (KeyError, TypeError, ValueError):
        return None

    return project


def annotation_to_json(annotation: Annotation) -> str:
    """将单个 Annotation 对象序列化为 JSON 字符串.

    Args:
        annotation: Annotation 强类型实例.

    Returns:
        str: JSON 字符串.
    """
    return json.dumps(annotation.to_dict(), ensure_ascii=False)


def annotation_from_json(json_str: str) -> Optional[Annotation]:
    """从 JSON 字符串反序列化为 Annotation 对象.

    Args:
        json_str: JSON 字符串.

    Returns:
        Optional[Annotation]: Annotation 实例，解析失败返回 None.
    """
    try:
        data = json.loads(json_str)
        return Annotation.from_dict(data)
    except (json.JSONDecodeError, KeyError, TypeError):
        return None


def tag_library_to_json(tags: list) -> str:
    """将标签库列表序列化为 JSON 字符串.

    Args:
        tags: TagDefinition 列表.

    Returns:
        str: JSON 字符串.
    """
    return json.dumps([t.to_dict() for t in tags], ensure_ascii=False, indent=2)


def tag_library_from_json(json_str: str) -> list:
    """从 JSON 字符串反序列化为 TagDefinition 列表.

    Args:
        json_str: JSON 字符串.

    Returns:
        list: TagDefinition 实例列表.
    """
    try:
        data = json.loads(json_str)
        return [TagDefinition.from_dict(t) for t in data]
    except (json.JSONDecodeError, KeyError, TypeError):
        return []
