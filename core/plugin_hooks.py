"""插件钩子常量定义 —— 标识所有扩展点.

本模块定义 BoxInk 插件系统的所有钩子名称。插件通过 register_hook()
注册回调，主程序在适当时机通过 call_hook() 触发钩子。

**钩子分类**：
    - 项目生命周期：项目打开/保存/创建
    - 图片生命周期：图片加载/切换
    - 标注生命周期：标注创建/修改/删除
    - 导出：导出前后
    - UI 扩展：菜单/工具栏初始化
    - 自定义：插件自定义钩子

**使用示例**：
    # 插件端
    def on_load(self, ctx):
        ctx.register_hook(PluginHooks.IMAGE_LOADED, self._on_image)

    # 主程序端
    self._plugin_manager.call_hook(PluginHooks.IMAGE_LOADED, image_data=img)
"""


class PluginHooks:
    """插件钩子常量定义.

    所有钩子名称使用 UPPER_SNAKE_CASE 命名。
    钩子回调函数的参数通过 **kwargs 传递。
    """

    # ── 项目生命周期 ────────────────────────────────

    PROJECT_OPENED = "project_opened"
    """项目打开后触发.

    Args:
        project (ProjectConfig): 打开的项目配置对象.
    """

    PROJECT_SAVED = "project_saved"
    """项目保存后触发.

    Args:
        project (ProjectConfig): 保存的项目配置对象.
    """

    PROJECT_CREATED = "project_created"
    """项目创建后触发.

    Args:
        project (ProjectConfig): 新创建的项目配置对象.
    """

    # ── 图片生命周期 ────────────────────────────────

    IMAGE_LOADED = "image_loaded"
    """图片加载到画布后触发.

    Args:
        image_data (ImageItem): 加载的图片数据.
        image_path (str): 图片文件路径.
    """

    IMAGE_CHANGED = "image_changed"
    """当前图片切换后触发.

    Args:
        image_data (ImageItem): 新的当前图片数据.
        index (int): 新图片的索引.
    """

    # ── 标注生命周期 ────────────────────────────────

    ANNOTATION_CREATED = "annotation_created"
    """标注创建后触发.

    Args:
        annotation (Annotation): 新创建的标注.
        image_data (ImageItem): 所属图片.
    """

    ANNOTATION_MODIFIED = "annotation_modified"
    """标注修改后触发.

    Args:
        annotation (Annotation): 修改后的标注.
        image_data (ImageItem): 所属图片.
        old_values (dict): 修改前的值.
    """

    ANNOTATION_DELETED = "annotation_deleted"
    """标注删除后触发.

    Args:
        annotation (Annotation): 被删除的标注.
        image_data (ImageItem): 所属图片.
    """

    # ── 导出 ────────────────────────────────────────

    BEFORE_EXPORT = "before_export"
    """导出前触发.

    Args:
        project (ProjectConfig): 项目配置.
        formats (list): 导出格式列表.
        output_dir (str): 输出目录.
    """

    AFTER_EXPORT = "after_export"
    """导出后触发.

    Args:
        project (ProjectConfig): 项目配置.
        results (dict): 导出结果.
    """

    # ── UI 扩展 ─────────────────────────────────────

    MENU_SETUP = "menu_setup"
    """菜单初始化时触发.

    Args:
        menubar (QMenuBar): 菜单栏对象.
    """

    TOOLBAR_SETUP = "toolbar_setup"
    """工具栏初始化时触发.

    Args:
        toolbar (QToolBar): 工具栏对象.
    """

    # ── 自定义 ──────────────────────────────────────

    CUSTOM = "custom"
    """自定义钩子，插件可自行定义和触发.

    Args:
        name (str): 自定义钩子名称.
        data (any): 自定义数据.
    """
