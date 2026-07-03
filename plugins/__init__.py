"""BoxInk 插件目录.

本目录存放 BoxInk 插件。每个插件是一个 Python 模块，文件名以 _plugin.py 结尾。

**插件开发指南**：
    1. 创建文件: plugins/my_plugin.py
    2. 继承 PluginBase
    3. 实现 get_name() 和 get_version()
    4. 在 on_load() 中注册钩子
    5. 重启 BoxInk 或使用插件管理器加载

**示例**：
    from core.plugin_base import PluginBase
    from core.plugin_hooks import PluginHooks

    class MyPlugin(PluginBase):
        def get_name(self):
            return "我的插件"

        def get_version(self):
            return "1.0.0"

        def on_load(self, ctx):
            ctx.register_hook(PluginHooks.IMAGE_LOADED, self._on_image)

        def _on_image(self, image_data, **kwargs):
            print(f"图片加载: {image_data.name}")
"""
