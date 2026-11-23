"""PCB Defect Detection — utility modules.

``utils.patches`` / ``utils.detector`` 依赖 torch / ultralytics（可选依赖），
这里**刻意不在包导入时 eager import**。否则任何 ``from utils.validators import ...``
（GUI 启动路径就要用）都会连带导入 torch —— 没装 torch 的机器上连
``python main.py`` 都起不来。需要时通过下面的 ``__getattr__`` 懒加载。
"""

from utils.preprocess import enhance_contrast, denoise, resize_image

__all__ = [
    "apply_patches",
    "PCBDefectDetector",
    "enhance_contrast",
    "denoise",
    "resize_image",
]


def __getattr__(name):
    """PEP 562：只在真正访问时才导入依赖 torch 的模块。"""
    if name == "apply_patches":
        from utils.patches import apply_patches
        return apply_patches
    if name == "PCBDefectDetector":
        from utils.detector import PCBDefectDetector
        return PCBDefectDetector
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
