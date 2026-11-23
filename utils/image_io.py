"""OpenCV 图像读写（Unicode 路径安全）。

``cv2.imread`` / ``cv2.imwrite`` 在 Windows 上走 ANSI 的 ``fopen``，遇到中文等
非 ASCII 路径会**静默失败**：读返回 ``None``、写返回 ``False``。本项目所在
目录本身就含中文（``大创-基于机器视觉的...``），GUI 文件对话框返回的又是绝对
路径，因此所有面向用户的图像读写都必须走这里。

实现是 ``np.fromfile`` + ``cv2.imdecode`` / ``cv2.imencode`` + ``ndarray.tofile``，
这两组接口按字节读写，不经过 ANSI 路径转换。
"""

import os

import cv2
import numpy as np


def imread_unicode(path, flags: int = cv2.IMREAD_COLOR):
    """读取图像，支持中文等非 ASCII 路径。

    行为与 ``cv2.imread`` 对齐：读不到时返回 ``None``，不抛异常。
    """
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except (OSError, ValueError):
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def imwrite_unicode(path, image, params=None) -> bool:
    """写出图像，支持中文等非 ASCII 路径。

    Returns:
        是否写入成功。写不进去时返回 ``False``，与 ``cv2.imwrite`` 语义一致。
    """
    ext = os.path.splitext(str(path))[1]
    if not ext:
        return False
    try:
        ok, buf = cv2.imencode(ext, image, params or [])
    except cv2.error:
        return False
    if not ok:
        return False
    try:
        buf.tofile(str(path))
    except OSError:
        return False
    return True
