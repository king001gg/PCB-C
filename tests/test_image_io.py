"""Unicode 路径图像读写测试。

背景：``cv2.imread`` / ``cv2.imwrite`` 在 Windows 上走 ANSI fopen，遇到中文
路径会静默失败。本项目目录本身含中文，GUI 文件对话框又返回绝对路径，故
所有面向用户的读写都走 ``utils.image_io``。
"""

import cv2
import numpy as np
import pytest

from utils.image_io import imread_unicode, imwrite_unicode


@pytest.fixture
def color_image():
    """一张可辨认的三通道测试图（BGR 顺序）。"""
    img = np.zeros((8, 8, 3), dtype=np.uint8)
    img[:, :, 0] = 10
    img[:, :, 1] = 20
    img[:, :, 2] = 30
    img[0, 0] = (1, 2, 3)
    return img


class TestRead:

    def test_reads_chinese_filename(self, tmp_path, color_image):
        path = tmp_path / "中文目录" / "喷砂试样_甲.png"
        path.parent.mkdir()
        assert imwrite_unicode(str(path), color_image)

        loaded = imread_unicode(str(path))

        assert loaded is not None
        assert np.array_equal(loaded, color_image)

    def test_missing_file_returns_none_instead_of_raising(self, tmp_path):
        assert imread_unicode(str(tmp_path / "不存在.png")) is None

    def test_directory_returns_none_instead_of_raising(self, tmp_path):
        assert imread_unicode(str(tmp_path)) is None


class TestWrite:

    def test_writes_into_chinese_directory(self, tmp_path, color_image):
        path = tmp_path / "中文输出" / "结果.bmp"
        path.parent.mkdir()

        assert imwrite_unicode(str(path), color_image) is True
        assert path.is_file() and path.stat().st_size > 0
        assert np.array_equal(imread_unicode(str(path)), color_image)

    def test_returns_false_when_extension_is_missing(self, tmp_path,
                                                     color_image):
        assert imwrite_unicode(str(tmp_path / "无扩展名"), color_image) is False

    def test_returns_false_when_directory_does_not_exist(self, tmp_path,
                                                         color_image):
        assert imwrite_unicode(
            str(tmp_path / "不存在" / "结果.png"), color_image
        ) is False
