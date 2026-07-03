"""ai.letterbox.LetterboxResize 测试 —— 保持宽高比的 Letterbox 缩放与仿射变换.

所有测试依赖 cv2, 若环境不可用则整体跳过.
"""

import pytest

cv2 = pytest.importorskip("cv2", reason="LetterboxResize 依赖 cv2")
import numpy as np

from ai.letterbox import LetterboxResize
from ai.types import LetterboxResult


@pytest.fixture
def resizer():
    """默认 640x640 目标尺寸的 LetterboxResize 实例."""
    return LetterboxResize(target_size=(640, 640))


class TestLetterboxProcess:
    """LetterboxResize.process() 核心方法测试."""

    def test_process_square_image_no_padding(self, resizer):
        """640x640 正方形输入不需要 padding 或缩放."""
        img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        result = resizer.process(img)

        assert isinstance(result, LetterboxResult)
        assert result.image.shape == (640, 640, 3)
        assert result.scale == pytest.approx(1.0)
        assert result.pad_x == 0
        assert result.pad_y == 0

    def test_process_wide_image(self, resizer):
        """1280x640 宽图 → scale=0.5, 上下 padding."""
        img = np.zeros((640, 1280, 3), dtype=np.uint8)
        result = resizer.process(img)

        assert result.scale == pytest.approx(0.5)
        # 缩放后 640x320, 上下各 padding (640-320)/2 = 160
        assert result.pad_y == 160
        assert result.pad_x == 0
        assert result.image.shape == (640, 640, 3)

    def test_process_tall_image(self, resizer):
        """640x1280 高图 → scale=0.5, 左右 padding."""
        img = np.zeros((1280, 640, 3), dtype=np.uint8)
        result = resizer.process(img)

        assert result.scale == pytest.approx(0.5)
        # 缩放后 320x640, 左右各 padding (640-320)/2 = 160
        assert result.pad_x == 160
        assert result.pad_y == 0
        assert result.image.shape == (640, 640, 3)

    def test_output_size_always_matches_target(self, resizer):
        """任意输入尺寸 → 输出始终为 (640, 640, 3)."""
        test_sizes = [
            (100, 100),
            (480, 640),
            (1920, 1080),
            (640, 1280),
            (2000, 500),
            (640, 640),
        ]
        for h, w in test_sizes:
            img = np.zeros((h, w, 3), dtype=np.uint8)
            result = resizer.process(img)
            assert result.image.shape == (640, 640, 3), (
                f"输入 ({h},{w}) 输出 shape={result.image.shape}"
            )

    def test_invalid_channels_raises(self, resizer):
        """单通道图像应抛出 ValueError."""
        img_1ch = np.zeros((640, 640), dtype=np.uint8)
        with pytest.raises(ValueError, match="三通道"):
            resizer.process(img_1ch)

    def test_invalid_4channels_raises(self, resizer):
        """四通道图像应抛出 ValueError."""
        img_4ch = np.zeros((640, 640, 4), dtype=np.uint8)
        with pytest.raises(ValueError, match="三通道"):
            resizer.process(img_4ch)


class TestLetterboxTransformMatrix:
    """仿射变换矩阵属性测试."""

    def test_transform_matrix_shape_and_dtype(self, resizer):
        """transform_matrix 为 2x3 float64."""
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        result = resizer.process(img)

        assert result.transform_matrix.shape == (2, 3)
        assert result.transform_matrix.dtype == np.float64

    def test_transform_matrix_values(self, resizer):
        """transform_matrix 内容为 [[scale, 0, pad_x], [0, scale, pad_y]]."""
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        result = resizer.process(img)

        m = result.transform_matrix
        assert m[0, 0] == pytest.approx(result.scale)
        assert m[0, 1] == pytest.approx(0.0)
        assert m[0, 2] == pytest.approx(float(result.pad_x))
        assert m[1, 0] == pytest.approx(0.0)
        assert m[1, 1] == pytest.approx(result.scale)
        assert m[1, 2] == pytest.approx(float(result.pad_y))


class TestLetterboxCoordinateTransform:
    """坐标变换与逆变换测试."""

    def test_inverse_transform_roundtrip(self, resizer):
        """transform_coordinates → inverse_transform 恢复原始坐标."""
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        result = resizer.process(img)

        original_points = np.array([
            [100.0, 50.0],
            [320.0, 240.0],
            [0.0, 0.0],
            [639.0, 479.0],
        ], dtype=np.float64)

        # 正向变换
        transformed = resizer.transform_coordinates(original_points, result.transform_matrix)
        assert transformed.shape == (4, 2)

        # 逆变换恢复
        recovered = resizer.inverse_transform(transformed, result.transform_matrix)
        np.testing.assert_allclose(recovered, original_points, atol=1e-10)

    def test_transform_coordinates_applies_padding(self, resizer):
        """正向变换应在缩放基础上加上 padding 偏移."""
        img = np.zeros((640, 1280, 3), dtype=np.uint8)
        result = resizer.process(img)
        # scale=0.5, pad_x=0, pad_y=160

        points = np.array([[0.0, 0.0]], dtype=np.float64)
        transformed = resizer.transform_coordinates(points, result.transform_matrix)

        # x' = 0*0.5 + 0 = 0, y' = 0*0.5 + 160 = 160
        assert transformed[0, 0] == pytest.approx(0.0)
        assert transformed[0, 1] == pytest.approx(160.0)
