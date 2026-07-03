"""ai.tiling.TilingEngine 测试 —— 滑动窗口切片与标注裁剪.

基础测试不依赖 cv2；使用 numpy 生成测试图像.
"""

import pytest
import numpy as np

from ai.types import TilingConfig
from ai.tiling import TilingEngine, TileResult


@pytest.fixture
def default_engine():
    """默认配置 (640, 0.2) 的切片引擎."""
    return TilingEngine(TilingConfig(window_size=640, overlap_ratio=0.2))


@pytest.fixture
def small_engine():
    """小窗口配置，便于构造简单测试场景."""
    return TilingEngine(TilingConfig(window_size=100, overlap_ratio=0.0))


class TestTilingStride:
    """步长计算测试."""

    def test_stride_calculation(self, default_engine):
        """window_size=640, overlap=0.2 → stride=512."""
        assert default_engine.stride == 512

    def test_stride_zero_overlap(self, small_engine):
        """overlap=0 → stride == window_size."""
        assert small_engine.stride == 100

    def test_stride_custom(self):
        """自定义参数验证."""
        engine = TilingEngine(TilingConfig(window_size=500, overlap_ratio=0.25))
        assert engine.stride == int(500 * 0.75)  # 375


class TestTileGrid:
    """get_tile_grid 网格计算测试."""

    def test_tile_grid_basic(self, default_engine):
        """1280x1280, window=640, stride=512 → 大约 (3, 3)."""
        cols, rows = default_engine.get_tile_grid(1280, 1280)
        # ceil((1280-640)/512) + 1 = ceil(1.25) + 1 = 2 + 1 = 3
        assert cols == 3
        assert rows == 3

    def test_tile_grid_exact_multiple(self):
        """图像恰好是 window 整数倍 → (2, 2)."""
        engine = TilingEngine(TilingConfig(window_size=640, overlap_ratio=0.0))
        cols, rows = engine.get_tile_grid(1280, 1280)
        assert cols == 2
        assert rows == 2

    def test_tile_grid_single_tile(self, default_engine):
        """图像 <= window → (1, 1)."""
        cols, rows = default_engine.get_tile_grid(640, 640)
        assert cols == 1
        assert rows == 1


class TestTilePositions:
    """generate_tile_positions 位置计算测试."""

    def test_tile_positions_covers_full_image(self, default_engine):
        """所有 tile 位置并集覆盖 [0, W] x [0, H]."""
        W, H = 1280, 1280
        positions = default_engine.generate_tile_positions(W, H)

        xs = sorted(set(x for _, _, x, _ in positions))
        ys = sorted(set(y for _, _, _, y in positions))

        # 第一个 tile 从 (0,0) 开始
        assert xs[0] == 0
        assert ys[0] == 0

        # 最后一个 tile 的右边界 >= W, 下边界 >= H
        last_x = max(x for _, _, x, _ in positions)
        last_y = max(y for _, _, _, y in positions)
        win = default_engine.config.window_size
        assert last_x + win >= W
        assert last_y + win >= H

    def test_tile_positions_last_stretches_to_edge(self, default_engine):
        """最后一个 tile 位置贴到右/下边缘."""
        W, H = 1000, 800
        positions = default_engine.generate_tile_positions(W, H)
        win = default_engine.config.window_size

        last_x = max(x for _, _, x, _ in positions)
        last_y = max(y for _, _, _, y in positions)

        assert last_x == W - win
        assert last_y == H - win

    def test_tile_positions_no_negative_offsets(self, default_engine):
        """所有偏移非负."""
        W, H = 1500, 1500
        positions = default_engine.generate_tile_positions(W, H)
        for col, row, x, y in positions:
            assert x >= 0, f"col={col}, row={row}, x={x}"
            assert y >= 0, f"col={col}, row={row}, y={y}"

    def test_tile_positions_small_image(self, default_engine):
        """图像小于 window → 只有一个 tile 在 (0,0)."""
        positions = default_engine.generate_tile_positions(320, 320)
        assert len(positions) == 1
        col, row, x, y = positions[0]
        assert col == 0
        assert row == 0
        # 对于小于 window 的图像，偏移可能为负，但 get_tile_grid 返回 (1,1)
        # generate_tile_positions 内部会将 start 贴到 (W-win, H-win)
        # 320 - 640 = -320，此处验证不会出错即可


class TestGenerateTiles:
    """generate_tiles 生成器测试."""

    def test_generate_tiles_yields_correct_count(self, default_engine):
        """生成的 tile 数量 == cols * rows."""
        W, H = 1280, 1280
        cols, rows = default_engine.get_tile_grid(W, H)
        img = np.zeros((H, W, 3), dtype=np.uint8)

        tiles = list(default_engine.generate_tiles(img))
        assert len(tiles) == cols * rows

    def test_tile_image_size_always_window_size(self, default_engine):
        """每个 tile.image.shape == (window_size, window_size, 3)."""
        W, H = 1000, 800
        img = np.zeros((H, W, 3), dtype=np.uint8)

        for tile in default_engine.generate_tiles(img):
            assert tile.image.shape == (640, 640, 3)

    def test_tile_result_fields(self, default_engine):
        """TileResult 包含正确的字段."""
        img = np.zeros((640, 640, 3), dtype=np.uint8)
        tiles = list(default_engine.generate_tiles(img))
        assert len(tiles) == 1

        t = tiles[0]
        assert isinstance(t, TileResult)
        assert t.x_offset == 0
        assert t.y_offset == 0
        assert t.tile_index == (0, 0)
        assert t.bboxes == []
        assert t.polygons == []

    def test_generate_tiles_with_no_annotations(self, default_engine):
        """无标注时 bboxes 和 polygons 均为空列表."""
        img = np.zeros((640, 640, 3), dtype=np.uint8)
        tiles = list(default_engine.generate_tiles(img, bboxes=None, polygons=None))
        for tile in tiles:
            assert tile.bboxes == []
            assert tile.polygons == []


class TestClipBboxes:
    """bbox 裁剪逻辑测试 (通过 generate_tiles 端到端验证)."""

    def test_clip_bboxes_inside(self):
        """bbox 完全在 tile 内部 → 保留."""
        engine = TilingEngine(TilingConfig(window_size=640, overlap_ratio=0.0))
        img = np.zeros((640, 640, 3), dtype=np.uint8)
        bboxes = [(100, 100, 200, 200)]

        tiles = list(engine.generate_tiles(img, bboxes=bboxes))
        assert len(tiles) == 1
        assert len(tiles[0].bboxes) == 1
        assert tiles[0].bboxes[0] == (100, 100, 200, 200)

    def test_clip_bboxes_outside(self):
        """bbox 完全在 tile 外部 → 丢弃."""
        engine = TilingEngine(TilingConfig(window_size=640, overlap_ratio=0.0))
        img = np.zeros((1280, 1280, 3), dtype=np.uint8)
        # bbox 在右下角区域
        bboxes = [(700, 700, 900, 900)]

        tiles = list(engine.generate_tiles(img, bboxes=bboxes))
        # 第一个 tile (0,0)~(640,640) 不应包含该 bbox
        first_tile = [t for t in tiles if t.tile_index == (0, 0)][0]
        assert len(first_tile.bboxes) == 0

    def test_clip_bboxes_partial(self):
        """bbox 部分重叠 → 被裁剪到 tile 边界内."""
        engine = TilingEngine(TilingConfig(window_size=640, overlap_ratio=0.0))
        img = np.zeros((640, 640, 3), dtype=np.uint8)
        # bbox 右侧超出 tile
        bboxes = [(500, 100, 800, 300)]

        tiles = list(engine.generate_tiles(img, bboxes=bboxes))
        assert len(tiles) == 1
        clipped = tiles[0].bboxes
        assert len(clipped) == 1
        x1, y1, x2, y2 = clipped[0]
        # 裁剪后右边界不能超过 640
        assert x2 <= 640
        # 左边界保持不变
        assert x1 == 500
        assert y1 == 100

    def test_clip_bboxes_small_area_discarded(self):
        """面积过小的裁剪残片被丢弃."""
        # min_area_threshold=10000, 裁剪后面积远小于此值
        engine = TilingEngine(
            TilingConfig(window_size=640, overlap_ratio=0.0, min_area_threshold=10000)
        )
        img = np.zeros((640, 640, 3), dtype=np.uint8)
        # bbox 刚触碰边缘，裁剪后面积很小
        bboxes = [(638, 100, 800, 200)]

        tiles = list(engine.generate_tiles(img, bboxes=bboxes))
        assert len(tiles[0].bboxes) == 0  # 被丢弃
