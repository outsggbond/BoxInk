"""Tests for utils.image_utils pure utility functions.

Covers:
    - compute_downsample_size: downscaling large images and passthrough for small
    - needs_downsample: threshold-based boolean check
    - compute_scale_factor: origin-to-viewport ratio
    - build_gaussian_pyramid_levels: progressive halving until min_dim
    - compute_clahe_clip_limit: normalized clip limit
    - pad_to_square: letterbox padding for wide, tall, and square images
"""

import pytest

from utils.image_utils import (
    compute_downsample_size,
    needs_downsample,
    compute_scale_factor,
    build_gaussian_pyramid_levels,
    compute_clahe_clip_limit,
    pad_to_square,
)


# ---------------------------------------------------------------------------
# compute_downsample_size
# ---------------------------------------------------------------------------

class TestComputeDownsampleSize:

    def test_compute_downsample_size_large(self):
        """8000x6000 with max_dim=2000 should scale proportionally."""
        w, h = compute_downsample_size(8000, 6000, max_dim=2000)
        assert w == 2000
        assert h == 1500

    def test_compute_downsample_size_small(self):
        """1000x800 is already within max_dim; dimensions must not change."""
        w, h = compute_downsample_size(1000, 800, max_dim=2000)
        assert w == 1000
        assert h == 800

    def test_compute_downsample_size_tall_image(self):
        """A tall image (3000x6000) should scale the long side to max_dim."""
        w, h = compute_downsample_size(3000, 6000, max_dim=2000)
        assert w == 1000
        assert h == 2000


# ---------------------------------------------------------------------------
# needs_downsample
# ---------------------------------------------------------------------------

class TestNeedsDownsample:

    def test_needs_downsample_true(self):
        """5000x3000 exceeds the 4000 threshold."""
        assert needs_downsample(5000, 3000) is True

    def test_needs_downsample_false(self):
        """2000x1000 is within the 4000 threshold."""
        assert needs_downsample(2000, 1000) is False

    def test_needs_downsample_at_threshold(self):
        """Exactly at 4000 should return False (not strictly greater)."""
        assert needs_downsample(4000, 3000) is False

    def test_needs_downsample_just_above_threshold(self):
        """4001 should trigger downsample."""
        assert needs_downsample(4001, 3000) is True


# ---------------------------------------------------------------------------
# compute_scale_factor
# ---------------------------------------------------------------------------

class TestComputeScaleFactor:

    def test_compute_scale_factor(self):
        """4000 original / 2000 viewport = 2.0."""
        assert compute_scale_factor(4000, 2000) == 2.0

    def test_compute_scale_factor_one_to_one(self):
        """Same width means scale factor of 1.0."""
        assert compute_scale_factor(1920, 1920) == 1.0


# ---------------------------------------------------------------------------
# build_gaussian_pyramid_levels
# ---------------------------------------------------------------------------

class TestBuildGaussianPyramidLevels:

    def test_build_pyramid_levels(self):
        """Each level should halve the previous dimensions until min_dim."""
        levels = build_gaussian_pyramid_levels(4000, 3000, min_dim=256)

        # First level is the original size
        assert levels[0] == (4000, 3000)

        # Each subsequent level is half the previous
        for i in range(1, len(levels)):
            prev_w, prev_h = levels[i - 1]
            curr_w, curr_h = levels[i]
            assert curr_w == max(1, prev_w // 2)
            assert curr_h == max(1, prev_h // 2)

        # The smallest level's minimum side should be <= min_dim
        last_w, last_h = levels[-1]
        assert min(last_w, last_h) <= 256

    def test_build_pyramid_levels_small_image(self):
        """An image already below min_dim yields a single level."""
        levels = build_gaussian_pyramid_levels(200, 150, min_dim=256)
        assert levels == [(200, 150)]

    def test_build_pyramid_levels_exact_min(self):
        """When smallest side equals min_dim, no further levels are added."""
        levels = build_gaussian_pyramid_levels(512, 256, min_dim=256)
        # 256 == min_dim, so the while condition (min > min_dim) is False
        assert levels == [(512, 256)]


# ---------------------------------------------------------------------------
# compute_clahe_clip_limit
# ---------------------------------------------------------------------------

class TestComputeClaheClipLimit:

    def test_compute_clahe_clip_limit(self):
        """2.0 / 256 = 0.0078125."""
        result = compute_clahe_clip_limit(hist_size=256, clip_limit=2.0)
        assert result == pytest.approx(0.0078125)

    def test_compute_clahe_clip_limit_custom(self):
        """Custom values: 4.0 / 512 = 0.0078125."""
        result = compute_clahe_clip_limit(hist_size=512, clip_limit=4.0)
        assert result == pytest.approx(4.0 / 512)

    def test_compute_clahe_clip_limit_zero_clip(self):
        """Zero clip_limit returns 0.0."""
        result = compute_clahe_clip_limit(hist_size=256, clip_limit=0.0)
        assert result == 0.0


# ---------------------------------------------------------------------------
# pad_to_square
# ---------------------------------------------------------------------------

class TestPadToSquare:

    def test_pad_to_square_wide(self):
        """800x600: pad top and bottom by 100 each to reach 800x800."""
        assert pad_to_square(800, 600) == (0, 100, 0, 100)

    def test_pad_to_square_tall(self):
        """600x800: pad left and right by 100 each to reach 800x800."""
        assert pad_to_square(600, 800) == (100, 0, 100, 0)

    def test_pad_to_square_already_square(self):
        """640x640 needs no padding."""
        assert pad_to_square(640, 640) == (0, 0, 0, 0)

    def test_pad_to_square_odd_difference(self):
        """Odd padding difference: 700x500 → 200 total height padding,
        split 100/100."""
        assert pad_to_square(700, 500) == (0, 100, 0, 100)

    def test_pad_to_square_odd_width(self):
        """501x500: 1 pixel of height padding, split 0 top / 1 bottom."""
        assert pad_to_square(501, 500) == (0, 0, 0, 1)
