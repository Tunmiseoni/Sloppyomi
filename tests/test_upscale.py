import numpy as np
import pytest
import torch

from sloppyomi.upscale import _layout, upscale_array


class NearestModel:
    """Stand-in for a spandrel model: nearest-neighbour upscale on the CPU."""

    device = torch.device("cpu")
    dtype = torch.float32

    def __init__(self, scale: int):
        self.scale = scale

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.interpolate(x, scale_factor=self.scale, mode="nearest")


@pytest.mark.parametrize("length", [1, 100, 512, 513, 800, 1000, 1300, 32028])
@pytest.mark.parametrize("tile,overlap", [(512, 128), (768, 128), (256, 64)])
def test_layout_covers_with_overlap(length, tile, overlap):
    size, starts = _layout(length, tile, overlap)
    assert size <= tile
    assert starts[0] == 0
    assert starts[-1] + size == length
    for a, b in zip(starts, starts[1:], strict=False):
        assert size - (b - a) >= overlap


def test_layout_avoids_near_double_coverage():
    # 800 px with 768 px tiles: two ~464 px tiles, not two 768 px tiles.
    size, starts = _layout(800, 768, 128)
    assert len(starts) == 2
    assert size * 2 < 800 * 1.2


@pytest.mark.parametrize("shape", [(37, 53, 3), (300, 90, 1), (1000, 70, 3)])
@pytest.mark.parametrize("scale", [1, 2, 4])
def test_tiled_matches_untiled(shape, scale):
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, shape, dtype=np.uint8)
    model = NearestModel(scale)
    expected = img.repeat(scale, axis=0).repeat(scale, axis=1)

    out, tiles, _ = upscale_array(model, img, tile=64, overlap=16)

    assert out.shape == expected.shape
    np.testing.assert_array_equal(out, expected)
    assert tiles >= 1


def test_overlap_too_large():
    with pytest.raises(ValueError):
        upscale_array(NearestModel(2), np.zeros((8, 8, 3), np.uint8), tile=64, overlap=32)
