"""Runs a spandrel-loadable upscaling model over an image, in overlapping tiles.

Tiling keeps memory bounded for webtoon strips tens of thousands of pixels tall.
Each tile is run with `overlap` pixels of extra context on every interior side,
and only its centre is kept, so tile edges never reach the output.
"""

import math
import resource
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import spandrel
import torch
from PIL import Image

from sloppyomi import mps_fixes


@dataclass
class Stats:
    seconds: float
    tiles: int
    peak_gpu_mb: float
    peak_rss_mb: float


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_model(
    path: Path, device: torch.device, half: bool = True
) -> spandrel.ImageModelDescriptor:
    if device.type == "mps":
        mps_fixes.apply()
    model = spandrel.ModelLoader().load_from_file(path)
    if not isinstance(model, spandrel.ImageModelDescriptor):
        raise ValueError(f"{path.name} is not a single-image model")
    model.to(device).eval()
    if half and device.type != "cpu":
        if model.supports_half:
            model.half()
        elif model.supports_bfloat16:
            model.bfloat16()
    return model


def verify_tile(model: spandrel.ImageModelDescriptor, image: Image.Image, tile: int) -> float:
    """Run one tile on the model's device and on the CPU in fp32.

    Returns the mean absolute difference in 0-255 units. GPU backends can
    silently return wrong values (see mps_fixes), so this checks a model and
    tile size before trusting a long run. Expect well under 1 for a good result.
    """
    mode = "L" if model.input_channels == 1 else "RGB"
    crop = image.convert(mode).crop((0, 0, min(tile, image.width), min(tile, image.height)))
    arr = np.array(crop)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    reference = spandrel.ModelLoader().load_from_state_dict(model.model.state_dict())
    reference.to("cpu").float().eval()
    got, _, _ = upscale_array(model, arr, tile, 0)
    want, _, _ = upscale_array(reference, arr, tile, 0)
    return float(np.abs(got.astype(np.int16) - want.astype(np.int16)).mean())


def _gpu_mb(device: torch.device) -> float:
    if device.type == "mps":
        return torch.mps.driver_allocated_memory() / 2**20
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated() / 2**20
    return 0.0


def _peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # ru_maxrss is bytes on macOS, kilobytes on Linux.
    return rss / 2**20 if sys.platform == "darwin" else rss / 2**10


def _layout(length: int, tile: int, overlap: int) -> tuple[int, list[int]]:
    """Tile size and start offsets covering [0, length) along one axis.

    Uses the fewest tiles of at most `tile` pixels, then shrinks them to spread
    evenly, so an image just over the tile size isn't processed nearly twice.
    Neighbouring tiles overlap by at least `overlap`, and all tiles are the same
    size (one shape per image, which also suits GPU kernel caching).
    """
    if length <= tile:
        return length, [0]
    n = math.ceil((length - overlap) / (tile - overlap))
    size = math.ceil((length + (n - 1) * overlap) / n)
    return size, [i * (length - size) // (n - 1) for i in range(n)]


def upscale_array(
    model: spandrel.ImageModelDescriptor,
    img: np.ndarray,
    tile: int = 512,
    overlap: int = 128,
) -> tuple[np.ndarray, int, float]:
    """Upscale an HxWxC uint8 array.

    Returns the output array, the tile count and peak GPU memory in MB.
    """
    if overlap * 2 >= tile and overlap > 0:
        raise ValueError("overlap must be less than half the tile size")
    device = model.device
    dtype = model.dtype
    scale = model.scale
    h, w, c = img.shape
    out = np.empty((h * scale, w * scale, c), dtype=np.uint8)
    th, ys = _layout(h, tile, overlap)
    tw, xs = _layout(w, tile, overlap)
    half = overlap // 2
    peak_gpu = 0.0

    with torch.inference_mode():
        for y in ys:
            for x in xs:
                patch = torch.from_numpy(img[y : y + th, x : x + tw]).to(device)
                patch = patch.permute(2, 0, 1).unsqueeze(0).to(dtype) / 255
                result = model(patch).clamp_(0, 1).mul_(255).round_()
                result = result.squeeze(0).permute(1, 2, 0).to("cpu", torch.uint8).numpy()
                peak_gpu = max(peak_gpu, _gpu_mb(device))

                # Keep only the centre: drop half the overlap on interior edges.
                top = 0 if y == 0 else half
                left = 0 if x == 0 else half
                bottom = th if y + th >= h else th - half
                right = tw if x + tw >= w else tw - half
                out[
                    (y + top) * scale : (y + bottom) * scale,
                    (x + left) * scale : (x + right) * scale,
                ] = result[top * scale : bottom * scale, left * scale : right * scale]

    return out, len(ys) * len(xs), peak_gpu


def upscale_image(
    model: spandrel.ImageModelDescriptor,
    image: Image.Image,
    tile: int = 512,
    overlap: int = 128,
) -> tuple[Image.Image, Stats]:
    mode = "L" if model.input_channels == 1 else "RGB"
    arr = np.array(image.convert(mode))
    if arr.ndim == 2:
        arr = arr[:, :, None]

    start = time.perf_counter()
    out, tiles, peak_gpu = upscale_array(model, arr, tile, overlap)
    stats = Stats(
        seconds=time.perf_counter() - start,
        tiles=tiles,
        peak_gpu_mb=peak_gpu,
        peak_rss_mb=_peak_rss_mb(),
    )
    if out.shape[2] == 1:
        out = out[:, :, 0]
    return Image.fromarray(out), stats


def find_model(name: str, models_dir: Path) -> Path:
    """A model path as given, or else the file of that name inside `models_dir`."""
    path = Path(name).expanduser()
    if path.is_file():
        return path
    matches = sorted(models_dir.rglob(path.name))
    if not matches:
        raise FileNotFoundError(f"model not found: {name} (searched {models_dir})")
    return matches[0]


class ModelUpscaler:
    """Runs upscale steps, keeping the most recently used models loaded.

    A preset that routes by page type alternates between two models, so two
    are kept by default; more would not fit alongside activations in 8 GB.
    """

    def __init__(self, models_dir: Path, device: torch.device | None = None, keep: int = 2):
        self.models_dir = models_dir
        self.device = device or pick_device()
        self.keep = keep
        self._models: OrderedDict[str, spandrel.ImageModelDescriptor] = OrderedDict()

    def model(self, name: str) -> spandrel.ImageModelDescriptor:
        if name in self._models:
            self._models.move_to_end(name)
            return self._models[name]
        while len(self._models) >= self.keep:
            self._models.popitem(last=False)
            if self.device.type == "mps":
                torch.mps.empty_cache()
        model = load_model(find_model(name, self.models_dir), self.device)
        self._models[name] = model
        return model

    def upscale(self, image: Image.Image, step) -> Image.Image:
        out, _ = upscale_image(self.model(step.model), image, step.tile, step.overlap)
        return out


def device_info() -> tuple[str, int | None]:
    """The device workers report: its type and memory in MB (system memory on MPS)."""
    device = pick_device()
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        return f"cuda:{props.name}", props.total_memory // 2**20
    if device.type == "mps":
        import subprocess

        out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True)
        memory = int(out.stdout) // 2**20 if out.returncode == 0 else None
        return "mps", memory
    return "cpu", None
