"""Built-in pipeline steps: route by page type, upscale, resize, encode.

Each step is a pydantic model holding its settings. A step takes a page and
returns a page; `encode` is the exception and must come last, turning a page
into one or more encoded files.
"""

import io
import math
from dataclasses import dataclass, replace
from typing import Annotated, Literal, Protocol

import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, model_validator

# Pixels whose channels differ by more than this count as coloured (0-255 scale).
CHROMA_THRESHOLD = 24
# A page is colour when more than this fraction of its pixels are coloured.
# Small enough to catch colour covers, large enough to ignore JPEG colour noise
# and tinted paper on scans.
COLOUR_FRACTION = 0.01


@dataclass(frozen=True)
class Page:
    """One page moving through a pipeline."""

    name: str  # file name without extension, e.g. "001"
    image: Image.Image
    grayscale: bool


def is_grayscale(image: Image.Image) -> bool:
    if image.mode in ("1", "L", "LA", "I", "I;16", "F"):
        return True
    small = image.convert("RGB")
    small.thumbnail((512, 512))
    a = np.asarray(small, dtype=np.int16)
    chroma = a.max(axis=2) - a.min(axis=2)
    return float((chroma > CHROMA_THRESHOLD).mean()) <= COLOUR_FRACTION


class Upscaler(Protocol):
    """Runs an upscale step. The real one loads models; tests use a stand-in."""

    def upscale(self, image: Image.Image, step: "Upscale") -> Image.Image: ...


class _Step(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Upscale(_Step):
    type: Literal["upscale"] = "upscale"
    model: str = Field(description="model file name, looked up in the models folder")
    tile: int = Field(768, ge=64)
    overlap: int = Field(128, ge=0)

    @model_validator(mode="after")
    def _check_overlap(self):
        if self.overlap * 2 >= self.tile:
            raise ValueError("overlap must be less than half the tile size")
        return self


class Resize(_Step):
    """Scale by a factor, then shrink (never enlarge) to fit the maximum size."""

    type: Literal["resize"] = "resize"
    scale: float | None = Field(None, gt=0)
    max_width: int | None = Field(None, gt=0)
    max_height: int | None = Field(None, gt=0)

    def size_for(self, width: int, height: int) -> tuple[int, int]:
        factor = self.scale or 1.0
        if self.max_width:
            factor = min(factor, self.max_width / width)
        if self.max_height:
            factor = min(factor, self.max_height / height)
        return max(1, round(width * factor)), max(1, round(height * factor))


class Route(_Step):
    """Send grayscale and colour pages through different steps."""

    type: Literal["route"] = "route"
    grayscale: list["InnerStep"] = []
    colour: list["InnerStep"] = []


InnerStep = Annotated[Upscale | Resize | Route, Field(discriminator="type")]
Route.model_rebuild()


# Largest dimension each format can store.
MAX_DIMENSION = {"webp": 16383, "jpeg": 65535, "png": 2**31 - 1}
EXTENSIONS = {"webp": ".webp", "jpeg": ".jpg", "png": ".png"}


class Encode(_Step):
    type: Literal["encode"] = "encode"
    format: Literal["webp", "jpeg", "png"] = "webp"
    quality: int = Field(90, ge=1, le=100)
    lossless: bool = False
    # Pages taller than this are split into equal parts. Defaults to the
    # format's limit, which 2x webtoon strips easily exceed.
    max_height: int | None = Field(None, gt=0)


AnyStep = Annotated[Upscale | Resize | Route | Encode, Field(discriminator="type")]


@dataclass(frozen=True)
class EncodedFile:
    name: str  # file name with extension
    data: bytes


def run_step(step: Upscale | Resize | Route, page: Page, upscaler: Upscaler) -> Page:
    match step:
        case Upscale():
            return replace(page, image=upscaler.upscale(page.image, step))
        case Resize():
            size = step.size_for(*page.image.size)
            if size == page.image.size:
                return page
            return replace(page, image=page.image.resize(size, Image.Resampling.LANCZOS))
        case Route():
            for inner in step.grayscale if page.grayscale else step.colour:
                page = run_step(inner, page, upscaler)
            return page
    raise TypeError(f"not a page step: {step!r}")


def encode(step: Encode, page: Page) -> list[EncodedFile]:
    image = page.image
    if page.grayscale and image.mode != "L":
        image = image.convert("L")
    elif not page.grayscale and image.mode not in ("RGB", "L"):
        image = image.convert("RGB")

    limit = min(step.max_height or MAX_DIMENSION[step.format], MAX_DIMENSION[step.format])
    if image.width > MAX_DIMENSION[step.format]:
        raise ValueError(f"{page.name}: {image.width} px is too wide for {step.format}")
    parts = math.ceil(image.height / limit)
    ext = EXTENSIONS[step.format]

    files = []
    for i in range(parts):
        top = image.height * i // parts
        bottom = image.height * (i + 1) // parts
        part = image if parts == 1 else image.crop((0, top, image.width, bottom))
        buf = io.BytesIO()
        match step.format:
            case "webp":
                part.save(buf, "WEBP", quality=step.quality, lossless=step.lossless, method=4)
            case "jpeg":
                part.save(buf, "JPEG", quality=step.quality, optimize=True)
            case "png":
                part.save(buf, "PNG", optimize=True)
        name = page.name if parts == 1 else f"{page.name}-{i + 1:0{len(str(parts))}d}"
        files.append(EncodedFile(name + ext, buf.getvalue()))
    return files
