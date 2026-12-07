import io
import zipfile

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from sloppyomi import pipeline
from sloppyomi.chapters import StoredChapter
from sloppyomi.steps import Encode, Page, Resize, Upscale, encode, is_grayscale


class FakeUpscaler:
    """Nearest-neighbour 2x; records which model each call asked for."""

    def __init__(self):
        self.calls: list[str] = []

    def upscale(self, image, step):
        self.calls.append(step.model)
        return image.resize((image.width * 2, image.height * 2), Image.Resampling.NEAREST)


def gray(w=40, h=60, value=128):
    return Image.new("RGB", (w, h), (value, value, value))


def colour(w=40, h=60):
    return Image.new("RGB", (w, h), (200, 40, 40))


ROUTED = pipeline.Preset.model_validate(
    {
        "name": "t",
        "steps": [
            {
                "type": "route",
                "grayscale": [{"type": "upscale", "model": "bw.pth"}],
                "colour": [{"type": "upscale", "model": "col.pth"}],
            },
            {"type": "encode", "format": "png"},
        ],
    }
)


# --- page type ---


def test_is_grayscale():
    assert is_grayscale(gray())
    assert is_grayscale(Image.new("L", (10, 10)))
    assert not is_grayscale(colour())


def test_is_grayscale_ignores_jpeg_noise():
    rng = np.random.default_rng(0)
    base = rng.integers(0, 256, (200, 150, 1), dtype=np.int16)
    noisy = np.clip(base + rng.integers(-6, 7, (200, 150, 3)), 0, 255).astype(np.uint8)
    assert is_grayscale(Image.fromarray(noisy))


def test_small_colour_area_makes_a_colour_page():
    a = np.full((200, 200, 3), 255, np.uint8)
    a[:40, :40] = (30, 90, 220)  # 4% of the page
    assert not is_grayscale(Image.fromarray(a))


# --- presets ---


def test_starter_presets_are_valid():
    for preset in pipeline.STARTER_PRESETS.values():
        assert isinstance(preset.steps[-1], Encode)


@pytest.mark.parametrize(
    "steps",
    [
        [],
        [{"type": "upscale", "model": "m"}],
        [{"type": "encode"}, {"type": "upscale", "model": "m"}],
        [{"type": "encode"}, {"type": "encode"}],
        [{"type": "sharpen"}, {"type": "encode"}],
        [{"type": "upscale", "model": "m", "colour": True}, {"type": "encode"}],
        [{"type": "upscale", "model": "m", "tile": 100, "overlap": 50}, {"type": "encode"}],
    ],
)
def test_invalid_presets(steps):
    with pytest.raises(ValidationError):
        pipeline.Preset.model_validate({"name": "x", "steps": steps})


def test_settings_hash():
    renamed = ROUTED.model_copy(update={"name": "other"})
    assert renamed.settings_hash() == ROUTED.settings_hash()
    changed = pipeline.Preset.model_validate(
        {"name": "t", "steps": [{"type": "encode", "quality": 80}]}
    )
    same = pipeline.Preset.model_validate(
        {"name": "u", "steps": [{"type": "encode", "quality": 80}]}
    )
    assert changed.settings_hash() != ROUTED.settings_hash()
    assert changed.settings_hash() == same.settings_hash()


def test_load_preset(tmp_path):
    assert pipeline.load_preset("manga-2x").name == "Manga 2x"
    path = tmp_path / "p.json"
    path.write_text(ROUTED.model_dump_json())
    assert pipeline.load_preset(str(path)) == ROUTED
    with pytest.raises(ValueError, match="unknown preset"):
        pipeline.load_preset("nope")


# --- steps ---


def test_route_by_page_type():
    up = FakeUpscaler()
    pages = [Page("1", gray(), True), Page("2", colour(), False)]
    results = list(pipeline.run_pages(ROUTED, pages, up))
    assert up.calls == ["bw.pth", "col.pth"]
    assert all(len(files) == 1 for _, files in results)


@pytest.mark.parametrize(
    "resize,size,expected",
    [
        (Resize(scale=0.5), (100, 200), (50, 100)),
        (Resize(max_width=50), (100, 200), (50, 100)),
        (Resize(max_width=500), (100, 200), (100, 200)),  # never enlarges
        (Resize(scale=2, max_height=300), (100, 200), (150, 300)),
    ],
)
def test_resize(resize, size, expected):
    assert resize.size_for(*size) == expected


def test_encode_grayscale_as_single_channel():
    [f] = encode(Encode(format="png"), Page("001", gray(), True))
    assert f.name == "001.png"
    assert Image.open(io.BytesIO(f.data)).mode == "L"


def test_encode_splits_tall_pages_in_order():
    tall = Image.new("RGB", (20, 1000), (10, 200, 10))
    files = encode(Encode(format="webp", max_height=300), Page("007", tall, False))
    assert [f.name for f in files] == ["007-1.webp", "007-2.webp", "007-3.webp", "007-4.webp"]
    heights = [Image.open(io.BytesIO(f.data)).height for f in files]
    assert sum(heights) == 1000 and max(heights) <= 300


def test_encode_respects_format_limit():
    tall = Image.new("L", (4, 20000))
    files = encode(Encode(format="webp"), Page("1", tall, True))
    assert len(files) == 2


def test_upscale_overlap_validation():
    with pytest.raises(ValidationError):
        Upscale(model="m", tile=128, overlap=64)


# --- chapters ---


def make_chapter(folder, n=3):
    folder.mkdir()
    for i in range(1, n + 1):
        img = gray() if i % 2 else colour()
        img.save(folder / f"{i}.jpg")  # unpadded: natural sort must handle 10 after 9
    (folder / "notes.txt").write_text("not a page")
    return folder


def test_folder_pages_natural_order(tmp_path):
    chapter = make_chapter(tmp_path / "ch", n=11)
    assert [p.name for p in StoredChapter(chapter).pages()] == [str(i) for i in range(1, 12)]


def test_run_chapter_writes_cbz(tmp_path):
    chapter = make_chapter(tmp_path / "ch", n=11)
    out = tmp_path / "out" / "ch.cbz"
    seen = []
    pipeline.run_chapter(
        ROUTED,
        StoredChapter(chapter).pages(),
        out,
        FakeUpscaler(),
        on_page=lambda i, p: seen.append(i),
    )
    assert seen == list(range(11))
    assert not out.with_name("ch.cbz.part").exists()
    with zipfile.ZipFile(out) as zf:
        assert zf.namelist() == [f"{i}.png" for i in range(1, 12)]
        img = Image.open(io.BytesIO(zf.read("1.png")))
        assert img.size == (80, 120)


def test_failed_chapter_leaves_no_output(tmp_path):
    chapter = make_chapter(tmp_path / "ch")

    class Broken(FakeUpscaler):
        def upscale(self, image, step):
            raise RuntimeError("model crashed")

    out = tmp_path / "ch.cbz"
    with pytest.raises(RuntimeError):
        pipeline.run_chapter(
            ROUTED, StoredChapter(chapter).pages(), out, Broken(), work_dir=tmp_path / "w"
        )
    assert not out.exists()
    assert list((tmp_path / "w").iterdir()) == []


def test_name_clash_is_an_error(tmp_path):
    chapter = tmp_path / "ch"
    chapter.mkdir()
    gray().save(chapter / "1.jpg")
    gray().save(chapter / "1.png")
    with pytest.raises(ValueError, match="both"):
        pipeline.run_chapter(
            ROUTED, StoredChapter(chapter).pages(), tmp_path / "c.cbz", FakeUpscaler()
        )
