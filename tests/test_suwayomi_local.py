import zipfile
from xml.etree import ElementTree as ET

import pytest
from PIL import Image

from sloppyomi import chapters, local, pipeline
from sloppyomi.cli import _parse_range
from sloppyomi.suwayomi import Chapter, Manga, valid_filename

MANGA = Manga(
    id=7,
    title='Sword: "The" Tale?',
    source_name="Some Source",
    source_lang="en",
    author="A. Writer",
    artist="B. Artist",
    description="A story.",
    genre=("Action", "Drama"),
    status="ON_HIATUS",
)


def chapter(id, name, number, scanlator=None, order=None):
    return Chapter(id, name, scanlator, number, order or id, True)


# --- naming (mirrors Suwayomi) ---


@pytest.mark.parametrize(
    "name,expected",
    [
        ("Plain Title", "Plain Title"),
        ('a/b\\c:d*e?f"g<h>i|j', "a_b_c_d_e_f_g_h_i_j"),
        ("  ..Dots and spaces.. ", "Dots and spaces"),
        ("...", "(invalid)"),
        ("tab\there", "tab_here"),
        ("é" * 200, "é" * 120),  # 2 bytes each, cut at 240 bytes
    ],
)
def test_valid_filename(name, expected):
    assert valid_filename(name) == expected


def test_download_dirs():
    assert MANGA.source_dir == "Some Source (EN)"
    assert MANGA.title_dir == "Sword_ _The_ Tale_"
    assert chapter(1, "Chapter 1", 1, "Group").dir_name == "Group_Chapter 1"
    assert chapter(1, "Chapter 1", 1).dir_name == "Chapter 1"


# --- reading chapters ---


def page(path, colour=(128, 128, 128)):
    Image.new("RGB", (30, 40), colour).save(path)


@pytest.fixture
def downloads(tmp_path):
    root = tmp_path / "Downloads"
    series = root / "mangas" / "Some Source (EN)" / "Sword_ _The_ Tale_"
    folder = series / "Group_Chapter 1"
    folder.mkdir(parents=True)
    for n in (1, 2, 10):
        page(folder / f"{n}.jpg")
    (folder / "ComicInfo.xml").write_text("<ComicInfo/>")
    with zipfile.ZipFile(series / "Chapter 2.cbz", "w") as zf:
        zf.writestr("__MACOSX/._1.png", b"junk")
        for n in (2, 1):
            path = tmp_path / f"{n}.png"
            page(path, (200, 30, 30))
            zf.write(path, f"pages/{n}.png")
    (series / "Chapter 3").mkdir()  # empty: an interrupted download
    return root


def find(downloads, ch):
    found = chapters.downloaded(downloads, MANGA, [ch])
    return found[0] if found else None


def test_find_folder_and_cbz(downloads):
    ch1 = find(downloads, chapter(1, "Chapter 1", 1, "Group"))
    assert ch1 and not ch1.is_cbz
    assert ch1.page_names() == ["1.jpg", "2.jpg", "10.jpg"]
    assert ch1.comic_info() == b"<ComicInfo/>"

    ch2 = find(downloads, chapter(2, "Chapter 2", 2))
    assert ch2 and ch2.is_cbz
    assert ch2.page_names() == ["pages/1.png", "pages/2.png"]
    pages = list(ch2.pages())
    assert [p.name for p in pages] == ["1", "2"]
    assert not pages[0].grayscale
    assert ch2.comic_info() is None


def test_downloaded_trusts_the_disk(downloads):
    listed = [
        chapter(1, "Chapter 1", 1, "Group"),
        chapter(2, "Chapter 2", 2),
        chapter(3, "Chapter 3", 3),  # empty folder
        chapter(4, "Chapter 4", 4),  # missing
    ]
    found = chapters.downloaded(downloads, MANGA, listed)
    assert [s.chapter.id for s in found] == [1, 2]


def test_find_download_from_before_scanlator_was_set(downloads):
    # On disk as "Chapter 2.cbz"; Suwayomi now expects "Late Group_Chapter 2".
    found = find(downloads, chapter(2, "Chapter 2", 2, "Late Group"))
    assert found is not None and found.path.name == "Chapter 2.cbz"


def test_find_download_after_scanlator_changed(downloads):
    # On disk as "Group_Chapter 1"; Suwayomi now expects "Official_Chapter 1".
    found = find(downloads, chapter(1, "Chapter 1", 1, "Official"))
    assert found is not None and found.path.name == "Group_Chapter 1"


def test_old_name_is_not_taken_from_another_chapter(downloads):
    # "Group_Chapter 1" belongs to chapter 1, so chapter 9 (also named
    # "Chapter 1", different scanlator) must not claim it.
    listed = [chapter(1, "Chapter 1", 1, "Group"), chapter(9, "Chapter 1", 1, "Other")]
    assert [s.chapter.id for s in chapters.downloaded(downloads, MANGA, listed)] == [1]


def test_ambiguous_old_name_is_skipped(downloads):
    series = chapters.manga_dir(downloads, MANGA)
    (series / "Another_Chapter 1").mkdir()
    page(series / "Another_Chapter 1" / "1.jpg")
    assert find(downloads, chapter(1, "Chapter 1", 1, "Official")) is None


# --- writing the local source entry ---


def test_chapter_file_names():
    names = local.chapter_file_names(
        [
            chapter(1, "Chapter 1", 1),
            chapter(2, "Chapter 1.5: Extra", 1.5),
            chapter(3, "Oneshot", -1),
            chapter(4, "Chapter 2", 2, "A"),
            chapter(5, "Chapter 2", 2, "B"),
        ]
    )
    assert names == {
        1: "Ch. 1 - Chapter 1.cbz",
        2: "Ch. 1.5 - Chapter 1.5_ Extra.cbz",
        3: "Oneshot.cbz",
        4: "Ch. 2 - Chapter 2 (A).cbz",
        5: "Ch. 2 - Chapter 2 (B).cbz",
    }


def test_comic_info_xml():
    root = ET.fromstring(local.comic_info_xml(MANGA, "Manga 2x"))
    assert root.tag == "ComicInfo"
    assert root.findtext("Series") == 'Sword: "The" Tale? [Manga 2x]'
    assert root.findtext("Writer") == "A. Writer"
    assert root.findtext("Penciller") == "B. Artist"
    assert root.findtext("Genre") == "Action, Drama"
    status = root.find("{http://www.w3.org/2001/XMLSchema}PublishingStatusTachiyomi")
    assert status is not None and status.text == "On hiatus"


def test_write_series(tmp_path):
    folder = local.write_series(tmp_path, MANGA, "Manga 2x", (b"png", "image/png"))
    assert folder.name == "Sword_ _The_ Tale_ [Manga 2x]"
    assert (folder / "cover.png").read_bytes() == b"png"
    local.write_series(tmp_path, MANGA, "Manga 2x", (b"jpg", "image/jpeg"))
    assert sorted(p.name for p in folder.iterdir()) == ["ComicInfo.xml", "cover.jpg"]


def test_run_chapter_from_cbz_keeps_comic_info(downloads, tmp_path):
    from tests.test_pipeline import ROUTED, FakeUpscaler

    stored = find(downloads, chapter(1, "Chapter 1", 1, "Group"))
    out = tmp_path / "out.cbz"
    pipeline.run_chapter(
        ROUTED, stored.pages(), out, FakeUpscaler(), extra_files={"ComicInfo.xml": b"<x/>"}
    )
    with zipfile.ZipFile(out) as zf:
        assert zf.namelist() == ["1.png", "2.png", "10.png", "ComicInfo.xml"]


# --- CLI helpers ---


def test_parse_range():
    assert _parse_range(None) == (float("-inf"), float("inf"))
    assert _parse_range("5") == (5, 5)
    assert _parse_range("1-10") == (1, 10)
    assert _parse_range("2.5-3") == (2.5, 3)
