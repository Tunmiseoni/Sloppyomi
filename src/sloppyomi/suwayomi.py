"""Talks to the Suwayomi server's GraphQL API, and mirrors its file naming."""

import json
import urllib.error
import urllib.request
from dataclasses import dataclass

# SafePath.buildValidFilename (AndroidCompat) in Suwayomi-Server.
_INVALID_CHARS = set('"*/:<>?\\|\x7f') | {chr(c) for c in range(0x20)}
_MAX_FILENAME_BYTES = 240


def valid_filename(name: str) -> str:
    """The file name Suwayomi uses for a title, source or chapter."""
    name = name.strip(". ")
    if not name:
        return "(invalid)"
    name = "".join("_" if c in _INVALID_CHARS else c for c in name)
    out, used = [], 0
    for c in name:
        size = len(c.encode("utf-8", "surrogatepass"))
        if used + size > _MAX_FILENAME_BYTES:
            break
        out.append(c)
        used += size
    return "".join(out)


class SuwayomiError(Exception):
    pass


@dataclass(frozen=True)
class Manga:
    id: int
    title: str
    source_name: str
    source_lang: str
    author: str | None = None
    artist: str | None = None
    description: str | None = None
    genre: tuple[str, ...] = ()
    status: str = "UNKNOWN"

    @property
    def source_dir(self) -> str:
        # HttpSource.toString() is "$name (${lang.uppercase()})".
        return valid_filename(f"{self.source_name} ({self.source_lang.upper()})")

    @property
    def title_dir(self) -> str:
        return valid_filename(self.title)


@dataclass(frozen=True)
class Chapter:
    id: int
    name: str
    scanlator: str | None
    number: float
    source_order: int
    is_downloaded: bool  # Suwayomi's flag; can disagree with the disk

    @property
    def dir_name(self) -> str:
        return valid_filename(f"{self.scanlator}_{self.name}" if self.scanlator else self.name)


_MANGA_FIELDS = "id title author artist description genre status source { name lang }"


def _manga(node: dict) -> Manga:
    source = node.get("source") or {}
    return Manga(
        id=node["id"],
        title=node["title"],
        source_name=source.get("name", "Local source"),
        source_lang=source.get("lang", "localsourcelang"),
        author=node.get("author"),
        artist=node.get("artist"),
        description=node.get("description"),
        genre=tuple(node.get("genre") or ()),
        status=node.get("status") or "UNKNOWN",
    )


class Client:
    def __init__(self, url: str, timeout: float = 30):
        self.url = url.rstrip("/")
        self.timeout = timeout

    def _request(self, path: str, body: bytes | None = None) -> tuple[bytes, str]:
        req = urllib.request.Request(self.url + path, data=body)
        if body is not None:
            req.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return resp.read(), resp.headers.get_content_type()
        except (urllib.error.URLError, TimeoutError) as e:
            raise SuwayomiError(f"cannot reach Suwayomi at {self.url}: {e}") from None

    def query(self, query: str, variables: dict | None = None) -> dict:
        body = json.dumps({"query": query, "variables": variables or {}}).encode()
        data, _ = self._request("/api/graphql", body)
        result = json.loads(data)
        if result.get("errors"):
            raise SuwayomiError("; ".join(e.get("message", "?") for e in result["errors"]))
        return result["data"]

    def library(self) -> list[Manga]:
        data = self.query(
            f"{{ mangas(condition: {{inLibrary: true}}) {{ nodes {{ {_MANGA_FIELDS} }} }} }}"
        )
        return [_manga(n) for n in data["mangas"]["nodes"]]

    def manga(self, manga_id: int) -> Manga:
        data = self.query(
            f"query($id: Int!) {{ manga(id: $id) {{ {_MANGA_FIELDS} }} }}", {"id": manga_id}
        )
        return _manga(data["manga"])

    def chapters(self, manga_id: int) -> list[Chapter]:
        """A series' chapters in reading order (first chapter first)."""
        data = self.query(
            """query($id: Int!) {
                chapters(condition: {mangaId: $id}) {
                    nodes { id name scanlator chapterNumber sourceOrder isDownloaded }
                }
            }""",
            {"id": manga_id},
        )
        chapters = [
            Chapter(
                id=n["id"],
                name=n["name"],
                scanlator=n["scanlator"],
                number=n["chapterNumber"],
                source_order=n["sourceOrder"],
                is_downloaded=n["isDownloaded"],
            )
            for n in data["chapters"]["nodes"]
        ]
        # Suwayomi numbers sourceOrder from 1 at the oldest chapter. Chapter
        # numbers can be -1 (unknown), so they are no good for ordering.
        return sorted(chapters, key=lambda c: c.source_order)

    def thumbnail(self, manga_id: int) -> tuple[bytes, str]:
        """The series cover as (bytes, media type)."""
        return self._request(f"/api/v1/manga/{manga_id}/thumbnail")

    def downloading(self) -> set[int]:
        """Ids of chapters in Suwayomi's download queue."""
        data = self.query("{ downloadStatus { queue { chapter { id } } } }")
        return {d["chapter"]["id"] for d in data["downloadStatus"]["queue"]}

    def fetch_chapter_pages(self, chapter_id: int) -> int:
        """Make Suwayomi re-read a chapter (from disk, if downloaded); returns its page count.

        This is what the reader calls when a chapter is opened. For a chapter
        on disk, it re-marks it downloaded and takes the page count from the files.
        """
        data = self.query(
            "mutation($id: Int!) { fetchChapterPages(input: {chapterId: $id}) { pages } }",
            {"id": chapter_id},
        )
        return len(data["fetchChapterPages"]["pages"])
