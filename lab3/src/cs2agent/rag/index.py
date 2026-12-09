"""Индекс корпуса: чанки, эмбеддинги, косинусный поиск, сборка из манифеста."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cs2agent.rag.chunk import chunk_text
from cs2agent.rag.clean import clean_wikitext
from cs2agent.rag.embed import Embedder

# виды документов манифеста, попадающие в индекс
_INDEXED_KINDS = ("major", "team", "overview", "static")


@dataclass(frozen=True)
class Doc:
    """Документ корпуса до чанкинга: текст + источник для цитирования."""

    title: str
    url: str
    text: str
    kind: str = "doc"


@dataclass(frozen=True)
class Chunk:
    text: str
    title: str
    url: str
    kind: str = "doc"


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float


class CorpusIndex:
    """Косинусный поиск по чанкам корпуса; собирается и сохраняется на диск."""

    def __init__(self, chunks: list[Chunk], matrix: np.ndarray, embedder: Embedder) -> None:
        self._chunks = chunks
        self._matrix = matrix
        self._embedder = embedder

    @classmethod
    def build(
        cls,
        docs: list[Doc],
        embedder: Embedder,
        max_len: int = 900,
        overlap: int = 150,
    ) -> "CorpusIndex":
        chunks: list[Chunk] = []
        for doc in docs:
            for piece in chunk_text(doc.text, max_len=max_len, overlap=overlap):
                chunks.append(Chunk(text=piece, title=doc.title, url=doc.url, kind=doc.kind))
        matrix = embedder.embed([c.text for c in chunks])
        return cls(chunks, matrix, embedder)

    def search(self, query: str, k: int = 4) -> list[SearchResult]:
        if not self._chunks:
            return []
        q = self._embedder.embed([query])[0]
        scores = self._matrix @ q
        top = np.argsort(-scores)[:k]
        return [SearchResult(chunk=self._chunks[i], score=float(scores[i])) for i in top]

    def __len__(self) -> int:
        return len(self._chunks)

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "chunks.jsonl").write_text(
            "\n".join(
                json.dumps(
                    {"text": c.text, "title": c.title, "url": c.url, "kind": c.kind},
                    ensure_ascii=False,
                )
                for c in self._chunks
            ),
            encoding="utf-8",
        )
        np.save(directory / "embeddings.npy", self._matrix)

    @classmethod
    def load(cls, directory: str | Path, embedder: Embedder) -> "CorpusIndex":
        directory = Path(directory)
        chunks = [
            Chunk(
                text=row["text"],
                title=row["title"],
                url=row["url"],
                kind=row.get("kind", "doc"),
            )
            for row in (
                json.loads(line)
                for line in (directory / "chunks.jsonl").read_text(
                    encoding="utf-8"
                ).splitlines()
            )
        ]
        matrix = np.load(directory / "embeddings.npy")
        return cls(chunks, matrix, embedder)


def _resolve_path(corpus_root: Path, manifest_file: str) -> Path:
    """Файл из манифеста («corpus/...» или путь от data/) → путь на диске."""
    rel = Path(manifest_file)
    if rel.parts and rel.parts[0] == "corpus":
        return corpus_root.joinpath(*rel.parts[1:])
    return corpus_root.parent / rel


def _indexed_entries(corpus_root: Path) -> list[tuple[dict, Path]]:
    """Записи манифеста, попадающие в индекс, вместе с путями к файлам."""
    manifest = json.loads((corpus_root / "manifest.json").read_text(encoding="utf-8"))
    entries: list[tuple[dict, Path]] = []
    for entry in manifest:
        if entry["kind"] not in _INDEXED_KINDS:
            continue
        path = _resolve_path(corpus_root, entry["file"])
        if not path.exists() or path.suffix not in (".wikitext", ".md"):
            continue
        if path.suffix == ".md" and "valve" not in path.name:
            continue
        entries.append((entry, path))
    return entries


def build_docs_from_manifest(corpus_root: str | Path) -> list[Doc]:
    """Манифест → документы для индексации (вики-страницы + rulebook Valve)."""
    corpus_root = Path(corpus_root)
    docs: list[Doc] = []
    for entry, path in _indexed_entries(corpus_root):
        raw = path.read_text(encoding="utf-8")
        text = clean_wikitext(raw) if path.suffix == ".wikitext" else raw
        docs.append(
            Doc(
                title=entry.get("title") or path.stem,
                url=entry["url"],
                text=text,
                kind=entry["kind"],
            )
        )
    return docs


def corpus_fingerprint(corpus_root: str | Path) -> str:
    """Отпечаток индексируемой части корпуса: меняется — индекс пересобирается."""
    corpus_root = Path(corpus_root)
    digest = hashlib.sha256()
    for entry, path in _indexed_entries(corpus_root):
        digest.update(entry["file"].encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()
