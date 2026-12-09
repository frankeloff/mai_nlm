#!/usr/bin/env python3
"""Сборка индекса RAG-корпуса на локальной модели эмбеддингов.

Запуск: .venv/bin/python scripts/build_index.py
Результат: data/index/ (чанки + матрица эмбеддингов + meta.json).
Индекс кэшируется: при неизменном корпусе и той же модели пересборка
пропускается (сравнивается отпечаток корпуса в data/index/meta.json).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cs2agent.rag import (
    FASTEMBED_MODEL,
    CorpusIndex,
    FastEmbedEmbedder,
    build_docs_from_manifest,
    corpus_fingerprint,
)


def needs_rebuild(index_dir: Path, fingerprint: str, model: str) -> bool:
    """True, если индекса нет или корпус/модель изменились."""
    meta = index_dir / "meta.json"
    if not (index_dir / "chunks.jsonl").exists() or not meta.exists():
        return True
    saved = json.loads(meta.read_text(encoding="utf-8"))
    return saved.get("fingerprint") != fingerprint or saved.get("model") != model


def main() -> None:
    corpus_root = ROOT / "data" / "corpus"
    index_dir = ROOT / "data" / "index"
    fingerprint = corpus_fingerprint(corpus_root)
    if not needs_rebuild(index_dir, fingerprint, FASTEMBED_MODEL):
        print(f"Корпус не изменился — индекс актуален: {index_dir}")
        return

    docs = build_docs_from_manifest(corpus_root)
    print(f"Документов: {len(docs)}")
    print("Загружаю модель эмбеддингов...")
    embedder = FastEmbedEmbedder()
    t0 = time.monotonic()
    index = CorpusIndex.build(docs, embedder=embedder)
    print(f"Чанков: {len(index)}; индексация заняла {time.monotonic() - t0:.1f} с")
    index.save(index_dir)
    (index_dir / "meta.json").write_text(
        json.dumps({"fingerprint": fingerprint, "model": FASTEMBED_MODEL}, indent=2),
        encoding="utf-8",
    )
    print(f"Сохранено: {index_dir}")


if __name__ == "__main__":
    main()
