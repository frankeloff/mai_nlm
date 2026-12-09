"""RAG-поиск по корпусу: чистка вики-текста, чанкинг, эмбеддинги, косинусный поиск.

Единственный шов для остальных модулей: ``CorpusIndex.build/search``.
Эмбеддер инъектируется: FastEmbedEmbedder (реальная модель, локально) или
HashEmbedder (детерминированный, для тестов без скачивания модели).
"""
from __future__ import annotations

from cs2agent.rag.chunk import chunk_text
from cs2agent.rag.clean import clean_wikitext
from cs2agent.rag.embed import Embedder, FASTEMBED_MODEL, FastEmbedEmbedder, HashEmbedder
from cs2agent.rag.index import (
    Chunk,
    CorpusIndex,
    Doc,
    SearchResult,
    build_docs_from_manifest,
    corpus_fingerprint,
)

__all__ = [
    "Chunk",
    "CorpusIndex",
    "Doc",
    "Embedder",
    "FASTEMBED_MODEL",
    "FastEmbedEmbedder",
    "HashEmbedder",
    "SearchResult",
    "build_docs_from_manifest",
    "chunk_text",
    "clean_wikitext",
    "corpus_fingerprint",
]
