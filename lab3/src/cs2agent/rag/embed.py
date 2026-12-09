"""Эмбеддеры: инъектируемая стратегия векторизации текста.

FastEmbedEmbedder — реальная локальная модель (мультилингвальная, оффлайн);
HashEmbedder — детерминированный мешок слов для тестов без модели.
Оба дают L2-нормированные векторы — косинусная близость сводится к скалярному
произведению.
"""
from __future__ import annotations

import re
import zlib
from typing import Protocol

import numpy as np

FASTEMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class Embedder(Protocol):
    """Векторизация текста: одинаковая для запросов и документов."""

    def embed(self, texts: list[str]) -> np.ndarray: ...

    @property
    def dim(self) -> int: ...


class HashEmbedder:
    """Детерминированный мешок слов по CRC32 токенов — для тестов без модели.

    ``zlib.crc32`` стабилен между процессами (в отличие от builtin ``hash``,
    который рандомизируется PYTHONHASHSEED).
    """

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def _tokenize(self, text: str) -> list[str]:
        return re.findall(r"[A-Za-zА-Яа-яЁё0-9]+", text.lower())

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for token in self._tokenize(text):
                out[i][zlib.crc32(token.encode("utf-8")) % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms


class FastEmbedEmbedder:
    """Локальная модель fastembed (мультилингвальная, оффлайн)."""

    def __init__(self, model_name: str = FASTEMBED_MODEL) -> None:
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=model_name)
        self._dim: int | None = None

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.array(list(self._model.embed(texts)), dtype=np.float32)

    @property
    def dim(self) -> int:
        if self._dim is None:
            self._dim = self.embed(["x"]).shape[1]
        return self._dim
