"""Чанкинг: разбиение длинного текста на фрагменты с перекрытием."""
from __future__ import annotations


def chunk_text(text: str, max_len: int = 900, overlap: int = 150) -> list[str]:
    """Текст → чанки не длиннее max_len с перекрытием по словам/абзацам."""
    if len(text) <= max_len:
        return [text] if text.strip() else []
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + max_len
        if end < len(text):
            # дотягиваем до границы слова/абзаца
            cut = max(
                text.rfind("\n", start, end),
                text.rfind(" ", start, end),
            )
            if cut > start + max_len // 2:
                end = cut
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks
