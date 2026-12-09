"""Тесты RAG-поиска — тикет 02.

Швы: публичные функции cs2agent.rag (чистка вики-текста, чанкинг, поиск).
Юнит-тесты — на синтетике с детерминированным HashEmbedder (без модели);
смоук — на реальных файлах корпуса.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from cs2agent.rag import (
    CorpusIndex,
    Doc,
    HashEmbedder,
    chunk_text,
    clean_wikitext,
    corpus_fingerprint,
)

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "corpus"

SYNTHETIC_WIKITEXT = """<!-- комментарий -->
{{Tabs static
|name1=Overview|link1=Somewhere
|This=1
}}
{{Infobox team
|name=Team Spirit
|location=Serbia
|name1=не должно попасть
|twitter=spirit
}}
'''Team Spirit''' is a [[Russia|Russian]] esports organization from [[:wikipedia:Belgrade|Belgrade]] <ref>{{cite web|url=https://x.com|title=Source}}</ref> founded in 2015.

==Timeline==
* June 9th - '''Team Spirit''' sign [[Team Phenomenon]] <ref name="x"/>
* March 30th - [[kibaken]] leaves '''Team Spirit'''.

{| class="wikitable"
| Таблица || должна исчезнуть
|}
"""


def test_clean_keeps_table_rows_as_lines() -> None:
    wikitext = """{|
|-
! Место !! Команда
|-
| 1 || {{Team|fnatic}}
|}"""
    text = clean_wikitext(wikitext)
    assert "Место | Команда" in text
    assert "1" in text.splitlines()
    assert "fnatic" in text.splitlines()


def test_clean_extracts_positional_team_names() -> None:
    wikitext = "{{GroupTableSlot|{{Team|virtus.pro}}|place=1|win_m=2}}"
    text = clean_wikitext(wikitext)
    assert "virtus.pro" in text
    assert "place: 1" in text


def test_clean_drops_noise_templates_positional() -> None:
    wikitext = "{{Tabs static|name1=Overview|link1=X}}"
    text = clean_wikitext(wikitext)
    assert "Overview" not in text.replace("Tabs", "")


def test_clean_removes_markup() -> None:
    text = clean_wikitext(SYNTHETIC_WIKITEXT)
    assert "{{" not in text and "[[" not in text
    assert "<ref" not in text and "wikitable" not in text
    assert "cite web" not in text


def test_clean_resolves_links_to_display_text() -> None:
    text = clean_wikitext(SYNTHETIC_WIKITEXT)
    assert "Russian esports organization" in text
    assert "[[:wikipedia" not in text
    assert "Belgrade" in text


def test_clean_keeps_whitelisted_infobox_params() -> None:
    text = clean_wikitext(SYNTHETIC_WIKITEXT)
    assert "name: Team Spirit" in text
    assert "location: Serbia" in text


def test_clean_drops_numbered_tabs_params_and_junk_keys() -> None:
    text = clean_wikitext(SYNTHETIC_WIKITEXT)
    assert "name1" not in text
    assert "twitter" not in text
    assert "This" not in text.split("Timeline")[0]


def test_clean_keeps_headings_and_bullets() -> None:
    text = clean_wikitext(SYNTHETIC_WIKITEXT)
    assert "Timeline" in text
    assert "June 9th" in text
    assert "kibaken" in text


# --- чанкинг ---

def test_chunks_respect_max_length() -> None:
    text = " ".join(f"word{i}" for i in range(500))
    chunks = chunk_text(text, max_len=200, overlap=40)
    assert chunks
    assert all(len(c) <= 200 for c in chunks)


def test_chunks_cover_text_with_overlap() -> None:
    text = " ".join(f"word{i}" for i in range(300))
    chunks = chunk_text(text, max_len=150, overlap=30)
    joined = " ".join(chunks)
    # все слова встречаются хотя бы раз
    assert "word0" in joined and "word299" in joined
    assert len(chunks) > 1


def test_short_text_is_single_chunk() -> None:
    assert chunk_text("короткий текст", max_len=200, overlap=30) == ["короткий текст"]


# --- индекс и поиск (HashEmbedder: детерминизм без модели) ---

DOCS = [
    Doc(
        title="Mirage callouts",
        url="https://example.com/mirage",
        text="Палас Рампа Мид Платформа А%",
    ),
    Doc(
        title="DreamHack Winter 2013",
        url="https://example.com/dhw2013",
        text="DreamHack Winter 2013 — первый мейджор CS:GO, победитель fnatic, "
        "призовой фонд 250000 долларов, Йёнчёпинг",
    ),
    Doc(
        title="Team Spirit",
        url="https://example.com/spirit",
        text="Team Spirit — российская киберспортивная организация, "
        "победитель мейджора PGL Stockholm 2021",
    ),
]


def _index() -> CorpusIndex:
    return CorpusIndex.build(DOCS, embedder=HashEmbedder(dim=64))


def test_search_returns_results_with_source() -> None:
    results = _index().search("DreamHack Winter 2013 fnatic", k=2)
    assert results
    top = results[0]
    assert top.chunk.title == "DreamHack Winter 2013"
    assert top.chunk.url == "https://example.com/dhw2013"
    assert top.score > 0


def test_search_ranks_relevant_first() -> None:
    results = _index().search("Team Spirit мейджор Stockholm", k=3)
    assert results[0].chunk.title == "Team Spirit"


def test_search_scores_descending() -> None:
    results = _index().search("мейджор", k=3)
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_index_roundtrip(tmp_path: Path) -> None:
    index = _index()
    index.save(tmp_path)
    loaded = CorpusIndex.load(tmp_path, embedder=HashEmbedder(dim=64))
    results = loaded.search("Team Spirit", k=1)
    assert results[0].chunk.title == "Team Spirit"


# --- смоук на реальном корпусе (чистка реального вики-текста) ---

@pytest.mark.skipif(
    not (CORPUS / "liquipedia" / "Team__Spirit.wikitext").exists(),
    reason="нет корпуса",
)
def test_clean_real_team_page() -> None:
    raw = (CORPUS / "liquipedia" / "Team__Spirit.wikitext").read_text(encoding="utf-8")
    text = clean_wikitext(raw)
    assert len(text) > 500
    assert "{{" not in text
    assert "Team Spirit" in text
    assert "Serbia" in text  # из инфобокса


@pytest.mark.skipif(
    not (CORPUS / "liquipedia" / "Team__Spirit.wikitext").exists(),
    reason="нет корпуса",
)
def test_search_real_corpus_with_hash_embedder() -> None:
    from cs2agent.rag import build_docs_from_manifest

    docs = build_docs_from_manifest(CORPUS)
    assert len(docs) >= 40
    by_title = {d.title: d for d in docs}
    assert {"Team Spirit", "DreamHack/2013/Winter"} <= by_title.keys()
    index = CorpusIndex.build(
        [by_title["Team Spirit"], by_title["DreamHack/2013/Winter"]],
        embedder=HashEmbedder(dim=64),
    )
    results = index.search("Team Spirit", k=5)
    assert results, "поиск по реальному корпусу пуст"
    assert results[0].chunk.title == "Team Spirit"


# --- отпечаток корпуса (кэширование пересборки индекса) ---


def _synthetic_corpus(tmp_path: Path) -> Path:
    corpus = tmp_path / "corpus"
    (corpus / "liquipedia").mkdir(parents=True)
    (corpus / "liquipedia" / "Team_Spirit.wikitext").write_text(
        "'''Team Spirit''' is a Russian esports organization.", encoding="utf-8"
    )
    (corpus / "manifest.json").write_text(
        json.dumps(
            [
                {
                    "kind": "team",
                    "title": "Team Spirit",
                    "file": "corpus/liquipedia/Team_Spirit.wikitext",
                    "url": "https://example.com/spirit",
                },
                {
                    "kind": "vrs",
                    "file": "vrs/standings.md",
                    "url": "https://example.com/vrs",
                },
            ]
        ),
        encoding="utf-8",
    )
    return corpus


def test_fingerprint_stable_for_same_corpus(tmp_path: Path) -> None:
    corpus = _synthetic_corpus(tmp_path)
    assert corpus_fingerprint(corpus) == corpus_fingerprint(corpus)


def test_fingerprint_changes_when_corpus_changes(tmp_path: Path) -> None:
    corpus = _synthetic_corpus(tmp_path)
    before = corpus_fingerprint(corpus)
    page = corpus / "liquipedia" / "Team_Spirit.wikitext"
    page.write_text(page.read_text(encoding="utf-8") + " More facts.", encoding="utf-8")
    assert corpus_fingerprint(corpus) != before


def test_fingerprint_ignores_non_indexed_files(tmp_path: Path) -> None:
    corpus = _synthetic_corpus(tmp_path)
    before = corpus_fingerprint(corpus)
    (corpus.parent / "vrs").mkdir()
    (corpus.parent / "vrs" / "standings.md").write_text("x", encoding="utf-8")
    assert corpus_fingerprint(corpus) == before


# --- русский запрос → английский корпус (мультилингвальная модель) ---

INDEX_DIR = ROOT / "data" / "index"


@pytest.mark.skipif(
    not (INDEX_DIR / "chunks.jsonl").exists(), reason="нет собранного индекса"
)
def test_cologne_demo_query_finds_2014_chunk_with_url() -> None:
    """Демо-критерий тикета 02: запрос про ESL One Cologne 2014.

    Корпус англоязычный, поэтому агент формулирует запрос на английском
    (см. инструкцию инструмента rag_search) — проверяем этот механизм.
    """
    from cs2agent.rag import FastEmbedEmbedder

    index = CorpusIndex.load(INDEX_DIR, embedder=FastEmbedEmbedder())
    results = index.search("ESL One Cologne 2014 winner", k=4)
    assert results, "поиск пуст"
    assert any(
        r.chunk.title == "ESL/One/2014/Cologne" for r in results
    ), [r.chunk.title for r in results]
    assert all(r.chunk.url.startswith("https://") for r in results)


@pytest.mark.skipif(
    not (INDEX_DIR / "chunks.jsonl").exists(), reason="нет собранного индекса"
)
def test_crosslingual_query_finds_relevant_english_doc() -> None:
    """Мультилингвальность модели: русский запрос находит английский контент."""
    from cs2agent.rag import FastEmbedEmbedder

    index = CorpusIndex.load(INDEX_DIR, embedder=FastEmbedEmbedder())
    results = index.search("состав команды Team Spirit", k=4)
    assert results, "поиск пуст"
    assert any("Team Spirit" in r.chunk.title for r in results), [
        r.chunk.title for r in results
    ]
