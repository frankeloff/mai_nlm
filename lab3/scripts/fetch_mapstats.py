#!/usr/bin/env python3
"""Сбор статистики карт по мейджорам — тикет 08.

Обходит stage-подстраницы мейджоров из корпуса (Liquipedia API), парсит
шаблоны {{Match}} с картами и складывает в data/mapstats.json: на каждый
матч — дата, турнир, URL, команды и карты со счётом.

Этикет Liquipedia: кастомный User-Agent, 1 запрос / 2.5 с, gzip. Ответы
кэшируются в data/cache/liquipedia — при rate-limit (429) обход
останавливается с сохранением прогресса, повторный запуск добирает остаток.
Запуск: .venv/bin/python scripts/fetch_mapstats.py [--limit N-мейджоров]
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cs2agent.data import load_vrs
from cs2agent.mapstats import SHORT_ALIASES, alias_keys, norm_name, parse_matches

BASE = "https://liquipedia.net/counterstrike/api.php"
UA = "MaiNlpLab3/1.0 (educational; ruskiborg@list.ru)"
PAUSE = 2.5  # этикет: 1 запрос / 2.5 с
# кэш ответов: переживает rate-limit (429 у Liquipedia длинный) — повторный
# запуск добирает только недостающее, не перекачивая уже скачанное
CACHE = ROOT / "data" / "cache" / "liquipedia"

# подстраницы с матчами: стадии, группы, плейофф (квалификации не считаем —
# там полупрофессиональные составы, не относящиеся к статистике топ-команд)
_STAGE_PAGE = re.compile(r"(Stage|Group|Playoff|Legends|Challengers)", re.I)


class RateLimited(Exception):
    """429 держится дольше всех повторов — обход останавливаем, прогресс в кэше."""


def _cache_key(key: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9]+", "_", key).strip("_")[:180]
    return CACHE / f"{safe}.json"


def api(params: dict, retries: int = 4) -> dict:
    """Один запрос к Liquipedia API (gzip, кастомный UA, пауза этикета).

    При 429/5xx — повтор с нарастающим ожиданием (30 с × номер попытки);
    если не помогло — RateLimited (вызывающий сохраняет прогресс и выходит).
    """
    url = BASE + "?" + urllib.parse.urlencode(params)
    for attempt in range(1, retries + 1):
        req = urllib.request.Request(
            url, headers={"User-Agent": UA, "Accept-Encoding": "gzip"}
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
                if resp.headers.get("Content-Encoding") == "gzip":
                    data = gzip.decompress(data)
            time.sleep(PAUSE)
            return json.loads(data)
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503) and attempt < retries:
                wait = 30 * attempt
                print(f"    HTTP {e.code} — жду {wait} с и повторяю ({attempt}/{retries})")
                time.sleep(wait)
                continue
            if e.code == 429:
                raise RateLimited("Liquipedia: 429 не отпускает") from e
            raise
    raise RuntimeError("недостижимо")


def cached(key: str, params: dict) -> dict:
    """Ответ API с дисковым кэшем (переживает rate-limit и перезапуски)."""
    path = _cache_key(key)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    data = api(params)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return data


def vrs_aliases() -> dict[str, str]:
    """Алиасы канонизации имён команд: все команды из всех VRS-снапшотов.

    Ключи — и полное нормализованное имя («teamspirit»), и без орг-слов
    («spirit»); поверх — известные аббревиатуры Liquipedia (SHORT_ALIASES).
    """
    aliases: dict[str, str] = {norm_name(k): v for k, v in SHORT_ALIASES.items()}
    for path in sorted((ROOT / "data" / "vrs").glob("standings_global_*.md")):
        date = re.search(r"(\d{4}_\d{2}_\d{2})", path.name).group(1).replace("_", "-")
        for entry in load_vrs(path.read_text(encoding="utf-8"), date=date):
            for key in alias_keys(entry.team):
                aliases.setdefault(key, entry.team)
    return aliases


@dataclass(frozen=True)
class MajorSource:
    """Мейджор из корпуса: где искать матчи.

    local — вики-текст страницы турнира в корпусе (0 запросов); часть
    мейджоров держит все матчи прямо на своей странице.
    """

    prefix: str  # префикс подстраниц Liquipedia (Stage/Group/Playoff)
    title: str
    url: str
    local: Path | None


def major_sources() -> list[MajorSource]:
    """Мейджоры из манифеста корпуса."""
    manifest = json.loads((ROOT / "data" / "corpus" / "manifest.json").read_text(encoding="utf-8"))
    majors = []
    for item in manifest:
        if item.get("kind") != "major":
            continue
        path = urllib.parse.urlparse(item["url"]).path
        prefix = path.removeprefix("/counterstrike/")
        title = (item.get("title") or prefix).strip()
        local = ROOT / "data" / item["file"]
        majors.append(
            MajorSource(prefix, title, item["url"], local if local.exists() else None)
        )
    return majors


def corpus_matches(majors: list[MajorSource], aliases: dict[str, str]) -> dict[str, list]:
    """Матчи из локальных страниц мейджоров корпуса (без сети): название → матчи."""
    by_tournament: dict[str, list] = {}
    for major in majors:
        if major.local is None:
            continue
        matches = parse_matches(
            major.local.read_text(encoding="utf-8"),
            url=major.url,
            aliases=aliases,
            tournament=major.title,
        )
        by_tournament[major.title] = matches
    return by_tournament


def stage_subpages(prefix: str) -> list[str]:
    """Подстраницы турнира, где живут матчи (Stage/Group/Playoff)."""
    data = cached(
        f"list:{prefix}",
        {
            "action": "query",
            "list": "allpages",
            "apprefix": prefix.replace("_", " "),
            "aplimit": "500",
            "format": "json",
        },
    )
    titles = [p["title"] for p in data.get("query", {}).get("allpages", [])]
    return [t for t in titles if _STAGE_PAGE.search(t)]


def fetch_page(title: str) -> str:
    """Вики-текст страницы по названию (с кэшем)."""
    data = cached(
        f"page:{title}",
        {"action": "parse", "page": title, "prop": "wikitext", "format": "json"},
    )
    return data["parse"]["wikitext"]["*"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="только первые N мейджоров (отладка)")
    args = parser.parse_args()

    aliases = vrs_aliases()
    print(f"алиасы команд из VRS: {len(aliases)}")

    majors = major_sources()
    if args.limit:
        majors = majors[: args.limit]
    print(f"мейджоров в корпусе: {len(majors)}")

    # источник №1 — локальные страницы мейджоров (0 запросов к Liquipedia);
    # подстраницы добираем только тем мейджорам, где матчей на странице нет
    by_tournament = corpus_matches(majors, aliases)
    inline = {t: len(m) for t, m in by_tournament.items()}
    print(
        f"из локальных страниц: {sum(inline.values())} матчей "
        f"({sum(1 for n in inline.values() if n > 0)} мейджоров с инлайн-данными)"
    )

    def match_key(m) -> tuple:
        return (m.team1, m.team2, tuple((r.map, r.score1, r.score2) for r in m.maps))

    seen: set[tuple] = set()
    all_matches: list = []

    def add_fresh(m) -> bool:
        """Добавить матч, если такого ещё не было; True — новый."""
        key = match_key(m)
        if key in seen:
            return False
        seen.add(key)
        all_matches.append(m)
        return True

    stopped: str | None = None
    try:
        # сперва мейджоры, где на странице данных нет — им нужны подстраницы;
        # порядок: меньше инлайн-матчей — раньше (ценнее при коротких окнах)
        need_subpages = sorted(
            (mj for mj in majors if inline.get(mj.title, 0) < 5),
            key=lambda mj: inline.get(mj.title, 0),
        )
        for major in majors:
            for m in by_tournament.get(major.title, []):
                add_fresh(m)
        for major in need_subpages:
            try:
                subpages = stage_subpages(major.prefix)
            except RateLimited:
                raise
            except Exception as e:  # noqa: BLE001 — краулер падает мягко, по турниру
                print(f"  ! {major.prefix}: не получили список подстраниц ({e})")
                continue
            fresh = 0
            for page in subpages:
                matches = parse_matches(
                    fetch_page(page),
                    url=f"https://liquipedia.net/counterstrike/{page.replace(' ', '_')}",
                    aliases=aliases,
                    tournament=major.title,
                )
                fresh += sum(1 for m in matches if add_fresh(m))
            print(f"  {major.prefix}: {len(subpages)} stage-страниц, +{fresh} новых матчей")
    except RateLimited as e:
        stopped = str(e)
    out = ROOT / "data" / "mapstats.json"
    # пустой результат (сразу упёрлись в rate-limit) не должен затирать
    # уже собранные данные — прогресс добирается повторными запусками
    if all_matches or not out.exists():
        write_mapstats(all_matches, partial=bool(stopped))
    teams = {m.team1 for m in all_matches} | {m.team2 for m in all_matches}
    if stopped:
        print(f"  ! остановлено: {stopped} — повтори запуск, кэш сохранит прогресс")
        raise SystemExit(1)
    print(f"готово: {out} ({len(all_matches)} матчей, {len(teams)} команд)")


def write_mapstats(all_matches: list, *, partial: bool = False) -> None:
    """Матчи → data/mapstats.json + запись в манифест (частичный прогресс — тоже).

    partial=True — обход прерван rate-limit'ом: в манифесте это помечено,
    повторный запуск краулера добирает остаток.
    """
    payload = {
        "source": "Liquipedia",
        "license": "CC BY-SA 3.0 (https://liquipedia.net/counterstrike/Liquipedia:Copyrights)",
        "generated": time.strftime("%Y-%m-%d"),
        "matches": [
            {
                "date": m.date,
                "tournament": m.tournament,
                "url": m.url,
                "team1": m.team1,
                "team2": m.team2,
                "maps": [
                    {"map": r.map, "score1": r.score1, "score2": r.score2} for r in m.maps
                ],
            }
            for m in all_matches
        ],
    }
    (ROOT / "data" / "mapstats.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    update_manifest(partial=partial)


def update_manifest(*, partial: bool = False) -> None:
    """Записать mapstats.json в манифест данных (атрибуция источника)."""
    path = ROOT / "data" / "corpus" / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    entry = {
        "kind": "mapstats",
        "file": "mapstats.json",
        "url": "https://liquipedia.net/counterstrike/Category:Majors (stage-страницы)",
        "license": "CC BY-SA 3.0",
        "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S+00:00"),
    }
    if partial:
        entry["partial"] = True  # обход прерван rate-limit'ом, доберёт повторный запуск
    manifest = [m for m in manifest if m.get("kind") != "mapstats"] + [entry]
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
