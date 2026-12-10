#!/usr/bin/env python3
"""Сбор статистики карт по мейджорам — тикет 08.

Обходит stage-подстраницы мейджоров из корпуса (Liquipedia API), парсит
шаблоны {{Match}} с картами и складывает в data/mapstats.json: на каждый
матч — дата, турнир, URL, команды и карты со счётом.

Этикет Liquipedia: кастомный User-Agent, 1 запрос / 2.5 с, gzip.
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
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cs2agent.data import load_vrs
from cs2agent.mapstats import norm_name, parse_matches

BASE = "https://liquipedia.net/counterstrike/api.php"
UA = "MaiNlpLab3/1.0 (educational; ruskiborg@list.ru)"
PAUSE = 2.5  # этикет: 1 запрос / 2.5 с

# подстраницы с матчами: стадии, группы, плейофф
_STAGE_PAGE = re.compile(r"(Stage|Group|Playoff|Legends|Challengers|Qualifier)", re.I)


def api(params: dict, retries: int = 5) -> dict:
    """Один запрос к Liquipedia API (gzip, кастомный UA, пауза этикета).

    При 429/5xx — повтор с нарастающим ожиданием (30 с × номер попытки).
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
            raise
    raise RuntimeError("недостижимо")


def vrs_aliases() -> dict[str, str]:
    """Алиасы канонизации имён команд: все команды из всех VRS-снапшотов."""
    aliases: dict[str, str] = {}
    for path in sorted((ROOT / "data" / "vrs").glob("standings_global_*.md")):
        date = re.search(r"(\d{4}_\d{2}_\d{2})", path.name).group(1).replace("_", "-")
        for entry in load_vrs(path.read_text(encoding="utf-8"), date=date):
            aliases.setdefault(norm_name(entry.team), entry.team)
    return aliases


def major_sources() -> list[tuple[str, str, str]]:
    """Мейджоры из манифеста корпуса: (префикс подстраниц, название, URL)."""
    manifest = json.loads((ROOT / "data" / "corpus" / "manifest.json").read_text(encoding="utf-8"))
    majors = []
    for item in manifest:
        if item.get("kind") != "major":
            continue
        path = urllib.parse.urlparse(item["url"]).path
        prefix = path.removeprefix("/counterstrike/")
        title = (item.get("title") or prefix).strip()
        majors.append((prefix, title, item["url"]))
    return majors


def stage_subpages(prefix: str) -> list[str]:
    """Подстраницы турнира, где живут матчи (Stage/Group/Playoff)."""
    data = api(
        {
            "action": "query",
            "list": "allpages",
            "apprefix": prefix.replace("_", " "),
            "aplimit": "500",
            "format": "json",
        }
    )
    titles = [p["title"] for p in data.get("query", {}).get("allpages", [])]
    return [t for t in titles if _STAGE_PAGE.search(t)]


def fetch_page(title: str) -> str:
    """Вики-текст страницы по названию."""
    data = api({"action": "parse", "page": title, "prop": "wikitext", "format": "json"})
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

    all_matches = []
    for prefix, title, url in majors:
        try:
            subpages = stage_subpages(prefix)
        except Exception as e:  # noqa: BLE001 — краулер падает мягко, по турниру
            print(f"  ! {prefix}: не получили список подстраниц ({e})")
            continue
        got = 0
        for page in subpages:
            wt = fetch_page(page)
            matches = parse_matches(
                wt,
                url=f"https://liquipedia.net/counterstrike/{page.replace(' ', '_')}",
                aliases=aliases,
                tournament=title,
            )
            all_matches.extend(matches)
            got += len(matches)
        print(f"  {prefix}: {len(subpages)} stage-страниц, {got} матчей")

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
    out = ROOT / "data" / "mapstats.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    teams = {m.team1 for m in all_matches} | {m.team2 for m in all_matches}
    update_manifest()
    print(f"готово: {out} ({len(all_matches)} матчей, {len(teams)} команд)")


def update_manifest() -> None:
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
    manifest = [m for m in manifest if m.get("kind") != "mapstats"] + [entry]
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
