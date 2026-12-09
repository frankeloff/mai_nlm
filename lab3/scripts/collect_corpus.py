#!/usr/bin/env python3
"""Сбор RAG-корпуса и справочных данных для «Штаба аналитика».

Источники:
  - Liquipedia (CC BY-SA): страницы мейджоров и топ-команд, вики-текст
  - Valve: Major Supplemental Rulebook, VRS-рейтинги (Markdown)
  - counterstrikego.com: CSV характеристик оружия
  - sink3x/cs2-server-admin-callouts: коллауты карт (MIT)

Уважает условия Liquipedia API: кастомный User-Agent, пауза 2.5 с между
запросами, gzip. Запуск: .venv/bin/python scripts/collect_corpus.py
"""
from __future__ import annotations

import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CORPUS = DATA / "corpus"
LIQ = CORPUS / "liquipedia"
VRS = DATA / "vrs"

UA = (
    "cs2-analyst-hq/0.1 "
    "(educational lab project; https://github.com/frankeloff/mai_nlm; "
    "contact: ruskiborg@list.ru)"
)
LP_API = "https://liquipedia.net/counterstrike/api.php"
DELAY = 2.5  # Liquipedia: не чаще 1 запроса в 2 секунды

# Все мейджоры CS:GO/CS2 (2013–2026) + избранные крупные турниры.
MAJOR_PAGES = [
    "DreamHack Winter 2013",
    "ESL/Major_Series_One/2014/Katowice",
    "ESL One: Cologne 2014",
    "DreamHack Winter 2014",
    "ESL/One/2015/Katowice",
    "ESL One: Cologne 2015",
    "DreamHack/2015/Cluj-Napoca",
    "MLG/2016/Columbus",
    "ESL/One/2016/Cologne",
    "ELEAGUE/2017/Major",
    "PGL/2017/Krakow",
    "ELEAGUE/2018/Major",
    "FACEIT/2018/Major",
    "IEM Katowice 2019",
    "StarLadder/2019/Major",
    "PGL/2021/Stockholm",
    "PGL/2022/Antwerp",
    "Intel Extreme Masters/2022/Rio",
    "BLAST/2023/Major",
    "PGL/2024/Copenhagen",
    "Perfect World/2024/Shanghai",
    "BLAST/Major/2025/Austin",
    "StarLadder/2025/Major",
    "PGL/2026/Singapore",
    # Обзорные страницы
    "Majors",
    "Counter-Strike Majors",
    # Крупные турниры вне мейджоров
    "Intel Extreme Masters/2026/Cologne",
    "Intel Extreme Masters/2026/Katowice",
]

VRS_SNAPSHOTS = [
    "live/2026/standings_global_2026_12_07.md",
    "live/2026/standings_global_2026_11_02.md",
    "live/2026/standings_global_2026_10_05.md",
    "live/2026/standings_global_2026_09_07.md",
]

STATIC = {
    "weapons.csv": "https://counterstrikego.com/guides/cs2-weapon-stats.csv",
    "callouts.json": "https://raw.githubusercontent.com/sink3x/cs2-server-admin-callouts/main/callouts.json",
    "corpus/valve_major_rulebook.md": "https://raw.githubusercontent.com/ValveSoftware/counter-strike_rules_and_regs/main/major-supplemental-rulebook.md",
    "corpus/valve_tournament_requirements.md": "https://raw.githubusercontent.com/ValveSoftware/counter-strike_rules_and_regs/main/tournament-operation-requirements.md",
}

VRS_RAW = "https://raw.githubusercontent.com/ValveSoftware/counter-strike_regional_standings/main/"
TOP_TEAMS = 35


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def safe_name(title: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "__", title)


class Liquipedia:
    def __init__(self) -> None:
        self._client = httpx.Client(
            headers={"User-Agent": UA}, timeout=60.0, follow_redirects=True
        )
        self._last = 0.0

    def _throttle(self) -> None:
        wait = DELAY - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.monotonic()

    def api(self, **params) -> dict:
        for attempt in range(3):
            self._throttle()
            r = self._client.get(LP_API, params={"format": "json", **params})
            if r.status_code == 429:
                log(f"  429, жду 30 с (попытка {attempt + 1})")
                time.sleep(30)
                continue
            r.raise_for_status()
            return r.json()
        raise RuntimeError("Liquipedia: слишком много 429")

    def wikitext(self, title: str) -> str | None:
        """Вики-текст страницы; редиректы проходятся до цели (до 2 переходов)."""
        target = title
        for _ in range(3):
            data = self.api(
                action="query",
                prop="revisions",
                rvprop="content",
                rvslots="main",
                titles=target,
            )
            page = next(iter(data.get("query", {}).get("pages", {}).values()))
            if "missing" in page or "revisions" not in page:
                return None
            text = page["revisions"][0]["slots"]["main"]["*"]
            m = re.match(r"\s*#REDIRECT\s*\[\[([^\]|#]+)", text)
            if not m:
                return text
            target = m.group(1).strip()
        return None

    def search(self, query: str) -> str | None:
        data = self.api(action="query", list="search", srsearch=query, srlimit=3)
        hits = data.get("query", {}).get("search", [])
        return hits[0]["title"] if hits else None


def parse_vrs_teams(md: str, limit: int) -> list[str]:
    teams = []
    for line in md.splitlines():
        m = re.match(r"^\|\s*(\d+)\s*\|\s*\d+\s*\|\s*(.+?)\s*\|", line)
        if m:
            teams.append(m.group(2).strip())
    return teams[:limit]


def main() -> None:
    LIQ.mkdir(parents=True, exist_ok=True)
    VRS.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []
    now = datetime.now(timezone.utc).isoformat()

    # --- статичные справочники ---
    log("Скачиваю статичные справочники...")
    with httpx.Client(headers={"User-Agent": UA}, timeout=120.0, follow_redirects=True) as c:
        for rel, url in STATIC.items():
            path = DATA / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            r = c.get(url)
            r.raise_for_status()
            path.write_bytes(r.content)
            log(f"  {rel}: {len(r.content)} байт")
            manifest.append({"kind": "static", "file": rel, "url": url, "fetched_at": now})
        for snap in VRS_SNAPSHOTS:
            r = c.get(VRS_RAW + snap)
            r.raise_for_status()
            out = VRS / Path(snap).name
            out.write_bytes(r.content)
            log(f"  vrs/{out.name}: {len(r.content)} байт")
            manifest.append({"kind": "vrs", "file": f"vrs/{out.name}", "url": VRS_RAW + snap, "fetched_at": now})

    # --- Liquipedia ---
    lp = Liquipedia()
    skipped: list[dict] = []
    log("Качаю страницы мейджоров и турниров...")
    for title in MAJOR_PAGES:
        text = lp.wikitext(title)
        if text is None:
            log(f"  ПРОПУСК (нет страницы): {title}")
            skipped.append({"title": title, "reason": "страница не найдена"})
            continue
        fname = f"{safe_name(title)}.wikitext"
        (LIQ / fname).write_text(text, encoding="utf-8")
        url = "https://liquipedia.net/counterstrike/" + title.replace(" ", "_")
        manifest.append({"kind": "major", "title": title, "file": f"corpus/liquipedia/{fname}", "url": url, "fetched_at": now})
        log(f"  {title}: {len(text)} символов")

    # --- топ-команды из свежего VRS ---
    latest = VRS / Path(VRS_SNAPSHOTS[0]).name
    teams = parse_vrs_teams(latest.read_text(encoding="utf-8"), TOP_TEAMS)
    log(f"Команд из VRS: {len(teams)}")
    for team in teams:
        title = lp.search(team)
        if title is None:
            log(f"  ПРОПУСК (не нашёл): {team}")
            skipped.append({"title": team, "reason": "поиск не дал результатов"})
            continue
        text = lp.wikitext(title)
        if text is None:
            log(f"  ПРОПУСК (нет страницы): {title}")
            skipped.append({"title": title, "reason": "страница не найдена"})
            continue
        fname = f"{safe_name(title)}.wikitext"
        (LIQ / fname).write_text(text, encoding="utf-8")
        url = "https://liquipedia.net/counterstrike/" + title.replace(" ", "_")
        manifest.append({"kind": "team", "title": title, "file": f"corpus/liquipedia/{fname}", "url": url, "fetched_at": now})
        log(f"  {team} -> {title}: {len(text)} символов")

    (CORPUS / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (CORPUS / "skipped.json").write_text(
        json.dumps(skipped, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    log(f"Готово. Документов в манифесте: {len(manifest)}; пропущено: {len(skipped)}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # noqa: BLE001
        log(f"ОШИБКА: {e}")
        sys.exit(1)
