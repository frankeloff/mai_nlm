"""Загрузка справочников и корпуса: VRS-рейтинги, оружие, коллауты, манифест.

Единственное место, знающее форматы файлов в ``data/``. Остальной код
(агент, MCP-сервер, RAG) получает отсюда типизированные структуры.
"""
from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import dataclass
from pathlib import Path

# | 1 | 1959 | MOUZ | PR, Spinx, ... | ...
_VRS_ROW = re.compile(r"^\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(.+?)\s*\|\s*(.+?)\s*\|")


@dataclass(frozen=True)
class VrsEntry:
    """Строка VRS-рейтинга Valve: место, очки, команда, ростер."""

    rank: int
    points: int
    team: str
    roster: tuple[str, ...]
    date: str


@dataclass(frozen=True)
class Weapon:
    """Характеристики оружия: цена, урон, темп стрельбы (выстрелов в минуту)."""

    name: str
    category: str
    price: int
    kill_award: int
    damage: int
    rpm: float
    armor_ratio: float
    magazine: int

    @property
    def dps(self) -> float:
        return self.damage * self.rpm / 60.0


@dataclass(frozen=True)
class Callout:
    name: str
    name_ru: str | None
    side: str
    bombsite: str


@dataclass(frozen=True)
class CalloutMap:
    display_name: str
    places: tuple[Callout, ...]


@dataclass(frozen=True)
class Callouts:
    maps: dict[str, CalloutMap]


@dataclass(frozen=True)
class ManifestEntry:
    """Документ корпуса: файл, источник, URL для цитирования."""

    kind: str
    file: str
    url: str
    title: str | None = None


def load_mapstats(path: str | Path) -> list[MapMatch]:
    """Статистика карт по мейджорам (data/mapstats.json) → список матчей."""
    from cs2agent.mapstats import MapMatch, MapResult

    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [
        MapMatch(
            date=item["date"],
            url=item.get("url", ""),
            team1=item["team1"],
            team2=item["team2"],
            maps=tuple(
                MapResult(map=m["map"], score1=m["score1"], score2=m["score2"])
                for m in item["maps"]
            ),
            tournament=item.get("tournament", ""),
        )
        for item in raw["matches"]
    ]


def load_vrs(md: str, date: str) -> list[VrsEntry]:
    """Парсит Markdown-снапшот VRS-рейтинга Valve."""
    entries: list[VrsEntry] = []
    for line in md.splitlines():
        m = _VRS_ROW.match(line)
        if not m:
            continue
        rank, points, team, roster = m.groups()
        entries.append(
            VrsEntry(
                rank=int(rank),
                points=int(points),
                team=team.strip(),
                roster=tuple(p.strip() for p in roster.split(",") if p.strip()),
                date=date,
            )
        )
    return entries


def load_weapons(csv_text: str) -> list[Weapon]:
    """Парсит CSV характеристик оружия; rpm считается из cycle_time."""
    weapons: list[Weapon] = []
    for row in csv.DictReader(io.StringIO(csv_text)):
        cycle_time = float(row["cycle_time"].split("|")[0])
        weapons.append(
            Weapon(
                name=row["weapon"],
                category=row["type"],
                price=int(row["price"]),
                kill_award=int(row["kill_award"]),
                damage=int(row["damage"]),
                rpm=60.0 / cycle_time,
                armor_ratio=float(row["armor_ratio"]),
                magazine=int(row["magazine"]),
            )
        )
    return weapons


def load_callouts(path: str | Path) -> Callouts:
    """Коллауты карт: место на карте + локализация (ru)."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    names = raw.get("names", {})
    maps: dict[str, CalloutMap] = {}
    for map_id, info in raw.get("maps", {}).items():
        places = []
        for p in info.get("places", []):
            place_name, _x, _y, side, bombsite, _floor = p
            ru = names.get(place_name, {}).get("ru")
            places.append(Callout(name=place_name, name_ru=ru, side=side, bombsite=bombsite))
        maps[map_id] = CalloutMap(
            display_name=info.get("name", map_id), places=tuple(places)
        )
    return Callouts(maps=maps)


def load_manifest(path: str | Path) -> list[ManifestEntry]:
    """Манифест корпуса: какие документы есть и откуда."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [
        ManifestEntry(
            kind=item["kind"],
            file=item["file"],
            url=item["url"],
            title=item.get("title"),
        )
        for item in raw
    ]
