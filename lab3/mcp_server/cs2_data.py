#!/usr/bin/env python3
"""MCP-сервер «cs2-data»: статичные справочники CS 2.

Оружие (CSV), VRS-рейтинги Valve, коллауты карт. Отдельный процесс по stdio
(ADR-0002). Запуск: .venv/bin/python mcp_server/cs2_data.py
"""
from __future__ import annotations

import functools
import json
import re
from pathlib import Path
from typing import Literal

from mcp.server.mcpserver import MCPServer

from cs2agent.data import VrsEntry, load_callouts, load_mapstats, load_vrs, load_weapons
from cs2agent.mapstats import aggregate_team, resolve_team_name
from cs2agent.mapstats import norm_name as _norm

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

mcp = MCPServer("cs2-data")

Side = Literal["t", "ct"]

_ARMOR_COST = 1000  # Kevlar + Helmet

# CSV не содержит сторону; для закупов важны именно основные стволы
_WEAPON_SIDE = {
    "Galil AR": "t",
    "AK-47": "t",
    "SG 553": "t",
    "Sawed-Off": "t",
    "MAC-10": "t",
    "FAMAS": "ct",
    "M4A1-S": "ct",
    "M4A4": "ct",
    "AUG": "ct",
    "MAG-7": "ct",
    "MP9": "ct",
    "USP-S": "ct",
    "P2000": "ct",
    "Five-SeveN": "ct",
}

_UTILITY_PRICES = (("Smoke Grenade", 300), ("Flashbang", 200), ("Flashbang", 200))

# сколько свежих матчей отдавать в team_map_stats (без подкачки истории)
_RECENT_MATCHES = 8


@functools.lru_cache(maxsize=1)
def _weapons() -> tuple:
    text = (DATA / "weapons.csv").read_text(encoding="utf-8")
    return tuple(load_weapons(text))


def _find_weapon(name: str):
    key = _norm(name)
    for w in _weapons():
        if _norm(w.name) == key:
            return w
    for w in _weapons():
        if key in _norm(w.name):
            return w
    raise ValueError(f"Оружие не найдено: {name!r}")


def _find_entry(entries: list[VrsEntry], key: str) -> VrsEntry:
    """Точное совпадение имени команды, затем нечёткое (подстрока)."""
    norm_key = _norm(key)
    for e in entries:
        if _norm(e.team) == norm_key:
            return e
    for e in entries:
        team = _norm(e.team)
        if norm_key in team or team in norm_key:
            return e
    raise ValueError(f"Команда не найдена в VRS-рейтинге: {key!r}")


def _vrs_snapshots() -> list[tuple[str, Path]]:
    snaps = []
    for path in sorted((DATA / "vrs").glob("standings_global_*.md")):
        m = re.search(r"(\d{4}_\d{2}_\d{2})", path.name)
        if m:
            snaps.append((m.group(1).replace("_", "-"), path))
    return snaps


@functools.lru_cache(maxsize=1)
def _mapstats() -> tuple:
    path = DATA / "mapstats.json"
    if not path.exists():
        raise RuntimeError(
            "Статистика карт не собрана: нет data/mapstats.json. "
            "Запусти .venv/bin/python scripts/fetch_mapstats.py и повтори."
        )
    return tuple(load_mapstats(path))


def _affordable(remaining: int, categories: tuple[str, ...], side: str) -> list:
    return [
        w
        for w in _weapons()
        if w.price <= remaining
        and w.category in categories
        and _WEAPON_SIDE.get(w.name, "both") in (side, "both")
    ]


def _weapon_dict(w) -> dict:
    return {
        "name": w.name,
        "category": w.category,
        "price": w.price,
        "kill_award": w.kill_award,
        "damage": w.damage,
        "rpm": round(w.rpm),
        "dps": round(w.dps, 1),
        "armor_ratio": w.armor_ratio,
        "magazine": w.magazine,
    }


@mcp.tool()
def weapon_info(name: str) -> str:
    """Характеристики одного оружия: цена, урон, темп стрельбы, DPS, магазин."""
    return json.dumps(_weapon_dict(_find_weapon(name)), ensure_ascii=False)


@mcp.tool()
def compare_weapons(first: str, second: str) -> str:
    """Сравнение двух видов оружия по цене, урону, темпу, DPS и броне с выводом."""
    a, b = _find_weapon(first), _find_weapon(second)
    if a.dps > b.dps and a.price <= b.price:
        verdict = f"{a.name} доминирует: не дороже, но урона в секунду больше."
    elif b.dps > a.dps and b.price <= a.price:
        verdict = f"{b.name} доминирует: не дороже, но урона в секунду больше."
    else:
        cheaper, pricier = (a, b) if a.price < b.price else (b, a)
        verdict = (
            f"{cheaper.name} дешевле на {pricier.price - cheaper.price}$ "
            f"({round(cheaper.dps)} против {round(pricier.dps)} DPS) — "
            f"выбор зависит от роли и экономики."
        )
    tankier = a if a.armor_ratio > b.armor_ratio else b
    verdict += (
        f" По пробитию брони эффективнее {tankier.name} "
        f"(коэффициент {max(a.armor_ratio, b.armor_ratio):.2f} против "
        f"{min(a.armor_ratio, b.armor_ratio):.2f}: выше — больше урона по броне)."
    )
    return json.dumps(
        {"first": _weapon_dict(a), "second": _weapon_dict(b), "verdict": verdict},
        ensure_ascii=False,
    )


@mcp.tool()
def loadout_for_budget(budget: int, side: Side) -> str:
    """Закуп под бюджет: броня + лучшее доступное оружие + гранаты на остаток."""
    if budget < 200:
        raise ValueError("Бюджета не хватает даже на пистолет.")
    items: list[dict] = []
    remaining = budget
    if remaining >= _ARMOR_COST:
        items.append({"name": "Kevlar + Helmet", "price": _ARMOR_COST, "role": "броня"})
        remaining -= _ARMOR_COST
    primary = None
    for categories in (("rifle", "sniper"), ("smg", "heavy", "pistol")):
        options = _affordable(remaining, categories, side)
        if options:
            primary = max(options, key=lambda w: w.dps)
            break
    if primary is None:
        raise ValueError("На такой бюджет нечего купить.")
    items.append(
        {"name": primary.name, "price": primary.price, "role": "основное оружие"}
    )
    remaining -= primary.price
    for name, price in _UTILITY_PRICES:
        if remaining >= price:
            items.append({"name": name, "price": price, "role": "граната"})
            remaining -= price
    total = sum(i["price"] for i in items)
    return json.dumps(
        {
            "budget": budget,
            "side": side,
            "items": items,
            "total": total,
            "change_left": budget - total,
            "reasoning": (
                f"Броня в приоритете ({_ARMOR_COST}$), затем лучшее оружие по DPS "
                f"в рамках остатка — {primary.name} ({primary.price}$), "
                f"остаток — на утилити."
            ),
        },
        ensure_ascii=False,
    )


@mcp.tool()
def vrs_top(n: int = 10) -> str:
    """Топ-N команд по официальному VRS-рейтингу Valve (свежий снапшот)."""
    if not 1 <= n <= 50:
        raise ValueError("n должен быть от 1 до 50.")
    date, path = _vrs_snapshots()[-1]
    entries = load_vrs(path.read_text(encoding="utf-8"), date=date)[:n]
    return json.dumps(
        [
            {"rank": e.rank, "team": e.team, "points": e.points, "roster": list(e.roster)}
            for e in entries
        ],
        ensure_ascii=False,
    )


@mcp.tool()
def vrs_team(team: str) -> str:
    """Позиция, очки и ростер команды в свежем VRS-рейтинге."""
    date, path = _vrs_snapshots()[-1]
    entry = _find_entry(load_vrs(path.read_text(encoding="utf-8"), date=date), team)
    return json.dumps(
        {
            "rank": entry.rank,
            "team": entry.team,
            "points": entry.points,
            "roster": list(entry.roster),
            "date": entry.date,
        },
        ensure_ascii=False,
    )


@mcp.tool()
def vrs_team_history(team: str) -> str:
    """Динамика команды по всем снапшотам VRS: дата → место и очки."""
    history = []
    for date, path in _vrs_snapshots():
        entries = load_vrs(path.read_text(encoding="utf-8"), date=date)
        try:
            entry = _find_entry(entries, team)
        except ValueError:
            continue
        history.append({"date": date, "rank": entry.rank, "points": entry.points})
    if not history:
        raise ValueError(f"Команда не найдена в истории VRS: {team!r}")
    return json.dumps(history, ensure_ascii=False)


@mcp.tool()
def team_map_stats(team: str, opponent: str = "") -> str:
    """Статистика команды по картам на мейджорах: W/L на каждой карте + матчи.

    Возвращает карты (wins/losses/winrate) и последние 8 матчей.
    opponent — очные матчи двух команд; если очных не было, вернёт общую
    статистику team с пометкой в note.
    Источник: stage-страницы мейджоров Liquipedia (лицензия CC BY-SA).
    """
    matches = _mapstats()
    note = "источник: stage-страницы мейджоров Liquipedia (CC BY-SA 3.0)"
    if opponent:
        resolved = {
            resolve_team_name(matches, team),
            resolve_team_name(matches, opponent),
        }
        wanted = {_norm(t) for t in resolved if t is not None}
        head_to_head = [
            m
            for m in matches
            if {_norm(m.team1), _norm(m.team2)} == wanted
        ]
        if head_to_head:
            matches = head_to_head
        else:
            note = (
                f"очных матчей {team} — {opponent} в статистике нет; "
                f"ниже общая статистика {team}. " + note
            )
    stats = aggregate_team(matches, team)
    return json.dumps(
        {
            "team": stats.team,
            "maps": [
                {
                    "map": s.map,
                    "wins": s.wins,
                    "losses": s.losses,
                    "winrate": round(s.winrate, 2),
                }
                for s in stats.maps
            ],
            "matches": [
                {
                    "date": r.date,
                    "tournament": r.tournament,
                    "opponent": r.opponent,
                    "result": r.result,
                    "url": r.url,
                }
                for r in stats.matches[:_RECENT_MATCHES]
            ],
            "note": note,
        },
        ensure_ascii=False,
    )


@mcp.tool()
def map_callouts(map_name: str, lang: str = "ru") -> str:
    """Коллауты карты (активный пул); lang: ru или en."""
    callouts = load_callouts(DATA / "callouts.json")
    key = _norm(map_name)
    map_id = next(
        (
            mid
            for mid, m in callouts.maps.items()
            if _norm(mid) == key or _norm(m.display_name) == key
        ),
        None,
    )
    if map_id is None:
        raise ValueError(
            f"Карта не найдена: {map_name!r}. Доступны: "
            + ", ".join(m.display_name for m in callouts.maps.values())
        )
    m = callouts.maps[map_id]
    return json.dumps(
        {
            "map": m.display_name,
            "callouts": [
                {
                    "name": (c.name_ru if lang == "ru" and c.name_ru else c.name),
                    "en": c.name,
                    "side": c.side,
                    "bombsite": c.bombsite,
                }
                for c in m.places
            ],
        },
        ensure_ascii=False,
    )


if __name__ == "__main__":
    mcp.run()
