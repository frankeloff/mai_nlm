"""Тесты MCP-сервера «cs2-data» — тикет 03.

Шов: stdio-протокол MCP. Тесты — полноправный MCP-клиент: поднимают сервер
как отдельный процесс и вызывают инструменты. Данные — реальные, из data/.
Сессия открывается внутри теста (вход и выход в одной задаче — требование anyio).
"""
from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parents[1]
SERVER = ROOT / "mcp_server" / "cs2_data.py"
PYTHON = ROOT / ".venv" / "bin" / "python"

pytestmark = pytest.mark.skipif(
    not (ROOT / "data" / "weapons.csv").exists(), reason="нет данных"
)


@asynccontextmanager
async def mcp_session():
    params = StdioServerParameters(command=str(PYTHON), args=[str(SERVER)])
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            yield session


async def call(session: ClientSession, tool: str, args: dict) -> dict | list:
    result = await session.call_tool(tool, args)
    assert not result.is_error, result.content
    return json.loads(result.content[0].text)


async def test_server_exposes_expected_tools() -> None:
    async with mcp_session() as session:
        tools = await session.list_tools()
        names = {t.name for t in tools.tools}
        assert {
            "weapon_info",
            "compare_weapons",
            "loadout_for_budget",
            "vrs_top",
            "vrs_team",
            "vrs_team_history",
            "team_map_stats",
            "map_callouts",
        } <= names


async def test_weapon_info_ak47() -> None:
    async with mcp_session() as session:
        info = await call(session, "weapon_info", {"name": "AK-47"})
    assert info["name"] == "AK-47"
    assert info["price"] == 2700
    assert info["damage"] == 36
    assert info["rpm"] == pytest.approx(600.0, rel=0.01)


async def test_weapon_info_case_insensitive() -> None:
    async with mcp_session() as session:
        info = await call(session, "weapon_info", {"name": "ak47"})
    assert info["name"] == "AK-47"


async def test_compare_weapons() -> None:
    async with mcp_session() as session:
        cmp = await call(
            session, "compare_weapons", {"first": "AK-47", "second": "M4A1-S"}
        )
    assert {cmp["first"]["name"], cmp["second"]["name"]} == {"AK-47", "M4A1-S"}
    assert cmp["first"]["price"] < cmp["second"]["price"]


async def test_loadout_fits_budget() -> None:
    async with mcp_session() as session:
        loadout = await call(
            session, "loadout_for_budget", {"budget": 5400, "side": "t"}
        )
    assert loadout["total"] <= 5400
    assert loadout["total"] > 3000
    names = [item["name"] for item in loadout["items"]]
    assert any("AK-47" in n for n in names)


async def test_loadout_mid_budget_still_buys_rifle() -> None:
    """Регресс: резерв под гранаты не должен блокировать доступную винтовку."""
    async with mcp_session() as session:
        loadout = await call(
            session, "loadout_for_budget", {"budget": 4100, "side": "t"}
        )
    assert loadout["total"] <= 4100
    names = [item["name"] for item in loadout["items"]]
    assert any("AK-47" in n for n in names), loadout


async def test_vrs_top() -> None:
    async with mcp_session() as session:
        top = await call(session, "vrs_top", {"n": 3})
    assert len(top) == 3
    assert [e["rank"] for e in top] == [1, 2, 3]
    assert all(e["team"] and e["points"] > 0 for e in top)


async def test_vrs_team_case_insensitive() -> None:
    async with mcp_session() as session:
        team = await call(session, "vrs_team", {"team": "mouz"})
    assert team["rank"] == 1
    assert team["team"] == "MOUZ"
    assert len(team["roster"]) == 5


async def test_vrs_team_history_spans_snapshots() -> None:
    async with mcp_session() as session:
        history = await call(session, "vrs_team_history", {"team": "MOUZ"})
    assert len(history) >= 3
    dates = [h["date"] for h in history]
    assert dates == sorted(dates)
    assert all("rank" in h and "points" in h for h in history)


async def test_map_callouts_russian() -> None:
    async with mcp_session() as session:
        callouts = await call(
            session, "map_callouts", {"map_name": "Mirage", "lang": "ru"}
        )
    assert callouts["map"] == "Mirage"
    assert len(callouts["callouts"]) >= 15
    ru_names = [c["name"] for c in callouts["callouts"]]
    assert any("Платформа" in n or "Мид" in n or "Рампа" in n for n in ru_names)


async def test_map_callouts_unknown_map_is_error() -> None:
    async with mcp_session() as session:
        result = await session.call_tool(
            "map_callouts", {"map_name": "de_nuke_old", "lang": "ru"}
        )
    assert result.is_error


needs_mapstats = pytest.mark.skipif(
    not (ROOT / "data" / "mapstats.json").exists(), reason="нет mapstats.json"
)


@needs_mapstats
async def test_team_map_stats_known_team() -> None:
    async with mcp_session() as session:
        stats = await call(session, "team_map_stats", {"team": "MOUZ"})
    assert stats["team"] == "MOUZ"
    assert stats["maps"], "нет статистики по картам"
    assert all({"map", "wins", "losses", "winrate"} <= set(s) for s in stats["maps"])
    assert stats["matches"], "нет списка матчей"
    assert all("url" in m and "opponent" in m for m in stats["matches"])


@needs_mapstats
async def test_team_map_stats_head_to_head_filter() -> None:
    async with mcp_session() as session:
        stats = await call(
            session, "team_map_stats", {"team": "MOUZ", "opponent": "Team Spirit"}
        )
    assert stats["matches"], "нет очных матчей MOUZ — Team Spirit"
    assert {m["opponent"] for m in stats["matches"]} == {"Team Spirit"}


@needs_mapstats
async def test_team_map_stats_unknown_team_is_error() -> None:
    async with mcp_session() as session:
        result = await session.call_tool(
            "team_map_stats", {"team": "Команда мечты"}
        )
    assert result.is_error
