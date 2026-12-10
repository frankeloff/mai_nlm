"""Тесты статистики карт по мейджорам — тикет 08.

Парсер вики-текста stage-страниц Liquipedia ({{Match}}/{{Map}}), агрегация
по командам и MCP-инструмент ``team_map_stats``.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from cs2agent.data import load_mapstats
from cs2agent.mapstats import (
    MapMatch,
    MapResult,
    MapWl,
    aggregate_team,
    parse_matches,
    resolve_team_name,
)

ROOT = Path(__file__).resolve().parents[1]

FIXTURE = """
{{Match
\t|opponent1={{TeamOpponent|bb team}}|opponent2={{TeamOpponent|nemiga}}
\t|date=December 2, 2026 - 12:00 {{Abbr/SGT}} |finished=true
\t|twitch=PGL CS2 |youtube=PGL/Vz0HzIrMyfA |kick=PGL CS2
\t|map1={{Map|map=Inferno|finished=true
\t\t|t1firstside=ct|t1t=7|t1ct=6|t2t=6|t2ct=0
\t\t|stats=245394|vod=https://youtu.be/YIhCU2c0m9E?t=26}}
\t|map2={{Map|map=Nuke|finished=true
\t\t|t1firstside=t|t1t=4|t1ct=1|t2t=5|t2ct=8
\t\t|stats=245398|vod=https://youtu.be/YIhCU2c0m9E?t=2659}}
\t|map3={{Map|map=Dust II|finished=true
\t\t|t1firstside=ct|t1t=3|t1ct=5|t2t=7|t2ct=6
\t\t|stats=245403|vod=https://youtu.be/YIhCU2c0m9E?t=5216}}
\t|hltv=2400757
\t}}
{{Match
\t|opponent1={{TeamOpponent|team spirit|score=2}}|opponent2={{TeamOpponent|mouz|score=0}}
\t|date=December 6, 2026 - 20:20 {{Abbr/SGT}} |finished=true
\t|map1={{Map|map=Mirage|finished=true
\t\t|t1t=9|t1ct=4|t2t=2|t2ct=6}}
\t|map2={{Map|map=Inferno|finished=true
\t\t|t1t=7|t1ct=6|t2t=4|t2ct=1}}
\t}}
{{Match
\t|opponent1={{TeamOpponent|future team}}|opponent2={{TeamOpponent|other team}}
\t|date=December 7, 2026 - 15:00 {{Abbr/SGT}} |finished=false
\t|map1={{Map|map=Overpass|finished=false
\t\t|t1t=3|t1ct=2|t2t=5|t2ct=4}}
\t}}
"""


ALIASES = {
    "bb team": "BB Team",
    "nemiga": "Nemiga",
    "team spirit": "Team Spirit",
    "mouz": "MOUZ",
}


def test_parse_matches_teams_date_maps() -> None:
    """{{Match}} → команды, дата, карты со счётом по половинам."""
    matches = parse_matches(FIXTURE, url="https://liquipedia.net/counterstrike/PGL/2026/Singapore/Stage_3", aliases=ALIASES)
    assert len(matches) == 2  # третий матч не закончен — не считается
    m = matches[0]
    assert m.team1 == "BB Team"
    assert m.team2 == "Nemiga"
    assert m.date == "December 2, 2026"
    assert [(r.map, r.score1, r.score2) for r in m.maps] == [
        ("Inferno", 13, 6),
        ("Nuke", 5, 13),
        ("Dust II", 8, 13),
    ]


def test_parse_matches_skips_unfinished() -> None:
    """Незавершённый матч не попадает в статистику."""
    matches = parse_matches(FIXTURE, url="u", aliases=ALIASES)
    assert all(m.maps for m in matches)
    assert "Future Team" not in {m.team1 for m in matches} | {m.team2 for m in matches}


def test_parse_match_names_normalized() -> None:
    """Имена команд приходят в каноническом виде (BB Team, Team Spirit)."""
    matches = parse_matches(FIXTURE, url="u", aliases=ALIASES)
    names = {m.team1 for m in matches} | {m.team2 for m in matches}
    assert "Team Spirit" in names and "MOUZ" in names


def test_aggregate_team_wins_losses() -> None:
    """Агрегация: по команде — W/L на каждой карте и список матчей."""
    matches = parse_matches(FIXTURE, url="u", aliases=ALIASES)
    stats = aggregate_team(matches, "BB Team")
    by_map = {s.map: s for s in stats.maps}
    assert by_map["Inferno"].wins == 1 and by_map["Inferno"].losses == 0
    assert by_map["Nuke"].wins == 0 and by_map["Nuke"].losses == 1
    assert stats.matches and stats.matches[0].opponent == "Nemiga"
    assert stats.matches[0].result.startswith("loss 1:2")


def test_aggregate_team_head_to_head_counts() -> None:
    """Матчи против конкретного соперника выделяются отдельно (для veto)."""
    matches = parse_matches(FIXTURE, url="u", aliases=ALIASES)
    stats = aggregate_team(matches, "Team Spirit")
    assert stats.maps[0].map in {"Mirage", "Inferno"}
    assert stats.matches[0].result == "win 2:0 (Mirage 13:8, Inferno 13:5)"


def test_resolve_team_name_aliases() -> None:
    """Регрессия реального прогона: агент назвал команду «Team Spirit»,
    а в статистике она лежит как «Spirit» (канон из VRS) — до фикса
    aggregate_team молча не находил матчи, ход Тренера оставался «без данных».
    """
    match = MapMatch(
        date="d",
        url="u",
        team1="Spirit",
        team2="MOUZ",
        maps=(MapResult(map="Mirage", score1=16, score2=5),),
    )
    matches = [match]
    assert resolve_team_name(matches, "Team Spirit") == "Spirit"
    assert resolve_team_name(matches, "spirit") == "Spirit"
    assert resolve_team_name(matches, "MOUZ") == "MOUZ"
    assert resolve_team_name(matches, "mouz") == "MOUZ"
    assert resolve_team_name(matches, "Нет такой") is None
    # статистика под алиасом считается и зовётся каноническим именем
    stats = aggregate_team(matches, "Team Spirit")
    assert stats.team == "Spirit"
    assert stats.maps[0] == MapWl(map="Mirage", wins=1, losses=0)


def test_aggregate_unknown_team_hint_lists_known() -> None:
    """Ошибка про неизвестную команду подсказывает, кто есть в статистике."""
    matches = parse_matches(FIXTURE, url="u", aliases=ALIASES)
    with pytest.raises(ValueError, match="BB Team") as exc:
        aggregate_team(matches, "Natus Vincere")
    assert "Проверь написание" in str(exc.value), "нет подсказки об опечатке"


def test_alias_keys_strip_org_words() -> None:
    """«Team Spirit» матчится и по полному ключу, и по короткому «spirit»."""
    from cs2agent.mapstats import alias_keys

    assert alias_keys("Team Spirit") == ["teamspirit", "spirit"]
    assert alias_keys("G2 Esports") == ["g2esports", "g2"]
    assert alias_keys("MOUZ") == ["mouz"]


OT_FIXTURE = """
{{Match
\t|opponent1={{TeamOpponent|legacy}}|opponent2={{TeamOpponent|navi}}
\t|date=December 4, 2026 - 21:30 {{Abbr/SGT}} |finished=true
\t|map1={{Map|map=Ancient|finished=true
\t\t|t1firstside=ct|t1t=6|t1ct=6|t2t=6|t2ct=6
\t\t|o1t1firstside=t|o1t1t=1|o1t1ct=0|o1t2t=2|o1t2ct=2
\t\t|stats=245411}}
\t}}
"""


def test_parse_overtime_counts_into_final_score() -> None:
    """Овертаймы (|o1t1t=…) добивают счёт: 12:12 + OT → 13:16, не 12:12."""
    matches = parse_matches(OT_FIXTURE, url="u", aliases={"navi": "Natus Vincere"})
    assert len(matches) == 1
    assert list(matches[0].maps) == [
        MapResult(map="Ancient", score1=13, score2=16)
    ]


def test_load_mapstats_roundtrip(tmp_path: Path) -> None:
    """mapstats.json → список матчей (тот же шов, что и остальные данные)."""
    matches = parse_matches(FIXTURE, url="u")
    payload = {
        "source": "Liquipedia",
        "generated": "2026-12-10",
        "matches": [
            {
                "date": m.date,
                "tournament": "PGL Major Singapore 2026",
                "url": m.url,
                "team1": m.team1,
                "team2": m.team2,
                "maps": [{"map": r.map, "score1": r.score1, "score2": r.score2} for r in m.maps],
            }
            for m in matches
        ],
    }
    path = tmp_path / "mapstats.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    loaded = load_mapstats(path)
    assert len(loaded) == len(matches)
    assert loaded[1].team1 == "Team Spirit"
    assert loaded[1].maps[0].map == "Mirage"
