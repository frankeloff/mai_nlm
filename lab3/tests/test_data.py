"""Тесты загрузки справочников и корпуса — тикет 01.

Шов: публичные функции cs2agent.data. Синтетические фикстуры — детерминизм;
смоук на реальных файлах пропускается, если данных ещё нет.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from cs2agent.data import (
    load_callouts,
    load_manifest,
    load_vrs,
    load_weapons,
)

DATA = Path(__file__).resolve().parents[1] / "data"

VRS_SYNTHETIC = """### Standings as of 2026_12_07<br />
<br />

| Standing | Points | Team Name            | Roster                                             |                                                                                                   |
| :- | -: | :- | :- | :- |
| 1        |   1959 | MOUZ                 | PR, Spinx, torzsi, xelex, xertioN                  | [details](details/x.md)                        |
| 2        |   1938 | FURIA                | FalleN, KSCERATO, molodoy, YEKINDAR, yuurih        | [details](details/y.md)             |
"""

WEAPONS_SYNTHETIC = (
    "weapon,type,price,kill_award,damage,bullets_per_shot,headshot_multiplier,"
    "armor_ratio,penetration,range,range_modifier,cycle_time,magazine,reserve,"
    "movement_speed,spread,inaccuracy_standing,inaccuracy_crouching,inaccuracy_moving,"
    "recoil_magnitude,reserve_unit,game_build,game_files_date\n"
    "AK-47,rifle,2700,300,36,1,4,0.775,1,4096,0.98,0.1,30,3,215,"
    "0.001,0.0035,0.0021,0.01,30,magazines,2000935,2026-10-22\n"
    "Glock-18,pistol,200,300,30,1,4,0.94,1,4096,0.85,0.15|0.3,20,3,240,"
    "0.002|0.015,0.0056,0.0042|0.003,0.01|0.01295,18|30,magazines,2000935,2026-10-22\n"
)


# --- VRS ---

def test_vrs_parses_rank_points_team_roster() -> None:
    entries = load_vrs(VRS_SYNTHETIC, date="2026-12-07")
    assert [e.rank for e in entries] == [1, 2]
    assert entries[0].team == "MOUZ"
    assert entries[0].points == 1959
    assert list(entries[1].roster) == ["FalleN", "KSCERATO", "molodoy", "YEKINDAR", "yuurih"]


def test_vrs_ignores_non_table_lines() -> None:
    entries = load_vrs("| foo | bar |\nтекст без таблицы\n", date="2026-12-07")
    assert entries == []


@pytest.mark.skipif(not (DATA / "vrs").exists(), reason="нет данных")
def test_vrs_real_snapshot_smoke() -> None:
    files = sorted((DATA / "vrs").glob("standings_global_*.md"))
    assert files, "VRS-снапшоты не скачаны"
    entries = load_vrs(files[-1].read_text(encoding="utf-8"), date="2026-12-07")
    assert len(entries) >= 30
    assert entries[0].rank == 1
    assert all(len(e.roster) == 5 for e in entries[:5])
    assert all(e.points > 0 for e in entries)


# --- Оружие ---

def test_weapons_parses_core_fields_and_rpm() -> None:
    weapons = load_weapons(WEAPONS_SYNTHETIC)
    assert len(weapons) == 2
    ak = weapons[0]
    assert ak.name == "AK-47"
    assert ak.category == "rifle"
    assert ak.price == 2700
    assert ak.damage == 36
    assert ak.rpm == pytest.approx(600.0)  # 60 / 0.1 c


def test_weapons_takes_first_cycle_time_for_alt_fire() -> None:
    weapons = load_weapons(WEAPONS_SYNTHETIC)
    glock = weapons[1]
    assert glock.rpm == pytest.approx(400.0)  # 60 / 0.15, а не 60/0.3


@pytest.mark.skipif(not (DATA / "weapons.csv").exists(), reason="нет данных")
def test_weapons_real_csv_smoke() -> None:
    weapons = load_weapons((DATA / "weapons.csv").read_text(encoding="utf-8"))
    assert len(weapons) >= 25
    by_name = {w.name: w for w in weapons}
    assert by_name["AK-47"].price == 2700
    assert by_name["AWP"].damage >= 100


# --- Коллауты ---

@pytest.mark.skipif(not (DATA / "callouts.json").exists(), reason="нет данных")
def test_callouts_real_smoke() -> None:
    callouts = load_callouts(DATA / "callouts.json")
    assert "de_mirage" in callouts.maps
    mirage = callouts.maps["de_mirage"]
    assert mirage.display_name == "Mirage"
    assert len(mirage.places) >= 15
    # русский перевод есть хотя бы для части коллаутов
    ru = [p for p in mirage.places if p.name_ru]
    assert len(ru) >= 5


# --- Манифест корпуса ---

@pytest.mark.skipif(not (DATA / "corpus" / "manifest.json").exists(), reason="нет данных")
def test_manifest_real_smoke() -> None:
    manifest = load_manifest(DATA / "corpus" / "manifest.json")
    assert len(manifest) >= 40
    assert all(m.url for m in manifest)
    assert all(m.file for m in manifest)
    kinds = {m.kind for m in manifest}
    assert {"major", "team", "vrs", "static"} <= kinds
