"""Статистика команд по картам на мейджорах — тикет 08.

Источник — вики-текст stage-страниц турниров Liquipedia: шаблоны ``{{Match}}``
с картами ``{{Map|map=…|t1t=…|t1ct=…|t2t=…|t2ct=…}}`` (счёт по половинам).
Краулер (:mod:`scripts.fetch_mapstats`) собирает матчи в
``data/mapstats.json``; здесь — парсер, канонизация имён команд и агрегация
по команде (W/L на каждой карте + список матчей) для veto и MCP-инструмента.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping

# {{TeamOpponent|имя|прочие-параметры}} — пара opponents матча идёт подряд
_OPPONENT_PAIR = re.compile(
    r"opponent1=\{\{TeamOpponent\|([^|}]+)[^}]*\}\}"
    r"\|opponent2=\{\{TeamOpponent\|([^|}]+)[^}]*\}\}",
    re.DOTALL,
)
# {{Map|map=Имя|finished=true …|t1t=7|t1ct=6|t2t=6|t2ct=0 …}}
_MAP = re.compile(
    r"\{\{Map\|map=([^|}]+)([^}]*)\}\}",
    re.DOTALL,
)
_DATE = re.compile(r"\|date=([^-|}]+)")
_HALF_SCORE = re.compile(r"\|t(1|2)(t|ct)=(\d+)")
# овертаймы: |o1t1t=…|o1t1ct=…|o1t2t=… (номер OT × команда × сторона)
_OT_SCORE = re.compile(r"\|o\d+t(1|2)(t|ct)=(\d+)")


def norm_name(name: str) -> str:
    """Канонический ключ имени команды/карты: без разделителей, в нижнем регистре."""
    return re.sub(r"[\s\-_\.]", "", name).lower()


# organizational words that are not part of a team's distinctive name
_ORG_WORDS = ("team", "esports", "gaming", "clan", "sports")

# well-known Liquipedia short pages/abbreviations that cannot be derived
# from the full name (full names cover the rest via alias_keys)
SHORT_ALIASES = {
    "navi": "Natus Vincere",
    "vit": "Team Vitality",
    "nip": "Ninjas in Pyjamas",
    "1w": "1w Team",
    "100t": "100 Thieves",
}


def alias_keys(name: str) -> list[str]:
    """Canonical name → all alias keys: full and without organizational words.

    «Team Spirit» → ['teamspirit', 'spirit']; «G2 Esports» → ['g2esports', 'g2'].
    """
    full = norm_name(name)
    stripped = re.sub("|".join(_ORG_WORDS), "", full)
    return list(dict.fromkeys(k for k in (full, stripped) if k))


def resolve_team_name(matches: list[MapMatch], name: str) -> str | None:
    """Имя команды в любом написании → имя как в статистике (или None).

    «Team Spirit», «spirit» и «Spirit» → «Spirit»: точная нормализация,
    затем пересечение алиасов (без org-слов) и известные аббревиатуры.
    """
    keys = set(alias_keys(name))
    short = SHORT_ALIASES.get(norm_name(name))
    if short is not None:
        keys.update(alias_keys(short))
    for m in matches:
        for team in (m.team1, m.team2):
            if set(alias_keys(team)) & keys:
                return team
    return None


def _canonical(name: str, aliases: Mapping[str, str]) -> str:
    """Имя из Liquipedia → каноническое имя команды (алиасы из VRS-снапшотов).

    Неизвестные имена остаются как есть — с заглавной буквы.
    """
    key = norm_name(name)
    if key in aliases:
        return aliases[key]
    return " ".join(w.capitalize() if len(w) > 3 else w.upper() for w in name.split())


@dataclass(frozen=True)
class MapResult:
    """Одна карта матча: название и счёт (по сумме половин)."""

    map: str
    score1: int
    score2: int


@dataclass(frozen=True)
class MapMatch:
    """Матч турнира: две команды, дата, карты со счётом, источник."""

    date: str
    url: str
    team1: str
    team2: str
    maps: tuple[MapResult, ...]
    tournament: str = ""


@dataclass(frozen=True)
class MapWl:
    """Победы/поражения команды на одной карте."""

    map: str
    wins: int
    losses: int

    @property
    def matches(self) -> int:
        return self.wins + self.losses

    @property
    def winrate(self) -> float:
        return self.wins / self.matches if self.matches else 0.0


@dataclass(frozen=True)
class MatchRecord:
    """Матч из истории команды (с её точки зрения): счёт и карты."""

    date: str
    opponent: str
    url: str
    maps: tuple[str, ...]  # «Mirage 13:8» — счёт команды:соперника
    wins: int
    losses: int
    tournament: str = ""

    @property
    def result(self) -> str:
        return f"{'win' if self.wins > self.losses else 'loss'} {self.wins}:{self.losses} ({', '.join(self.maps)})"


@dataclass(frozen=True)
class TeamMapStats:
    """Статистика команды: карты (W/L) и список матчей с результатами."""

    team: str
    maps: tuple[MapWl, ...]
    matches: tuple[MatchRecord, ...]


def parse_matches(
    wikitext: str,
    *,
    url: str = "",
    aliases: Mapping[str, str] | None = None,
    tournament: str = "",
) -> list[MapMatch]:
    """Вики-текст stage-страницы → матчи с картами.

    Незавершённые матчи и карты без счёта пропускаются: статистика — только
    по сыгранному.
    """
    aliases = aliases or {}
    matches: list[MapMatch] = []
    pairs = list(_OPPONENT_PAIR.finditer(wikitext))
    for i, pair in enumerate(pairs):
        end = pairs[i + 1].start() if i + 1 < len(pairs) else len(wikitext)
        block = wikitext[pair.start():end]
        date_m = _DATE.search(block)
        maps: list[MapResult] = []
        for map_m in _MAP.finditer(block):
            params = map_m.group(2)
            if "finished=true" not in params.replace(" ", ""):
                continue
            halves = {(t, side): int(v) for t, side, v in _HALF_SCORE.findall(params)}
            if not all(k in halves for k in (("1", "t"), ("1", "ct"), ("2", "t"), ("2", "ct"))):
                continue  # счёта нет (не играли/воковер) — не статистика
            # овертаймы добивают счёт до победных 13+: |o1t1t=… и т.д.
            for t, _side, v in _OT_SCORE.findall(params):
                halves[(t, "ot")] = halves.get((t, "ot"), 0) + int(v)
            s1 = sum(v for (t, _s), v in halves.items() if t == "1")
            s2 = sum(v for (t, _s), v in halves.items() if t == "2")
            maps.append(MapResult(map=map_m.group(1).strip(), score1=s1, score2=s2))
        if not maps:
            continue
        matches.append(
            MapMatch(
                date=date_m.group(1).strip() if date_m else "",
                url=url,
                team1=_canonical(pair.group(1).strip(), aliases),
                team2=_canonical(pair.group(2).strip(), aliases),
                maps=tuple(maps),
                tournament=tournament,
            )
        )
    return matches


def aggregate_team(matches: list[MapMatch], team: str) -> TeamMapStats:
    """Матчи → статистика одной команды: W/L по картам + история матчей.

    Имя команды разрешается алиасами: «Team Spirit» и «spirit» → «Spirit».
    """
    resolved = resolve_team_name(matches, team)
    if resolved is None:
        known = _known_teams(matches)
        raise ValueError(
            f"У команды {team!r} нет матчей в статистике карт. "
            f"Команды в статистике (по числу матчей): {', '.join(known)}. "
            "Проверь написание имени."
        )
    key = norm_name(resolved)
    mine: list[tuple[MapMatch, int]] = []  # (матч, мой индекс: 1 или 2)
    for m in matches:
        if norm_name(m.team1) == key:
            mine.append((m, 1))
        elif norm_name(m.team2) == key:
            mine.append((m, 2))

    wl: dict[str, list[int]] = {}
    history: list[MatchRecord] = []
    for m, side in mine:
        maps_str: list[str] = []
        series_w = series_l = 0
        for r in m.maps:
            won = (r.score1 > r.score2) if side == 1 else (r.score2 > r.score1)
            wl.setdefault(r.map, [0, 0])[0 if won else 1] += 1
            series_w, series_l = (
                (series_w + 1, series_l) if won else (series_w, series_l + 1)
            )
            s_my, s_opp = (
                (r.score1, r.score2) if side == 1 else (r.score2, r.score1)
            )
            maps_str.append(f"{r.map} {s_my}:{s_opp}")
        opponent = m.team2 if side == 1 else m.team1
        history.append(
            MatchRecord(
                date=m.date,
                opponent=opponent,
                url=m.url,
                maps=tuple(maps_str),
                wins=series_w,
                losses=series_l,
                tournament=m.tournament,
            )
        )
    maps = tuple(
        MapWl(map=name, wins=w, losses=l)
        for name, (w, l) in sorted(wl.items(), key=lambda kv: -kv[1][0])
    )
    return TeamMapStats(
        team=resolved,
        maps=maps,
        matches=tuple(reversed(history)),  # свежие сверху
    )


def _known_teams(matches: list[MapMatch], limit: int = 8) -> list[str]:
    """Команды с наибольшим числом матчей — подсказка при опечатке в имени."""
    count: dict[str, int] = {}
    for m in matches:
        count[m.team1] = count.get(m.team1, 0) + 1
        count[m.team2] = count.get(m.team2, 0) + 1
    return [t for t, _ in sorted(count.items(), key=lambda kv: -kv[1])][:limit]
