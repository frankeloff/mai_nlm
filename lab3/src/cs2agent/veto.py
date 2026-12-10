"""Veto-симулятор: конечный автомат BO3 на пуле активных карт.

Порядок BO3 (7 карт): бан-бан, пик-пик, бан-бан, остаток — решающая карта.
Итог: 3 карты (2 пика + решающая). ``VetoState`` неизменяем: ``apply``
возвращает новое состояние, невалидный ход — ``InvalidVetoMove`` с подсказкой.

Состояние публикуется сессией событиями (тип ``veto``) и доступно напрямую
для экрана veto (ADR: единственный шов — события сессии).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Literal

Actor = Literal["user", "coach"]
Action = Literal["ban", "pick"]

# активный пул карт (совпадает с картами в data/callouts.json)
ACTIVE_POOL: tuple[str, ...] = (
    "Mirage",
    "Inferno",
    "Nuke",
    "Overpass",
    "Ancient",
    "Anubis",
    "Dust II",
)

# BO3-последовательность ходов: (актор, действие); пользователь банит первым
BO3_SEQUENCE: tuple[tuple[Actor, Action], ...] = (
    ("user", "ban"),
    ("coach", "ban"),
    ("user", "pick"),
    ("coach", "pick"),
    ("user", "ban"),
    ("coach", "ban"),
)

_ACTOR_LABEL = {"user": "ты", "coach": "Тренер"}
_ACTION_LABEL = {"ban": "бан", "pick": "пик"}


def _norm(name: str) -> str:
    """Нормализация имени карты: «Dust II» → «dust2», «де_анубис» → «anubis»."""
    s = re.sub(r"[\s\-_]", "", name.lower())
    return s.replace("ii", "2")


class InvalidVetoMove(Exception):
    """Невалидный ход veto: сообщение уже содержит подсказку для игрока."""


@dataclass(frozen=True)
class VetoMove:
    actor: Actor
    action: Action
    map: str
    reason: str = ""


@dataclass(frozen=True)
class VetoState:
    """Неизменяемое состояние veto: команды, пул, история ходов, итоговые карты."""

    pool: tuple[str, ...]
    team_user: str = ""  # команда пользователя (называет сам или выбор из vrs_top)
    team_coach: str = ""  # команда Тренера — соперник
    moves: tuple[VetoMove, ...] = ()

    @classmethod
    def start(
        cls,
        pool: tuple[str, ...] = ACTIVE_POOL,
        *,
        team_user: str = "",
        team_coach: str = "",
    ) -> "VetoState":
        return cls(pool=pool, team_user=team_user, team_coach=team_coach)

    @property
    def has_teams(self) -> bool:
        """Зафиксированы ли команды сторон (для экрана и сводки)."""
        return bool(self.team_user or self.team_coach)

    @property
    def current_actor(self) -> Actor | None:
        if self.is_finished:
            return None
        return BO3_SEQUENCE[len(self.moves)][0]

    @property
    def expected_action(self) -> Action | None:
        if self.is_finished:
            return None
        return BO3_SEQUENCE[len(self.moves)][1]

    @property
    def is_finished(self) -> bool:
        return len(self.moves) >= len(BO3_SEQUENCE)

    @property
    def remaining_maps(self) -> tuple[str, ...]:
        """Карты, ещё доступные для хода (баны и пики выводят карту из пула)."""
        taken = {m.map for m in self.moves}
        return tuple(m for m in self.pool if m not in taken)

    @property
    def picked_maps(self) -> tuple[str, ...]:
        """Карты матча: 2 пика + решающая (остаток) — только когда veto завершено."""
        if not self.is_finished:
            return ()
        picks = tuple(m.map for m in self.moves if m.action == "pick")
        return picks + self.remaining_maps

    def apply(
        self,
        actor: Actor,
        action: Action,
        map_name: str,
        reason: str = "",
    ) -> "VetoState":
        """Применяет ход; невалидный ход — ``InvalidVetoMove`` с подсказкой."""
        if self.is_finished:
            raise InvalidVetoMove(
                "Veto уже завершено. Карты матча: " + ", ".join(self.picked_maps)
            )
        if self.current_actor != actor:
            raise InvalidVetoMove(
                f"Сейчас ход {_ACTOR_LABEL[self.current_actor]} "
                f"({self._next_hint()}), а не {_ACTOR_LABEL[actor]}."
            )
        if self.expected_action != action:
            raise InvalidVetoMove(
                f"Сейчас ожидался {_ACTION_LABEL[self.expected_action]}, а не "
                f"{_ACTION_LABEL[action]}. {self._next_hint()}."
            )
        resolved = self.resolve_map(map_name)
        if resolved in {m.map for m in self.moves}:
            raise InvalidVetoMove(
                f"Карта {resolved} уже выбыла. Доступны: {self._available_list()}."
            )
        return replace(
            self, moves=self.moves + (VetoMove(actor, action, resolved, reason),)
        )

    def resolve_map(self, name: str) -> str:
        """Имя карты (EN/RU/de_-алиас) → каноническое имя из пула."""
        key = _norm(name)
        for m in self.pool:
            if _norm(m) == key:
                return m
        for alias_key, canonical in _ALIAS_NORM.items():
            if alias_key == key and canonical in self.pool:
                return canonical
        raise InvalidVetoMove(
            f"Карта «{name}» не найдена. Доступны: {self._available_list()}."
        )

    def _available_list(self) -> str:
        return ", ".join(self.remaining_maps)

    def _next_hint(self) -> str:
        actor = _ACTOR_LABEL[self.current_actor]
        action = _ACTION_LABEL[self.expected_action]
        return f"следующий ход: {action} от {actor}"


# --- парсинг хода пользователя ---


_MAP_ALIASES: dict[str, str] = {
    # русские разговорные названия карт
    "мираж": "Mirage",
    "инферно": "Inferno",
    "нюк": "Nuke",
    "оверпас": "Overpass",
    "эншент": "Ancient",
    "анубис": "Anubis",
    "даст": "Dust II",
    "даст2": "Dust II",
    "пыль": "Dust II",
    "пыль2": "Dust II",
    "demirage": "Mirage",
    "deinferno": "Inferno",
    "denuke": "Nuke",
    "deoverpass": "Overpass",
    "deancient": "Ancient",
    "deanubis": "Anubis",
    "dedust2": "Dust II",
}
_ALIAS_NORM = {_norm(k): v for k, v in _MAP_ALIASES.items()}

_BAN_WORDS = {"бан", "ban", "банить", "забанить"}
_PICK_WORDS = {"пик", "pick", "пикнуть", "выбрать"}


def parse_user_move(text: str, state: VetoState) -> VetoMove:
    """Текст пользователя («бан мираж», «пик Nuke») → ход для текущего состояния."""
    words = re.findall(r"[A-Za-zА-Яа-яЁё0-9]+", text.lower())
    action: Action | None = None
    if any(w in _BAN_WORDS for w in words):
        action = "ban"
    elif any(w in _PICK_WORDS for w in words):
        action = "pick"

    map_name: str | None = None
    # сперва пробуем карту целиком («Dust II» — единственная карта из двух
    # слов: по одному слову она не разрешается), затем отдельные слова
    candidates = [" ".join(w for w in words if w not in _BAN_WORDS and w not in _PICK_WORDS)]
    candidates += [w for w in words if w not in _BAN_WORDS and w not in _PICK_WORDS]
    for candidate in candidates:
        if not candidate:
            continue
        try:
            map_name = state.resolve_map(candidate)
            break
        except InvalidVetoMove:
            continue

    if map_name is None:
        raise InvalidVetoMove(
            f"Не распознал карту в «{text}». Доступны: "
            + ", ".join(state.remaining_maps)
            + ". Примеры: «бан мираж», «пик Nuke»."
        )
    if action is None:
        action = state.expected_action
    return VetoMove(actor="user", action=action, map=map_name)
