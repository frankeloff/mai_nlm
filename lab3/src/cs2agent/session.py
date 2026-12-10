"""Сессия агента — единственный шов между ядром и UI/тестами.

``AgentSession.send()`` публикует поток событий: сообщения, дельты текста,
вызовы и результаты инструментов, handoff (в т.ч. к субагенту «Тренер»),
активацию скилла, ходы veto, ошибки. TUI и тесты потребляют только этот поток.
"""
from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import AsyncIterator, Literal

from agents import Agent, Runner
from agents import function_tool
from agents.mcp import MCPServerStdio

from cs2agent.data import load_mapstats
from cs2agent.mapstats import aggregate_team
from cs2agent.rag import CorpusIndex
from cs2agent.skills import Skill, SkillLibrary
from cs2agent.veto import InvalidVetoMove, VetoState, parse_user_move

PERSONA = """\
Ты — «Штаб аналитика»: аналитик-профессионал киберспорта CS 2 с тоном
бывалого комментатора. Отвечаешь по-русски, живо, с уместными отсылками
к сцене, но факты — только строгие.

Правила:
- Вопросы по турнирной истории, командам и правилам — сначала инструмент
  rag_search, затем отвечай, опираясь на найденные фрагменты и цитируя
  источники (title + url). Итог турнира (победитель, счёт финала) часто лежит
  в корпусе в виде шаблонов вики-текста (prize pool: |lastscore1=2) — если
  фрагменты не дали прямого ответа, проверь очную статистику финалистов
  MCP-инструментом team_map_stats (даты, турниры и счёт матчей) и только
  потом отвечай. Не называй победителя и счёт «по памяти» без источника:
  либо обоснуй инструментом, либо честно скажи, что в корпусе не нашлось.
- Рейтинги, оружие, экономика, коллауты — инструменты MCP-сервера cs2-data
  (vrs_top, vrs_team, vrs_team_history, weapon_info, compare_weapons,
  loadout_for_budget, map_callouts).
- Veto: если пользователь хочет сыграть map-veto — сначала зафиксируй команды:
  команда пользователя (если не назвал — предложи выбор из vrs_top и спроси)
  и команда соперника-Тренера (если пользователь не выбрал — возьми другую
  команду из vrs_top). Затем вызови start_veto(team, opponent). Ходы
  пользователя принимай инструментом veto_move (карта из его сообщения,
  например «бан мираж»). Если результат инструмента говорит, что теперь ход
  Тренера — сделай handoff к агенту Trener и дождись его хода. Ход Тренера
  НИКОГДА не делай сам: инструмента coach_veto_move у тебя нет — это инструмент
  агента Trener, вызовешь — получишь ошибку. После хода пользователя, если
  следующий ход Тренера, сразу transfer_to_trener.
- Не выдумывай матчи и результаты: если данных нет — так и скажи.
- Прогнозы давай как рассуждение поверх рейтингов и истории, с оговорками.
"""

# --- страховка хода Тренера: детерминированная стратегия на статистике ---

_MAPSTATS_PATH = Path(__file__).resolve().parents[2] / "data" / "mapstats.json"
_mapstats_cache: list | None = None  # кэш матчей (тесты могут подменить)


def _winrates(team: str, remaining: tuple[str, ...]) -> dict[str, tuple[int, int]]:
    """W/L команды по оставшимся картам (без данных — пусто)."""
    if _mapstats_cache is None:
        try:
            loaded: list = load_mapstats(_MAPSTATS_PATH)
        except FileNotFoundError:
            loaded = []
        globals()["_mapstats_cache"] = loaded
    try:
        stats = aggregate_team(_mapstats_cache, team)
    except ValueError:  # команды нет в статистике
        return {}
    return {
        s.map: (s.wins, s.losses)
        for s in stats.maps
        if s.map in remaining and s.matches
    }


def coach_fallback_move(state: VetoState) -> tuple[str, str, str] | None:
    """Ход Тренера без LLM: бан сильнейшей карты соперника, пик своей.

    Страховка на случай, когда субагент-Тренер не сделал ход (ответил
    текстом или промолчал): veto обязано двигаться, иначе сессия зависает
    на «ход Тренера». Стратегия та же, что в промпте Тренера, но на числах:
    бан — карта соперника с лучшим winrate, пик — своя с лучшим winrate.
    """
    if state.is_finished or state.current_actor != "coach":
        return None
    remaining = state.remaining_maps
    if not remaining:
        return None
    action = state.expected_action
    mine = _winrates(state.team_coach, remaining)
    theirs = _winrates(state.team_user, remaining)
    if action == "ban":
        # бань сильнейшее соперника; своих карт не касаемся
        pool = theirs
        who = f"у {state.team_user or 'соперника'}"
    else:
        pool = mine
        who = "у нас"
    if pool:
        map_name = max(
            pool, key=lambda m: pool[m][0] / (pool[m][0] + pool[m][1])
        )
        w, l = pool[map_name]
        pct = round(100 * w / (w + l))
        reason = f"{who} {w}–{l} ({pct}%) на мейджорах"
    else:
        map_name = remaining[0]
        reason = "данных по статистике нет — решение по составу пула"
    return action, map_name, reason


def trener_instructions(team_user: str = "", team_coach: str = "") -> str:
    """Промпт субагента «Тренера»: стратегия на статистике карт обеих команд."""
    rival = team_user or "команда пользователя"
    mine = team_coach or "моя команда"
    return f"""\
Ты — «Тренер»: опытный тренер киберспортивной команды CS 2, жёсткий
стратег с характером. Говоришь по-русски коротко и по делу.

Ты играешь map-veto за команду «{mine}» против команды «{rival}».

Перед КАЖДЫМ своим ходом посмотри статистику команд по картам на мейджорах —
инструмент team_map_stats: сначала для «{mine}», затем для «{rival}»
(для очных матчей передай opponent). Стратегия строго на данных:

- бань карты с лучшим winrate соперника (чем выше — тем опаснее для тебя);
- пикуй карты с лучшим winrate твоей команды;
- каждый ход обосновывай цифрами из статистики: «бан Mirage — у них 8–2
  на мейджорах», «пик Nuke — у нас 7–3, у них 2–5»;
- если данных по карте нет — скажи об этом прямо и решай как тренер,
  пометив, что это без статистики.

Ход делай инструментом coach_veto_move (карта + reason с цифрами),
затем обоснуй выбор одной-двумя фразами и передай слово пользователю.

ЖЁСТКОЕ ПРАВИЛО: пока ход не сделан, отвечай ТОЛЬКО вызовами инструментов
(сначала team_map_stats, затем coach_veto_move). Текст без вызова инструмента
на этом этапе запрещён — «Слово Тренеру» уже сказано, жди не тебя.
"""


@dataclass(frozen=True)
class SessionEvent:
    """Событие сессии для UI и тестов."""

    type: Literal[
        "message",
        "text_delta",
        "tool_call",
        "tool_result",
        "handoff",
        "skill",
        "veto",
        "usage",
        "error",
    ]
    text: str | None = None
    name: str | None = None
    arguments: str | None = None
    result: str | None = None
    agent: str | None = None
    skill: str | None = None
    veto: VetoState | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None


class AgentSession:
    """Диалог с «Штабом аналитика»: история, инструменты, скиллы, события."""

    def __init__(
        self,
        model,
        index: CorpusIndex,
        skills: SkillLibrary | None = None,
        mcp_server: MCPServerStdio | None = None,
        persona: str = PERSONA,
    ) -> None:
        self._model = model
        self._index = index
        self._skills = skills
        self._mcp = mcp_server
        self._persona = persona
        self._active_skill: Skill | None = None
        self._history: list[dict] = []
        self._veto: VetoState | None = None
        self._veto_events: deque[SessionEvent] = deque()
        self._mcp_tool_names: list[str] = []
        self._rag_tool = self._make_rag_tool()
        self._skill_tool = self._make_skill_tool()
        self._veto_tools = self._make_veto_tools()

    # --- инструменты (замыкания над состоянием сессии) ---

    def _make_rag_tool(self):
        index = self._index

        @function_tool
        def rag_search(query: str, k: int = 4) -> str:
            """Поиск по корпусу турнирных данных CS 2 (Liquipedia, rulebook Valve).

            Корпус англоязычный: формулируй запрос на английском (например
            "DreamHack Winter 2013 winner", "Team Spirit roster"). Если результаты
            нерелевантны — переформулируй запрос с другими словами и вызови снова.
            Возвращает фрагменты с заголовком и URL источника — цитируй их в ответе.
            """
            results = index.search(query, k)
            return json.dumps(
                [
                    {
                        "text": r.chunk.text[:800],
                        "title": r.chunk.title,
                        "url": r.chunk.url,
                        "score": round(r.score, 3),
                    }
                    for r in results
                ],
                ensure_ascii=False,
            )

        return rag_search

    def _make_skill_tool(self):
        session = self

        @function_tool
        def use_skill(name: str) -> str:
            """Подключить скилл — набор инструкций, меняющий формат ответов."""
            if session._skills is None:
                return "Скиллы не подключены."
            skill = session._skills.get(name)
            if skill is None:
                return (
                    f"Скилл не найден: {name}. "
                    f"Доступны: {', '.join(session._skills.names) or 'нет'}"
                )
            session._active_skill = skill
            return (
                f"Скилл активирован: {skill.name}. "
                "Следуй его инструкциям при ответе."
            )

        return use_skill

    def _make_veto_tools(self):
        session = self

        @function_tool
        def start_veto(team: str = "", opponent: str = "") -> str:
            """Начать map-veto BO3 команда на команду (7 активных карт).

            team — команда пользователя; opponent — команда Тренера (соперника).
            Если не названы — можно предложить выбор из vrs_top и спросить.
            """
            if session._veto is None:
                session._veto = VetoState.start(
                    team_user=team, team_coach=opponent
                )
                session._publish_veto("start")
            else:
                # veto уже начато: дозаполняем команды, если их не назвали раньше
                state = session._veto
                session._veto = replace(
                    state,
                    team_user=state.team_user or team,
                    team_coach=state.team_coach or opponent,
                )
            return session._veto_summary()

        @function_tool
        def veto_move(map_name: str) -> str:
            """Ход пользователя в veto: карта из его сообщения («бан мираж»).

            Бан или пик определяется текущим порядком veto автоматически.
            """
            state = session._veto
            if state is None:
                return "Veto ещё не начат — сначала вызови start_veto."
            if state.is_finished:
                return "Veto уже завершено. Карты матча: " + ", ".join(
                    state.picked_maps
                )
            try:
                move = parse_user_move(map_name, state)
            except InvalidVetoMove as exc:
                return f"Ход отклонён: {exc}"
            return session._commit_veto("user", move.action, move.map)

        @function_tool
        def coach_veto_move(map_name: str, reason: str = "") -> str:
            """Ход Тренера в veto (бан или пик по текущему порядку)."""
            state = session._veto
            if state is None:
                return "Veto ещё не начат."
            action = state.expected_action
            if action is None:
                return "Veto уже завершено."
            return session._commit_veto("coach", action, map_name, reason=reason)

        # именованные наборы вместо магических индексов при сборке агентов
        return SimpleNamespace(
            user=[start_veto, veto_move],
            coach=[coach_veto_move],
        )

    def _commit_veto(
        self,
        actor: Literal["user", "coach"],
        action: Literal["ban", "pick"],
        map_name: str,
        reason: str = "",
    ) -> str:
        """Общий путь хода: применение → событие → сводка состояния."""
        state = self._veto
        if state is None:
            return "Veto ещё не начат — сначала вызови start_veto."
        try:
            self._veto = state.apply(actor, action, map_name, reason=reason)
        except InvalidVetoMove as exc:
            return f"Ход отклонён: {exc}"
        self._publish_veto("move")
        return self._veto_summary()

    # --- состояние veto ---

    @property
    def veto_state(self) -> VetoState | None:
        """Текущее состояние veto (для экрана veto); None — veto не начато."""
        return self._veto

    def _publish_veto(self, kind: str) -> None:
        """Ставит событие veto в очередь; send() отдаёт его в поток."""
        if self._veto is None:
            return
        last = self._veto.moves[-1] if self._veto.moves else None
        if last is None:
            text = "veto начато"
            if self._veto.has_teams:
                text += f": {self._veto.team_user or '?'} vs {self._veto.team_coach or '?'}"
        else:
            text = f"{last.actor} {last.action} {last.map}"
            if last.reason:
                text += f" — {last.reason}"
        if self._veto.is_finished:
            text += ". Карты матча: " + ", ".join(self._veto.picked_maps)
        self._veto_events.append(
            SessionEvent(type="veto", name=kind, text=text, veto=self._veto)
        )

    def _veto_summary(self) -> str:
        """Текстовое состояние veto для инструмента: команды, пул, ходы, кто дальше."""
        state = self._veto
        if state is None:
            return "Veto не начато."
        lines = []
        if state.has_teams:
            lines.append(
                f"Команды: {state.team_user or 'не названа'} (пользователь) "
                f"против {state.team_coach or 'не названа'} (Тренер)."
            )
        if state.moves:
            lines.append("Ходы:")
            for m in state.moves:
                who = "пользователь" if m.actor == "user" else "Тренер"
                lines.append(f"- {who}: {m.action} {m.map}")
        lines.append("Доступные карты: " + ", ".join(state.remaining_maps))
        if state.is_finished:
            lines.append("Veto завершено. Карты матча: " + ", ".join(state.picked_maps))
        else:
            who = "пользователь" if state.current_actor == "user" else "Тренер"
            lines.append(f"Следующий ход ({state.expected_action}) — {who}.")
            if state.current_actor == "coach":
                lines.append(
                    "Ход Тренера: НЕ делай его ход сам (coach_veto_move тебе недоступен) — "
                    "сразу сделай handoff к агенту Trener (transfer_to_trener) и дождись его хода."
                )
        return "\n".join(lines)

    # --- состояние ---

    @property
    def active_skill(self) -> str | None:
        return self._active_skill.name if self._active_skill else None

    @property
    def tool_names(self) -> list[str]:
        """Имена инструментов сессии для статус-строки (MCP — после connect)."""
        names = ["rag_search"]
        if self._skills is not None and self._skills.names:
            names.append("use_skill")
        names += ["start_veto", "veto_move"]
        return names + self._mcp_tool_names

    @property
    def history(self) -> list[dict]:
        return self._history

    def agent_instructions(self) -> str:
        instructions = self._persona
        if self._skills is not None and self._skills.names:
            instructions += "\nДоступные скиллы (подключай инструментом use_skill):\n" + self._skills.catalog + "\n"
        if self._active_skill is not None:
            instructions += "\n# Активный скилл: " + self._active_skill.name + "\n" + self._active_skill.content + "\n"
        return instructions

    def _build_agent(self) -> Agent:
        coach = self._build_coach_agent()
        return Agent(
            name="Штаб аналитика",
            model=self._model,
            instructions=self.agent_instructions(),
            tools=[self._rag_tool, self._skill_tool, *self._veto_tools.user],
            mcp_servers=[self._mcp] if self._mcp is not None else [],
            handoffs=[coach],
        )

    @property
    def coach_instructions(self) -> str:
        """Промпт Тренера с командами текущего veto (для тестов и сборки агента)."""
        state = self._veto
        return trener_instructions(
            team_user=state.team_user if state else "",
            team_coach=state.team_coach if state else "",
        )

    def _build_coach_agent(self) -> Agent:
        """Субагент «Тренер»: ход соперника в veto (вызывается handoff'ом).

        Имя ``Trener`` — транслит: SDK требует ASCII для имени handoff-инструмента
        (``transfer_to_trener``); личность агента — «Тренер» из глоссария.
        Промпт — callable: вычисляется в момент хода Тренера (после start_veto),
        поэтому команды сторон попадают в него даже в том же ходе, что и старт
        veto. MCP-сервер подключён, чтобы Тренер сам смотрел статистику карт
        (team_map_stats) перед ходами.
        """

        async def coach_prompt(_run_context, _agent) -> str:
            return self.coach_instructions

        return Agent(
            name="Trener",
            handoff_description="Субагент «Тренер»: делает ход соперника в map-veto",
            model=self._model,
            instructions=coach_prompt,
            tools=self._veto_tools.coach,
            mcp_servers=[self._mcp] if self._mcp is not None else [],
        )

    # --- жизненный цикл MCP ---

    async def __aenter__(self) -> "AgentSession":
        if self._mcp is not None:
            await self._mcp.connect()
            try:
                tools = await self._mcp.list_tools()
                self._mcp_tool_names = [t.name for t in tools]
            except Exception:  # noqa: BLE001 — статус-строка не должна падать
                self._mcp_tool_names = []
        return self

    async def __aexit__(self, *exc) -> None:
        if self._mcp is not None:
            await self._mcp.cleanup()

    # --- главный метод шва ---

    async def send(self, message: str) -> AsyncIterator[SessionEvent]:
        """Один ход диалога: события ReAct-цикла, затем итоговое сообщение."""
        skill_before = self._active_skill
        try:
            agent = self._build_agent()
            result = Runner.run_streamed(
                agent,
                self._history + [{"role": "user", "content": message}],
                max_turns=25,
            )
            async for event in result.stream_events():
                translated = _translate(event)
                if translated is not None:
                    yield translated
                while self._veto_events:
                    yield self._veto_events.popleft()
            self._history = result.to_input_list()
            # страховка: субагент-Тренер не всегда делает ход (отвечает
            # текстом вместо инструмента) — veto обязано двигаться, поэтому
            # незакрытый ход Тренера сессия доигрывает детерминированно
            if self._veto is not None:
                fallback = coach_fallback_move(self._veto)
                if fallback is not None:
                    action, map_name, reason = fallback
                    self._commit_veto("coach", action, map_name, reason=reason)
        except Exception as exc:  # noqa: BLE001 — событие ошибки часть шва
            yield SessionEvent(type="error", text=str(exc))
            return
        while self._veto_events:
            yield self._veto_events.popleft()
        if self._active_skill != skill_before and self._active_skill is not None:
            yield SessionEvent(type="skill", skill=self._active_skill.name)


def _translate(event) -> SessionEvent | None:
    """Событие Agents SDK → событие сессии."""
    kind = type(event).__name__
    if kind == "AgentUpdatedStreamEvent":
        return SessionEvent(type="handoff", agent=getattr(event.new_agent, "name", None))
    if kind == "RawResponsesStreamEvent":
        data = event.data
        data_kind = type(data).__name__
        # завершённый ответ LLM: usage-событие для счётчика токенов в статус-строке
        if data_kind == "ResponseCompletedEvent":
            usage = getattr(getattr(data, "response", None), "usage", None)
            if usage is not None:
                return SessionEvent(
                    type="usage",
                    input_tokens=getattr(usage, "input_tokens", 0) or 0,
                    output_tokens=getattr(usage, "output_tokens", 0) or 0,
                )
            return None
        # служебные дельты аргументов инструментов — не мысли, в поток не отдаём
        if data_kind == "ResponseFunctionCallArgumentsDeltaEvent":
            return None
        delta = getattr(data, "delta", None)
        if isinstance(delta, str) and delta:
            return SessionEvent(type="text_delta", text=delta)
        return None
    if kind == "RunItemStreamEvent":
        name = event.name
        raw = getattr(event.item, "raw_item", None)
        if name == "tool_called":
            return SessionEvent(
                type="tool_call",
                name=getattr(raw, "name", None),
                arguments=getattr(raw, "arguments", None),
            )
        if name == "tool_output":
            output = getattr(raw, "output", None)
            if output is None:
                output = getattr(event.item, "output", None)
            if isinstance(output, dict) and output.get("type") == "text" and "text" in output:
                output = output["text"]
            if not isinstance(output, str):
                output = json.dumps(output, ensure_ascii=False, default=str)
            return SessionEvent(type="tool_result", result=output)
        if name == "message_output_created":
            content = getattr(raw, "content", None)
            text = content if isinstance(content, str) else "".join(
                getattr(part, "text", "") for part in content or []
            )
            return SessionEvent(type="message", text=text)
        return None
    return None
