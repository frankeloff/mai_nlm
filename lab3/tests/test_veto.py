"""Тесты veto-симулятора — тикет 05.

Швы: VetoState (конечный автомат BO3) и parse_user_move (текст пользователя →
ход). Интеграционные тесты полного veto-диалога — в test_session.py.
"""
from __future__ import annotations

import pytest

from cs2agent.veto import (
    ACTIVE_POOL,
    InvalidVetoMove,
    VetoState,
    parse_user_move,
)


def test_fresh_state_expects_user_ban() -> None:
    state = VetoState.start()
    assert state.current_actor == "user"
    assert state.expected_action == "ban"
    assert not state.is_finished
    assert state.remaining_maps == ACTIVE_POOL


def _play_full_bo3(state: VetoState) -> VetoState:
    """Проигрывает эталонную BO3-последовательность до конца."""
    for actor, action, m in (
        ("user", "ban", "Mirage"),
        ("coach", "ban", "Inferno"),
        ("user", "pick", "Nuke"),
        ("coach", "pick", "Overpass"),
        ("user", "ban", "Ancient"),
        ("coach", "ban", "Anubis"),
    ):
        state = state.apply(actor, action, m)
    return state


def test_bo3_full_sequence_ends_with_three_maps() -> None:
    """BO3: бан-бан, пик-пик, бан-бан, остаток — решающая. Итог: 3 карты."""
    state = _play_full_bo3(VetoState.start())

    assert state.is_finished
    # 2 пика + решающая карта (остаток пула)
    assert state.picked_maps == ("Nuke", "Overpass", "Dust II")


def test_pool_shrinks_with_each_move() -> None:
    state = VetoState.start().apply("user", "ban", "Mirage")
    assert "Mirage" not in state.remaining_maps
    assert len(state.remaining_maps) == len(ACTIVE_POOL) - 1
    # забаненную карту нельзя выбрать снова
    with pytest.raises(InvalidVetoMove) as exc:
        state.apply("coach", "ban", "Mirage")
    assert "уже выбыла" in str(exc.value)


def test_wrong_actor_rejected_with_hint() -> None:
    state = VetoState.start()
    with pytest.raises(InvalidVetoMove) as exc:
        state.apply("coach", "ban", "Mirage")
    assert "ход" in str(exc.value)


def test_wrong_action_rejected() -> None:
    state = VetoState.start()
    with pytest.raises(InvalidVetoMove) as exc:
        state.apply("user", "pick", "Mirage")
    assert "бан" in str(exc.value)


def test_unknown_map_rejected_with_available_list() -> None:
    state = VetoState.start()
    with pytest.raises(InvalidVetoMove) as exc:
        state.apply("user", "ban", "Vertigo")
    assert "Vertigo" in str(exc.value)
    assert "Mirage" in str(exc.value)  # подсказка: доступные карты


def test_move_after_finish_rejected() -> None:
    state = _play_full_bo3(VetoState.start())
    with pytest.raises(InvalidVetoMove) as exc:
        state.apply("user", "ban", "Dust II")
    assert "завершено" in str(exc.value)


def test_moves_history_preserved() -> None:
    state = VetoState.start().apply("user", "ban", "Mirage", reason="их лучший пик")
    assert len(state.moves) == 1
    assert state.moves[0].actor == "user"
    assert state.moves[0].action == "ban"
    assert state.moves[0].map == "Mirage"
    assert state.moves[0].reason == "их лучший пик"


# --- парсинг ходов пользователя ---


def test_parse_ru_ban() -> None:
    move = parse_user_move("бан мираж", VetoState.start())
    assert move.actor == "user"
    assert move.action == "ban"
    assert move.map == "Mirage"


def test_parse_ru_pick() -> None:
    move = parse_user_move("пик Nuke", VetoState.start())
    assert move.action == "pick"
    assert move.map == "Nuke"


def test_parse_en_and_de_notation() -> None:
    assert parse_user_move("ban dust2", VetoState.start()).map == "Dust II"
    assert parse_user_move("пик de_overpass", VetoState.start()).map == "Overpass"


def test_parse_two_word_map_name() -> None:
    """«Dust II» — карта из двух слов: распознаётся целиком, не по словам."""
    assert parse_user_move("бан Dust II", VetoState.start()).map == "Dust II"


def test_parse_action_defaults_to_expected() -> None:
    # без слова «бан»/«пик» действие берётся из ожидаемого по порядку
    move = parse_user_move("мираж", VetoState.start())
    assert move.action == "ban"
    move2 = parse_user_move("Ancient", VetoState.start().apply("user", "ban", "Mirage").apply("coach", "ban", "Inferno"))
    assert move2.action == "pick"


def test_parse_rejects_garbage_with_hint() -> None:
    with pytest.raises(InvalidVetoMove) as exc:
        parse_user_move("давай машину", VetoState.start())
    assert "распознал" in str(exc.value).lower()
    assert "Mirage" in str(exc.value)  # подсказка со списком карт


# --- интеграция: полный veto-диалог через сессию (фейковый LLM) ---


async def _collect(session, message: str) -> list:
    return [event async for event in session.send(message)]


def test_veto_state_keeps_teams() -> None:
    """Тикет 09: команды сторон живут в состоянии veto."""
    state = VetoState.start(team_user="Team Spirit", team_coach="MOUZ")
    assert state.team_user == "Team Spirit"
    assert state.team_coach == "MOUZ"
    moved = state.apply("user", "ban", "Mirage")
    assert moved.team_user == "Team Spirit", "команды теряются при ходах"


async def test_start_veto_with_teams_via_session() -> None:
    """Тикет 09: start_veto(team, opponent) фиксирует команды, событие их называет."""
    from agents.testing import ScriptedModel, assistant_message, function_call

    from cs2agent.rag import CorpusIndex, Doc, HashEmbedder
    from cs2agent.session import AgentSession

    index = CorpusIndex.build(
        [Doc(title="x", url="https://example.com/x", text="текст")],
        embedder=HashEmbedder(dim=64),
    )
    model = ScriptedModel(
        [
            [function_call(name="start_veto", arguments={
                "team": "Team Spirit", "opponent": "MOUZ"
            }, call_id="v0")],
            [function_call(name="veto_move", arguments={"map_name": "мираж"}, call_id="v1")],
            [function_call(name="transfer_to_trener", arguments={}, call_id="h1")],
            [function_call(name="coach_veto_move", arguments={
                "map_name": "Inferno", "reason": "у соперника 5–1 на Inferno — баню"
            }, call_id="v2")],
            [function_call(name="veto_move", arguments={"map_name": "Nuke"}, call_id="v3")],
            [function_call(name="transfer_to_trener", arguments={}, call_id="h2")],
            [function_call(name="coach_veto_move", arguments={
                "map_name": "Overpass", "reason": "наша карта: 7–3 на мейджорах"
            }, call_id="v4")],
            [function_call(name="veto_move", arguments={"map_name": "Ancient"}, call_id="v5")],
            [function_call(name="transfer_to_trener", arguments={}, call_id="h3")],
            [function_call(name="coach_veto_move", arguments={
                "map_name": "Anubis", "reason": "у них 6–2 — убираю"
            }, call_id="v6")],
            [function_call(name="veto_move", arguments={"map_name": "Dust II"}, call_id="v7")],
        ]
    )
    session = AgentSession(model=model, index=index)

    events = await _collect(session, "сыграем veto за Team Spirit против MOUZ, бан мираж")
    await _collect(session, "пик Nuke")
    await _collect(session, "бан Ancient")

    state = session.veto_state
    assert state is not None and state.team_user == "Team Spirit"
    assert state.team_coach == "MOUZ"
    start_events = [e for e in events if e.type == "veto" and e.name == "start"]
    assert start_events, "стартовое событие veto не опубликовано"
    assert "Team Spirit" in (start_events[0].text or "") and "MOUZ" in (start_events[0].text or "")


def test_trener_instructions_grounded_in_teams_and_data() -> None:
    """Тикет 10: промпт Тренера содержит обе команды и работу со статистикой."""
    from cs2agent.session import trener_instructions

    text = trener_instructions(team_user="Team Spirit", team_coach="MOUZ")
    assert "Team Spirit" in text and "MOUZ" in text
    assert "team_map_stats" in text, "Тренеру не положен инструмент статистики"
    assert "winrate" in text, "промпт без метрики winrate"
    assert "цифр" in text, "промпт не требует обоснований цифрами"


async def test_coach_instructions_update_after_start() -> None:
    """После старта veto промпт Тренера получает актуальные команды."""
    from agents.testing import ScriptedModel, assistant_message, function_call

    from cs2agent.rag import CorpusIndex, Doc, HashEmbedder
    from cs2agent.session import AgentSession

    index = CorpusIndex.build(
        [Doc(title="x", url="https://example.com/x", text="текст")],
        embedder=HashEmbedder(dim=64),
    )
    model = ScriptedModel(
        [
            [function_call(name="start_veto", arguments={
                "team": "Team Spirit", "opponent": "MOUZ"
            }, call_id="v0")],
            [assistant_message("Veto начато: Team Spirit против MOUZ. Твой первый бан.")],
        ]
    )
    session = AgentSession(model=model, index=index)
    assert "Team Spirit" not in session.coach_instructions
    await _collect(session, "сыграем veto за Team Spirit против MOUZ")
    assert "Team Spirit" in session.coach_instructions
    assert "MOUZ" in session.coach_instructions


async def test_start_veto_fills_teams_for_started_veto() -> None:
    """Повторный start_veto дозаполняет команды, а не молча теряет их."""
    from agents.testing import ScriptedModel, assistant_message, function_call

    from cs2agent.rag import CorpusIndex, Doc, HashEmbedder
    from cs2agent.session import AgentSession

    index = CorpusIndex.build(
        [Doc(title="x", url="https://example.com/x", text="текст")],
        embedder=HashEmbedder(dim=64),
    )
    model = ScriptedModel(
        [
            [function_call(name="start_veto", arguments={}, call_id="v0")],
            [function_call(name="start_veto", arguments={
                "team": "Team Spirit", "opponent": "MOUZ"
            }, call_id="v1")],
            [assistant_message("Команды зафиксированы. Твой первый бан.")],
        ]
    )
    session = AgentSession(model=model, index=index)
    await _collect(session, "сыграем veto")
    state = session.veto_state
    assert state is not None
    assert state.team_user == "Team Spirit" and state.team_coach == "MOUZ"


def test_coach_agent_gets_mcp_server() -> None:
    """Тикет 10: у субагента Trener подключён MCP-сервер (team_map_stats)."""
    from agents.mcp import MCPServerStdio
    from agents.testing import ScriptedModel

    from cs2agent.rag import CorpusIndex, Doc, HashEmbedder
    from cs2agent.session import AgentSession

    index = CorpusIndex.build(
        [Doc(title="x", url="https://example.com/x", text="текст")],
        embedder=HashEmbedder(dim=64),
    )
    server = MCPServerStdio(params={"command": "python3", "args": ["-c", "pass"]})
    session = AgentSession(
        model=ScriptedModel([]), index=index, mcp_server=server
    )
    assert session._build_coach_agent().mcp_servers, "у Тренера нет MCP-сервера"


def test_veto_summary_forbids_playing_coach_move() -> None:
    """Регрессия видеопрогона: на ходе Тренера инструмент обязан явно запретить
    главному агенту делать этот ход самому (он звал coach_veto_move и ловил
    ошибку «tool not found», из-за чего ход Тренера выпадал из turno) —
    и указать на handoff к агенту Trener.
    """
    from cs2agent.session import AgentSession
    from cs2agent.veto import VetoMove, VetoState

    session = AgentSession.__new__(AgentSession)  # только сводка, без I/O
    session._veto = VetoState.start(team_user="Team Spirit", team_coach="MOUZ")
    from dataclasses import replace

    session._veto = replace(
        session._veto,
        moves=(VetoMove(actor="user", action="ban", map="Ancient", reason=""),),
    )
    summary = session._veto_summary()
    assert "coach_veto_move" in summary and "НЕ делай" in summary
    assert "transfer_to_trener" in summary
    assert "handoff" in summary


def test_coach_fallback_bans_opponents_best_and_picks_own(monkeypatch) -> None:
    """Страховка хода Тренера: бан — сильнейшая карта соперника, пик — своя."""
    from cs2agent import session as session_mod
    from cs2agent.mapstats import MapMatch, MapResult
    from cs2agent.session import coach_fallback_move
    from cs2agent.veto import VetoMove, VetoState
    from dataclasses import replace

    def match(loser: str, winner: str, map_name: str) -> MapMatch:
        return MapMatch(
            date="d",
            url="u",
            team1=loser,
            team2=winner,
            maps=(MapResult(map=map_name, score1=5, score2=16),),
        )

    # Spirit сильнее всех на Mirage (2-0), слабее на Nuke (0-2);
    # MOUZ сильна на Inferno (2-0)
    matches = [
        match("MOUZ", "Spirit", "Mirage"),
        match("MOUZ", "Spirit", "Mirage"),
        match("Spirit", "MOUZ", "Nuke"),
        match("Spirit", "MOUZ", "Nuke"),
        match("Spirit", "MOUZ", "Inferno"),
        match("Spirit", "MOUZ", "Inferno"),
    ]
    monkeypatch.setattr(session_mod, "_mapstats_cache", matches)

    state = VetoState.start(team_user="Spirit", team_coach="MOUZ")
    # ход 2 Тренера — бан: Mirage у Spirit 2–0, банить нужно её
    state = replace(state, moves=(
        VetoMove(actor="user", action="ban", map="Ancient", reason=""),
    ))
    action, map_name, reason = coach_fallback_move(state)
    assert (action, map_name) == ("ban", "Mirage")
    assert "2–0" in reason
    # ход 4 Тренера — пик: своя сильнейшая Inferno (2–0)
    state = replace(state, moves=(
        VetoMove(actor="user", action="ban", map="Ancient", reason=""),
        VetoMove(actor="coach", action="ban", map="Mirage", reason=""),
        VetoMove(actor="user", action="pick", map="Nuke", reason=""),
    ))
    action, map_name, reason = coach_fallback_move(state)
    assert (action, map_name) == ("pick", "Inferno")
    assert "2–0" in reason
    # не ход Тренера или veto завершено — страховка молчит
    finished = replace(state, moves=state.moves + (
        VetoMove(actor="coach", action="pick", map="Inferno", reason=""),
        VetoMove(actor="user", action="ban", map="Overpass", reason=""),
        VetoMove(actor="coach", action="ban", map="Anubis", reason=""),
    ))
    assert coach_fallback_move(finished) is None


async def test_coach_fallback_completes_stalled_veto(monkeypatch) -> None:
    """Субагент-Тренер ответил текстом без хода — сессия доигрывает его ход.

    Регрессия реальных прогонов deepseek-flash: Тренер дважды игнорировал
    правило «до хода — только инструменты», veto зависало на «ход Тренера».
    """
    from agents.testing import ScriptedModel, assistant_message, function_call

    from cs2agent import session as session_mod
    from cs2agent.mapstats import MapMatch, MapResult
    from cs2agent.rag import CorpusIndex, Doc, HashEmbedder
    from cs2agent.session import AgentSession

    index = CorpusIndex.build(
        [Doc(title="x", url="https://example.com/x", text="текст")],
        embedder=HashEmbedder(dim=64),
    )
    monkeypatch.setattr(
        session_mod,
        "_mapstats_cache",
        [MapMatch(
            date="d", url="u", team1="MOUZ", team2="Spirit",
            maps=(MapResult(map="Mirage", score1=5, score2=16),),
        )],
    )
    # модель: старт veto, ход пользователя, handoff… и Тренер «молчит» —
    # финальный текст без coach_veto_move
    model = ScriptedModel(
        [
            [function_call(name="start_veto", arguments={
                "team": "Spirit", "opponent": "MOUZ"
            }, call_id="v0")],
            [function_call(name="veto_move", arguments={
                "map_name": "Ancient"
            }, call_id="v1")],
            [assistant_message("Слово Тренеру. Жду его бан.")],
        ]
    )
    session = AgentSession(model=model, index=index)
    events = []
    async with session:
        async for event in session.send("сыграем veto за Spirit против MOUZ, бан Ancient"):
            events.append(event)
    state = session.veto_state
    assert state is not None and len(state.moves) == 2, "ход Тренера не доигран"
    assert state.moves[1].actor == "coach" and state.moves[1].action == "ban"
    assert state.moves[1].map == "Mirage"  # сильнейшая карта Spirit в синтетике
    assert any(e.type == "veto" for e in events), "ход страховки не попал в поток"


async def test_coach_instructions_evaluated_at_handoff_time() -> None:
    """Промпт Тренера вычисляется в момент его хода, а не в начале хода сессии.

    Регрессия: в ходе «сыграем veto за X против Y, бан Z» агент строится до
    start_veto — зашитая строка промпта оставала бы Тренера без команд.
    Callable-инструкции SDK вычисляет при заходе в субагента — команды уже
    зафиксированы start_veto.
    """
    import inspect

    from agents.testing import ScriptedModel, assistant_message, function_call

    from cs2agent.rag import CorpusIndex, Doc, HashEmbedder
    from cs2agent.session import AgentSession

    index = CorpusIndex.build(
        [Doc(title="x", url="https://example.com/x", text="текст")],
        embedder=HashEmbedder(dim=64),
    )
    model = ScriptedModel(
        [
            [function_call(name="start_veto", arguments={"team": "Spirit", "opponent": "MOUZ"}, call_id="v0")],
            [assistant_message("Veto начато. Твой бан.")],
        ]
    )
    session = AgentSession(model=model, index=index)
    async with session:
        coach = session._build_agent().handoffs[0]
        assert callable(coach.instructions), "промпт Тренера не callable — устареет"
        prompt = coach.instructions(None, coach)
        if inspect.isawaitable(prompt):
            prompt = await prompt
        assert "Spirit" not in prompt, "до start_veto команд в промпте быть не должно"

        async for _event in session.send("сыграем veto за Spirit против MOUZ"):
            pass
        # после start_veto тот же callable отдаёт промпт с командами:
        # именно так SDK вычислит его в момент хода Тренера внутри этого хода
        prompt = coach.instructions(None, coach)
        if inspect.isawaitable(prompt):
            prompt = await prompt
        assert "Spirit" in prompt and "MOUZ" in prompt, (
            "промпт Тренера застрял без команд — Тренер получит мусорный промпт"
        )


async def test_full_veto_dialogue_through_session() -> None:
    """Демо-критерий тикета 05: полный BO3-veto через сессию даёт 3 карты."""
    from agents.testing import ScriptedModel, assistant_message, function_call

    from cs2agent.rag import CorpusIndex, Doc, HashEmbedder
    from cs2agent.session import AgentSession

    index = CorpusIndex.build(
        [Doc(title="x", url="https://example.com/x", text="текст")],
        embedder=HashEmbedder(dim=64),
    )
    # один общий ScriptedModel: шаги потребляются по порядку агентами
    model = ScriptedModel(
        [
            # ход 1: старт + бан пользователя, затем handoff к Тренеру
            [function_call(name="start_veto", arguments={}, call_id="v0")],
            [function_call(name="veto_move", arguments={"map_name": "мираж"}, call_id="v1")],
            [function_call(name="transfer_to_trener", arguments={}, call_id="h1")],
            [function_call(name="coach_veto_move", arguments={"map_name": "Inferno"}, call_id="v2")],
            [assistant_message("Забанил Inferno — ваша сильная карта. Ваш пик.")],
            # ход 2: пик пользователя + ход Тренера
            [function_call(name="veto_move", arguments={"map_name": "Nuke"}, call_id="v3")],
            [function_call(name="transfer_to_trener", arguments={}, call_id="h2")],
            [function_call(name="coach_veto_move", arguments={"map_name": "Overpass"}, call_id="v4")],
            [assistant_message("Пикую Overpass — наш комфортный выбор.")],
            # ход 3: бан пользователя + финальный бан Тренера
            [function_call(name="veto_move", arguments={"map_name": "Ancient"}, call_id="v5")],
            [function_call(name="transfer_to_trener", arguments={}, call_id="h3")],
            [function_call(name="coach_veto_move", arguments={"map_name": "Anubis"}, call_id="v6")],
            [assistant_message("Баню Anubis. Решающая карта — Dust II. Удачи!")],
        ]
    )
    session = AgentSession(model=model, index=index)

    events1 = await _collect(session, "сыграем veto, бан мираж")
    events2 = await _collect(session, "пик Nuke")
    events3 = await _collect(session, "бан Ancient")

    all_events = events1 + events2 + events3
    handoffs = [e for e in all_events if e.type == "handoff" and e.agent == "Trener"]
    assert len(handoffs) == 3, "Тренер не вызывался handoff'ом на каждый свой ход"

    veto_events = [e for e in all_events if e.type == "veto"]
    assert veto_events, "состояние veto не опубликовано событиями"
    final_events = [
        e for e in veto_events if e.veto is not None and e.veto.is_finished
    ]
    assert final_events, "итоговое событие veto не опубликовано"
    assert "Карты матча" in (final_events[-1].text or "")

    state = session.veto_state
    assert state is not None and state.is_finished
    assert state.picked_maps == ("Nuke", "Overpass", "Dust II")
    assert len(state.moves) == 6


async def test_invalid_user_move_rejected_with_hint() -> None:
    from agents.testing import ScriptedModel, assistant_message, function_call

    from cs2agent.rag import CorpusIndex, Doc, HashEmbedder
    from cs2agent.session import AgentSession

    index = CorpusIndex.build(
        [Doc(title="x", url="https://example.com/x", text="текст")],
        embedder=HashEmbedder(dim=64),
    )
    model = ScriptedModel(
        [
            [function_call(name="start_veto", arguments={}, call_id="v0")],
            [function_call(name="veto_move", arguments={"map_name": "мираж"}, call_id="v1")],
            [function_call(name="transfer_to_trener", arguments={}, call_id="h1")],
            [function_call(name="coach_veto_move", arguments={"map_name": "Inferno"}, call_id="v2")],
            [assistant_message("Забанил Inferno. Ваш пик.")],
            [function_call(name="veto_move", arguments={"map_name": "Vertigo"}, call_id="v3")],
            [assistant_message("Vertigo нет в пуле. Доступны: Nuke, Overpass, Ancient, Anubis, Dust II.")],
        ]
    )
    session = AgentSession(model=model, index=index)
    await _collect(session, "veto, бан мираж")

    events = await _collect(session, "пик Vertigo")
    tool_results = [e for e in events if e.type == "tool_result"]
    rejected = [r for r in tool_results if "отклонён" in (r.result or "")]
    assert rejected, "невалидный ход не отклонён"
    assert "Доступны" in rejected[0].result  # подсказка с доступными картами
    # состояние не изменилось: 2 хода (бан юзера + бан Тренера)
    assert len(session.veto_state.moves) == 2
