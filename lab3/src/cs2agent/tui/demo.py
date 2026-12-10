"""Детерминированные демо-сценарии TUI — ScriptedModel без сети.

Один источник сценариев для Pilot-тестов (tests/test_tui.py) и скрипта
скриншотов (scripts/tui_screenshots.py): RAG-диалог с цитатой и полный
BO3-veto против Тренера. Индекс — синтетический, HashEmbedder (ADR-0001).
"""
from __future__ import annotations

from agents.testing import ScriptedModel, assistant_message, function_call

from cs2agent.rag import CorpusIndex, Doc, HashEmbedder
from cs2agent.session import AgentSession
from cs2agent.tui.app import ConsoleApp

CITATION = (
    "NiP взяли верх над fnatic (2:1) и впервые выиграли мейджор — "
    "ESL One Cologne 2014. Источник: "
    "https://liquipedia.net/counterstrike/ESL/One/2014/Cologne"
)

VETO_MESSAGES = (
    "сыграем veto за Spirit против MOUZ, бан Ancient",
    "пик Mirage",
    "бан Dust II",
)


def demo_index() -> CorpusIndex:
    """Синтетический индекс: один документ с фактом для демо-цитаты."""
    return CorpusIndex.build(
        [
            Doc(
                title="ESL One Cologne 2014",
                url="https://liquipedia.net/counterstrike/ESL/One/2014/Cologne",
                text="ESL One Cologne 2014 — победитель NiP",
            )
        ],
        embedder=HashEmbedder(dim=64),
    )


def chat_model() -> ScriptedModel:
    """RAG-диалог: вызов инструмента → ответ с источником."""
    return ScriptedModel(
        [
            [
                function_call(
                    name="rag_search",
                    arguments={"query": "ESL One Cologne 2014 winner", "k": 4},
                    call_id="demo-1",
                )
            ],
            [assistant_message(CITATION)],
        ]
    )


def veto_model() -> ScriptedModel:
    """Полный BO3-veto команда на команду: Тренер на статистике карт.

    Перед каждым ходом Тренер зовёт team_map_stats (MCP) для обеих команд,
    затем ходит с обоснованием цифрами. Все цифры — реальные, из
    data/mapstats.json (статистика Spirit и MOUZ по мейджорам). Сценарий
    требует MCP-сервер cs2-data (``build_app(mcp=True)``).
    """
    return ScriptedModel(
        [
            [
                function_call(
                    name="start_veto",
                    arguments={"team": "Spirit", "opponent": "MOUZ"},
                    call_id="v0",
                )
            ],
            # ход 1 (бан): убираю Ancient — там MOUZ сильнее (2–1 против наших 1–2)
            [function_call(name="veto_move", arguments={"map_name": "Ancient"}, call_id="v1")],
            [function_call(name="transfer_to_trener", arguments={}, call_id="h1")],
            [
                function_call(
                    name="team_map_stats",
                    arguments={"team": "MOUZ", "opponent": "Spirit"},
                    call_id="s1",
                )
            ],
            [
                function_call(
                    name="team_map_stats",
                    arguments={"team": "Spirit"},
                    call_id="s2",
                )
            ],
            [
                function_call(
                    name="coach_veto_move",
                    arguments={
                        "map_name": "Nuke",
                        "reason": "у Spirit 2–3 на Nuke, у нас 1–3 — баню их карту",
                    },
                    call_id="v2",
                )
            ],
            [assistant_message("Забанил Nuke — у них 2–3, у нас 1–3. Ваш пик.")],
            # ход 2 (пик): Mirage — наша лучшая из оставшихся (Spirit 2–3, MOUZ 5–11)
            [function_call(name="veto_move", arguments={"map_name": "Mirage"}, call_id="v3")],
            [function_call(name="transfer_to_trener", arguments={}, call_id="h2")],
            [
                function_call(
                    name="team_map_stats",
                    arguments={"team": "MOUZ", "opponent": "Spirit"},
                    call_id="s3",
                )
            ],
            [
                function_call(
                    name="coach_veto_move",
                    arguments={
                        "map_name": "Inferno",
                        "reason": "наша лучшая из оставшихся: 6–3 на Inferno, у Spirit данных нет",
                    },
                    call_id="v4",
                )
            ],
            [assistant_message("Пикую Inferno — у нас 6–3, у Spirit матчей на ней нет.")],
            # ход 3 (бан): Dust II — там у MOUZ 2–5, у нас 1–1
            [function_call(name="veto_move", arguments={"map_name": "Dust II"}, call_id="v5")],
            [function_call(name="transfer_to_trener", arguments={}, call_id="h3")],
            [
                function_call(
                    name="team_map_stats",
                    arguments={"team": "Spirit"},
                    call_id="s4",
                )
            ],
            [
                function_call(
                    name="coach_veto_move",
                    arguments={
                        "map_name": "Overpass",
                        "reason": "наш Overpass 1–2 — убираю; решающая Anubis, там у обеих статистики нет",
                    },
                    call_id="v6",
                )
            ],
            [assistant_message("Баню Overpass — у нас 1–2. Решающая Anubis, без статистики у обеих. Удачи!")],
        ]
    )


def build_app(
    model: ScriptedModel,
    model_name: str = "демо-LLM",
    *,
    mcp: bool = False,
) -> ConsoleApp:
    """Сценарий → приложение с инъектированной сессией (шов для Pilot).

    mcp=True подключает реальный MCP-сервер cs2-data по stdio (нужен veto-
    сценарию: Тренер зовёт team_map_stats). Тесты со сценарием veto обязаны
    передавать mcp=True.
    """
    from agents.mcp import MCPServerStdio

    from cs2agent.config import load_settings

    server = None
    if mcp:
        settings = load_settings()
        server = MCPServerStdio(
            params={"command": settings.mcp_command, "args": list(settings.mcp_args)}
        )
    session = AgentSession(model=model, index=demo_index(), mcp_server=server)
    return ConsoleApp(session=session, model_name=model_name)


async def submit_and_wait(app: ConsoleApp, pilot, message: str) -> None:
    """Вводит сообщение и ждёт завершения хода (без таймеров)."""
    from textual.widgets import Input

    target = app.turns_done + 1
    app.query_one("#prompt", Input).value = message
    await pilot.press("enter")
    for _ in range(500):
        if app.turns_done >= target:
            return
        await pilot.pause()
    raise AssertionError("обработка хода не завершилась")
