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

VETO_MESSAGES = ("сыграем veto, бан мираж", "пик Nuke", "бан Ancient")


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
    """Полный BO3-veto: старт, ходы пользователя, handoff'ы к Тренеру."""
    return ScriptedModel(
        [
            [function_call(name="start_veto", arguments={}, call_id="v0")],
            [function_call(name="veto_move", arguments={"map_name": "мираж"}, call_id="v1")],
            [function_call(name="transfer_to_trener", arguments={}, call_id="h1")],
            [
                function_call(
                    name="coach_veto_move",
                    arguments={
                        "map_name": "Inferno",
                        "reason": "твоя сильная карта — не отдам её тебе",
                    },
                    call_id="v2",
                )
            ],
            [assistant_message("Забанил Inferno — ваша сильная карта. Ваш пик.")],
            [function_call(name="veto_move", arguments={"map_name": "Nuke"}, call_id="v3")],
            [function_call(name="transfer_to_trener", arguments={}, call_id="h2")],
            [
                function_call(
                    name="coach_veto_move",
                    arguments={
                        "map_name": "Overpass",
                        "reason": "наш комфортный пик — на нём мы сыграны",
                    },
                    call_id="v4",
                )
            ],
            [assistant_message("Пикую Overpass — наш комфортный выбор.")],
            [function_call(name="veto_move", arguments={"map_name": "Ancient"}, call_id="v5")],
            [function_call(name="transfer_to_trener", arguments={}, call_id="h3")],
            [
                function_call(
                    name="coach_veto_move",
                    arguments={
                        "map_name": "Anubis",
                        "reason": "убираю твою сильную — решающая останется на Dust II",
                    },
                    call_id="v6",
                )
            ],
            [assistant_message("Баню Anubis. Решающая карта — Dust II. Удачи!")],
        ]
    )


def build_app(model: ScriptedModel, model_name: str = "демо-LLM") -> ConsoleApp:
    """Сценарий → приложение с инъектированной сессией (шов для Pilot)."""
    session = AgentSession(model=model, index=demo_index())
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
