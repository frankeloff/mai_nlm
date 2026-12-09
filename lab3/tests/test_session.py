"""Тесты ядра агента — тикет 04.

Шов: AgentSession.send() → поток событий. LLM — ScriptedModel (без сети),
RAG — синтетический индекс с HashEmbedder, MCP — реальный сервер (отдельный
интеграционный тест; команда запуска — из load_settings(), единственный источник).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from agents.mcp import MCPServerStdio
from agents.testing import ScriptedModel, assistant_message, function_call

from cs2agent.config import load_settings
from cs2agent.rag import CorpusIndex, Doc, HashEmbedder
from cs2agent.session import AgentSession
from cs2agent.skills import SkillLibrary

ROOT = Path(__file__).resolve().parents[1]

DOCS = [
    Doc(
        title="Team Spirit",
        url="https://liquipedia.net/counterstrike/Team_Spirit",
        text="Team Spirit — российская киберспортивная организация, "
        "победитель мейджора PGL Stockholm 2021",
    ),
    Doc(
        title="DreamHack Winter 2013",
        url="https://liquipedia.net/counterstrike/DreamHack_Winter_2013",
        text="DreamHack Winter 2013 — первый мейджор CS:GO, победитель fnatic",
    ),
]


@pytest.fixture
def index() -> CorpusIndex:
    return CorpusIndex.build(DOCS, embedder=HashEmbedder(dim=64))


@pytest.fixture
def skills(tmp_path: Path) -> SkillLibrary:
    skill = tmp_path / "match-preview.md"
    skill.write_text(
        "---\nname: match-preview\ndescription: Превью матча\n---\n"
        "# Превью матча\nСтруктура отчёта: формы, head-to-head, прогноз.\n",
        encoding="utf-8",
    )
    return SkillLibrary.load(tmp_path)


def events_of(types: list[str], events: list) -> list:
    return [e for e in events if e.type in types]


async def collect(session: AgentSession, message: str) -> list:
    return [event async for event in session.send(message)]


async def test_react_cycle_calls_tool_and_returns_message(index: CorpusIndex) -> None:
    model = ScriptedModel(
        [
            [
                function_call(
                    name="rag_search",
                    arguments={"query": "Team Spirit", "k": 4},
                    call_id="c1",
                )
            ],
            [assistant_message("Team Spirit — победитель Stockholm 2021")],
        ]
    )
    session = AgentSession(model=model, index=index)
    events = await collect(session, "расскажи про Team Spirit")

    tool_calls = events_of(["tool_call"], events)
    assert len(tool_calls) == 1
    assert tool_calls[0].name == "rag_search"

    tool_results = events_of(["tool_result"], events)
    assert len(tool_results) == 1
    payload = json.loads(tool_results[0].result)
    assert payload[0]["url"] == DOCS[0].url
    assert "Team Spirit" in payload[0]["text"]

    messages = events_of(["message"], events)
    assert messages[-1].text == "Team Spirit — победитель Stockholm 2021"


async def test_tournament_answer_carries_source_citation(
    index: CorpusIndex,
) -> None:
    """Цитирование: URL источника доходит из RAG до итогового сообщения."""
    citation = (
        "Team Spirit — победитель PGL Stockholm 2021. "
        "Источник: https://liquipedia.net/counterstrike/Team_Spirit"
    )
    model = ScriptedModel(
        [
            [
                function_call(
                    name="rag_search",
                    arguments={"query": "Team Spirit major winner", "k": 4},
                    call_id="c1",
                )
            ],
            [assistant_message(citation)],
        ]
    )
    session = AgentSession(model=model, index=index)
    events = await collect(session, "кто выиграл мейджор в Стокгольме")

    tool_results = events_of(["tool_result"], events)
    payload = json.loads(tool_results[0].result)
    assert all("url" in chunk for chunk in payload), "RAG отдаёт URL для цитирования"

    final = events_of(["message"], events)[-1]
    assert "https://liquipedia.net/counterstrike/Team_Spirit" in (final.text or "")


async def test_history_grows_across_sends(index: CorpusIndex) -> None:
    model = ScriptedModel(
        [
            [assistant_message("первый")],
            [assistant_message("второй")],
        ]
    )
    session = AgentSession(model=model, index=index)
    await collect(session, "вопрос один")
    await collect(session, "вопрос два")
    history_text = json.dumps(session.history, ensure_ascii=False)
    assert "вопрос один" in history_text
    assert "вопрос два" in history_text
    assert "первый" in history_text


async def test_skill_activation_changes_agent(
    index: CorpusIndex, skills: SkillLibrary
) -> None:
    model = ScriptedModel(
        [
            [
                function_call(
                    name="use_skill", arguments={"name": "match-preview"}, call_id="s1"
                )
            ],
            [assistant_message("скилл подключён")],
            [assistant_message("отчёт по скиллу")],
        ]
    )
    session = AgentSession(model=model, index=index, skills=skills)
    events = await collect(session, "сделай превью матча Spirit против MOUZ")

    skill_events = events_of(["skill"], events)
    assert skill_events and skill_events[0].skill == "match-preview"
    assert session.active_skill == "match-preview"
    assert "Структура отчёта" in session.agent_instructions()

    events2 = await collect(session, "ну, давай отчёт")
    assert events_of(["message"], events2)[-1].text == "отчёт по скиллу"


async def test_unknown_skill_reports_error(
    index: CorpusIndex, skills: SkillLibrary
) -> None:
    model = ScriptedModel(
        [
            [
                function_call(
                    name="use_skill", arguments={"name": "no-such-skill"}, call_id="s1"
                )
            ],
            [assistant_message("нет такого")],
        ]
    )
    session = AgentSession(model=model, index=index, skills=skills)
    events = await collect(session, "подключи скилл no-such-skill")
    tool_results = events_of(["tool_result"], events)
    assert "не найден" in tool_results[0].result
    assert not events_of(["skill"], events)
    assert session.active_skill is None


async def test_error_event_on_bad_arguments(index: CorpusIndex) -> None:
    # скрипт иссякнет на втором ходе — сессия обязана отдать событие ошибки
    model = ScriptedModel([[assistant_message("первый")]])
    session = AgentSession(model=model, index=index)
    events = await collect(session, "вопрос один")
    assert events_of(["message"], events)
    events2 = await collect(session, "вопрос два")
    assert events_of(["error"], events2)


async def test_usage_events_emitted_per_turn(index: CorpusIndex) -> None:
    """Счётчик токенов для статус-строки TUI: каждый ход отдаёт usage-событие."""
    model = ScriptedModel([[assistant_message("ок")]])
    session = AgentSession(model=model, index=index)
    events = await collect(session, "вопрос")
    usage = [e for e in events if e.type == "usage"]
    assert usage, "usage-событие не опубликовано"
    # ScriptedModel отчитывается нулями — поля присутствуют и корректного типа
    last = usage[-1]
    assert last.input_tokens == 0
    assert last.output_tokens == 0


def test_translate_usage_carries_nonzero_tokens() -> None:
    """usage-событие переносит реальные числа из ResponseCompletedEvent."""
    from types import SimpleNamespace

    from cs2agent.session import _translate

    class ResponseCompletedEvent:  # noqa: N801 — имя важно для _translate
        def __init__(self) -> None:
            self.response = SimpleNamespace(
                usage=SimpleNamespace(input_tokens=120, output_tokens=45)
            )

    class RawResponsesStreamEvent:  # noqa: N801
        def __init__(self, data) -> None:
            self.data = data

    event = _translate(RawResponsesStreamEvent(ResponseCompletedEvent()))
    assert event is not None and event.type == "usage"
    assert event.input_tokens == 120
    assert event.output_tokens == 45


def test_translate_skips_tool_argument_deltas() -> None:
    """Служебные дельты аргументов инструментов не попадают в поток."""

    from cs2agent.session import _translate

    class ResponseFunctionCallArgumentsDeltaEvent:  # noqa: N801
        delta = '{"map_name":'

    class RawResponsesStreamEvent:  # noqa: N801
        def __init__(self, data) -> None:
            self.data = data

    assert _translate(RawResponsesStreamEvent(ResponseFunctionCallArgumentsDeltaEvent())) is None


async def test_mcp_tools_reachable(
    index: CorpusIndex, skills: SkillLibrary
) -> None:
    if not (ROOT / "data" / "weapons.csv").exists():
        pytest.skip("нет данных")
    settings = load_settings()
    model = ScriptedModel(
        [
            [function_call(name="vrs_top", arguments={"n": 2}, call_id="m1")],
            [assistant_message("топ-2 готов")],
        ]
    )
    mcp = MCPServerStdio(
        params={"command": settings.mcp_command, "args": list(settings.mcp_args)}
    )
    session = AgentSession(model=model, index=index, skills=skills, mcp_server=mcp)
    async with session:
        events = await collect(session, "топ 2 команд")
    tool_results = events_of(["tool_result"], events)
    assert tool_results, "MCP-инструмент не вызван"
    payload = json.loads(tool_results[0].result)
    assert payload[0]["rank"] == 1
