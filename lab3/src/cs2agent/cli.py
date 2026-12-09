"""CLI-диалог с «Штабом аналитика» — точка входа тикета 04.

Провайдер выбирается фабрикой ``make_model``: с DEEPSEEK_API_KEY — реальный
DeepSeek, без ключа — детерминированный демо-LLM (ReAct-цикл + цитата),
чтобы запуск не требовал сети и оплаты. Печатает поток событий сессии:
вызовы инструментов, результаты, итоговое сообщение.

Запуск: .venv/bin/python -m cs2agent.cli   (или cs2hq после `uv pip install -e .`)
"""
from __future__ import annotations

import asyncio
import sys

from agents.mcp import MCPServerStdio

from cs2agent.config import Settings, load_settings
from cs2agent.llm import make_model
from cs2agent.rag import CorpusIndex, FastEmbedEmbedder
from cs2agent.session import AgentSession
from cs2agent.skills import SkillLibrary


def build_session(settings: Settings) -> AgentSession:
    """Настройки → сессия агента (модель, индекс, скиллы, MCP-сервер)."""
    embedder = FastEmbedEmbedder()
    index = CorpusIndex.load(settings.index_dir, embedder=embedder)
    skills = SkillLibrary.load(settings.skills_dir)
    mcp = MCPServerStdio(
        params={"command": settings.mcp_command, "args": list(settings.mcp_args)}
    )
    return AgentSession(
        model=make_model(settings),
        index=index,
        skills=skills,
        mcp_server=mcp,
    )


async def chat(session: AgentSession) -> None:
    print("Штаб аналитика. Пустая строка или Ctrl-D — выход.")
    async with session:
        while True:
            try:
                message = input("\n> ").strip()
            except EOFError:
                break
            if not message:
                break
            final: str | None = None
            async for event in session.send(message):
                if event.type == "message":
                    final = event.text
                elif event.type == "tool_call":
                    print(f"  ⚙ {event.name}({event.arguments})")
                elif event.type == "tool_result":
                    preview = (event.result or "")[:160].replace("\n", " ")
                    print(f"  ↳ {preview}…")
                elif event.type == "skill":
                    print(f"  ★ скилл активирован: {event.skill}")
                elif event.type == "error":
                    print(f"  ✗ ошибка: {event.text}")
            if final:
                print(f"\n{final}")


async def _run() -> int:
    settings = load_settings()
    session = build_session(settings)
    await chat(session)
    return 0


def main() -> int:
    """Точка входа: cs2hq-chat."""
    return asyncio.run(_run())


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
