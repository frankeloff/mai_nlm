#!/usr/bin/env python3
"""Экспорт скриншотов TUI «Консоль агента» — артефакты для README/демо.

Запуск: .venv/bin/python scripts/tui_screenshots.py
Результат: images/01-dialog.svg, images/02-veto.svg (SVG, без сети —
детерминированные сценарии из cs2agent.tui.demo: RAG-диалог и полный BO3-veto).

Скрипт управляет приложением через Textual Pilot (тот же шов, что в тестах):
вводит сообщения, ждёт завершения хода и снимает экраны в SVG.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cs2agent.tui.app import ConsoleApp
from cs2agent.tui.demo import VETO_MESSAGES, build_app, chat_model, submit_and_wait, veto_model


async def export_dialog(path: Path) -> None:
    app: ConsoleApp = build_app(chat_model(), model_name="deepseek-flash")
    async with app.run_test(size=(110, 34)) as pilot:
        await submit_and_wait(app, pilot, "кто выиграл ESL One Cologne 2014?")
        await pilot.pause()
        path.write_text(app.export_screenshot(), encoding="utf-8")
    print(f"скриншот диалога: {path}")


async def export_veto(path: Path) -> None:
    app: ConsoleApp = build_app(veto_model(), model_name="deepseek-flash", mcp=True)
    async with app.run_test(size=(110, 34)) as pilot:
        for message in VETO_MESSAGES:
            await submit_and_wait(app, pilot, message)
        await pilot.pause()
        await pilot.press("f2")
        await pilot.pause()
        path.write_text(app.export_screenshot(), encoding="utf-8")
    print(f"скриншот veto: {path}")


async def main() -> None:
    images = ROOT / "images"
    images.mkdir(exist_ok=True)
    await export_dialog(images / "01-dialog.svg")
    await export_veto(images / "02-veto.svg")


if __name__ == "__main__":
    asyncio.run(main())
