#!/usr/bin/env python3
"""Запись демо-видео лабораторной — анимированный SVG из кадров TUI.

Запуск (реальный DeepSeek, тратит токены):
    .venv/bin/python scripts/tui_video.py
Сухой прогон механики без сети и оплаты (демо-LLM):
    .venv/bin/python scripts/tui_video.py --demo

Результат: images/demo.svg — «терминальная запись» ~3 мин: приложение
запускается через Textual Pilot, по сценарию вводятся вопросы (RAG с
цитатами, закуп через MCP-сервер, veto против Тренера, скилл «Превью
матча»), снимаются кадры и склеиваются в анимированный SVG с титрами.
Кадры — настоящие скриншоты терминала (SMIL-анимация, работает в браузере
и в README на GitHub через <img>).
"""
from __future__ import annotations

import argparse
import asyncio
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from textual.widgets import Input

from cs2agent.cli import build_session
from cs2agent.config import load_settings
from cs2agent.tui.app import ConsoleApp
from cs2agent.tui.demo import chat_model, submit_and_wait, veto_model

WIDTH, HEIGHT = 110, 34

# сценарий демо: (титр, длительность) и ходы; длительности дают ~3 минуты
TITLE_CARDS: list[tuple[str, str, float]] = [
    ("Штаб аналитика", "агент-аналитик киберспорта CS 2 · RAG · MCP · veto · скиллы\nЛабораторная работа 3 · МАИ · Зинин Владислав Владимирович", 7.0),
    ("RAG-поиск по корпусу", "снимок Liquipedia (25 мейджоров, 35 команд) + rulebook Valve;\nлокальные эмбеддинги, ответы с цитатами и ссылками на источники", 7.0),
    ("MCP-сервер cs2-data", "отдельный процесс по stdio: характеристики оружия, VRS-рейтинги,\nэкономика закупа, коллауты карт — агент зовёт инструменты MCP", 7.0),
    ("Veto против Тренера", "субагент «Тренер» с собственной стратегией, handoff через Agents SDK;\nконечный автомат BO3: бан-бан · пик-пик · бан-бан · решающая карта", 7.0),
    ("Скилл «Превью матча»", "подключаемая инструкция: агент меняет формат ответа\nи собирает структурированный предматчевый отчёт", 7.0),
    ("Итоги", "весь цикл рассуждений виден в трассировке; факты — с источниками.\nПодробнее: README.md · тесты: pytest (74 зелёных)", 10.0),
]

REAL_PLAN: list[tuple[str, float]] = [
    ("кто выиграл ESL One Cologne 2014?", 22.0),
    ("что купить на второй раунд при бюджете 3000$?", 22.0),
    ("сыграем veto, бан мираж", 18.0),
    ("пик Nuke", 16.0),
    ("бан Ancient", 16.0),
    ("подключи скилл match-preview и сделай превью матча Team Spirit против MOUZ", 24.0),
]

DEMO_PLAN: list[tuple[str, float]] = [
    ("сыграем veto, бан мираж", 12.0),
    ("пик Nuke", 12.0),
    ("бан Ancient", 12.0),
]


def _inner(svg: str) -> tuple[str, float, float]:
    """SVG-документ → (внутренности, ширина, высота) по viewBox."""
    m = re.search(r'<svg[^>]*viewBox="0 0 ([\d.]+) ([\d.]+)"[^>]*>', svg)
    if not m:
        raise ValueError("не нашёл viewBox в SVG-кадре")
    w, h = float(m.group(1)), float(m.group(2))
    start = m.end()
    end = svg.rindex("</svg>")
    return svg[start:end], w, h


def _namespace(inner: str, prefix: str) -> str:
    """Переименовывает id кадра, чтобы кадры не конфликтовали в одном SVG."""
    inner = re.sub(r'\bid="([^"]+)"', f'id="{prefix}\\1"', inner)
    inner = re.sub(r"url\(#([^)]+)\)", f"url(#{prefix}\\1)", inner)
    inner = re.sub(r'href="#([^"]+)"', f'href="#{prefix}\\1"', inner)
    return inner


def title_frame(title: str, subtitle: str) -> str:
    """Титр-кадр в стиле терминала (rich export_svg, тот же размер кадра)."""
    from rich.console import Group

    console = Console(record=True, width=WIDTH, height=HEIGHT)
    body = Group(
        Text("\n\n\n"),
        Text(title, style="bold cyan", justify="center"),
        Text("\n"),
        *(Text(line, justify="center") for line in subtitle.splitlines()),
        Text("\n"),
    )
    console.print(
        Panel(body, border_style="blue", title="Штаб аналитика — консоль", title_align="left")
    )
    inner, w, h = _inner(console.export_svg(title=""))
    # масштабируем титр к размеру кадров приложения, если метрики разошлись
    app_w, app_h = _APP_VIEWBOX
    if (w, h) != (app_w, app_h):
        scale_x, scale_y = app_w / w, app_h / h
        inner = f'<g transform="scale({scale_x:.4f} {scale_y:.4f})">{inner}</g>'
    return inner


# viewBox кадров приложения узнаем при первом кадре; до этого — заглушка
_APP_VIEWBOX = (1360.0, 879.6)


def assemble(frames: list[tuple[str, float]], out: Path) -> None:
    """Кадры + длительности → анимированный SVG (SMIL, без цикла)."""
    w, h = _APP_VIEWBOX
    groups = []
    t = 0.0
    for i, (inner, dur) in enumerate(frames):
        begin = f"{t:.2f}s"
        t += dur
        freeze = ' fill="freeze"' if i == len(frames) - 1 else ""
        groups.append(
            f'<g display="none">'
            f'<set attributeName="display" to="inline" begin="{begin}" dur="{dur:.2f}s"{freeze}/>'
            f"{inner}</g>"
        )
    doc = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        f'width="{int(w)}" height="{int(h)}">\n'
        f'<rect width="{w}" height="{h}" fill="#0c0c0e"/>\n'
        + "\n".join(groups)
        + "\n</svg>\n"
    )
    out.write_text(doc, encoding="utf-8")
    print(f"видео: {out} ({t:.0f} с, {len(frames)} кадров)")


def _app_real() -> ConsoleApp:
    settings = load_settings()
    if not settings.deepseek_api_key:
        raise SystemExit("нет DEEPSEEK_API_KEY в .env — для сухого прогона используй --demo")
    session = build_session(settings)
    return ConsoleApp(session=session, model_name=settings.model_name)


async def record_real() -> list[tuple[str, float]]:
    """Полный демо-сценарий на реальном LLM: все режимы за одну сессию."""
    global _APP_VIEWBOX
    app = _app_real()
    frames: list[tuple[str, float]] = []

    async with app.run_test(size=(WIDTH, HEIGHT)) as pilot:
        first = app.export_screenshot()
        _, w, h = _inner(first)
        _APP_VIEWBOX = (w, h)
        frames.append((_namespace(_inner(first)[0], "f0"), 6.0))

        steps = iter(REAL_PLAN)
        card = iter(TITLE_CARDS)

        def next_card() -> tuple[str, str, float]:
            return next(card)

        # 1) RAG-вопрос с цитатами
        t, s, d = next_card()
        frames.append((_namespace(title_frame(t, s), "t0"), d))
        message, dur = next(steps)
        await submit_and_wait(app, pilot, message)
        await pilot.pause()
        frames.append((_namespace(_inner(app.export_screenshot())[0], "f1"), dur))

        # 2) закуп через MCP
        t, s, d = next_card()
        frames.append((_namespace(title_frame(t, s), "t1"), d))
        message, dur = next(steps)
        await submit_and_wait(app, pilot, message)
        await pilot.pause()
        frames.append((_namespace(_inner(app.export_screenshot())[0], "f2"), dur))

        # 3) veto против Тренера (3 хода пользователя)
        t, s, d = next_card()
        frames.append((_namespace(title_frame(t, s), "t2"), d))
        for i, (message, dur) in enumerate(
            [s for s in REAL_PLAN[2:5]]
        ):
            await submit_and_wait(app, pilot, message)
            await pilot.pause()
            frames.append(
                (_namespace(_inner(app.export_screenshot())[0], f"f{3 + i}"), dur)
            )
        # экран veto после F2
        await pilot.press("f2")
        await pilot.pause()
        frames.append((_namespace(_inner(app.export_screenshot())[0], "f6"), 14.0))
        await pilot.press("f2")
        await pilot.pause()

        # 4) скилл «Превью матча»
        t, s, d = next_card()
        frames.append((_namespace(title_frame(t, s), "t3"), d))
        message, dur = REAL_PLAN[5]
        await submit_and_wait(app, pilot, message)
        await pilot.pause()
        frames.append((_namespace(_inner(app.export_screenshot())[0], "f7"), dur + 6.0))

        # 5) финальный титр итогов (последний кадр приложения остаётся до конца f7)
        t, s, d = TITLE_CARDS[-1]
        frames.append((_namespace(title_frame(t, s), "t4"), d))

    return frames


async def record_demo() -> list[tuple[str, float]]:
    """Сухой прогон механики: демо-LLM без сети (валидация склейки кадров)."""
    global _APP_VIEWBOX
    from cs2agent.session import AgentSession

    from cs2agent.tui.demo import demo_index

    session = AgentSession(model=veto_model(), index=demo_index())
    app = ConsoleApp(session=session, model_name="демо-LLM")
    frames: list[tuple[str, float]] = []
    async with app.run_test(size=(WIDTH, HEIGHT)) as pilot:
        first = app.export_screenshot()
        _, w, h = _inner(first)
        _APP_VIEWBOX = (w, h)
        frames.append((_namespace(_inner(first)[0], "f0"), 4.0))
        for i, (message, dur) in enumerate(DEMO_PLAN):
            await submit_and_wait(app, pilot, message)
            await pilot.pause()
            frames.append(
                (_namespace(_inner(app.export_screenshot())[0], f"f{i + 1}"), dur)
            )
        await pilot.press("f2")
        await pilot.pause()
        frames.append((_namespace(_inner(app.export_screenshot())[0], "fz"), 8.0))
        t, s, d = TITLE_CARDS[0]
        frames.append((_namespace(title_frame(t, s), "t0"), d))
    return frames


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true", help="без сети, демо-LLM")
    args = parser.parse_args()
    frames = await (record_demo() if args.demo else record_real())
    images = ROOT / "images"
    images.mkdir(exist_ok=True)
    out = images / "demo.svg" if not args.demo else images / "demo-dryrun.svg"
    assemble(frames, out)


if __name__ == "__main__":
    asyncio.run(main())
