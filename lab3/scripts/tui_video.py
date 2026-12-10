#!/usr/bin/env python3
"""Запись демо-видео лабораторной — анимированный SVG из кадров TUI.

Запуск (реальный DeepSeek, тратит токены):
    .venv/bin/python scripts/tui_video.py
Сухой прогон механики без сети и оплаты (демо-LLM):
    .venv/bin/python scripts/tui_video.py --demo

Результат: images/demo.svg — «живая» терминальная запись ~3 мин. Приложение
запускается через Textual Pilot; по сценарию вводятся вопросы (RAG с
цитатами, закуп через MCP-сервер, veto против Тренера, скилл «Превью
матча»). Кадры снимаются непрерывно: вопрос печатается посимвольно, во
время ответа экран опрашивается каждые POLL секунд (трассировка заполняется
в реальном времени), одинаковые соседние кадры схлопываются, паузы сжаты
time-lapse'ом. Кадры — настоящие скриншоты терминала, склейка — SMIL-анимация
(работает в браузере и в README на GitHub через <img>).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rich.console import Console, Group
from rich.panel import Panel
from rich.text import Text
from textual.widgets import Input

from cs2agent.cli import build_session
from cs2agent.config import load_settings
from cs2agent.tui.app import ConsoleApp
from cs2agent.tui.demo import veto_model

WIDTH, HEIGHT = 110, 34
POLL = 0.5          # опрос завершения хода, с
SNAP_INTERVAL = 1.5  # минимальный интервал снимка экрана, с
TYPE_STEP = 9       # символов на кадр печати вопроса
MIN_DUR = 0.12      # минимальная длительность кадра, с
FREEZE = 2.0        # до этой длительности пауза идёт в реальном времени
SQUEEZE = 0.25      # коэффициент сжатия пауз длиннее FREEZE (time-lapse)
MAX_TURN_FRAMES = 18  # максимум различных кадров на ход (прореживание)
TARGET_TOTAL = 175.0  # целевая длительность видео, с

# титры: (заголовок, подпись)
TITLE_CARDS: list[tuple[str, str]] = [
    (
        "Штаб аналитика",
        "агент-аналитик киберспорта CS 2 · RAG · MCP · veto · скиллы\n"
        "Лабораторная работа 3 · МАИ · Зинин Владислав Владимирович",
    ),
    (
        "RAG-поиск по корпусу",
        "снимок Liquipedia (25 мейджоров, 35 команд) + rulebook Valve;\n"
        "локальные эмбеддинги, ответы с цитатами и ссылками на источники",
    ),
    (
        "MCP-сервер cs2-data",
        "отдельный процесс по stdio: характеристики оружия, VRS-рейтинги,\n"
        "экономика закупа, коллауты карт, статистика карт на мейджорах",
    ),
    (
        "Veto команда на команду",
        "сыграем за Team Spirit против MOUZ; Тренер — субагент, который перед\n"
        "каждым ходом зовёт team_map_stats и обосновывает баны и пики цифрами",
    ),
    (
        "Скилл «Превью матча»",
        "подключаемая инструкция: агент меняет формат ответа\n"
        "и собирает структурированный предматчевый отчёт",
    ),
    (
        "Итоги",
        "весь цикл рассуждений виден в трассировке; факты — с источниками.\n"
        "Подробнее: README.md и REPORT.md · тесты: pytest (99 зелёных)",
    ),
]

# --- адаптивные veto-сообщения: ход по фактическому состоянию и статистике ---

_WL_CACHE: dict[str, dict[str, tuple[int, int]]] | None = None


def _wl_by_team() -> dict[str, dict[str, tuple[int, int]]]:
    """W/L команд по картам из data/mapstats.json (кэш на модуль)."""
    global _WL_CACHE
    if _WL_CACHE is None:
        data = json.loads((ROOT / "data" / "mapstats.json").read_text())
        agg: dict[str, dict[str, tuple[int, int]]] = {}
        for m in data["matches"]:
            for mp in m["maps"]:
                for team, own, other in (
                    (m["team1"], mp["score1"], mp["score2"]),
                    (m["team2"], mp["score2"], mp["score1"]),
                ):
                    w, l = agg.setdefault(team, {}).get(mp["map"], (0, 0))
                    if own > other:
                        w += 1
                    elif other > own:
                        l += 1
                    agg[team][mp["map"]] = (w, l)
        _WL_CACHE = agg
    return _WL_CACHE


def _team_maps(needle: str) -> dict[str, tuple[int, int]]:
    """Статистика первой команды, чьё имя содержит needle (регистр неважен)."""
    for team, maps in _wl_by_team().items():
        if needle.lower() in team.lower():
            return maps
    return {}


def _winrate(maps: dict[str, tuple[int, int]], map_name: str) -> float | None:
    w, l = maps.get(map_name, (0, 0))
    return w / (w + l) if w + l else None


def _best_for(team: str, remaining: tuple[str, ...]) -> str:
    """Карта из remaining с лучшим winrate команды (без данных — последняя)."""
    maps = _team_maps(team)
    rated = [(wr, m) for m in remaining if (wr := _winrate(maps, m)) is not None]
    if rated:
        return max(rated)[1]
    return remaining[-1]


def _adaptive_pick(app: "ConsoleApp") -> str:
    """Пик пользователя: лучшая карта Spirit из оставшихся в пуле."""
    state = app.session._veto
    remaining = state.remaining_maps if state else ()
    if not remaining:
        return "пик Mirage"  # недостижимо: veto уже начато ходом раньше
    return f"пик {_best_for('Spirit', remaining)}"


def _adaptive_ban(app: "ConsoleApp") -> str:
    """Бан пользователя: самая опасная карта MOUZ из оставшихся."""
    state = app.session._veto
    remaining = state.remaining_maps if state else ()
    if not remaining:
        return "бан Nuke"
    return f"бан {_best_for('MOUZ', remaining)}"


# ходы демо: (сообщение, сколько держать итоговый кадр, с)
# veto-сообщения — callable: вычисляются по фактическому состоянию veto на
# момент хода, поэтому план не ломается, если Тренер забанит не ту карту,
# что в сценарии (реальный ход модели непредсказуем)
REAL_PLAN: list[tuple[str | Callable[["ConsoleApp"], str], float]] = [
    ("кто выиграл ESL One Cologne 2014 и с каким счётом был финал?", 12.0),
    ("что купить на второй раунд при бюджете 3000$?", 12.0),
    ("сыграем veto за Spirit против MOUZ, бан Ancient", 10.0),
    (_adaptive_pick, 9.0),
    (_adaptive_ban, 10.0),
    ("подключи скилл match-preview и сделай превью матча Spirit против MOUZ", 14.0),
]

DEMO_PLAN: list[tuple[str, float]] = [
    ("сыграем veto за Spirit против MOUZ, бан Ancient", 6.0),
    ("пик Mirage", 6.0),
    ("бан Dust II", 7.0),
]


# --- работа с кадрами SVG ---


def _inner(svg: str) -> tuple[str, float, float]:
    """SVG-документ → (внутренности, ширина, высота) по viewBox."""
    m = re.search(r'<svg[^>]*viewBox="0 0 ([\d.]+) ([\d.]+)"[^>]*>', svg)
    if not m:
        raise ValueError("не нашёл viewBox в SVG-кадре")
    w, h = float(m.group(1)), float(m.group(2))
    return svg[m.end(): svg.rindex("</svg>")], w, h


def _namespace(inner: str, prefix: str) -> str:
    """Переименовывает id кадра, чтобы кадры не конфликтовали в одном SVG."""
    inner = re.sub(r'\bid="([^"]+)"', f'id="{prefix}\\1"', inner)
    inner = re.sub(r"url\(#([^)]+)\)", f"url(#{prefix}\\1)", inner)
    inner = re.sub(r'href="#([^"]+)"', f'href="#{prefix}\\1"', inner)
    return inner


def title_frame(title: str, subtitle: str, viewbox: tuple[float, float]) -> str:
    """Титр-кадр в стиле терминала (rich export_svg, тот же размер кадра)."""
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
    svg = console.export_svg(title="")
    inner, w, h = _inner(svg)
    if (w, h) != viewbox:
        # масштабируем титр к размеру кадров приложения, если метрики разошлись
        inner = (
            f'<g transform="scale({viewbox[0] / w:.4f} {viewbox[1] / h:.4f})">{inner}</g>'
        )
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {viewbox[0]} {viewbox[1]}"'
            f' width="{int(viewbox[0])}" height="{int(viewbox[1])}">{inner}</svg>'
        )
    return svg


def squeeze(gap: float) -> float:
    """Длительность паузы в видео: короткие — в реальном времени, длинные — time-lapse."""
    return min(gap, FREEZE) + max(0.0, gap - FREEZE) * SQUEEZE


class Recorder:
    """Снимает кадры приложения и превращает их в раскадровку с длительностями.

    Кадры дедуплицируются на лету (одинаковые соседние схлопываются), внутри
    одного хода прореживаются до MAX_TURN_FRAMES, паузы сжимаются time-lapse'ом.
    """

    def __init__(self, app: ConsoleApp) -> None:
        self.app = app
        # раскадровка на лету: (svg, момент снятия); одинаковые соседи схлопываются
        self.board: list[tuple[str, float]] = []
        self._last_snap = 0.0
        self._last_svg: str | None = None
        self._holds: dict[int, float] = {}  # индекс в board → сколько держать
        self.viewbox: tuple[float, float] = (1360.0, 879.6)

    def snap(self, *, force: bool = True) -> None:
        """Снимает кадр; не чаще SNAP_INTERVAL (если не force), дубли пропускает."""
        now = time.monotonic()
        if not force and now - self._last_snap < SNAP_INTERVAL:
            return
        svg = self.app.export_screenshot()
        if not self.board:
            self.viewbox = _inner(svg)[1:]
        self._last_snap = now
        if svg == self._last_svg:
            return
        self._last_svg = svg
        self.board.append((svg, now))

    def hold_last(self, hold: float) -> None:
        """Итоговый кадр секции держится на экране hold секунд."""
        self._holds[len(self.board) - 1] = hold

    async def type_message(self, pilot, message: str) -> None:
        """Печатает вопрос посимвольно, снимая кадры."""
        inp = self.app.query_one("#prompt", Input)
        for i in range(TYPE_STEP, len(message) + TYPE_STEP, TYPE_STEP):
            inp.value = message[:i]
            await pilot.pause()
            self.snap()
        inp.value = message
        await pilot.pause()
        self.snap()

    async def run_turn(self, pilot, message: str, hold: float) -> None:
        """Отправляет сообщение и снимает экран, пока агент отвечает."""
        target = self.app.turns_done + 1
        start = len(self.board)
        await pilot.press("enter")
        while self.app.turns_done < target:
            await asyncio.sleep(POLL)
            await pilot.pause()
            self.snap(force=False)
        await pilot.pause()
        self.snap()
        self._thin(start)
        self.hold_last(hold)

    def _thin(self, start: int) -> None:
        """Прореживает кадры хода до MAX_TURN_FRAMES (равномерно)."""
        turn = self.board[start:]
        if len(turn) <= MAX_TURN_FRAMES:
            return
        step = len(turn) / MAX_TURN_FRAMES
        kept_idx = {round(i * step) for i in range(MAX_TURN_FRAMES)}
        kept_idx.add(len(turn) - 1)  # итоговый кадр не теряем
        self.board = self.board[:start] + [turn[i] for i in sorted(kept_idx)]

    def frames(self, title_cards: list[tuple[str, str, int, float]]) -> list[tuple[str, float]]:
        """Раскадровка + длительности (сжатие пауз) + титры.

        title_cards: (заголовок, подпись, индекс вставки в board, длительность).
        """
        n = len(self.board)
        # длительность кадра = время до следующего (со сжатием пауз), либо hold
        out: list[tuple[str, float]] = []
        for i, (svg, t) in enumerate(self.board):
            if i in self._holds:
                dur = self._holds[i]
            else:
                gap = self.board[i + 1][1] - t if i + 1 < len(self.board) else 1.0
                dur = squeeze(gap)
            out.append((svg, max(dur, MIN_DUR)))
        # титры вставляются после кадра с записанным индексом
        result: list[tuple[str, float]] = []
        cursor = 0
        for title, subtitle, at, dur in sorted(title_cards, key=lambda c: c[2]):
            pos = min(at + 1, n)
            result.extend(out[cursor:pos])
            result.append((title_frame(title, subtitle, self.viewbox), dur))
            cursor = pos
        result.extend(out[cursor:])
        # растяжка до целевой длительности (не быстрее реального времени)
        total = sum(d for _, d in result)
        if total < TARGET_TOTAL:
            scale = min(TARGET_TOTAL / total, 1.6)
            result = [(svg, d * scale) for svg, d in result]
        return result


def assemble(frames: list[tuple[str, float]], out: Path) -> float:
    """Раскадровка → анимированный SVG (SMIL, без цикла). Возвращает длительность."""
    groups = []
    t = 0.0
    for i, (svg, dur) in enumerate(frames):
        inner, _, _ = _inner(svg)
        begin = f"{t:.2f}s"
        t += dur
        freeze = ' fill="freeze"' if i == len(frames) - 1 else ""
        groups.append(
            f'<g display="none">'
            f'<set attributeName="display" to="inline" begin="{begin}" dur="{dur:.2f}s"{freeze}/>'
            f"{_namespace(inner, f'f{i}')}</g>"
        )
    w, h = _inner(frames[0][0])[1:]
    doc = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        f'width="{int(w)}" height="{int(h)}">\n'
        f'<rect width="{w}" height="{h}" fill="#0c0c0e"/>\n'
        + "\n".join(groups)
        + "\n</svg>\n"
    )
    out.write_text(doc, encoding="utf-8")
    return t


def _app_real() -> ConsoleApp:
    settings = load_settings()
    if not settings.deepseek_api_key:
        raise SystemExit("нет DEEPSEEK_API_KEY в .env — для сухого прогона используй --demo")
    session = build_session(settings)
    return ConsoleApp(session=session, model_name=settings.model_name)


async def _record(
    plan: list[tuple[str | Callable[["ConsoleApp"], str], float]],
    app: ConsoleApp,
    *,
    demo: bool,
) -> Path:
    rec = Recorder(app)
    async with app.run_test(size=(WIDTH, HEIGHT)) as pilot:
        await pilot.pause()
        rec.snap()
        rec.hold_last(4.0)  # стартовый кадр

        cards: list[tuple[str, str, int, float]] = []
        card_titles = iter(TITLE_CARDS)

        def add_card(dur: float = 5.0) -> None:
            title, subtitle = next(card_titles)
            cards.append((title, subtitle, len(rec.board) - 1, dur))

        add_card()  # заставка

        for i, (entry, hold) in enumerate(plan):
            message = entry(app) if callable(entry) else entry
            await rec.type_message(pilot, message)
            await rec.run_turn(pilot, message, hold)
            # титры между смысловыми блоками: после RAG-вопроса, после MCP-вопроса,
            # после veto (перед скиллом) — плюс экран veto внутри блока
            if i == 1:
                add_card()
            if i == 4:
                # экран veto после завершённого BO3
                await pilot.press("f2")
                await pilot.pause()
                rec.snap()
                rec.hold_last(12.0)
                await pilot.press("f2")
                await pilot.pause()
                add_card()
        # финальный титр держим дольше
        title, subtitle = TITLE_CARDS[-1]
        cards.append((title, subtitle, len(rec.board) - 1, 12.0))

        frames = rec.frames(cards)
        out = ROOT / "images" / ("demo-dryrun.svg" if demo else "demo.svg")
        out.parent.mkdir(exist_ok=True)
        total = assemble(frames, out)
        print(f"видео: {out} ({total:.0f} с, {len(frames)} кадров)")
        return out


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true", help="без сети, демо-LLM")
    args = parser.parse_args()
    if args.demo:
        from cs2agent.session import AgentSession
        from cs2agent.tui.demo import build_app

        app = build_app(veto_model(), model_name="демо-LLM", mcp=True)
    else:
        app = _app_real()
    await _record(DEMO_PLAN if args.demo else REAL_PLAN, app, demo=args.demo)


if __name__ == "__main__":
    asyncio.run(main())
