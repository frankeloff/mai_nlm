"""TUI «Консоль агента» на Textual — точка входа тикета 06.

Экран 1 «Диалог»: слева переписка с агентом (с цитатами источников), справа —
живая трассировка ReAct (мысли, вызовы инструментов с аргументами и
результатами, handoff'ы). Экран 2 «Veto»: пул карт, ходы сторон и итог.
Статус-строка: модель, потраченные токены, подключённые инструменты, активный
скилл. Приложение потребляет только события сессии (единственный шов) и
принимает инъектированную сессию — на этом же шве сидят Pilot-тесты.

Запуск: .venv/bin/cs2hq   (или python -m cs2agent.tui.app)
"""
from __future__ import annotations

from rich.text import Text
from textual.app import App, ComposeResult
from textual.containers import Horizontal
from textual.widgets import Footer, Header, Input, RichLog, Static, TabbedContent, TabPane

from cs2agent.cli import build_session
from cs2agent.config import load_settings
from cs2agent.session import AgentSession, SessionEvent
from cs2agent.veto import VetoState

_ACTOR_LABEL = {"user": "ты", "coach": "Тренер"}
_ACTION_LABEL = {"ban": "бан", "pick": "пик"}


class ConsoleApp(App[None]):
    """Консоль агента: диалог + трассировка ReAct, статус-строка, экран veto."""

    TITLE = "Штаб аналитика — консоль"
    CSS = """
    TabbedContent { height: 1fr; }
    #chat-panes { height: 1fr; }
    #chat-log {
        width: 1fr;
        border: round $primary;
        border-title-align: left;
    }
    #trace-log {
        width: 1fr;
        border: round $secondary;
        border-title-align: left;
    }
    #veto-board { padding: 1 2; }
    #status { height: auto; padding: 0 1; background: $panel; }
    """
    BINDINGS = [
        ("f2", "toggle_veto", "Экран veto"),
        ("ctrl+q", "quit", "Выход"),
    ]

    def __init__(
        self,
        session: AgentSession,
        model_name: str = "демо-LLM",
    ) -> None:
        super().__init__()
        self.session = session
        self.model_name = model_name
        # наблюдаемое состояние: транскрипт панелей для Pilot-тестов и отладки
        self.busy = False
        self.turns_done = 0
        self.chat_transcript: list[str] = []
        self.trace_lines: list[str] = []
        self.active_skill: str | None = None
        self.tokens_in = 0
        self.tokens_out = 0
        self._delta_buffer = ""

    # --- компоновка ---

    def compose(self) -> ComposeResult:
        yield Header(show_clock=False)
        with TabbedContent(initial="chat"):
            with TabPane("Диалог", id="chat"):
                with Horizontal(id="chat-panes"):
                    yield RichLog(id="chat-log", markup=False, wrap=True)
                    yield RichLog(id="trace-log", markup=False, wrap=True)
            with TabPane("Veto", id="veto"):
                yield Static(self._render_veto(None), id="veto-board")
        yield Static("", id="status")
        yield Input(
            placeholder="> вопрос аналитику… (Enter — отправить, F2 — veto)",
            id="prompt",
        )
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#chat-log", RichLog).border_title = "Диалог"
        self.query_one("#trace-log", RichLog).border_title = "Трассировка ReAct"
        self._write_chat("Штаб аналитика к твоим услугам. Спрашивай про CS 2.")
        self._refresh_status()

    # --- ввод и обработка хода ---

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        message = event.value.strip()
        if not message or self.busy:
            return
        self.busy = True
        self.query_one("#prompt", Input).value = ""
        self._refresh_status()
        self.run_worker(self._process_turn(message), exclusive=True)

    async def _process_turn(self, message: str) -> None:
        """Один ход диалога: события сессии → диалог/трассировка/статус/veto."""
        try:
            self._write_chat(f"» {message}", is_user=True)
            self._delta_buffer = ""
            async with self.session:
                async for event in self.session.send(message):
                    self._handle(event)
        finally:
            self.busy = False
            self.turns_done += 1
            self._refresh_status()

    def _handle(self, event: SessionEvent) -> None:
        """Событие сессии → соответствующий виджет.

        ``text_delta`` (стриминг ответа) пишется в трассировку чанками
        ~60 символов: ответ агента виден «печатающимся», но без пословного
        мусора; полный текст приходит событием ``message``.
        """
        if event.type == "message":
            text = event.text or ""
            self._write_chat(text)
            if self._delta_buffer:
                self._write_trace(f"✎ {self._delta_buffer}")  # хвост стрима
            else:
                self._write_trace(f"✎ ответ: {self._oneline(text)[:80]}…")
            self._delta_buffer = ""
        elif event.type == "text_delta":
            self._delta_buffer += event.text or ""
            if len(self._delta_buffer) >= 60:
                self._write_trace(f"✎ {self._delta_buffer}")
                self._delta_buffer = ""
        elif event.type == "tool_call":
            self._write_trace(f"⚙ {event.name}({event.arguments})")
        elif event.type == "tool_result":
            preview = self._oneline(event.result or "")[:120]
            self._write_trace(f"↳ {preview}…")
        elif event.type == "handoff":
            self._write_trace(f"→ агент: {event.agent}")
        elif event.type == "skill":
            self.active_skill = event.skill
            self._write_trace(f"★ скилл: {event.skill}")
            self._refresh_status()
        elif event.type == "veto":
            self._update_veto_board(event.veto)
            self._write_trace(f"V: {event.text}")
        elif event.type == "usage":
            self.tokens_in += event.input_tokens or 0
            self.tokens_out += event.output_tokens or 0
            self._refresh_status()
        elif event.type == "error":
            self._write_chat(f"✗ ошибка: {event.text}")
            self._write_trace(f"✗ {event.text}")

    # --- виджеты ---

    def _write_chat(self, text: str, *, is_user: bool = False) -> None:
        self.chat_transcript.append(text)
        log = self.query_one("#chat-log", RichLog)
        log.write(Text(text, style="bold cyan" if is_user else "default"))
        log.scroll_end(animate=False)

    def _write_trace(self, line: str) -> None:
        self.trace_lines.append(line)
        log = self.query_one("#trace-log", RichLog)
        log.write(Text(line, style="dim"))
        log.scroll_end(animate=False)

    def _refresh_status(self) -> None:
        skill = self.active_skill or "—"
        tools = ", ".join(self.session.tool_names) or "—"
        busy = " · думает…" if self.busy else ""
        self.query_one("#status", Static).update(
            f"Модель: {self.model_name}"
            f" · Токены: {self.tokens_in}+{self.tokens_out}"
            f" · Инструменты: {tools}"
            f" · Скилл: {skill}{busy}"
        )

    def _update_veto_board(self, state: VetoState | None) -> None:
        self.query_one("#veto-board", Static).update(self._render_veto(state))

    def _render_veto(self, state: VetoState | None) -> str:
        """Состояние veto → текст доски: пул, стороны, ходы, итог."""
        if state is None:
            return (
                "Veto не начато.\n\n"
                "Скажи «сыграем veto за <команду> против <команды>» —\n"
                "например, за Team Spirit против MOUZ\n"
                "против субагента-«Тренера»."
            )
        taken = {m.map for m in state.moves}
        lines = [
            "Veto BO3 — активный маппул CS 2 (7 карт Active Duty,",
            "тот же набор, что в коллаутах MCP-сервера cs2-data)",
            "",
            "Пул: " + ", ".join(f"✗ {m}" if m in taken else m for m in state.pool),
            "Порядок BO3: бан-бан · пик-пик · бан-бан · решающая (остаток)",
        ]
        if state.team_user or state.team_coach:
            lines += [
                "",
                f"Команды: ты — {state.team_user or 'не названа'} · "
                f"Тренер — {state.team_coach or 'не названа'}",
                "Стратегия Тренера — на статистике карт обеих команд",
                "по мейджорам (инструмент team_map_stats): банит карты",
                "с лучшим winrate твоей команды, пикует свои сильные —",
                "обоснование каждого хода с цифрами ниже.",
            ]
        else:
            lines += [
                "",
                "Стороны: ты — своя команда (банит первой);",
                "Тренер — команда-соперник. Его стратегия: банит карты,",
                "на которых силён ты, и пикует свои комфортные —",
                "обоснование каждого его хода — в списке ходов ниже.",
            ]
        if state.moves:
            lines += ["", "Ходы:"]
            for i, m in enumerate(state.moves, 1):
                reason = f" — {m.reason}" if m.reason else ""
                lines.append(
                    f"  {i}. {_ACTOR_LABEL[m.actor]}: "
                    f"{_ACTION_LABEL[m.action]} {m.map}{reason}"
                )
        if state.is_finished:
            user_pick = next(m.map for m in state.moves if m.actor == "user" and m.action == "pick")
            coach_pick = next(m.map for m in state.moves if m.actor == "coach" and m.action == "pick")
            decider = self._oneline(", ".join(state.remaining_maps))
            lines += [
                "",
                "Карты матча: "
                f"{user_pick} (твой пик) · {coach_pick} (пик Тренера) · {decider} (решающая)",
            ]
        else:
            who = _ACTOR_LABEL[state.current_actor or "user"]
            lines += [
                "",
                f"Следующий ход: {_ACTION_LABEL[state.expected_action]} — {who}",
                "Доступны: " + ", ".join(state.remaining_maps),
            ]
        return "\n".join(lines)

    # --- действия (биндинги) ---

    def action_toggle_veto(self) -> None:
        """F2 — переключение между экраном диалога и экраном veto."""
        tabs = self.query_one(TabbedContent)
        tabs.active = "veto" if tabs.active != "veto" else "chat"

    # --- утилиты ---

    @staticmethod
    def _oneline(text: str) -> str:
        return " ".join(text.split())


def main() -> None:
    """Точка входа: cs2hq."""
    settings = load_settings()
    session = build_session(settings)
    model_name = (
        settings.model_name if settings.deepseek_api_key else "демо-LLM (без ключа)"
    )
    ConsoleApp(session=session, model_name=model_name).run()


if __name__ == "__main__":
    main()
