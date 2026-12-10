"""Смоук-тесты TUI «Консоль агента» — тикет 06.

Textual Pilot без сети: сессия с ScriptedModel и синтетическим индексом
(HashEmbedder). Приложение принимает инъектированную сессию — это шов для
тестов (тот же шов событий сессии, что и в остальных тестах). Сценарии
LLM — общий модуль cs2agent.tui.demo (его же использует скрипт скриншотов).
"""
from __future__ import annotations

from textual.widgets import RichLog, Static, TabbedContent

from cs2agent.session import SessionEvent
from cs2agent.tui.app import ConsoleApp
from cs2agent.tui.demo import VETO_MESSAGES, build_app, chat_model, submit_and_wait, veto_model


async def test_send_message_shows_answer_and_trace() -> None:
    """Вопрос → в диалоге ответ с источником, в трассировке — вызов RAG."""
    app = build_app(chat_model())
    async with app.run_test() as pilot:
        await submit_and_wait(app, pilot, "кто выиграл мейджор в Кёльне?")
        await pilot.pause()

        chat = "\n".join(app.chat_transcript)
        assert "кто выиграл мейджор в Кёльне?" in chat, "вопрос не попал в диалог"
        assert "NiP" in chat and "Источник:" in chat, "ответ с цитатой не попал в диалог"

        trace = "\n".join(app.trace_lines)
        assert "rag_search" in trace, "вызов инструмента не попал в трассировку"


async def test_status_bar_shows_model_tools_tokens_skill() -> None:
    """Статус-строка: модель, счётчик токенов, инструменты сессии, скилл."""
    app = build_app(chat_model())
    async with app.run_test() as pilot:
        status = str(app.query_one("#status", Static).content)
        assert "демо-LLM" in status
        assert "rag_search" in status and "start_veto" in status
        assert "Токены" in status
        assert "—" in status  # скилл не активен

        await submit_and_wait(app, pilot, "кто выиграл мейджор в Кёльне?")
        status = str(app.query_one("#status", Static).content)
        # ScriptedModel отчитывается нулями — важен сам счётчик в статусе
        assert "Токены: 0+0" in status


async def test_token_counter_accumulates_usage_events() -> None:
    """Счётчик суммирует usage-события (единица проверки — ненулевые числа)."""
    app = build_app(chat_model())
    async with app.run_test() as pilot:
        app._handle(SessionEvent(type="usage", input_tokens=120, output_tokens=45))
        app._handle(SessionEvent(type="usage", input_tokens=30, output_tokens=5))
        await pilot.pause()
        status = str(app.query_one("#status", Static).content)
        assert "Токены: 150+50" in status


async def test_skill_event_updates_status() -> None:
    """Активация скилла меняет статус-строку (скилл приходит событием)."""
    app = build_app(chat_model())
    async with app.run_test() as pilot:
        app._handle(SessionEvent(type="skill", skill="match-preview"))
        await pilot.pause()
        status = str(app.query_one("#status", Static).content)
        assert "match-preview" in status


async def test_chat_log_follows_new_events() -> None:
    """Скролл следует за новыми событиями: после записи лог у дна."""
    app = build_app(chat_model())
    async with app.run_test() as pilot:
        for i in range(60):
            app._handle(SessionEvent(type="message", text=f"строка {i} " * 6))
        await pilot.pause()
        log = app.query_one("#chat-log", RichLog)
        assert log.scroll_y == log.max_scroll_y, "лог не прокручен к новой записи"


async def test_veto_screen_updates_and_switches_by_key() -> None:
    """F2 переключает на экран veto; доска отражает пул, ходы и итог."""
    app = build_app(veto_model(), mcp=True)
    async with app.run_test() as pilot:
        board = app.query_one("#veto-board", Static)
        assert "Veto не начато" in str(board.content)

        for message in VETO_MESSAGES:
            await submit_and_wait(app, pilot, message)
        await pilot.pause()

        await pilot.press("f2")
        await pilot.pause()
        text = str(board.content)
        assert "Mirage" in text, "пул карт не отображается"
        assert "Active Duty" in text, "происхождение пула не объяснено"
        assert "Team Spirit" not in text and "Spirit" in text and "MOUZ" in text, "команды не отображаются"
        assert "Тренер" in text, "ходы соперника не отображаются"
        assert "team_map_stats" in text, "стратегия Тренера не объяснена"
        assert "winrate" in text, "стратегия без метрики winrate"
        assert "обоснование" in text, "ходы Тренера без обоснования"
        assert "Mirage (твой пик)" in text and "Inferno (пик Тренера)" in text, (
            "итог veto не размечен по сторонам"
        )
        assert "Anubis (решающая)" in text, "решающая карта не помечена"

        # F2 возвращает на экран диалога
        await pilot.press("f2")
        await pilot.pause()
        assert app.query_one(TabbedContent).active == "chat"


async def test_handoff_and_coach_moves_appear_in_trace() -> None:
    """Трассировка показывает handoff к Тренеру и его ходы."""
    app = build_app(veto_model(), mcp=True)
    async with app.run_test() as pilot:
        await submit_and_wait(app, pilot, VETO_MESSAGES[0])
        trace = "\n".join(app.trace_lines)
        assert "Trener" in trace, "handoff к Тренеру не попал в трассировку"
        assert "coach_veto_move" in trace
        assert "team_map_stats" in trace, "Тренер не смотрел статистику карт"


async def test_streaming_deltas_chunked_into_trace() -> None:
    """Стриминг ответа виден в трассировке чанками, без пословного мусора."""
    app = build_app(chat_model())
    async with app.run_test() as pilot:
        words = ["NiP ", "взяли ", "верх ", "над ", "fnatic ", "2:1 ", "и ", "впервые ",
                 "выиграли ", "мейджор ", "ESL ", "One ", "Cologne ", "2014 ", "дома "]
        for w in words:
            app._handle(SessionEvent(type="text_delta", text=w))
        app._handle(SessionEvent(type="message", text="NiP взяли верх над fnatic (2:1)."))
        await pilot.pause()

        chunks = [l for l in app.trace_lines if l.startswith("✎")]
        assert len(chunks) >= 2, "стрим не разбился на чанки"
        assert all(len(l) < 200 for l in chunks), "чанки слишком длинные"
        # хвост стрима дошёл, полный ответ — в диалоге
        assert any("Cologne" in c for c in chunks)
        assert "NiP взяли верх над fnatic (2:1)." in "\n".join(app.chat_transcript)


async def test_screenshot_export() -> None:
    """export_screenshot отдаёт SVG — заготовка артефактов тикета 07."""
    app = build_app(chat_model())
    async with app.run_test(size=(100, 32)) as pilot:
        await submit_and_wait(app, pilot, "кто выиграл мейджор в Кёльне?")
        await pilot.pause()
        svg = app.export_screenshot()
        assert svg.lstrip().startswith("<"), "скриншот не похож на SVG"
        assert "NiP" in svg, "текст диалога не попал в скриншот"
