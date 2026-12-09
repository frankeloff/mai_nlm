"""Чистка вики-текста Liquipedia в читаемый текст.

Сохраняем факты: именованные параметры инфобоксов, имена команд из
Team-шаблонов, строки таблиц. Убираем разметку, ссылки разворачиваем
в отображаемый текст.
"""
from __future__ import annotations

import re

# именованные параметры шаблонов, которые несут факты (инфобоксы, достижения)
_KEEP_PARAMS = {
    "name",
    "location",
    "location2",
    "region",
    "created",
    "founded",
    "disbanded",
    "ceo",
    "director",
    "manager",
    "igl",
    "coach",
    "coaches",
    "captain",
    "team",
    "p1",
    "p2",
    "p3",
    "p4",
    "p5",
    "date",
    "sdate",
    "edate",
    "tournament",
    "tier",
    "liquipediatier",
    "place",
    "result",
    "prize",
    "prizepool",
    "prizepoolusd",
    "usdprize",
    "winner",
    "runnerup",
    "opponent",
    "opponent1",
    "opponent2",
    "team1",
    "team2",
    "score",
    "finalscore",
    "score1",
    "score2",
    "win_m",
    "lose_m",
    "maps",
    "mapswon",
    "title",
    "value",
    "city",
    "country",
    "venue",
    "numberofteams",
    "format",
    "mvp",
}

# шаблоны, у которых первый позиционный аргумент — имя команды/игрока
_POSITIONAL_TEMPLATES = {"team", "teamopponent", "person", "player", "stand", "prize pool slot"}

_REF = re.compile(r"<ref[^>]*/>|<ref[^>]*>.*?</ref>", re.DOTALL | re.IGNORECASE)
_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_TEMPLATE = re.compile(r"\{\{[^{}]*\}\}", re.DOTALL)
_TEMPLATE_NAME = re.compile(r"\A\{\{\s*([A-Za-z][A-Za-z /]*)\s*(\||\}\})")
_PARAM = re.compile(r"\|\s*([A-Za-z0-9_]+)\s*=\s*([^{}|<>]*)")
_LINK = re.compile(r"\[\[(?:[^|\]]*\|)?([^\]|#]+)\]\]")
_EXT_LINK = re.compile(r"\[https?://\S+\s+([^\]]+)\]")
_HEADING = re.compile(r"^\s*(={2,6})\s*(.+?)\s*\1\s*$")
_TAGS = re.compile(r"</?[a-zA-Z][^>]*>")

_FACT_LINE = re.compile(r"[^|{}<>=]+: .+")
_BARE_NAME = re.compile(r"[A-Za-z0-9._'& -]+")


def clean_wikitext(raw: str) -> str:
    """Вики-текст Liquipedia → читаемый текст с фактами инфобоксов."""
    text = _COMMENT.sub(" ", raw)
    text = _REF.sub(" ", text)
    text = _strip_templates(text)
    text = _tables_to_lines(text)
    text = _resolve_links(text)
    text = _TAGS.sub(" ", text)
    text = text.replace("'''", "").replace("''", "")
    lines = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line in ("|}", "{|"):
            continue
        m = _HEADING.match(line)
        if m:
            lines.append(f"\n{m.group(2).strip()}:")
            continue
        line = re.sub(r"^[*\-]+\s*", "- ", line)
        if line.startswith("|") or line.startswith("!"):
            continue
        lines.append(line)
    cleaned = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def _resolve_links(text: str) -> str:
    text = _EXT_LINK.sub(r"\1", text)
    text = _LINK.sub(r"\1", text)
    return text


def _strip_templates(text: str) -> str:
    """Убирает шаблоны, сохраняя факты: именованные параметры, имена Team-шаблонов и факты вложенных шаблонов."""
    while True:
        def _replace(m: re.Match) -> str:
            inner = m.group(0)
            facts: list[str] = []
            name_m = _TEMPLATE_NAME.match(inner)
            if name_m and name_m.group(1).strip().lower() in _POSITIONAL_TEMPLATES:
                for segment in inner.split("|")[1:]:
                    segment = re.sub(r"\}\}+\s*$", "", segment).strip()
                    if not segment or "=" in segment:
                        continue
                    if re.fullmatch(r"[^{}<>]+", segment):
                        facts.append(segment)
                        break
            for key, value in _PARAM.findall(inner):
                if key.lower() in _KEEP_PARAMS and value.strip():
                    facts.append(f"{key.lower()}: {value.strip()}")
            # факты, извлечённые из вложенных шаблонов на предыдущих проходах
            for line in inner.splitlines()[1:]:
                line = line.strip()
                if not line or line.startswith("|"):
                    continue
                if (_FACT_LINE.fullmatch(line) or _BARE_NAME.fullmatch(line)) and line not in facts:
                    facts.append(line)
            return "\n" + "\n".join(facts) + "\n"

        new = _TEMPLATE.sub(_replace, text)
        if new == text:
            return new
        text = new


def _tables_to_lines(text: str) -> str:
    """Вики-таблицы {| ... |} → строки «ячейка | ячейка» (факты не теряем)."""
    out_lines: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("{|") or stripped.startswith("|}") or stripped.startswith("|-"):
            out_lines.append("")
            continue
        if stripped.startswith("!"):
            out_lines.append(" | ".join(c.strip() for c in stripped.lstrip("!").split("!!") if c.strip()))
            continue
        if stripped.startswith("|"):
            cells = [c.strip() for c in stripped.lstrip("|").split("||")]
            out_lines.append(" | ".join(c for c in cells if c))
            continue
        out_lines.append(line)
    return "\n".join(out_lines)
