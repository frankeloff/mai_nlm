"""Скиллы: Markdown-файлы с инструкциями, меняющие поведение агента.

Формат файла: frontmatter (name, description) + текст инструкций.
Подключение скилла не требует изменения кода — только файл в skills/.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_FRONTMATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    content: str


class SkillLibrary:
    """Каталог скиллов, загружаемый из каталога skills/."""

    def __init__(self, skills: dict[str, Skill]) -> None:
        self._skills = skills

    @classmethod
    def load(cls, directory: str | Path) -> "SkillLibrary":
        directory = Path(directory)
        skills: dict[str, Skill] = {}
        if directory.exists():
            for path in sorted(directory.glob("*.md")):
                skill = _parse(path)
                skills[skill.name] = skill
        return cls(skills)

    def get(self, name: str) -> Skill | None:
        return self._skills.get(name)

    @property
    def names(self) -> list[str]:
        return sorted(self._skills)

    @property
    def catalog(self) -> str:
        return "\n".join(
            f"- {s.name}: {s.description}" for s in self._skills.values()
        )


def _parse(path: Path) -> Skill:
    """Markdown-файл → скилл (frontmatter name/description + текст инструкций)."""
    raw = path.read_text(encoding="utf-8")
    name = path.stem
    description = ""
    content = raw
    m = _FRONTMATTER.match(raw)
    if m:
        content = raw[m.end():]
        for line in m.group(1).splitlines():
            kv = line.split(":", 1)
            if len(kv) == 2:
                key, value = kv[0].strip().lower(), kv[1].strip()
                if key == "name":
                    name = value
                elif key == "description":
                    description = value
    return Skill(name=name, description=description, content=content.strip())
