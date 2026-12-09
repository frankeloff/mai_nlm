"""Конфигурация проекта: пути и секреты (.env)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    deepseek_api_key: str | None
    data_dir: Path
    index_dir: Path
    skills_dir: Path
    mcp_command: str
    mcp_args: tuple[str, ...]
    model_name: str


def load_settings() -> Settings:
    load_dotenv(ROOT / ".env")
    venv_python = ROOT / ".venv" / "bin" / "python"
    return Settings(
        deepseek_api_key=os.environ.get("DEEPSEEK_API_KEY"),
        data_dir=ROOT / "data",
        index_dir=ROOT / "data" / "index",
        skills_dir=ROOT / "skills",
        mcp_command=str(venv_python if venv_python.exists() else "python3"),
        mcp_args=(str(ROOT / "mcp_server" / "cs2_data.py"),),
        model_name=os.environ.get("CS2HQ_MODEL", "deepseek-flash"),
    )
