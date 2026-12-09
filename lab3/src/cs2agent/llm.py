"""Провайдеры LLM (ADR-0001): DeepSeek через OpenAI-совместимый endpoint.

Имя модели живёт в одном месте — ``Settings.model_name`` (config.py).
Без ключа DeepSeek ``make_model`` отдаёт ``demo_model``: детерминированный
ScriptedModel с полным ReAct-циклом, чтобы CLI и TUI работали без сети
и без оплаты API. Реальные вызовы — только для демо-артефактов.
"""
from __future__ import annotations

from agents import Model
from agents.testing import ScriptedModel, assistant_message, function_call

DEEPSEEK_BASE_URL = "https://api.deepseek.com"


def deepseek_model(api_key: str, model_name: str) -> Model:
    """Модель DeepSeek (``deepseek-flash``) через chat-completions endpoint."""
    from openai import AsyncOpenAI

    from agents import OpenAIChatCompletionsModel

    client = AsyncOpenAI(base_url=DEEPSEEK_BASE_URL, api_key=api_key)
    return OpenAIChatCompletionsModel(model=model_name, openai_client=client)


_DEMO_CITATION = (
    "ESL One Cologne 2014 — третий мейджор CS:GO. NiP взяли верх над fnatic "
    "со счётом 2:1 и впервые выиграли мейджор. "
    "Источник: https://liquipedia.net/counterstrike/ESL/One/2014/Cologne"
)


def demo_model() -> ScriptedModel:
    """Фейковый LLM для запуска без ключа: один ReAct-цикл + цитата."""
    return ScriptedModel(
        [
            [
                function_call(
                    name="rag_search",
                    arguments={"query": "ESL One Cologne 2014 winner", "k": 4},
                    call_id="demo-1",
                )
            ],
            [assistant_message(_DEMO_CITATION)],
        ]
    )


def make_model(settings) -> Model:
    """Настройки → модель: DeepSeek при ключе, демо-ScriptedModel без ключа."""
    if settings.deepseek_api_key:
        return deepseek_model(settings.deepseek_api_key, settings.model_name)
    return demo_model()
