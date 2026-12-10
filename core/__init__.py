"""Общее ИИ-ядро монорепо ai-trio: LLM-клиент, память, адаптация, персона."""

from .llm import LLMClient, LLMResponse, LLMSettings
from .memory import MemoryRecord, MemoryStream
from .adaptation import AdaptationStore
from .persona import EmotionalState, PersonaCard
from .bandit import LinUCB

__all__ = [
    "LLMClient",
    "LLMResponse",
    "LLMSettings",
    "MemoryRecord",
    "MemoryStream",
    "AdaptationStore",
    "EmotionalState",
    "PersonaCard",
    "LinUCB",
]
