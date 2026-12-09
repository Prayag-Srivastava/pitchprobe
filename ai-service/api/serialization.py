"""Turn LangGraph state (Pydantic reports, messages, ...) into JSON-safe data."""

from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel


def to_jsonable(value: Any, _depth: int = 0) -> Any:
    if _depth > 25:
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {str(k): to_jsonable(v, _depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_jsonable(v, _depth + 1) for v in value]
    # LangChain messages
    if hasattr(value, "content") and hasattr(value, "type"):
        return {"type": value.type, "content": to_jsonable(value.content, _depth + 1)}
    # LangGraph Send / Interrupt / other objects
    if hasattr(value, "value") and type(value).__name__ == "Interrupt":
        return to_jsonable(value.value, _depth + 1)
    return str(value)
