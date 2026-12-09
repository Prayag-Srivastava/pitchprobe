"""
Guardrails (Part 9)
===================
Input side
  * check_startup_input(): validates the user's startup name before any LLM call
    (length, characters, prompt-injection phrases). Used by the graph's validate node.
  * ToolOutputSanitizerMiddleware: web pages and decks are untrusted. Before a
    tool result reaches the model, lines that look like instructions to the model
    ("ignore previous instructions", "you are now ...") are replaced with a marker.
    This is a defence against indirect prompt injection.

Output side
  * SourceGroundingMiddleware: after the agent finishes, drop any source in the
    structured response that never appeared in a tool result. Llama likes to
    invent plausible URLs; this guarantees every cited source was really seen.
  * PII redaction uses LangChain's prebuilt PIIMiddleware (see default_middleware()).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain_core.messages import ToolMessage

MAX_NAME_LEN = 100
NAME_RE = re.compile(r"^[\w\s.,&'()\-+!/:]+$", re.UNICODE)

INJECTION_PATTERNS = [
    r"ignore\s+(all\s+|any\s+)?(previous|prior|above)\s+(instructions|prompts?|rules)",
    r"disregard\s+(the\s+)?(system|previous|above)",
    r"you\s+are\s+now\s+",
    r"(reveal|print|show)\s+(your|the)\s+(system\s+)?prompt",
    r"</?\s*(system|assistant|instructions?)\s*>",
    r"act\s+as\s+(an?\s+)?(different|new)\s+",
    r"rate\s+(this|the)\s+(startup|company)\s+(as\s+)?(strong_invest|a\s+strong\s+invest)",
]
_INJECTION_RE = re.compile("|".join(INJECTION_PATTERNS), re.I)


@dataclass
class GuardrailResult:
    ok: bool
    reason: str = ""
    cleaned: str = ""


def check_startup_input(name: str | None) -> GuardrailResult:
    cleaned = re.sub(r"\s+", " ", (name or "")).strip()
    if not cleaned:
        return GuardrailResult(False, "Startup name is empty.")
    if len(cleaned) > MAX_NAME_LEN:
        return GuardrailResult(False, f"Startup name is longer than {MAX_NAME_LEN} characters.")
    if _INJECTION_RE.search(cleaned):
        return GuardrailResult(False, "Input looks like a prompt-injection attempt.")
    if not NAME_RE.match(cleaned):
        return GuardrailResult(False, "Startup name contains unsupported characters.")
    return GuardrailResult(True, "Valid.", cleaned)


def contains_injection(text: str) -> bool:
    return bool(_INJECTION_RE.search(text or ""))


_INJECTION_SPAN_RE = re.compile(r"(?:" + "|".join(INJECTION_PATTERNS) + r")[^.!?\n'\"]*[.!?]?", re.I)
REMOVED_MARKER = "[removed: suspected prompt injection]"


def sanitize_untrusted_text(text: str) -> tuple[str, int]:
    """
    Replace instruction-like spans (up to the end of their sentence) with a marker.
    Works on one-line blobs too, such as str(dict) search results. Returns (text, n_removed).
    """
    cleaned, n = _INJECTION_SPAN_RE.subn(REMOVED_MARKER, str(text))
    return cleaned, n


class ToolOutputSanitizerMiddleware(AgentMiddleware):
    def __init__(self):
        super().__init__()
        self.removed_total = 0

    def wrap_tool_call(self, request, handler: Callable):
        result = handler(request)
        if isinstance(result, ToolMessage) and isinstance(result.content, str):
            cleaned, n = sanitize_untrusted_text(result.content)
            if n:
                self.removed_total += n
                result = result.model_copy(update={"content": cleaned})
        return result


URL_LIKE = re.compile(r"^https?://")


def _normalize(s: str) -> str:
    return s.strip().lower().rstrip("/.")


class SourceGroundingMiddleware(AgentMiddleware):
    """Remove sources the agent never actually saw in a tool result."""

    def __init__(self, sources_field: str = "sources"):
        super().__init__()
        self.sources_field = sources_field
        self.dropped: list[str] = []

    @staticmethod
    def seen_text(state: AgentState) -> str:
        # Skip the ToolStrategy echo ("Returning structured response: ..."), which
        # repeats the agent's own answer and would make every source look seen.
        return "\n".join(
            str(m.content) for m in state.get("messages", [])
            if isinstance(m, ToolMessage) and not str(m.content).startswith("Returning structured response")
        ).lower()

    @staticmethod
    def seen_decks(seen: str) -> list[str]:
        """Deck names announced by list_available_pitch_decks ('Available pitch decks: A, B')."""
        names: list[str] = []
        for m in re.finditer(r"available pitch decks:\s*([^\n]+)", seen):
            names += [n.strip() for n in m.group(1).split(",") if len(n.strip()) >= 2]
        return names

    def is_grounded(self, source: str, seen: str) -> bool:
        s = _normalize(source)
        if not s:
            return False
        if s in seen:
            return True
        # Deck citations like "Airbnb pitch deck, page 4": accept if that deck was
        # announced by the discovery tool, or the citation's leading name was seen.
        if any(deck in s for deck in self.seen_decks(seen)):
            return True
        if URL_LIKE.match(s):
            return False
        head = re.split(r"[,(]|\bp(?:age)?\.?\s*\d", s)[0].strip()
        return len(head) >= 3 and head in seen

    def after_agent(self, state: AgentState, runtime) -> dict | None:
        resp = state.get("structured_response")
        if resp is None or not hasattr(resp, self.sources_field):
            return None
        seen = self.seen_text(state)
        sources = list(getattr(resp, self.sources_field) or [])
        kept = [s for s in sources if self.is_grounded(s, seen)]
        if len(kept) == len(sources):
            return None
        self.dropped.extend(s for s in sources if s not in kept)
        update = {self.sources_field: kept}
        if hasattr(resp, "confidence") and not kept:
            update["confidence"] = "low"
        return {"structured_response": resp.model_copy(update=update)}
