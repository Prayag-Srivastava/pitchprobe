import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Never hit real APIs from unit tests.
os.environ.setdefault("GROQ_API_KEY", "test-key")
os.environ.setdefault("TAVILY_API_KEY", "test-key")
os.environ.setdefault("GOOGLE_API_KEY", "test-key")
os.environ["LANGSMITH_TRACING"] = "false"
# The Gemini fallback must never be reached by accident (GOOGLE_API_KEY above is fake);
# tests that cover it turn it on with a fake model (see test_free_tier.py).
os.environ["PITCHPROBE_FALLBACK"] = "false"
os.environ.setdefault("DATABASE_URL", "")
os.environ.setdefault("AI_SERVICE_API_KEY", "")


def pytest_addoption(parser):
    parser.addoption("--live", action="store_true", help="run tests that call real LLM/search APIs")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--live"):
        return
    skip = pytest.mark.skip(reason="needs --live and real API keys")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip)


class FakeStructured:
    """Stands in for llm.with_structured_output(Model): returns queued objects in order."""

    def __init__(self, *outputs):
        self.outputs = list(outputs)
        self.calls = []

    def invoke(self, messages, config=None):
        self.calls.append(messages)
        return self.outputs.pop(0) if len(self.outputs) > 1 else self.outputs[0]


class FakeText:
    def __init__(self, text):
        self.text = text
        self.calls = []

    def invoke(self, messages, config=None):
        from langchain_core.messages import AIMessage

        self.calls.append(messages)
        return AIMessage(content=self.text)


class FakeAgent:
    def __init__(self, structured):
        self.structured = structured
        self.calls = []

    def invoke(self, inputs, config=None):
        self.calls.append(inputs)
        return {"structured_response": self.structured, "messages": []}


@pytest.fixture
def full_review(monkeypatch):
    """Run with ECONOMY_MODE off: the full review loop (second review round, every debate)."""
    from pitchprobe import config

    monkeypatch.setattr(config, "ECONOMY_MODE", False)
