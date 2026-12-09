"""Part 11: LangChain subagents-as-tools pattern (fake models, no API keys)."""

import json
from typing import Any

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from pitchprobe.agents.registry import SPECIALISTS
from pitchprobe.agents.schemas import TeamReport
from pitchprobe.integrations.multi_agent import create_lead_analyst, make_subagent_tool


class ToolFake(FakeMessagesListChatModel):
    def bind_tools(self, tools: Any, **kwargs: Any):
        return self


class FakeSpecialist:
    def __init__(self, report):
        self.report = report
        self.questions = []

    def invoke(self, inputs, config=None):
        self.questions.append(inputs["messages"][-1]["content"])
        return {"structured_response": self.report, "messages": []}


def _team_report():
    # model_construct skips validation: only the fields the tool serialises matter here.
    return TeamReport.model_construct(startup_name="Acme", founders=[], notable_strengths=["repeat founders"])


def test_subagent_tool_returns_report_json():
    fake = FakeSpecialist(_team_report())
    t = make_subagent_tool(SPECIALISTS["team"], lambda: fake)
    assert t.name == "ask_team_analyst"
    out = json.loads(t.invoke({"question": "Who founded Acme?"}))
    assert out["startup_name"] == "Acme" and out["notable_strengths"] == ["repeat founders"]
    assert fake.questions == ["Who founded Acme?"]


def test_lead_analyst_delegates_only_what_it_needs():
    team, market = FakeSpecialist(_team_report()), FakeSpecialist(_team_report())
    model = ToolFake(responses=[
        AIMessage(content="", tool_calls=[{"name": "ask_team_analyst",
                                           "args": {"question": "Acme founders?"}, "id": "c1"}]),
        AIMessage(content="The founders are experienced (team analyst)."),
    ])
    lead = create_lead_analyst(
        model=model, get_agents={"team": lambda: team, "market": lambda: market},
        middleware=[], include_mcp=False,
    )
    out = lead.invoke({"messages": [{"role": "user", "content": "Who runs Acme?"}]})
    assert out["messages"][-1].content.startswith("The founders")
    assert team.questions == ["Acme founders?"] and market.questions == []
