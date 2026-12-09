"""
Entry point for LangGraph Studio / `langgraph dev` (Part 10).

    pip install -U "langgraph-cli[inmem]"
    cd ai-service && langgraph dev

Studio opens with the full six-agent graph. The approval gate shows up as an
interrupt you can answer in the Studio UI. The same server also works with the
prebuilt Agent Chat UI (https://github.com/langchain-ai/agent-chat-ui).
"""

from pitchprobe.graph.builder import build_graph

graph = build_graph(platform=True)


def lead_analyst():
    """
    Part 11: the LangChain "subagents as tools" lead analyst, as a second graph.
    A factory so the model is only created when Studio / Agent Chat UI opens it.
    It is a plain message-in/message-out agent, so it suits Agent Chat UI well.
    """
    from pitchprobe.integrations.multi_agent import create_lead_analyst

    return create_lead_analyst()
