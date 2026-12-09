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
