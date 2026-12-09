"""
PitchProbe agent service package.

Importing this package (or any submodule) never builds an LLM, an agent, a
vector store or a graph. Everything expensive is created lazily by a factory
the first time it is needed:

    from pitchprobe.graph import build_graph
    graph = build_graph()                # agents are created on first run

Layout:
    config.py        settings read from env / .env
    llm.py           get_chat_model(): cached chat model factory
    tools/           stream events, deck retrieval (RAG), deck + web tools
    agents/          report schemas + market / risk / team specialist agents
    agents/          + review agents: fact_check, critic, debate, editor
    middleware/      Part 9: guardrails, cost tracking, model selection, rate limit
    observability/   Part 10: LangSmith run config
    graph/           state, nodes, review loop, approval gate (HITL), synthesizer, builder
"""

__version__ = "0.9.0"
