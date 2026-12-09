"""
Part 11 integrations.

  mcp_server   PitchProbe tools served over MCP (stdio / streamable HTTP)
  mcp_client   load tools from external MCP servers into the agents (opt-in)
  multi_agent  LangChain "subagents as tools" pattern (lead analyst)

Submodules are imported lazily so the core service never needs the MCP SDK.
"""
