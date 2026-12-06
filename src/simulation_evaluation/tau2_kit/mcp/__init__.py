"""The MCP layer — the pieces of doing tau-bench over MCP.

mcp_real_env_server  a SERVER that exposes a domain's REAL tau2 tools over MCP
             (specs + real execution against the env DB). Deterministic, scorable.
             The simulated env is the external harness, NOT this file. See MCP.md.
mcp_client   the CLIENT plumbing: a persistent MCP session exposed synchronously,
             over two transports — McpToolClient (network → sim harness) and
             McpInProcessClient (in-memory → real env tools). Transport infra only;
             knows nothing about agents/LLMs.
mcp_agent    the AGENT / HOST (the thing under test): owns the LLM + the tool-calling
             loop, and holds one mcp_client to reach its tools. Backend-agnostic:
               backend="real" → in-process server built from the REAL env tools
                                (build_server_from_tools), scored — `run-real`
               backend="sim"  → the simulation harness at SIM_MCP_URL,
                                reward bypassed — `run-sim`
             Its simulation use is documented in ../simulation/SIMULATION.md.
"""
