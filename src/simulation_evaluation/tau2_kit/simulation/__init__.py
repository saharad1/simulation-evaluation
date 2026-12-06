"""SIMULATED — simulation harness integration.

native_openapi_export  export tau2's tool SPECS (read directly from the native Python
                tool objects, so it captures both input AND output schemas; not the MCP
                route) to OpenAPI and push them TO the harness, which then LLM-FAKES the
                tool responses (schema-valid, but made up — not scorable).
mcp_openapi_export  the MCP-route counterpart: builds OpenAPI from an MCP server's
                tool list (input schemas only). This is the ONLY harness-specific piece.

The agent that consumes the faked tools lives in ../mcp/mcp_agent.py (it is a
general MCP-consuming agent, not simulation-specific). See SIMULATION.md.
"""
