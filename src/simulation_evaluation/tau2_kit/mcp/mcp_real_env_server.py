"""
Real-env MCP server (deterministic, scorable) — specs + execution.

Serves tau2's ACTUAL tool logic against the real env DB. The *simulated* env is
the external ``simulation-harness`` (LLM-faked responses), NOT this file;
the agent that consumes either backend is ``mcp_agent.py``. So everything here is
real and scorable by construction.

tau2-bench ships no MCP layer, but every tau2 tool is already an introspectable
object that carries its own spec and an execute path:

    env = build_environment("retail")     # the world (DB) + its tools
    for t in env.get_tools():
        t.name           # "find_user_id_by_name_zip"
        t.openai_schema  # {"function": {"name", "description", "parameters": <JSON schema>}}
        t(**kwargs)      # actually runs it against the env DB

MCP needs exactly two things, which map one-to-one onto the above:

    list_tools()            -> name + description + input/outputSchema  (the SPECS)
    call_tool(name, args)   -> run the tool, return result + structured (EXECUTION)

So this module is a thin translator: it reads tau2's tool objects and re-publishes
them in MCP's format. No Skillberry, no env-manager service, no private libs.

State model — "one env + reset":
    A single Environment is held for the server's lifetime, so state persists
    across calls within a task (a booking made in one call is visible in the next).
    A synthetic `reset_environment` tool rebuilds the env (build_environment again)
    to start a fresh episode.

Run it:
    python -m simulation_evaluation.tau2_kit serve --domain retail                    # stdio (default)
    python -m simulation_evaluation.tau2_kit serve --domain retail --transport sse    # HTTP on :8087

stdio: point any MCP client (Claude Desktop, an agent framework, etc.) at the command
and it launches the server, seeing the domain's tools immediately. sse: a standing,
network-reachable server (``http://<host>:<port>/mcp/sse``) — same shape as the sim
harness, but serving real, scorable tools.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Optional

# tau2 import is deferred into _build_env so that importing this module is cheap
# and never triggers tau2's logging/registry load until a server is actually built.

#: Name of the synthetic meta-tool that restarts the episode (fresh world DB).
RESET_TOOL_NAME = "reset_environment"

#: outputSchema for the synthetic reset tool. It returns a plain status string,
#: wrapped to match tau2's ``{"returns": <value>}`` envelope (see ``_structured``).
_RESET_OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {"returns": {"type": "string"}},
    "required": ["returns"],
}


def _build_env(domain: str):
    """Construct a fresh tau2 Environment for ``domain`` (holds its own DB state).

    Uses tau2's clean, LLM-free helper — the same path ``inspect.py`` uses — which
    avoids the skillberry-tainted import chain of ``tau2.registry``.
    """
    from tau2.runner import build_environment

    return build_environment(domain)


def _json_default(obj: Any) -> Any:
    """JSON fallback that unpacks a nested pydantic model instead of ``str()``-ing it.

    A tau2 tool may return a CONTAINER of models — ``search_direct_flight`` returns
    ``list[DirectFlight]``. Falling back to ``str`` turned each element into its repr
    (``"flight_number='HAT139' origin='ORD' …"``), i.e. one opaque string where the payload
    is really a dict of ~13 fields. That is the ground truth response fidelity compares
    against, so the repr collapsed a whole flight into a single leaf and made list-returning
    tools nearly invisible to the grade (search_direct_flight: 46 leaves instead of ~900).
    """
    return obj.model_dump(mode="json") if hasattr(obj, "model_dump") else str(obj)


def _serialize(result: Any) -> str:
    """Turn a tau2 tool's return value into text for an MCP TextContent block."""
    if result is None:
        return "null"
    if hasattr(result, "model_dump_json"):  # pydantic v2 model
        return result.model_dump_json(indent=2)
    if isinstance(result, (dict, list)):
        return json.dumps(result, default=_json_default, indent=2)
    if isinstance(result, str):
        return result
    return str(result)


def _structured(result: Any) -> dict:
    """Wrap a tool's return value as MCP structured content.

    tau2 declares each tool's return type as a ``returns`` model whose schema is
    ``{"type": "object", "properties": {"returns": <value-schema>}}`` — the value in
    an envelope. The tools return the *raw* value (str, dict, list, scalar, or pydantic
    model), so we rebuild that envelope here. This is what makes a call's structured
    output match the advertised ``outputSchema`` (see ``TauBenchTools.specs``), so the
    MCP SDK's output validation passes instead of rejecting the call.
    """
    # Round-trips through ``_json_default`` so a CONTAINER of models is unpacked too, not just a
    # bare one — same reason as ``_serialize``: a raw model inside a list is not JSON-encodable
    # and would otherwise reach the SDK unconverted.
    value = json.loads(json.dumps(result, default=_json_default))
    return {"returns": value}


class TauBenchTools:
    """Holds one tau2 Environment for a domain and bridges its tools to MCP.

    This is the transport-agnostic core: ``specs()`` answers an MCP ``list_tools``
    request and ``call(name, args)`` answers ``call_tool``. The MCP Server in
    ``build_server`` is a thin async wrapper over these two methods, which also
    makes the bridge testable without standing up a stdio session.
    """

    def __init__(self, domain: str = "retail") -> None:
        self.domain = domain
        self.reset()

    def reset(self) -> None:
        """Rebuild the environment → fresh world DB. Backs ``reset_environment``."""
        self.env = _build_env(self.domain)
        # Map name -> Tool for O(1) lookup on call. Agent tools only (single-control);
        # dual-control user tools are intentionally not exposed here.
        self.tools = {t.name: t for t in self.env.get_tools()}

    # --- MCP list_tools ----------------------------------------------------
    def specs(self) -> list[dict]:
        """Return the published tool specs: name, description, JSON inputSchema.

        Includes the synthetic ``reset_environment`` tool so an MCP client can
        start a fresh episode without reconnecting.
        """
        out: list[dict] = []
        for tool in self.tools.values():
            fn = tool.openai_schema["function"]
            spec = {
                "name": fn["name"],
                "description": fn.get("description", "") or fn["name"],
                "inputSchema": fn["parameters"],
            }
            # NOTE: do NOT advertise outputSchema here. The MCP SDK's low-level server
            # enforces it strictly: if a tool declares outputSchema, every call MUST
            # return *structured* content or the SDK rejects it with "Output validation
            # error: outputSchema defined but no structured output returned" — and our
            # handler returns plain TextContent. Since the agent only reads text
            # (mcp_client.call_tool joins block.text), the schema buys nothing on the run
            # path and breaks every call. (tau2 tools do carry a pydantic `returns`
            # model, so structured output is reconstructable later if a consumer needs it.)
            out.append(spec)
        out.append(
            {
                "name": RESET_TOOL_NAME,
                "description": (
                    f"Reset the {self.domain} environment to its initial state, "
                    "discarding all changes made by prior tool calls. Use this to "
                    "start a fresh task/episode."
                ),
                "inputSchema": {"type": "object", "properties": {}},
            }
        )
        return out

    # --- MCP call_tool -----------------------------------------------------
    def call(self, name: str, arguments: Optional[dict] = None) -> str:
        """Execute tool ``name`` with ``arguments`` and return serialized output.

        Errors (unknown tool, bad args, tool exceptions) are returned as text so
        the calling agent sees the failure instead of the session dying.
        """
        args = arguments or {}
        if name == RESET_TOOL_NAME:
            self.reset()
            return f"Environment reset for domain '{self.domain}'."
        tool = self.tools.get(name)
        if tool is None:
            return f"ERROR: unknown tool '{name}'. Available: {sorted(self.tools)}"
        try:
            return _serialize(tool(**args))
        except Exception as exc:  # surface to the agent, don't crash the server
            return f"ERROR calling '{name}': {type(exc).__name__}: {exc}"


def build_server(domain: str = "retail"):
    """Build a low-level MCP ``Server`` wired to a ``TauBenchTools`` for ``domain``.

    Returns ``(server, tools)`` so callers (and tests) can reach the bridge.
    """
    from mcp.server import Server
    import mcp.types as types

    tools = TauBenchTools(domain)
    server = Server(f"taubench-{domain}")

    @server.list_tools()
    async def handle_list_tools() -> list[types.Tool]:
        return [types.Tool(**spec) for spec in tools.specs()]

    @server.call_tool()
    async def handle_call_tool(
        name: str, arguments: Optional[dict] = None
    ) -> list[types.TextContent]:
        text = tools.call(name, arguments)
        return [types.TextContent(type="text", text=text)]

    return server, tools


def build_server_from_tools(tools: list, name: str = "taubench-real"):
    """Build a low-level MCP ``Server`` over GIVEN tau2 ``Tool`` objects.

    Unlike ``build_server`` (which builds a fresh env), this wraps tools you pass
    in — e.g. the env-bound tools the benchmark hands the agent — so the agent can
    get **real** tool results in-process (no fresh env, no harness, no network).
    No ``reset_environment`` tool here: the caller owns the env's lifecycle.
    """
    from mcp.server import Server
    import mcp.types as types

    by_name = {t.name: t for t in tools}
    server = Server(name)

    @server.list_tools()
    async def _list_tools() -> list[types.Tool]:
        out = []
        for t in tools:
            fn = t.openai_schema["function"]
            out.append(
                types.Tool(
                    name=fn["name"],
                    description=fn.get("description", "") or fn["name"],
                    inputSchema=fn["parameters"],
                    # outputSchema intentionally omitted — see the note in
                    # TauBenchTools.specs(): declaring it makes the MCP SDK require
                    # structured output on every call, which our TextContent handler
                    # does not return, breaking every tool call on the real backend.
                )
            )
        return out

    @server.call_tool()
    async def _call_tool(name: str, arguments: Optional[dict] = None) -> list:
        tool = by_name.get(name)
        if tool is None:
            return [types.TextContent(type="text", text=f"ERROR: unknown tool '{name}'")]
        try:
            return [types.TextContent(type="text", text=_serialize(tool(**(arguments or {}))))]
        except Exception as exc:  # noqa: BLE001 — surface to the agent
            return [types.TextContent(
                type="text", text=f"ERROR calling '{name}': {type(exc).__name__}: {exc}"
            )]

    return server


async def _run_stdio(server) -> None:
    """Serve the MCP protocol over stdio (the transport client-launched setups expect).

    stdio is a full MCP transport: the client spawns this process and drives it over
    the stdin/stdout pipe. Run by hand it just blocks waiting for that client — use
    the ``sse`` transport for a standing, network-reachable server instead.
    """
    from mcp.server.stdio import stdio_server

    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream, write_stream, server.create_initialization_options()
        )


def _run_sse(server, host: str, port: int) -> None:
    """Serve the MCP protocol over HTTP/SSE — a standing, network-reachable server.

    Mirrors the sim harness's transport so a client points at the real server exactly
    as it would the harness: an SSE event stream at ``/mcp/sse`` and a POST endpoint at
    ``/mcp/messages/`` for client→server messages. URL: ``http://<host>:<port>/mcp/sse``.

    State note: a single Environment is shared by the whole process (see the class
    docstring), so concurrent SSE clients share one world DB — there is no per-session
    isolation. Fine for single-client / benchmarking use; multi-client isolation would
    need a per-session env, which this does not do.
    """
    import uvicorn
    from mcp.server.sse import SseServerTransport
    from starlette.applications import Starlette
    from starlette.responses import Response
    from starlette.routing import Mount, Route

    sse = SseServerTransport("/mcp/messages/")

    async def handle_sse(request) -> Response:
        async with sse.connect_sse(
            request.scope, request.receive, request._send
        ) as (read_stream, write_stream):
            await server.run(
                read_stream, write_stream, server.create_initialization_options()
            )
        return Response()  # SSE stream already handled; satisfy Starlette's endpoint contract

    app = Starlette(
        routes=[
            Route("/mcp/sse", endpoint=handle_sse),
            Mount("/mcp/messages/", app=sse.handle_post_message),
        ]
    )
    uvicorn.run(app, host=host, port=port, log_level="info")


def serve(
    domain: str = "retail",
    transport: str = "stdio",
    host: str = "127.0.0.1",
    port: int = 8087,
) -> None:
    """Start the tau2-bench MCP server for ``domain``.

    transport:
        "stdio" — standard MCP transport for client-launched local use (default).
                  Client spawns the process and drives it over the stdin/stdout pipe.
        "sse"   — standing HTTP/SSE server on ``host:port`` (``/mcp/sse``), symmetric
                  with the sim harness; ``host``/``port`` are ignored for stdio.
    """
    server, _tools = build_server(domain)
    if transport == "stdio":
        asyncio.run(_run_stdio(server))
    elif transport == "sse":
        _run_sse(server, host, port)
    else:
        raise ValueError(
            f"Unsupported transport {transport!r}. Use 'stdio' (client-launched) "
            "or 'sse' (standing HTTP server)."
        )
