"""
MCP client plumbing — synchronous access to an MCP server, two transports.

This is transport infrastructure, not agent logic: it knows nothing about
tau-bench, LLMs, or scoring. Anything that wants to call tools on an MCP server
from synchronous code can use it. The agent that drives an LLM with these tools
lives in ``mcp_agent.py``.

Why a blocking portal?
    The MCP SDK is async (built on anyio); tau-bench is synchronous. We need ONE
    ``ClientSession`` kept open for the client's lifetime and reused across calls:
    a server may key state per session (e.g. the sim harness's seeded DB), so
    reconnecting per call would lose multi-call coherence — a booking made in one
    call wouldn't be visible to the next.

    anyio's ``BlockingPortal`` provides exactly this: it runs an event loop on a
    background thread and lets synchronous code submit coroutines to it. We open
    the session's ``async with`` once via ``wrap_async_context_manager`` (which
    holds it open on the portal loop) and route each ``list_tools`` / ``call_tool``
    through ``portal.call``. No hand-rolled thread/loop/Event lifecycle — that's
    the portal's job, not ours.

Two transports, one sync API (``list_tools`` / ``call_tool`` / ``close``):
    McpToolClient        network session (sse / streamable-http) to a remote MCP
                         server — the simulation harness (``sim`` backend).
    McpInProcessClient   in-memory session to a low-level Server built from real
                         tau2 env tools — real results, no network (``real`` backend).

Both share all their machinery via ``_SyncMcpSession`` and differ only in how they
open the session (``_open``).
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, Optional

from anyio.from_thread import start_blocking_portal


# --------------------------------------------------------------------------
# MCP tool shim: gives tau2's generate() the `.openai_schema` it expects
# --------------------------------------------------------------------------
class _McpToolShim:
    """Wraps an MCP tool spec so tau2's `generate()` can advertise it.

    `generate()` does `[t.openai_schema for t in tools]`, so we only need a
    `.name` and an `.openai_schema` property — no full tau2 Tool object. The
    clients return these from `list_tools()`; the agent passes them to the LLM.

    Also carries the raw ``input_schema`` / ``output_schema`` (the latter is
    MCP-optional, ``None`` when the server doesn't advertise it). The agent ignores
    them — they're for consumers that need the full tool spec, e.g. the generic
    MCP→OpenAPI exporter, which always has the input and uses the output when given.
    """

    def __init__(
        self,
        name: str,
        description: str,
        input_schema: dict[str, Any],
        output_schema: Optional[dict[str, Any]] = None,
    ):
        self.name = name
        self.description = description
        self.input_schema = input_schema
        self.output_schema = output_schema
        self._description = description  # kept for back-compat with existing reads

    @property
    def openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self._description or self.name,
                "parameters": self.input_schema or {"type": "object", "properties": {}},
            },
        }


# --------------------------------------------------------------------------
# Shared base: one persistent MCP session, exposed synchronously via a portal
# --------------------------------------------------------------------------
class _SyncMcpSession:
    """Hold ONE persistent MCP ``ClientSession`` on an anyio ``BlockingPortal`` and
    expose it through blocking ``list_tools`` / ``call_tool`` calls.

    Subclasses implement only ``_open()`` — an async context manager that yields an
    initialized ``ClientSession`` over a particular transport. Everything else (the
    portal lifecycle, coroutine submission, the sync API) is shared.
    """

    #: Label used in the connect error; subclasses override.
    _label = "MCP"

    def __init__(self) -> None:
        self._portal_cm: Any = None
        self._portal: Any = None
        self._session_cm: Any = None
        self._session: Any = None

    # --- transport hook ---
    def _open(self):
        """Return an async CM yielding an initialized ``ClientSession``.

        Subclasses override with an ``@asynccontextmanager``-decorated coroutine,
        one per transport.
        """
        raise NotImplementedError

    # --- lifecycle ---
    def _ensure(self) -> None:
        """Start the portal and open the session once; idempotent."""
        if self._portal is not None:
            return
        try:
            self._portal_cm = start_blocking_portal()
            self._portal = self._portal_cm.__enter__()
            # wrap_async_context_manager -> a sync CM that enters our async CM on the
            # portal loop and hands back the session, holding it open until close().
            self._session_cm = self._portal.wrap_async_context_manager(self._open())
            self._session = self._session_cm.__enter__()
        except BaseException as exc:
            self.close()
            raise RuntimeError(f"{self._label} connect failed: {exc}") from exc

    # --- sync API ---
    def list_tools(self) -> list[_McpToolShim]:
        self._ensure()
        resp = self._portal.call(self._session.list_tools)
        return [
            _McpToolShim(
                t.name,
                t.description or "",
                t.inputSchema or {},
                getattr(t, "outputSchema", None),  # MCP-optional; None when absent
            )
            for t in resp.tools
        ]

    def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        self._ensure()
        result = self._portal.call(self._session.call_tool, name, arguments or {})
        parts = []
        for block in result.content:
            text = getattr(block, "text", None)
            parts.append(text if text is not None else str(block))
        return "\n".join(parts) if parts else ""

    def close(self) -> None:
        """Close the session then stop the portal. Safe to call more than once."""
        if self._session_cm is not None:
            try:
                self._session_cm.__exit__(None, None, None)
            except Exception:  # noqa: BLE001 — best-effort teardown
                pass
            self._session_cm = None
        if self._portal_cm is not None:
            try:
                self._portal_cm.__exit__(None, None, None)
            except Exception:  # noqa: BLE001 — best-effort teardown
                pass
            self._portal_cm = None
        self._portal = None
        self._session = None


# --------------------------------------------------------------------------
# Network client: a persistent session to a remote MCP server (sim harness)
# --------------------------------------------------------------------------
class McpToolClient(_SyncMcpSession):
    """Persistent NETWORK MCP session (sse / streamable-http) to a remote server.

    Used for the ``sim`` backend — the simulation harness at ``SIM_MCP_URL``,
    whose tools are LLM-faked and keyed to a seeded db.json per session.
    """

    _label = "MCP"

    def __init__(
        self,
        url: str,
        transport: str = "sse",
        task_id: str | None = None,
        run_id: str | None = None,
    ):
        super().__init__()
        self.url = url
        self.transport = transport
        # Sent as X-Task-Id / X-Run-Id on every request so the harness can attribute its
        # traces to this task and this eval run. The harness sees isolated tools/call
        # requests and cannot otherwise tell where one task ends and the next begins, nor
        # which run it is serving (its processes outlive many runs). With the headers it
        # groups a task run's calls into one row in its MLflow trace UI. Observational only
        # — the harness ignores absent headers, so leaving these None changes nothing.
        self.task_id = task_id
        self.run_id = run_id

    @asynccontextmanager
    async def _open(self):
        from mcp import ClientSession

        if self.transport == "streamable_http":
            from mcp.client.streamable_http import streamablehttp_client as _client
        else:
            from mcp.client.sse import sse_client as _client

        headers = {}
        if self.task_id:
            headers["X-Task-Id"] = str(self.task_id)
        if self.run_id:
            headers["X-Run-Id"] = str(self.run_id)
        async with _client(self.url, headers=headers or None) as streams:
            read, write = streams[0], streams[1]
            async with ClientSession(read, write) as session:
                await session.initialize()
                yield session


# --------------------------------------------------------------------------
# In-process client: a session to a Server built from real tau2 tools
# --------------------------------------------------------------------------
class McpInProcessClient(_SyncMcpSession):
    """In-process MCP session to a Server built from tau2 tools (REAL results).

    Connects to an in-process low-level Server via the MCP SDK's in-memory
    transport — no network, no harness. Used for the ``real`` backend: the agent
    gets genuine tool results from the env-bound tools, so the run is scorable.
    """

    _label = "In-process MCP"

    def __init__(self, server):
        super().__init__()
        self._server = server

    @asynccontextmanager
    async def _open(self):
        from mcp.shared.memory import create_connected_server_and_client_session as connect

        async with connect(self._server) as session:
            await session.initialize()
            yield session
