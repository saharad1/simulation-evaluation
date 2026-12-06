"""
A tau2-bench agent that consumes its tools from an MCP server — the skillberry
`lang_chain_agent_mcp` pattern, lean. This is a GENERAL tau-bench agent, NOT a
simulation-only component: the MCP server it talks to is a `backend` parameter.

Roles (don't conflate them):
    - This module is the AGENT / HOST: it owns the LLM and the tool-calling loop.
    - The MCP CLIENT it holds (from `mcp_client.py`) is just a session: list_tools
      + call_tool. The loop lives here, not in the client.
    - The SERVER (`mcp_real_env_server.py`) executes tools and never sees the LLM.

How it works:
    - It's a registered tau-bench agent (HalfDuplex/LLM agent), the thing under test.
    - Its tools come from an MCP server, not the tau-bench environment.
    - It runs an INTERNAL tool-calling loop: the LLM proposes calls, the agent
      executes them over MCP, feeds results back, and repeats until the LLM
      replies with text — then returns that **content-only** message.
    - Because tool execution happens inside the agent over MCP, tau-bench's
      environment never executes tools.

Two backends (`backend` arg / SIM_MCP_BACKEND; see runner.run_real):
    backend="real"  → builds an IN-PROCESS MCP server from the REAL env tools
                      (mcp_real_env_server.build_server_from_tools) and connects to it with
                      McpInProcessClient. Results are real, so the run is SCORABLE —
                      reward replays the agent's recorded tool calls. Drive it with
                      `run-real`.
    backend="sim"   → connects (McpToolClient) to the simulation harness at
                      SIM_MCP_URL (LLM-FAKED tools backed by its seeded db.json).
                      Reward is bypassed. Drive it with `run-sim`.
                      See ../simulation/SIMULATION.md.

Config (env vars), read by the factory:
    SIM_MCP_BACKEND    "sim" (default) or "real"
    SIM_MCP_URL        full MCP endpoint of the harness (sim backend), e.g.
                       http://localhost:8000/sse
    SIM_MCP_TRANSPORT  "sse" (default) or "streamable_http"
    SIM_MCP_MAX_STEPS  max internal tool iterations per turn (default 20, like skillberry)

Run it:
    python -m simulation_evaluation.tau2_kit run-real --domain airline
    SIM_MCP_URL=http://localhost:8000/sse \
        python -m simulation_evaluation.tau2_kit run-sim --domain airline --num-tasks 1
"""

from __future__ import annotations

import os
from typing import Any, Callable, Optional

from loguru import logger

from tau2.agent.llm_agent import LLMAgent, LLMAgentState
from tau2.data_model.message import (
    AssistantMessage,
    MultiToolMessage,
    ToolMessage,
)
from tau2.utils.llm_utils import generate as tau2_generate

from simulation_evaluation.tau2_kit.mcp.mcp_client import (
    McpInProcessClient,
    McpToolClient,
    _McpToolShim,
)

DEFAULT_MAX_STEPS = 20  # matches skillberry's react recursion_limit


# --------------------------------------------------------------------------
# Per-episode trajectory registry (for scored runs — see runner.run_real)
# --------------------------------------------------------------------------
# tau-bench reward REPLAYS the agent's tool calls from the transcript. Since this
# agent executes tools internally and returns content-only, those calls aren't in
# the orchestrator's transcript. We record the agent's full message trajectory
# (incl. tool calls) keyed by task id, so a scored run can surface it for the
# evaluator to replay (skillberry's trajectory() purpose).
_TRAJECTORY: dict[str, list] = {}

#: Per-task MCP discovery info: what `list_tools` returned + how the agent connected.
#: Lets a scored run record the otherwise-invisible discovery step (see pipeline.json).
_DISCOVERY: dict[str, dict] = {}


def get_trajectory(task_id: str) -> list:
    """Return the recorded message trajectory for a task id (incl. tool calls)."""
    return _TRAJECTORY.get(task_id, [])


def clear_trajectory(task_id: str) -> None:
    _TRAJECTORY.pop(task_id, None)


def get_discovery(task_id: str) -> dict:
    """Return the recorded MCP discovery (backend/transport/tools) for a task id."""
    return _DISCOVERY.get(task_id, {})


def clear_discovery(task_id: str) -> None:
    _DISCOVERY.pop(task_id, None)


# --------------------------------------------------------------------------
# The agent
# --------------------------------------------------------------------------
class MCPClientAgent(LLMAgent):
    """tau-bench agent whose tools live on an MCP server (the sim harness).

    Reuses LLMAgent's state + system prompt (from `domain_policy`, like
    skillberry). The env `tools` are ignored; tools come from MCP. Each turn runs
    an internal LLM↔MCP tool loop and returns a content-only AssistantMessage so
    the orchestrator never executes tools in the env.
    """

    def __init__(
        self,
        tools,
        domain_policy: str,
        llm: str,
        llm_args: Optional[dict] = None,
        *,
        backend: str = "sim",
        mcp_url: Optional[str] = None,
        mcp_transport: str = "sse",
        max_steps: int = DEFAULT_MAX_STEPS,
        task: Any = None,
        # injectable for testing (no live harness / LLM):
        tool_client: Optional[Any] = None,
        generate_fn: Optional[Callable] = None,
    ):
        super().__init__(tools=tools, domain_policy=domain_policy, llm=llm, llm_args=llm_args)
        self._backend = backend
        self._mcp_url = mcp_url
        self._mcp_transport = mcp_transport
        self._max_steps = max_steps
        self._task_id = getattr(task, "id", None)
        self._generate = generate_fn or tau2_generate
        self._client = tool_client
        self._mcp_tools: Optional[list[_McpToolShim]] = None

    def _get_client(self):
        if self._client is None:
            if self._backend == "real":
                # REAL results in-process from the env-bound tools (no harness/network).
                from simulation_evaluation.tau2_kit.mcp.mcp_real_env_server import build_server_from_tools

                server = build_server_from_tools(self.tools, name="taubench-real")
                self._client = McpInProcessClient(server)
            else:
                if not self._mcp_url:
                    raise ValueError("SIM_MCP_URL is not set; cannot reach the simulation server.")
                # Rides along as X-Task-Id so the harness can group this task's traces in
                # its trace UI (a task spans several tools/call requests, which the harness
                # cannot otherwise associate).
                #
                # The id must be unique per RUN of a task, not per task: `num_trials: N`
                # re-runs each task N times (at seed+trial), and a bare task id would
                # collapse all N repeats into one group — exactly the runs you want to
                # compare against each other. SIM_TRIAL is set by the runner loop around
                # run_single_task, which is tau2's function and takes no trial argument.
                trial = os.environ.get("SIM_TRIAL", "")
                task_key = f"{self._task_id}#t{trial}" if trial else self._task_id
                self._client = McpToolClient(
                    self._mcp_url,
                    self._mcp_transport,
                    task_id=task_key,
                    # The eval run's own id (same string as its output folder), so the
                    # harness can attribute traces to this run — its processes outlive any
                    # single run and serve many, so it cannot derive this itself.
                    run_id=os.environ.get("SIM_RUN_ID") or None,
                )
        return self._client

    def _get_tools(self) -> list[_McpToolShim]:
        if self._mcp_tools is None:
            tools = self._get_client().list_tools()
            self._mcp_tools = tools
            src = self._mcp_url if self._backend != "real" else "in-process env tools"
            logger.info(f"[mcp_agent] backend={self._backend}: loaded {len(tools)} tools from {src}")
            # Record the discovery step so a scored run can show it (pipeline.json).
            if self._task_id is not None:
                _DISCOVERY[self._task_id] = {
                    "backend": self._backend,
                    "transport": ("in-process (in-memory MCP)" if self._backend == "real"
                                  else f"network ({self._mcp_transport})"),
                    "source": src,
                    "tools": [t.name for t in tools],
                }
        return self._mcp_tools

    def _generate_next_message(self, message, state: LLMAgentState) -> AssistantMessage:
        # Append the incoming user/tool message(s), mirroring LLMAgent.
        if isinstance(message, MultiToolMessage):
            state.messages.extend(message.tool_messages)
        else:
            state.messages.append(message)

        tools = self._get_tools()
        client = self._get_client()

        # Internal tool-calling loop: propose → execute over MCP → feed back.
        for _ in range(self._max_steps):
            messages = state.system_messages + state.messages
            assistant = self._generate(
                model=self.llm,
                messages=messages,
                tools=tools,
                call_name="mcp_agent",
                **self.llm_args,
            )
            if not assistant.tool_calls:
                # Final textual reply — return it (the base wrapper appends it).
                return assistant

            # Record the tool-call turn and execute each call over MCP.
            state.messages.append(assistant)
            for tc in assistant.tool_calls:
                try:
                    result = client.call_tool(tc.name, tc.arguments)
                    err = False
                except Exception as exc:  # noqa: BLE001 — surface to the model
                    result = f"ERROR calling '{tc.name}': {type(exc).__name__}: {exc}"
                    err = True
                state.messages.append(
                    ToolMessage(
                        id=tc.id, role="tool", content=result, requestor="assistant", error=err
                    )
                )

        logger.warning("[mcp_agent] hit max_steps without a final reply")
        return AssistantMessage(
            role="assistant",
            content="I'm sorry, I couldn't complete that within the step limit. Could you clarify?",
        )

    def generate_next_message(self, message, state):
        """Same as LLMAgent, but record the full trajectory (incl. internal tool
        calls) so a scored run can surface it for the evaluator to replay."""
        assistant, state = super().generate_next_message(message, state)
        if self._task_id is not None:
            _TRAJECTORY[self._task_id] = list(state.messages)
        return assistant, state


# --------------------------------------------------------------------------
# Factory + registration
# --------------------------------------------------------------------------
def create_mcp_client_agent(tools, domain_policy: str, llm: str = None, llm_args: dict = None, **kwargs):
    """Factory used by tau-bench's registry: (tools, domain_policy, **kwargs).

    Backend via SIM_MCP_BACKEND ("sim" default → harness at SIM_MCP_URL; "real" →
    in-process server from the env-bound tools). `task` is passed by build_agent.
    """
    return MCPClientAgent(
        tools=tools,
        domain_policy=domain_policy,
        llm=llm,
        llm_args=llm_args,
        backend=os.environ.get("SIM_MCP_BACKEND", "sim"),
        mcp_url=os.environ.get("SIM_MCP_URL"),
        mcp_transport=os.environ.get("SIM_MCP_TRANSPORT", "sse"),
        max_steps=int(os.environ.get("SIM_MCP_MAX_STEPS", DEFAULT_MAX_STEPS)),
        task=kwargs.get("task"),
    )


def register(name: str = "mcp_client_agent") -> str:
    """Register the agent factory with tau-bench's registry (idempotent).

    The registered name stays ``mcp_client_agent`` (the agent's identity in saved
    runs/configs) even though the module is now ``mcp_agent`` — don't change it
    without migrating existing run artifacts.
    """
    from tau2.registry import registry

    if name not in registry.get_agents():
        registry.register_agent_factory(create_mcp_client_agent, name)
        logger.info(f"[mcp_agent] registered tau-bench agent '{name}'")
    return name
