"""
tau2_kit — a toolkit around the installed ``tau2`` package (simulation_evaluation).

This is NOT tau2-bench itself; tau2 lives in ``external/tau2-bench``. tau2_kit is
a thin, well-documented set of wrappers so we can drive tau2 from our own code,
inspect its internals, and read back conversations — without re-learning tau2's
API every time. See ``README.md`` for the map.

The four moving parts of a tau2 run (see external/tau2-bench/src/tau2/):
    - Environment   holds the DB, exposes tools, computes the reward
    - Agent         the thing under test (``llm_agent``)
    - User          the customer LLM (``user_simulator``)
    - Orchestrator  the turn-by-turn loop tying them together

Layout (see README.md for the full map):
    benchmark/    drive tau2 & read results
        runner          build a config, run one task or a batch, summarize rewards
        transcript      pretty-print a saved conversation (results.json)
    inspect_domain   look at a domain's policy / tools / DB / tasks (NO LLM calls)
    mcp/          the MCP layer
        mcp_real_env_server serve a domain's REAL tools over MCP (deterministic, scorable;
                            the simulated env is the external harness, not this)
        mcp_client          MCP client plumbing (network + in-process sessions)
        mcp_agent           a tau-bench agent that consumes tools over MCP
                            (backend: real in-process | sim harness)
    simulation/   simulation harness integration
        native_openapi_export  export tau2 tools (native, input+output schemas) → OpenAPI → push to the harness (faked)
    cli               ``python -m simulation_evaluation.tau2_kit {inspect,run,show,serve,...}``

Quick start:
    python -m simulation_evaluation.tau2_kit inspect --domain retail
    python -m simulation_evaluation.tau2_kit run --domain retail --num-tasks 1
    python -m simulation_evaluation.tau2_kit show artifacts/taubench/<domain>/runs/<mode>/<name>/results.json

Requires: tau2 installed editable (``pip install -e external/tau2-bench``) and
LLM_API_BASE + LLM_API_KEY in the project .env. All LLM calls (agent,
user, judge) route through that one litellm proxy — no per-provider keys needed.
"""

from simulation_evaluation.tau2_kit.benchmark.runner import (
    DEFAULT_JUDGE_MODEL,
    DEFAULT_MODEL,
    make_config,
    run_batch,
    run_one,
    set_judge_model,
    summarize,
)

__all__ = [
    "DEFAULT_JUDGE_MODEL",
    "DEFAULT_MODEL",
    "make_config",
    "run_one",
    "run_batch",
    "set_judge_model",
    "summarize",
]
