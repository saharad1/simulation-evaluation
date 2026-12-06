"""
Inspect a tau2 domain WITHOUT making any LLM calls.

Shows the four things that define a domain — its policy, its agent/user tools,
its database, and its tasks — so you can understand what the agent is being
asked to do and what it has to work with before spending tokens on a run.

This is domain *introspection*, not benchmarking: no run, no scoring, no LLM.
It is its own concern (a human-readable view of a domain), so it lives as a
top-level module rather than inside ``benchmark/`` (run + score + report).

    python -m simulation_evaluation.tau2_kit inspect --domain retail
    python -m simulation_evaluation.tau2_kit inspect --domain retail --num-tasks 2

Programmatic:
    from simulation_evaluation.tau2_kit import inspect_domain as ti
    ti.inspect_domain("retail", num_tasks=2)
"""

from __future__ import annotations

import json
from pathlib import Path

# tau2 data dir lives next to the package source. This file is at
# src/simulation_evaluation/tau2_kit/inspect_domain.py, so parents[3] == project root.
_TAU2_DATA = (
    Path(__file__).resolve().parents[3]
    / "external" / "tau2-bench" / "data" / "tau2" / "domains"
)


def _rule(title: str) -> None:
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def show_policy(domain: str, *, max_chars: int = 800) -> None:
    """Print the domain policy the agent must follow."""
    from tau2.runner import build_environment

    env = build_environment(domain)
    policy = env.get_policy()
    _rule(f"POLICY  ({domain}) — {len(policy)} chars")
    print(policy[:max_chars] + ("\n... [truncated]" if len(policy) > max_chars else ""))


def show_tools(domain: str) -> None:
    """Print the agent tools (and user tools, if dual-control)."""
    from tau2.runner import build_environment

    env = build_environment(domain)
    tools = env.get_tools()
    _rule(f"AGENT TOOLS  ({domain}) — {len(tools)}")
    for t in tools:
        desc = (getattr(t, "description", "") or "").strip().split("\n")[0]
        print(f"  - {t.name:<35} {desc[:70]}")
    try:
        user_tools = env.get_user_tools()
        _rule(f"USER TOOLS  ({domain}) — {len(user_tools)}")
        for t in user_tools:
            print(f"  - {t.name}")
    except ValueError:
        print("\nUser tools: none (single-control domain)")


def show_db(domain: str) -> None:
    """Summarize the raw domain database (top-level collections + shapes)."""
    db_path = _TAU2_DATA / domain / "db.json"
    _rule(f"DATABASE  ({domain})")
    if not db_path.exists():
        print(f"  (no db.json at {db_path})")
        return
    with open(db_path) as f:
        db = json.load(f)
    print(f"  file: {db_path}")
    for key, value in db.items():
        if isinstance(value, list):
            sample = list(value[0].keys()) if value and isinstance(value[0], dict) else "—"
            print(f"  {key}: {len(value)} items   sample keys: {sample}")
        elif isinstance(value, dict):
            print(f"  {key}: dict ({len(value)} keys)")
        else:
            print(f"  {key}: {type(value).__name__} = {str(value)[:60]}")


def show_tasks(domain: str, *, num_tasks: int = 3) -> None:
    """Print a few tasks: the user goal and the evaluation criteria."""
    from tau2.runner import get_tasks

    tasks = get_tasks(task_set_name=domain, num_tasks=num_tasks)
    _rule(f"TASKS  ({domain}) — showing {len(tasks)}")
    for task in tasks:
        print(f"\n--- task {task.id} ---")
        if task.description:
            purpose = getattr(task.description, "purpose", None) or task.description
            print(f"  description: {str(purpose)[:200]}")
        scn = task.user_scenario
        instr = getattr(scn, "instructions", scn)
        print(f"  user scenario: {str(instr)[:300]}")
        ec = task.evaluation_criteria
        if ec is not None:
            actions = getattr(ec, "actions", None)
            n_actions = len(actions) if actions else 0
            print(f"  eval: {n_actions} required action(s); {str(ec)[:160]}")


def inspect_domain(domain: str = "retail", *, num_tasks: int = 3) -> None:
    """Run all inspectors for a domain (no LLM calls)."""
    show_policy(domain)
    show_tools(domain)
    show_db(domain)
    show_tasks(domain, num_tasks=num_tasks)
