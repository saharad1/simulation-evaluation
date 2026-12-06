"""
Pretty-print tau2 conversations.

Works on either a live ``SimulationRun`` (from ``runner.run_one``) or a saved
``results.json`` file (from ``runner.run_batch`` / ``tau2 run``). Renders the
turn-by-turn exchange with tool calls and tool results inlined, then the reward
breakdown — the same view we want when "feeling how it works".

    python -m simulation_evaluation.tau2_kit show artifacts/taubench/<domain>/runs/<mode>/<name>/results.json
    python -m simulation_evaluation.tau2_kit show <path> --index 2   # 3rd simulation
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

_ROLE_ICON = {"assistant": "🤖", "user": "👤", "tool": "🔧", "system": "⚙️"}


def _as_dict(obj: Any) -> dict:
    """Normalize a pydantic model or dict to a plain dict."""
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    return obj


def normalize_tool_result_json(messages: list) -> list:
    """Re-serialize JSON tool-result content to ``indent=2`` so transcripts render
    consistently in ``tau2 view`` regardless of backend.

    The real env emits ``model_dump_json(indent=2)`` (one key per line); the sim
    harness emits a single flattened line — side by side they're hard to compare.
    This is **whitespace-only**: the data is unchanged, non-JSON content (plain
    text / error strings) is left as-is, and already-pretty content round-trips
    unchanged (so it's a no-op for real runs). Mutates ``ToolMessage.content`` in
    place and returns the list.
    """
    for m in messages:
        if getattr(m, "role", None) != "tool":
            continue
        content = getattr(m, "content", None)
        if isinstance(content, str):
            try:
                parsed = json.loads(content)
            except (ValueError, TypeError):
                continue
            if isinstance(parsed, (dict, list)):
                m.content = json.dumps(parsed, indent=2, default=str)
    return messages


def merge(orchestrator: list, agent: list) -> list:
    """The transcript grading must replay: tau2's orchestrator view ∪ the MCP agent's own view.

    Neither side alone is complete. The orchestrator's ``sim.messages`` holds the customer's
    text, the customer's **tool calls and their results** (telecom: phone actions), and the
    agent's content-only replies — but never the agent's inner MCP tool loop. The agent's
    recorded trajectory holds that inner loop but never the customer's tool calls. Replaying
    only one side into a fresh env (tau2's DB/ENV grading) loses the other side's writes.

    Shared messages (customer text, agent replies) are the same objects on both sides, or deep
    copies of them, so they carry identical timestamps: an agent message whose ``(role,
    timestamp)`` already appears in the orchestrator's list is dropped. The union is stably
    sorted by timestamp (ISO strings, lexically sortable), each tool-call message must be
    immediately followed by its results in call order — what ``Environment.set_state``
    requires — and ``turn_idx`` is reassigned. Inputs are not mutated (messages are copied).

    Raises ``ValueError`` on a missing timestamp, an orphan tool result, or a tool call not
    immediately followed by its results.
    """
    def key(m):
        ts = getattr(m, "timestamp", None)
        if ts is None:
            raise ValueError(f"cannot merge a {getattr(m, 'role', '?')} message with no timestamp")
        return (m.role, ts)

    seen = {key(m) for m in orchestrator}
    union = list(orchestrator) + [m for m in agent if key(m) not in seen]
    union = sorted(union, key=lambda m: m.timestamp)  # stable: ties keep source order

    merged = []
    for i, m in enumerate(union):
        m = m.model_copy(deep=True)
        m.turn_idx = i
        merged.append(m)

    pending: list = []  # (call id, requestor) still owed a result, in call order
    for i, m in enumerate(merged):
        if m.role == "tool":
            if not pending:
                raise ValueError(f"orphan tool result id={m.id!r} at position {i}")
            cid, req = pending.pop(0)
            if m.id != cid or m.requestor != req:
                raise ValueError(f"tool result id={m.id!r} ({m.requestor}) at position {i}, "
                                 f"expected result for call id={cid!r} ({req})")
            continue
        if pending:
            raise ValueError(f"tool call id={pending[0][0]!r} not immediately followed by its "
                             f"result (position {i} is a {m.role} message)")
        for tc in getattr(m, "tool_calls", None) or []:
            pending.append((tc.id, tc.requestor))
    if pending:
        raise ValueError(f"tool call id={pending[0][0]!r} has no result")
    return merged


def _print_messages(messages: list, *, content_chars: int = 240) -> None:
    id_to_name: dict = {}  # tool_call_id -> tool name, to label results
    for m in messages:
        m = _as_dict(m)
        role = m.get("role", "?")
        icon = _ROLE_ICON.get(role, "?")
        for tc in m.get("tool_calls") or []:
            fn = tc.get("name") or tc.get("function", {}).get("name")
            args = tc.get("arguments") or tc.get("function", {}).get("arguments")
            tc_id = tc.get("id") or tc.get("tool_call_id")
            if tc_id and fn:
                id_to_name[tc_id] = fn
            print(f"  {icon} [{role}] CALL {fn}({str(args)[:140]})")
        content = m.get("content")
        if content:
            text = str(content).strip().replace("\n", " ")
            if role == "tool":
                tool = id_to_name.get(m.get("id") or m.get("tool_call_id")) or m.get("name")
                label = f"RESULT[{tool}] " if tool else "RESULT "
            else:
                label = ""
            print(f"  {icon} [{role}] {label}{text[:content_chars]}")


def _print_reward(reward_info: Any) -> None:
    ri = _as_dict(reward_info) if reward_info is not None else None
    print("\n  --- reward ---")
    if not ri:
        print("  (not evaluated)")
        return
    print(f"  reward: {ri.get('reward')}")
    if ri.get("reward_breakdown"):
        print(f"  breakdown: {ri['reward_breakdown']}")
    db_check = ri.get("db_check")
    if db_check:
        print(f"  db_match: {db_check.get('db_match')}")
    checks = ri.get("action_checks") or []
    if checks:
        ok = sum(1 for c in checks if c.get("action_match"))
        print(f"  actions: {ok}/{len(checks)} matched")
    nl = ri.get("nl_assertions") or []
    if nl:
        ok = sum(1 for c in nl if c.get("met"))
        print(f"  nl_assertions: {ok}/{len(nl)} met")


def print_simulation(sim: Any, *, task: Any = None) -> None:
    """Print one simulation (live SimulationRun or dict from results.json)."""
    sim = _as_dict(sim)
    print("=" * 70)
    print(f"SIMULATION  task_id={sim.get('task_id')}  trial={sim.get('trial')}")
    print(f"termination: {sim.get('termination_reason')}  "
          f"duration: {sim.get('duration')}")
    print("=" * 70)
    if task is not None:
        task = _as_dict(task)
        scn = task.get("user_scenario") or {}
        instr = scn.get("instructions") if isinstance(scn, dict) else scn
        print(f"USER GOAL: {str(instr)[:400]}\n")
    _print_messages(sim.get("messages") or [])
    _print_reward(sim.get("reward_info"))


def show_results_file(path: str | Path, *, index: int = 0) -> None:
    """Load a results.json and print one simulation (with its task goal)."""
    path = Path(path)
    if path.is_dir():
        path = path / "results.json"
    with open(path) as f:
        data = json.load(f)

    sims = data.get("simulations", [])
    tasks = {t["id"]: t for t in data.get("tasks", [])}
    if not sims:
        print(f"No simulations in {path}")
        return
    if index >= len(sims):
        raise IndexError(f"index {index} out of range ({len(sims)} simulations)")

    print(f"{path}: {len(sims)} simulation(s). Showing index {index}.\n")
    sim = sims[index]
    print_simulation(sim, task=tasks.get(sim.get("task_id")))

    rewards = [s["reward_info"]["reward"] for s in sims if s.get("reward_info")]
    if rewards:
        avg = sum(rewards) / len(rewards)
        n_pass = sum(1 for r in rewards if r >= 0.999)
        print(f"\n[file totals] avg_reward={avg:.3f}  pass={n_pass}/{len(rewards)}")


# ==========================================================================
# Readable companion files: trajectory.json (clean conversation) + meta.json
# (run metadata + scores). Written next to tau2's raw results.json so a run is
# understandable without parsing the full pydantic dump.
# ==========================================================================
def _info_fields(data: dict) -> dict:
    """Pull the human-relevant run metadata out of a Results dict's ``info``."""
    info = data.get("info") or {}
    ai = info.get("agent_info") or {}
    ui = info.get("user_info") or {}
    ei = info.get("environment_info") or {}
    return {
        "domain": ei.get("domain_name") or ei.get("domain"),
        "agent": ai.get("implementation"),
        "agent_model": ai.get("llm"),
        "user_model": ui.get("llm"),
        "temperature": (ai.get("llm_args") or {}).get("temperature"),
        "seed": info.get("seed"),
        "num_trials": info.get("num_trials"),
        "max_steps": info.get("max_steps"),
        "git_commit": info.get("git_commit"),
        "timestamp": data.get("timestamp"),
    }


def _task_goal(task: dict):
    """The user's scenario/goal for a task (what the user-simulator pursues)."""
    scn = task.get("user_scenario") or {}
    return scn.get("instructions") if isinstance(scn, dict) else scn


def _clean_breakdown(bd) -> dict:
    """Normalize reward-breakdown keys (enum or str) to plain strings."""
    out = {}
    for k, v in (bd or {}).items():
        out[str(getattr(k, "value", k))] = v
    return out


def _clean_messages(messages: list) -> list[dict]:
    """Distill tau2 messages to {role, content, tool_calls, tool_call_id}.

    Full content is kept (no truncation); tool-result JSON strings are parsed
    back to objects so they nest readably.
    """
    out: list[dict] = []
    id_to_name: dict = {}  # tool_call_id -> tool name, to label results
    for m in messages:
        m = _as_dict(m)
        role = m.get("role", "?")
        entry: dict = {"role": role}
        content = m.get("content")
        tcs = m.get("tool_calls") or []
        if tcs:
            calls = []
            for tc in tcs:
                fn = tc.get("function") or {}
                name = tc.get("name") or fn.get("name")
                tc_id = tc.get("id") or tc.get("tool_call_id")
                if tc_id and name:
                    id_to_name[tc_id] = name
                calls.append({"tool": name, "arguments": tc.get("arguments") or fn.get("arguments")})
            entry["tool_calls"] = calls
        if role == "tool":
            # Label which tool this result came from (matched by call id).
            tc_id = m.get("id") or m.get("tool_call_id")
            entry["tool"] = id_to_name.get(tc_id) or m.get("name")
            if isinstance(content, str):
                try:
                    content = json.loads(content)  # nest JSON results readably
                except (ValueError, TypeError):
                    pass
        if content not in (None, ""):
            entry["content"] = content
        out.append(entry)
    return out


def _reward_summary(reward_info) -> dict:
    """Compact reward view: score, breakdown, db match, action/NL tallies."""
    ri = _as_dict(reward_info) if reward_info is not None else {}
    checks = ri.get("action_checks") or []
    nl = ri.get("nl_assertions") or []
    return {
        "reward": ri.get("reward"),
        "breakdown": _clean_breakdown(ri.get("reward_breakdown")),
        "db_match": (ri.get("db_check") or {}).get("db_match") if ri.get("db_check") else None,
        "actions_matched": (f"{sum(1 for c in checks if c.get('action_match'))}/{len(checks)}"
                            if checks else None),
        "nl_assertions_met": (f"{sum(1 for c in nl if c.get('met'))}/{len(nl)}"
                              if nl else None),
    }


def _raw_messages_for(sim: dict, trajectories: Optional[dict]) -> list:
    """Messages to render for a simulation.

    Prefer a recorded agent trajectory when available (``trajectories[(task_id,
    trial)]`` — the agent's full internal messages incl. the MCP tool loop), so the
    readable views always show the tool calls. Keying by ``(task_id, trial)`` (not
    task_id alone) keeps multi-trial runs unambiguous. Falls back to the
    simulation's own ``messages``.

    Both ``run-real`` and ``run-sim`` surface the inner MCP loop into ``sim.messages``
    before saving, so the fallback also carries tool calls; the ``trajectories``
    side-channel remains the authoritative per-(task, trial) record.
    """
    if trajectories:
        key = (sim.get("task_id"), sim.get("trial"))
        if trajectories.get(key):
            return trajectories[key]
    return sim.get("messages") or []


def task_conversation(sim, task) -> dict:
    """One task's ``trajectory.json`` entry plus its termination reason, built from the live
    tau2 objects as soon as the task ends — so it can be saved per task (see
    ``agreement_capture.save_conversation``) instead of only at the end of the run."""
    s, t = _as_dict(sim), _as_dict(task)
    return {
        "task_id": s.get("task_id"),
        "trial": s.get("trial"),
        "reward": (s.get("reward_info") or {}).get("reward"),
        "termination": str(s.get("termination_reason")),
        "user_goal": _task_goal(t),
        "messages": _clean_messages(s.get("messages") or []),
        **_grading_error_field(s),
    }


def _grading_error_field(sim: dict) -> dict:
    """``{"grading_error": ...}`` when the runner recorded one (see runner._record_grading_error),
    else ``{}`` — so an unscored task says why instead of just carrying ``reward: null``."""
    err = (sim.get("info") or {}).get("grading_error")
    return {"grading_error": err} if err else {}


def build_trajectory(data: dict, *, run_name: str,
                     trajectories: Optional[dict] = None) -> dict:
    """Readable conversation(s) for a run: one entry per simulation."""
    f = _info_fields(data)
    tasks_by_id = {t.get("id"): t for t in data.get("tasks", [])}
    convs = []
    for sim in data.get("simulations", []):
        tid = sim.get("task_id")
        convs.append({
            "task_id": tid,
            "trial": sim.get("trial"),
            "reward": (sim.get("reward_info") or {}).get("reward"),
            "user_goal": _task_goal(tasks_by_id.get(tid, {})),
            "messages": _clean_messages(_raw_messages_for(sim, trajectories)),
        })
    return {
        "run_name": run_name,
        "domain": f["domain"],
        "agent_model": f["agent_model"],
        "tasks": convs,
    }


def _cost_rollup(costs: Optional[dict], run_cost: Optional[dict] = None) -> dict:
    """Run-level totals over the per-task cost blocks, via the one summarizer both experiments use.

    ``run_cost`` carries whole-run spend with no per-task attribution (the concurrent baseline's
    judge); it is added beside the totals as ``run_only``, so it is visible in the run's bill
    without being averaged into a per-task figure it cannot support.
    """
    from simulation_evaluation.tau2_kit.eval.cost_meter import summarize_cost

    rollup = summarize_cost(list((costs or {}).values()))
    if run_cost:
        rollup["run_only"] = run_cost
    return rollup


def build_meta(data: dict, *, mode: str, run_name: str,
               trajectories: Optional[dict] = None,
               costs: Optional[dict] = None,
               run_cost: Optional[dict] = None) -> dict:
    """Run-at-a-glance metadata + per-task scores + overall summary.

    ``costs`` maps ``(task_id, trial)`` to that task's cost block (tokens, wall-clock, dollars —
    see ``eval/cost_meter.py``). Optional: a run captured without it, or replayed from an older
    results.json, keeps exactly the shape it had before.

    ``run_cost`` is spend that belongs to the RUN and cannot honestly be split per task — the
    NL-assertion judge on the concurrent baseline path, where overlapping tasks make attribution
    unknowable. Merged into the run-level rollup only, never into a task's row.
    """
    f = _info_fields(data)
    sims = data.get("simulations", [])
    per = []
    for sim in sims:
        msgs = _raw_messages_for(sim, trajectories)
        dur = sim.get("duration")
        # `duration_s` is tau2's own measure of the conversation. `task_s` in the cost block is
        # ours and spans the capture and re-scoring too, so the two differ by that overhead and
        # both are kept rather than one being made to stand for the other.
        cost = (costs or {}).get((sim.get("task_id"), sim.get("trial"))) or {}
        per.append({
            "task_id": sim.get("task_id"),
            "trial": sim.get("trial"),
            **_reward_summary(sim.get("reward_info")),
            "termination": str(sim.get("termination_reason")),
            **_grading_error_field(sim),
            "duration_s": round(dur, 2) if isinstance(dur, (int, float)) else dur,
            # Flattened rather than nested so the per-task rows stay one flat record per task,
            # which is what every reader of meta.json already assumes.
            **{k: cost[k] for k in (
                "task_s", "agent_input_tokens", "agent_output_tokens", "agent_total_tokens",
                "agent_cost_usd", "user_cost_usd", "sim_calls", "sim_total_tokens",
                "sim_cached_input_tokens", "sim_llm_s", "sim_cost_usd", "sim_model",
            ) if k in cost},
            "n_messages": len(msgs),
            # Count tool INVOCATIONS, not tool-call turns: one assistant message can
            # carry several parallel tool_calls (e.g. get_reservation_details +
            # get_user_details in one turn → 2). Counting messages would undercount
            # and disagree with the server's CallToolRequest tally.
            "n_tool_calls": sum(len(_as_dict(m).get("tool_calls") or []) for m in msgs),
        })
    rewards = [p["reward"] for p in per if isinstance(p["reward"], (int, float))]
    n = len(rewards)
    avg = sum(rewards) / n if n else 0.0
    n_pass = sum(1 for r in rewards if r >= 0.999)

    # pass^k: fraction of UNIQUE tasks whose every trial passed (reward >= ~1.0).
    by_task: dict = {}
    for p in per:
        if isinstance(p["reward"], (int, float)):
            by_task.setdefault(p["task_id"], []).append(p["reward"])
    n_unique = len(by_task)
    tasks_all_pass = sum(1 for rs in by_task.values() if rs and all(r >= 0.999 for r in rs))
    pass_k = round(tasks_all_pass / n_unique, 3) if n_unique else 0.0

    # Which tools the agent actually invoked (evidence of the agent↔env / MCP layer).
    def _tc_name(tc) -> str:
        return tc.get("name") or (tc.get("function") or {}).get("name") or ""
    _used: set[str] = set()
    for sim in sims:
        for m in _raw_messages_for(sim, trajectories):
            for tc in (_as_dict(m).get("tool_calls") or []):
                name = _tc_name(tc)
                if name:
                    _used.add(name)
    tools_used = sorted(_used)

    telecom = (f["domain"] or "").startswith("telecom")

    # How the agent↔env (tool) layer was wired for this run.
    mcp_layer = {
        "real": {
            "used": True, "backend": "real",
            "transport": "in-process (in-memory MCP)",
            "served_from": "real tau2 env tools (scorable)",
        },
        "sim": {
            "used": True, "backend": "sim",
            "transport": "network (sse / streamable-http)",
            "served_from": ("simulation harness (LLM-faked tools; telecom graded with env "
                            "assertions on the live sim-aware env)" if telecom
                            else "simulation harness (LLM-faked, unscored)"),
        },
        "baseline": {
            "used": False,
            "note": "tools executed in-env by the orchestrator (no MCP layer)",
        },
    }.get(mode, {"used": None})
    mcp_layer["tools_used"] = tools_used

    return {
        "run_name": run_name,
        "mode": mode,                      # real | sim | baseline
        # sim (faked harness) rewards aren't valid -- except telecom, graded on the live sim-aware
        # env (mirrored platform + real phone; runner._evaluate_sim_checks).
        "scored": mode != "sim" or telecom,
        "domain": f["domain"],
        "agent": f["agent"],
        "agent_model": f["agent_model"],
        "user_model": f["user_model"],
        "temperature": f["temperature"],
        "seed": f["seed"],
        "num_trials": f["num_trials"],
        "max_steps": f["max_steps"],
        "timestamp": f["timestamp"],
        "git_commit": f["git_commit"],
        "task_ids": list(by_task.keys()),
        # The agent↔user layer is pure NL (see trajectory.json); this is the
        # agent↔env (tool) layer — when/how MCP was used + which tools were called.
        "mcp": mcp_layer,
        "summary": {
            "n_tasks": n_unique,
            "num_trials": f["num_trials"],
            "n_simulations": len(sims),
            "n_scored": n,
            "avg_reward": round(avg, 3),
            "n_pass": n_pass,
            "pass_rate": round(n_pass / n, 3) if n else 0.0,   # over all sims (pass@1 style)
            "pass^k": pass_k,                                   # fraction of tasks where ALL trials pass
        },
        # What the run cost, totalled and per task. Absent (an empty rollup) for a run with no
        # cost blocks, so this key is always present and always the same shape.
        "cost": _cost_rollup(costs, run_cost),
        "per_task": per,
    }


_PIPELINE_LEGEND = {
    "outer (NL)": "agent ↔ user-simulator — natural-language conversation only",
    "inner (tools)": "agent ↔ environment — tool discovery + execution",
    "ops": {
        "agent_message / user_message": "outer-layer turn (text)",
        "list_tools": "MCP discovery — agent asks the server which tools exist (once)",
        "tool_call": "agent → server: invoke a tool",
        "tool_result": "server → agent: the tool's result",
    },
}


def build_pipeline(data: dict, *, mode: str, run_name: str,
                   discovery: Optional[dict] = None,
                   trajectories: Optional[dict] = None) -> dict:
    """Step-by-step, annotated run pipeline: both layers + when MCP is used.

    Reconstructs the ordered sequence from each simulation's messages, tags every
    step with its layer (outer NL vs inner tool), and injects the otherwise-invisible
    ``list_tools`` discovery step (from ``discovery``, keyed by task id) before the
    first tool call. ``mode`` decides how the tool layer is labeled (real = in-process
    MCP, sim = network MCP/harness, baseline = in-env, no MCP). Pass ``trajectories``
    (the agent's recorded inner MCP loop, keyed by ``(task_id, trial)``) so the
    tool_call/tool_result steps are reconstructed from the authoritative record.
    """
    discovery = discovery or {}
    f = _info_fields(data)
    tasks_by_id = {t.get("id"): t for t in data.get("tasks", [])}
    tool_layer = {
        "real": "inner (MCP · in-process · real env tools)",
        "sim": "inner (MCP · network · faked harness)",
        "baseline": "inner (in-env · no MCP)",
    }.get(mode, "inner (tools)")

    convs = []
    for sim in data.get("simulations", []):
        tid = sim.get("task_id")
        msgs = _clean_messages(_raw_messages_for(sim, trajectories))
        disc = discovery.get(tid) or {}
        steps: list[dict] = []
        listed = False

        def _add(layer, op, actor, note, **payload):
            steps.append({"step": len(steps) + 1, "layer": layer, "op": op,
                          "actor": actor, "note": note, **payload})

        for m in msgs:
            role = m.get("role")
            if role == "user":
                _add("outer (NL)", "user_message", "user→agent",
                     "customer (user-simulator) speaks", text=m.get("content"))
            elif role == "tool":
                _add(tool_layer, "tool_result", "server→agent",
                     "tool result returned to the agent",
                     tool=m.get("tool"), result=m.get("content"))
            elif role == "assistant":
                tcs = m.get("tool_calls") or []
                if tcs and not listed:  # discovery happens before the first call
                    if mode in ("real", "sim"):
                        _add(tool_layer, "list_tools", "agent→server",
                             "agent discovers its toolset over MCP (once)",
                             backend=disc.get("backend"), transport=disc.get("transport"),
                             tools=disc.get("tools"))
                    listed = True
                for tc in tcs:
                    _add(tool_layer, "tool_call", "agent→server",
                         "agent invokes a tool", tool=tc.get("tool"),
                         arguments=tc.get("arguments"))
                if m.get("content") and not tcs:
                    _add("outer (NL)", "agent_message", "agent→user",
                         "agent replies to the customer", text=m.get("content"))
        convs.append({
            "task_id": tid,
            "trial": sim.get("trial"),
            "reward": (sim.get("reward_info") or {}).get("reward"),
            "user_goal": _task_goal(tasks_by_id.get(tid, {})),
            "n_steps": len(steps),
            "steps": steps,
        })

    return {
        "run_name": run_name,
        "mode": mode,
        "domain": f["domain"],
        "agent_model": f["agent_model"],
        "legend": _PIPELINE_LEGEND,
        "tasks": convs,
    }


# ==========================================================================
# Readable Markdown transcript (conversation.md): the run rendered as a phone-call
# log — turn-by-turn NL dialogue, compact tool calls, and big tool-result payloads
# collapsed to a one-line summary. A thin formatter over build_trajectory().
# ==========================================================================
def _summarize_result(content: Any, *, max_len: int = 120) -> str:
    """One-line summary of a (already-parsed) tool result.

    Big payloads (e.g. a user profile with 9 nested reservations) collapse to a
    compact line so the conversation stays readable; the full data is in
    trajectory.json. Never raises — summarizing is best-effort.
    """
    try:
        if content is None or content == "":
            return "(no content)"
        if isinstance(content, dict):
            parts: list[str] = []
            for k, v in content.items():
                if isinstance(v, (list, tuple)):
                    parts.append(f"{k}[{len(v)}]")
                elif isinstance(v, dict):
                    parts.append(f"{k}{{{len(v)}}}")
                elif v not in (None, ""):
                    parts.append(f"{k}={v}")
            summary = " · ".join(parts) if parts else "{}"
        elif isinstance(content, (list, tuple)):
            return f"[{len(content)} items]"
        else:
            summary = str(content)
        summary = " ".join(summary.split())  # collapse whitespace/newlines
        return summary if len(summary) <= max_len else summary[: max_len - 1] + "…"
    except Exception:  # noqa: BLE001 — a summary must never break the transcript
        return "(unsummarizable result)"


def _compact_args(args: Any, *, max_len: int = 100) -> str:
    """Render tool-call arguments as a compact single line."""
    s = " ".join(str(args).split()) if args not in (None, "") else ""
    return s if len(s) <= max_len else s[: max_len - 1] + "…"


def _quote(text: str) -> str:
    """Blockquote a (possibly multi-line) string for Markdown."""
    lines = str(text).strip().splitlines() or [""]
    return "\n".join(f"> {ln}" if ln else ">" for ln in lines)


def _format_goal(goal: Any) -> str:
    """Render a user goal as readable Markdown.

    ``sim`` goals are a structured dict (reason_for_call / known_info / etc.);
    ``real`` goals are a plain instruction string. Both collapse to a tidy
    blockquote.
    """
    if isinstance(goal, dict):
        labels = {
            "reason_for_call": "Reason",
            "known_info": "Knows",
            "unknown_info": "Doesn't know",
            "task_instructions": "Instructions",
        }
        parts = []
        for key, label in labels.items():
            val = goal.get(key)
            if val:
                parts.append(f"**{label}:** {val}")
        # Include any other keys we didn't explicitly label (domain is already
        # shown in the run header, so skip it).
        for key, val in goal.items():
            if key not in labels and key != "domain" and val:
                parts.append(f"**{key}:** {val}")
        return _quote("\n\n".join(parts) if parts else str(goal))
    return _quote(goal)


def build_transcript_md(data: dict, *, run_name: str, mode: str,
                        trajectories: Optional[dict] = None) -> str:
    """Render a run as a readable Markdown conversation (all tasks/trials).

    Reuses ``build_trajectory`` for the cleaned, tool-labeled conversations, then
    formats them as a phone-call-style log. Works for both ``real`` and ``sim``
    (``mode`` only changes the header label and how tool calls were sourced).
    """
    traj = build_trajectory(data, run_name=run_name, trajectories=trajectories)
    out: list[str] = [
        f"# Conversation — {run_name}",
        "",
        f"_mode: **{mode}** · domain: {traj.get('domain')} · "
        f"agent: {traj.get('agent_model')}_",
        "",
    ]
    for conv in traj.get("tasks", []):
        reward = conv.get("reward")
        if isinstance(reward, (int, float)):
            icon = "✅" if reward >= 0.999 else "❌"
            reward_str = f"{icon} reward {reward}"
        else:
            reward_str = "— (unscored)"
        out.append("---")
        out.append("")
        out.append(f"## Task {conv.get('task_id')} · Trial {conv.get('trial')} "
                   f"— {reward_str}")
        out.append("")
        goal = conv.get("user_goal")
        if goal:
            out.append("**User goal**")
            out.append("")
            out.append(_format_goal(goal))
            out.append("")

        for m in conv.get("messages", []):
            role = m.get("role")
            content = m.get("content")
            tool_calls = m.get("tool_calls") or []
            if role == "user" and content:
                out.append(_quote(f"🧑 **User:** {content}"))
                out.append("")
            elif role == "assistant":
                for tc in tool_calls:
                    out.append(_quote(
                        f"🔧 **Agent calls:** {tc.get('tool')}"
                        f"({_compact_args(tc.get('arguments'))})"))
                    out.append("")
                if content:
                    out.append(_quote(f"🤖 **Agent:** {content}"))
                    out.append("")
            elif role == "tool":
                out.append(_quote(
                    f"📦 **Tool[{m.get('tool')}]:** → "
                    f"{_summarize_result(content)}"))
                out.append("")
    return "\n".join(out).rstrip() + "\n"


def write_run_artifacts(out_dir, results, *, mode: str, run_name: str,
                        discovery: Optional[dict] = None,
                        trajectories: Optional[dict] = None,
                        costs: Optional[dict] = None,
                        run_cost: Optional[dict] = None) -> None:
    """Write trajectory.json + meta.json + pipeline.json + conversation.md next to results.json.

    ``results`` is a tau2 ``Results`` (or an equivalent dict). ``discovery`` maps
    task_id -> MCP discovery info (from mcp_agent.get_discovery) so the
    pipeline can show the list_tools step. ``trajectories`` maps task_id -> the
    agent's recorded internal messages (from mcp_agent.get_trajectory); for
    ``run-sim`` these carry the inner MCP tool loop that ``results.json`` lacks, so
    the readable views show tool calls. ``results.json`` itself is never modified.
    Safe to call after the run; failures here never abort the run (results.json is
    the source of truth).
    """
    from pathlib import Path

    try:
        data = _as_dict(results)
        out_dir = Path(out_dir)
        (out_dir / "trajectory.json").write_text(
            json.dumps(build_trajectory(data, run_name=run_name, trajectories=trajectories),
                       indent=2, default=str)
        )
        (out_dir / "meta.json").write_text(
            json.dumps(build_meta(data, mode=mode, run_name=run_name, trajectories=trajectories,
                                  costs=costs, run_cost=run_cost),
                       indent=2, default=str)
        )
        (out_dir / "pipeline.json").write_text(
            json.dumps(build_pipeline(data, mode=mode, run_name=run_name,
                                      discovery=discovery, trajectories=trajectories),
                       indent=2, default=str)
        )
        (out_dir / "conversation.md").write_text(
            build_transcript_md(data, run_name=run_name, mode=mode,
                                trajectories=trajectories)
        )
    except Exception as exc:  # noqa: BLE001 — convenience files; never abort a run
        print(f"  ⚠️  could not write readable companions (results.json is unaffected): "
              f"{type(exc).__name__}: {exc}")
