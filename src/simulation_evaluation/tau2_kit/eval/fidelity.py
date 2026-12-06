"""
Fidelity experiment — does the simulator behave like the real environment?

Read this top to bottom; it's the whole thing:

  for each tau2 task:
      actions = the task's gold tool-call sequence
      real    = replay those actions in the REAL tau2 env   → final DB
      sim     = replay the SAME actions in the SIM (harness) → final state
      compare real vs sim with diff_states

We replay an identical, fixed action sequence into both environments (no live
agent), so any difference is the *environment's* fidelity, not agent randomness.
We compare the final states (and could compare per-step responses later).

Run (needs the litellm proxy + the harness up with the airline skill):
    export SIM_MCP_URL=http://localhost:8086/mcp/sse
    export SIM_MCP_TRANSPORT=sse
    python -m simulation_evaluation.tau2_kit eval --domain airline --ids 0 3 5
"""

from __future__ import annotations

import html
import json
import os
import subprocess
import sys
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlsplit, urlunsplit

from . import cost_meter as cm
from .config import EvalConfig
from .response_diff import _num_equal, diff_responses, summarize_responses
from .state_diff import (
    _canon, _canonical, _equal, _index, _list_key, REFERENCE_FRAME, build_findings, classify_residuals,
    db_hash, diff_states, directional_diff, match_and_remap, verdict,
)
from .state_transform import (
    artifact_subpath,
    domain_of,
    has_transform,
    skill_dir,
    transform_real_state,
)

PROJECT_ROOT = Path(__file__).resolve().parents[4]


# --------------------------------------------------------------------------
# 1. Tasks + their gold action sequences
# --------------------------------------------------------------------------
def _write_tool_names(domain: str) -> set[str]:
    """Names of the domain's WRITE tools, read from tau2's own ``tool_type`` metadata
    (``@is_tool(ToolType.WRITE)``) — dynamic, so we never hardcode a tool list."""
    from tau2.environment.toolkit import ToolType

    from simulation_evaluation.tau2_kit.mcp.mcp_real_env_server import TauBenchTools

    tk = TauBenchTools(domain).env.tools  # the tau2 toolkit (has tool_type + tool registry)
    return {name for name in tk.tools if tk.tool_type(name) == ToolType.WRITE}


def gold_actions(
    domain: str,
    ids: Optional[list[str]],
    num_tasks: Optional[int] = None,
    writes_only: bool = False,
    task_split: Optional[str] = None,
) -> list[tuple[str, list[dict], Any, Any]]:
    """Return ``[(task_id, actions, init_actions, init_data), ...]`` from tau2's gold trajectories.

    ``actions`` = ``[{tool, args}, ...]`` — the assistant gold tool calls that solve the
    task (``task.evaluation_criteria.actions``, requestor == assistant). Those are what we
    replay into both envs. ``ids`` selects specific task ids; ``num_tasks`` takes the first
    N. ``writes_only`` keeps only tasks whose gold actions call at least one WRITE tool
    (read-only tasks leave the DB unchanged, so their fidelity diff is vacuous).

    ``init_actions`` / ``init_data`` are the task's per-task setup (``initialization_actions``
    / ``initialization_data``), returned raw (tau2 objects) so the replay can establish the
    task's starting state. airline/retail have none; telecom carries them on every task.
    """
    from tau2.runner import get_tasks  # lazy: tau2 only needed when actually running

    tasks = get_tasks(task_set_name=domain, task_split_name=task_split, task_ids=ids, num_tasks=num_tasks)
    write_tools = _write_tool_names(domain) if writes_only else set()
    out: list[tuple[str, list[dict], Any, Any]] = []
    for task in tasks:
        ec = getattr(task, "evaluation_criteria", None)
        actions = [
            {"tool": a.name, "args": dict(a.arguments or {})}
            for a in (getattr(ec, "actions", None) or [])
            if getattr(a, "requestor", "assistant") == "assistant"
        ]
        if writes_only and not any(a["tool"] in write_tools for a in actions):
            continue
        # Per-task setup lives on task.initial_state (an InitialState), NOT on the task.
        init = getattr(task, "initial_state", None)
        out.append((
            str(task.id),
            actions,
            getattr(init, "initialization_actions", None) if init else None,
            getattr(init, "initialization_data", None) if init else None,
        ))
    return out


def task_brief(task: Any) -> dict[str, Any]:
    """The human-readable side of one tau2 task: what the user wanted, and how they behave.

    The gold actions say what a correct solve DOES; nothing in a run says what the task WAS.
    Reading a divergence cold ("price 346 → 491 on reservation XEHM4B") is guesswork without it.

    Every field is optional and domain-dependent — airline/telecom fill ``purpose``, retail leaves
    it empty; only telecom carries ``ticket``/``persona`` — so empties are DROPPED rather than
    stored as null, and the renderer shows whatever is present. ``instructions`` is normally a
    structured object; a task set that carries free text instead is kept as one string.
    """
    d = getattr(task, "description", None)
    us = getattr(task, "user_scenario", None)
    ins = getattr(us, "instructions", None) if us is not None else None
    out: dict[str, Any] = {
        "purpose": getattr(d, "purpose", None),
        "policies": getattr(d, "relevant_policies", None),
        "notes": getattr(d, "notes", None),
        "ticket": getattr(task, "ticket", None),
        "persona": getattr(us, "persona", None) if us is not None else None,
    }
    if isinstance(ins, str):
        out["instructions"] = ins
    elif ins is not None:
        for f in ("reason_for_call", "known_info", "unknown_info", "task_instructions"):
            out[f] = getattr(ins, f, None)
    return {k: v for k, v in out.items() if v not in (None, "", [], {})}


def dump_task_briefs(out_dir: Path, domain: str, task_split: Optional[str] = None) -> int:
    """Write ``tasks/<id>/task.json`` for every task directory already under ``out_dir``.

    Deliberately a separate pass over the run dir rather than part of the replay loop, and NOT
    something the report writer does: the writer reads only the run dir (no tau2 import, so a
    report can be regenerated anywhere), and ``recompute_fidelity`` can backfill runs captured
    before briefs existed. The ids on disk are the source of truth — a task the run skipped gets
    no brief. Returns how many were written.
    """
    from tau2.runner import get_tasks  # lazy: tau2 only needed when actually reading the task set

    tasks_dir = out_dir / "tasks"
    if not tasks_dir.is_dir():
        return 0
    have = {p.name for p in tasks_dir.iterdir() if p.is_dir()}
    n = 0
    for task in get_tasks(task_set_name=domain, task_split_name=task_split, task_ids=None, num_tasks=None):
        tid = str(task.id)
        if tid not in have:
            continue
        brief = task_brief(task)
        if brief:
            (tasks_dir / tid / "task.json").write_text(json.dumps(brief, indent=2, default=str))
            n += 1
    return n


def _select(cfg: EvalConfig) -> tuple[Optional[list[str]], Optional[int]]:
    """Resolve (ids, num_tasks) from cfg: explicit ids win, else first-N, else a tiny default."""
    if cfg.ids:
        return cfg.ids, None
    if cfg.num_tasks:
        return None, cfg.num_tasks
    if cfg.writes_only:
        return None, None  # all tasks → gold_actions then filters down to the write-bearing ones
    return ["0", "3", "5"], None  # smoke-test default when neither is given


def pk_map_for(skill: str) -> dict[str, str]:
    """store → primary-key field, read from the skill's schema.json (x-primary-key).

    Both the real and sim states must be keyed the same way for the diff to line up.
    Returns {} if not found (diff_states then defaults each store's pk to 'id').
    """
    folder = skill_dir(skill)
    if folder is None:
        return {}
    path = folder / "schema.json"
    if not path.exists():
        return {}
    schema = json.loads(path.read_text())
    defs = schema.get("$defs", {})
    out: dict[str, str] = {}
    for store, prop in (schema.get("properties") or {}).items():
        ref = (prop.get("items") or {}).get("$ref", "")
        entity = defs.get(ref.split("/")[-1], {}) if ref.startswith("#/$defs/") else {}
        pk = entity.get("x-primary-key") or ("id" if "id" in entity.get("required", []) else None)
        if pk:
            out[store] = pk
    return out


def volatile_fields_for(skill: str) -> dict[str, set[str]]:
    """store → set of VOLATILE field names, read from the skill's ``eval_volatile.json`` sidecar.

    Volatile fields are server-assigned and unreproducible by the sim's world model — e.g.
    airline's ``created_at``, which the real env stamps with the scenario clock while the sim
    stamps wall-clock now. They are dropped both when matching created entities by content
    and from field-accuracy scoring (see ``match_and_remap`` / ``diff_states`` ``ignore``).

    This is EVAL-ONLY metadata — the harness never reads it — so it lives in a sidecar the skill
    generator does not own, NOT in the generated ``schema.json``. (``schema.json`` is produced by
    the LLM skill generator; its ``x-primary-key`` is harness-consumed and re-emitted on regen, but
    an eval annotation added there would be silently wiped by a regeneration.) Format:
    ``{"<store>": ["<field>", ...]}``; keys starting with ``_`` (e.g. ``_note``) are ignored.
    Returns {} when the sidecar is absent, leaving all fields compared.
    """
    folder = skill_dir(skill)
    if folder is None:
        return {}
    path = folder / "eval_volatile.json"
    if not path.exists():
        return {}
    raw = json.loads(path.read_text())
    return {store: set(fields) for store, fields in raw.items()
            if fields and not store.startswith("_")}


def derived_stores_for(skill: str) -> set[str]:
    """Stores to EXCLUDE from the scored diff because they are pure projections of other
    stores (read from ``eval_volatile.json``'s reserved ``_derived_stores`` list).

    Airline's ``payments`` duplicates the ids in ``users.payment_methods`` and ``passengers``
    duplicates the passengers embedded in ``users.saved_passengers`` / ``reservations.passengers``,
    so scoring them double-counts a divergence already scored on ``users`` / ``reservations``.
    They also can't be hashed reliably: the transform rebuilds them from the real data while the
    sim carries its seed copy, so identical worlds still differ on these copies. They stay in each
    state on disk but are excluded from BOTH the granular diff AND the ``db_hash``. Returns ∅ when
    unset."""
    folder = skill_dir(skill)
    if folder is None:
        return set()
    path = folder / "eval_volatile.json"
    if not path.exists():
        return set()
    raw = json.loads(path.read_text())
    return set(raw.get("_derived_stores", []) or [])


def volatile_field_names(skill: str) -> frozenset[str]:
    """Flat set of ALL volatile field names across stores (e.g. ``{"created_at"}``).

    ``response_diff`` compares tool RETURNS, which are keyed by tool rather than by store, so
    it needs volatile fields as a plain name set: ``created_at`` is server-assigned wherever
    it appears in a payload. Derived from the same ``eval_volatile.json`` sidecar."""
    return frozenset(f for fields in volatile_fields_for(skill).values() for f in fields)


# Transport/provider failures that surface INSIDE a tool response (the replay itself did not
# throw, so states were still dumped) — e.g. ``{"error": "Internal error generating mock
# response", "details": "Connection error."}``. A task with any of these did NOT really run to
# completion; it is harness flakiness, NOT sim infidelity, so it is excluded from the fidelity
# aggregate (like a replay exception). Kept deliberately narrow to transport/provider signatures
# so a legitimate simulated domain error (e.g. a 404 "reservation not found") is NOT caught.
_INFRA_ERROR_MARKERS = (
    "internal error generating mock response",
    "connection error",
    "connection aborted",
    "connection reset",
    "read timed out",
    "service unavailable",
    "bad gateway",
    "rate limit",
    "overloaded",
)


def _response_error(responses: Any) -> Optional[str]:
    """Scan one side's tool responses for a transport/provider failure payload; return a short
    reason for the FIRST match, else None. Distinguishes infra flakiness (excluded from scoring)
    from valid simulated domain errors (kept). See ``_INFRA_ERROR_MARKERS``."""
    if not isinstance(responses, list):
        return None
    for r in responses:
        resp = r.get("response") if isinstance(r, dict) else r
        text = (resp if isinstance(resp, str) else json.dumps(resp, default=str)).lower()
        for marker in _INFRA_ERROR_MARKERS:
            if marker in text:
                return marker
    return None


def _response_error_in_dir(side_dir: Path) -> Optional[str]:
    """Response-error reason from a side's dumped ``responses.json`` (for recompute, which reads
    from disk rather than a live replay). None if the file is absent or clean."""
    path = side_dir / "responses.json"
    if not path.exists():
        return None
    try:
        return _response_error(json.loads(path.read_text()))
    except Exception:  # noqa: BLE001 — a malformed responses dump shouldn't crash scoring
        return None


# --------------------------------------------------------------------------
# 2. Replay into each environment → final world state
# --------------------------------------------------------------------------
def replay_real(
    domain: str,
    actions: list[dict],
    init_actions: Any = None,
    init_data: Any = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Replay actions in a fresh REAL tau2 env; return per-step states AND tool responses.

    If the task carries per-task setup (``init_actions`` / ``init_data``), it is applied
    via tau2's own ``Environment.set_state`` BEFORE snapshotting S0 — so S0 is the task's
    real starting state (static seed + init), exactly as a real tau2 run would establish it.
    set_state runs both user- and assistant-type init actions through the real tools.

    Returns ``(states, responses)``:
      states    = ``[S0, S1, ..., Sn]`` — S0 is the (post-init) initial DB, Si is the DB
                  after action i — length ``len(actions) + 1``; final state is ``[-1]``.
      responses = ``[{tool, args, response}, ...]`` — the REAL tool return for each action
                  (aligned to ``actions``). What the agent observes; kept for response fidelity.
    """
    from simulation_evaluation.tau2_kit.mcp.mcp_real_env_server import TauBenchTools

    bench = TauBenchTools(domain)  # fresh env == static seed
    if init_actions or init_data:
        # Establish the task's starting state the same way tau2 does (real logic).
        bench.env.set_state(init_data, init_actions, [])

    def snapshot() -> dict[str, Any]:
        db = bench.env.tools.db
        # mode="json" serializes native date/datetime fields to ISO strings, matching
        # the sim's JSON state and the seed db.json. No-op for airline/retail (string
        # fields); required for telecom, whose model uses real datetime/date types.
        return db.model_dump(mode="json") if hasattr(db, "model_dump") else {}

    states = [snapshot()]
    responses: list[dict[str, Any]] = []
    for a in actions:
        resp = bench.call(a["tool"], a["args"])  # real tau2 logic
        responses.append({"tool": a["tool"], "args": a["args"], "response": resp})
        states.append(snapshot())
    return states, responses


def replay_sim(
    actions: list[dict],
    init_actions: Any = None,
    task_id: str | None = None,
    run_id: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Replay actions against the running harness over MCP; return per-step states AND responses.

    Resets the harness session FIRST so the world starts from its seed, then — if the task
    has per-task setup — replays the ASSISTANT-type ``init_actions`` over MCP so the sim's S0
    matches the real env's post-init starting state. (User-type init actions touch the user
    simulator, which the sim doesn't model, so they're skipped; ``init_data.agent_data``, if
    any, can't be applied over MCP and is likewise skipped — flagged in the run notes.) Then
    snapshots the (post-init) S0 and the state after each gold action.

    Returns ``(states, responses)`` with the same shapes as ``replay_real`` — ``states`` is
    ``[S0, ..., Sn]`` and ``responses`` is the LLM-faked tool return per gold action (the init
    replay is setup, not recorded). Reads SIM_MCP_URL / SIM_MCP_TRANSPORT; state comes from the
    harness REST endpoint ``/api/v1/simulation/state``.
    """
    from simulation_evaluation.tau2_kit.mcp.mcp_client import McpToolClient

    url = os.environ.get("SIM_MCP_URL", "http://localhost:8086/mcp/sse")
    if not url:
        raise RuntimeError("SIM_MCP_URL is empty")

    parts = urlsplit(url)
    rest_base = urlunsplit((parts.scheme, parts.netloc, "", "", ""))

    def post_reset() -> None:
        # drops all per-thread stores → next /state read reloads the seed (S0)
        req = urllib.request.Request(f"{rest_base}/api/v1/simulation/reset", data=b"", method="POST")
        with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310 (trusted local)
            resp.read()

    def snapshot() -> dict[str, Any]:
        state_url = f"{rest_base}/api/v1/simulation/state?thread_id=default"
        with urllib.request.urlopen(state_url, timeout=30) as resp:  # noqa: S310 (trusted local)
            data = json.loads(resp.read().decode())
        return data if isinstance(data, dict) else {}

    post_reset()  # world back to seed before this task's replay
    # task_id/run_id ride along as X-Task-Id / X-Run-Id so the harness groups this task's
    # calls under one row in its MLflow trace UI (see its agent/tracing.py). Observational
    # only — the harness ignores them when absent, so passing None changes nothing.
    client = McpToolClient(
        url,
        os.environ.get("SIM_MCP_TRANSPORT", "sse"),
        task_id=task_id,
        run_id=run_id,
    )
    responses: list[dict[str, Any]] = []
    try:
        # Per-task setup: replay assistant-type init actions so the sim's S0 matches the
        # real env's post-init state (see docstring). Setup calls are not recorded.
        for a in (init_actions or []):
            if getattr(a, "env_type", "assistant") == "assistant":
                client.call_tool(a.func_name, dict(getattr(a, "arguments", None) or {}))
        states = [snapshot()]
        for a in actions:
            resp = client.call_tool(a["tool"], a["args"])  # LLM-faked response
            responses.append({"tool": a["tool"], "args": a["args"], "response": resp})
            states.append(snapshot())
    finally:
        client.close()
    return states, responses


def _dump_states(dirpath: Path, states: list[dict[str, Any]]) -> None:
    """Write each step's state to ``dirpath/step-NN.json`` (step-00 == initial state)."""
    dirpath.mkdir(parents=True, exist_ok=True)
    for i, state in enumerate(states):
        (dirpath / f"step-{i:02d}.json").write_text(json.dumps(state, indent=2, default=str))


def _load_states(dirpath: Path) -> list[dict[str, Any]]:
    """Inverse of ``_dump_states``: read ``dirpath/step-NN.json`` back as ``[S0, ..., Sn]``
    (sorted by the zero-padded step index). Empty list if the directory has no dumps."""
    if not dirpath.is_dir():
        return []
    return [json.loads(f.read_text()) for f in sorted(dirpath.glob("step-*.json"))]


def _load_responses(side_dir: Path) -> Optional[list[dict[str, Any]]]:
    """Read a side's dumped ``responses.json`` (``[{tool, args, response}, ...]``) for the
    offline response diff, or None if it's absent/malformed (→ response scoring is skipped)."""
    path = side_dir / "responses.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
        return data if isinstance(data, list) else None
    except Exception:  # noqa: BLE001 — a malformed dump shouldn't crash scoring
        return None


# --------------------------------------------------------------------------
# 3. Fidelity: replay both, dump every step, then transform real→sim + diff
# --------------------------------------------------------------------------
def _touched_pks(before: dict, after: dict, store: str, pk: str) -> set:
    """PKs in ``store`` whose presence or content changed between two states (added, removed,
    or modified). dict ``!=`` is key-order-insensitive, so reformatting alone isn't "touched"."""
    b, a = _index(before.get(store), pk), _index(after.get(store), pk)
    return {k for k in set(b) | set(a) if b.get(k) != a.get(k)}


def _project(state: dict, touched: dict, pk_map: dict) -> dict:
    """Restrict each store of ``state`` to the touched PKs (as a list). An entity present
    only on the other side simply won't appear → diff_states flags it missing/spurious."""
    out: dict[str, Any] = {}
    for store, pks in touched.items():
        idx = _index(state.get(store), pk_map.get(store, "id"))
        out[store] = [idx[k] for k in sorted(pks) if k in idx]
    return out


def _seed_ok(seed: Optional[dict]) -> bool:
    """Is the S0 seed check clean? The ONE definition every reader (CLI, both HTML reports) shares.

    Reads the ``seed_ok`` bit ``_seed_check`` computes; for a seed_check.json written before that key
    existed, recomputes it from the stored parts. Deliberately does NOT use ``field_accuracy`` — that
    metric is conditional on matched entities, so it is 0/0 = 1.0 when NOTHING matched, i.e. it reads
    perfect exactly when the seed is most broken. Entity overlap is the load-bearing signal: the seed
    is a fixed corpus on both sides, so any shortfall means the sim isn't holding the eval seed.
    """
    if not seed:
        return False
    if "seed_ok" in seed:
        return bool(seed["seed_ok"])
    # Legacy seed_check.json files were written with fewer keys (no entity_recall, sometimes no
    # field_recall). An ABSENT key is unknown, not a failure — judging it as 0 would flag every old
    # run as seed-broken. So each condition only vetoes when its key is actually present, and the
    # always-written signals (hash_match, only_in_real/only_in_sim) do the real gating.
    def clean(key: str, want: Any) -> bool:
        return key not in seed or seed[key] == want
    overlap = next((k for k in ("entity_overlap", "entity_recall", "entity_f1") if k in seed), None)
    return bool(seed.get("hash_match")
                and (overlap is None or seed[overlap] == 1.0)
                and clean("field_recall", 1.0)
                and not seed.get("bad_field") and not seed.get("only_in_real")
                and not seed.get("only_in_sim"))


def _seed_check(skill: str, real_s0: dict, sim_s0: dict) -> dict:
    """One-time S0 sanity: ``transform(real_S0)`` vs the sim seed ``S0``.

    The sim resets to the same seed before every task, so S0 is constant across a capture —
    computed ONCE here, not per task. A divergent seed means a transform/seed bug, not sim
    infidelity. Scores over the same NON-derived stores the per-task diff uses; the canonical
    hash is full-state (all stores) as an all-or-nothing bit. Counts use the direction
    vocabulary (only_in_real / only_in_sim / bad_field) — there is no write-oracle at S0, so the
    fabricated/extra_write split does not apply. The full per-store ``diff`` is kept for debugging.
    """
    pk_map = pk_map_for(skill)
    derived = derived_stores_for(skill)
    real_0_full = transform_real_state(skill, real_s0)
    real_0 = {k: v for k, v in real_0_full.items() if k not in derived}
    sim_0 = {k: v for k, v in sim_s0.items() if k not in derived}
    seed = directional_diff(diff_states(real_0, sim_0, pk_map, volatile_fields_for(skill)))
    rh, sh = db_hash(real_0), db_hash(sim_0)  # scored stores only (derived projections excluded)
    o = seed["overall"]
    return {
        "scope": "scored_stores",
        "field_recall": o["field_recall"],
        "field_precision": o["field_precision"],
        "field_f1": o["field_f1"],
        "field_accuracy": o["field_accuracy"],  # conditional (matched entities only)
        # Entity overlap at S0. The seed is a FIXED corpus on both sides, so anything less than
        # total overlap means the two seeds are not the same world — a wrong/unseeded sim DB, not
        # sim infidelity. Surfaced explicitly because field_accuracy is CONDITIONAL on matched
        # entities: when nothing matches it is 0/0 = 1.0, i.e. it reads PERFECT exactly when the
        # seed is most broken (observed: an unseeded harness serving its 12KB placeholder DB
        # against a 2.3MB real seed reported field_accuracy 1.0).
        "entity_overlap": o["entity"]["recall"],
        "seed_ok": (o["entity"]["recall"] == 1.0 and o["field_recall"] == 1.0
                    and o["mismatched_fields"] == 0 and rh == sh),
        "entity_recall": o["entity"]["recall"],
        "entity_precision": o["entity"]["precision"],
        "entity_f1": o["entity"]["f1"],
        "only_in_real": o["only_in_real"],
        "only_in_sim": o["only_in_sim"],
        "bad_field": o["mismatched_fields"],
        "hash_match": rh == sh,
        "real_hash": rh,
        "sim_hash": sh,
        "diff": seed,  # full per-store breakdown — for debugging if the seed ever diverges
    }


def _arg_values(actions: Optional[list]) -> set[str]:
    """Every request-argument value in a task's gold trajectory, flattened to scalar strings.

    Feeds ``diff_states``' provenance partition: a touched cell whose value the CALLER handed over
    is credit any condition earns (routing an argument into a field needs no contract and no
    schema), so separating those from values the simulator had to PRODUCE is what makes the
    denominator discriminating. Read from the gold actions, not from the sim, so the partition is
    identical across conditions.
    """
    out: set[str] = set()

    def walk(x: Any) -> None:
        if isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            out.add(json.dumps(x, sort_keys=True, default=str))
            for v in x:
                walk(v)
        else:
            out.add(str(x))

    for a in actions or []:
        walk((a.get("args") if isinstance(a, dict) else None) or {})
    return out


def _diff_final(skill: str, task_dir: Path, real_states: list, sim_states: list,
                response_error: Optional[str] = None,
                actions: Optional[list] = None) -> dict:
    """Transform real→sim, diff ONLY the entities the actions touched, and write
    ``final/{real_final.transformed,sim_final,diff}.json``.

    ``diff.json`` is restricted to TOUCHED entities (changed on either side between S0 and Sn).
    The headline: the ~2000 untouched records would otherwise drown a handful of real
    divergences, and field-accuracy over matched entities is blind to missing/spurious ones.
    The S0 seed sanity check is capture-level (see ``_seed_check``), not per task.

    Returns a compact score dict (entity f1, field accuracy, divergence counts, n_touched).
    """
    pk_map = pk_map_for(skill)
    volatile = volatile_fields_for(skill)
    derived = derived_stores_for(skill)  # pure projections — excluded from the scored diff (kept in db_hash)
    final_dir = task_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)

    real_0 = transform_real_state(skill, real_states[0])
    real_n = transform_real_state(skill, real_states[-1])
    sim_0, sim_n_raw = sim_states[0], sim_states[-1]

    # A created entity can carry a different primary key on each side: the real env assigns
    # ids by an internal rule the sim can't reproduce (airline hands out HATHAT/HATHAU/HATHAV;
    # the sim invents its own), and it also diverges on volatile server-assigned fields like
    # created_at (scenario clock vs wall-clock). Reconcile those by content — dropping the pk
    # AND the volatile fields — so the SAME record isn't scored as missing+spurious (with a
    # knock-on false mismatch on every field that references the id). Comparison-only: real is
    # the reference side, only a sim COPY is rewritten; the dumped sim_final.json below keeps
    # the true sim ids, and id_map records every equated pair.
    sim_n, id_map = match_and_remap(real_n, sim_n_raw, pk_map, volatile)

    # Touched = entities that changed between S0 and Sn (per store). Track EACH SIDE separately:
    # the union catches an action's new entity even when real/sim assign it different ids, and
    # the real side is the oracle for which stores the actions LEGITIMATELY wrote (used to
    # classify residuals — a spurious entity in a store real never wrote is a fabrication).
    real_touched: dict[str, set] = {}
    sim_touched: dict[str, set] = {}
    touched: dict[str, Any] = {}
    for store in (set(real_n) | set(sim_n)) - derived:  # skip derived/projection stores
        pk = pk_map.get(store, "id")
        rt = _touched_pks(real_0, real_n, store, pk)
        stt = _touched_pks(sim_0, sim_n, store, pk)
        if rt:
            real_touched[store] = rt
        if stt:
            sim_touched[store] = stt
        if rt | stt:
            touched[store] = rt | stt

    # Score only TOUCHED fields (changed from S0 on either side): both sides start from the same
    # seed, so untouched fields are trivially equal and would pad accuracy. real_0/sim_0 are the S0
    # states; passing them switches diff_states from all-fields to touched-fields scoring.
    d = diff_states(_project(real_n, touched, pk_map), _project(sim_n, touched, pk_map),
                    pk_map, volatile, real0=real_0, sim0=sim_0,
                    arg_values=_arg_values(actions))
    n_touched = sum(len(v) for v in touched.values())

    # Canonical whole-DB hash of each FINAL state (order-insensitive; see db_hash). Computed
    # over the TRUE sim ids (sim_n_raw), so it stays STRICTER than the id-reconciled diff
    # above: an id-only divergence leaves the diff clean but the hash mismatched. Scoped to the
    # SAME stores the diff scores (derived projections excluded): payments/passengers are copies
    # of users/reservations that the transform rebuilds but the sim carries from its seed, so
    # hashing them would make `exact` unreachable for a non-fidelity (formatting/derivation)
    # reason. It still covers untouched entities of the scored stores, which the diff skips.
    _hashable = lambda state: {k: v for k, v in state.items() if k not in derived}  # noqa: E731
    real_db_hash, sim_db_hash = db_hash(_hashable(real_n)), db_hash(_hashable(sim_n_raw))
    hash_match = real_db_hash == sim_db_hash

    # One-word verdict (exact/equivalent/diverged) + failure-mode classification of every
    # residual, using the real replay as the oracle for which stores were legitimately written.
    # A transport/provider error means the rollout was partial → verdict "errored" (its scores
    # below are over an incomplete state and are excluded from the run aggregate).
    task_verdict = "errored" if response_error else verdict(d, hash_match)
    classes = classify_residuals(d, set(real_touched))
    n_ignored = d["overall"]["ignored_field_instances"]

    (final_dir / "real_final.transformed.json").write_text(json.dumps(real_n, indent=2, default=str))
    (final_dir / "sim_final.json").write_text(json.dumps(sim_n_raw, indent=2, default=str))
    # One direction-labeled view: each divergence appears once, tagged with which side it
    # lives on (only_in_real / only_in_sim / field_mismatch) and its failure mode. This folds
    # the old `residual_classes` + `diff.per_store` (missing/spurious) vocabularies into one.
    found = build_findings(d, classes)
    (final_dir / "diff.json").write_text(json.dumps(
        {"scope": "touched_entities", "verdict": task_verdict,
         "response_error": response_error,  # set => rollout was partial; scores below are unreliable, task excluded
         "reference_frame": REFERENCE_FRAME,  # how to read every id below (real vs sim)
         "findings": found["findings"],       # flat, direction-labeled, one row per divergence
         "summary": found["summary"],         # true totals: direction + failure-mode counts
         "touched": {s: sorted(p) for s, p in touched.items()},
         "id_map": id_map,  # {sim_id: real_id} equated by content (created entities with divergent ids)
         "ignored_fields": {s: sorted(f) for s, f in volatile.items()},  # volatile fields excluded from scoring
         "real_wrote_stores": sorted(real_touched),  # oracle for the residual classification
         "db_hash": {"scope": "full_state", "real": real_db_hash, "sim": sim_db_hash, "match": hash_match},
         "diff": directional_diff(d)},  # low-level IR scores; entity lists in the same only_in_* vocabulary
        indent=2, default=str))

    # Compact headline: ONE metric vocabulary — the 4 non-overlapping residual counts
    # (dropped / extra_write / fabricated / bad_field), the continuous scores, the strict
    # hash bit, and normalization provenance. No missing/spurious COUNT aliases: the direction
    # vocabulary above is the only counted form. Recall/precision ARE reported at all three grains
    # (entity/field/leaf) — they are rates over those counts, not a second vocabulary for them.
    cps = classes["per_store"]
    return {
        "verdict": task_verdict,
        "n_touched": n_touched,
        "matched_entities": d["overall"]["matched"],
        # Residual divergence — 4 disjoint failure modes (real replay is the oracle for writes).
        "dropped": classes["dropped"],          # real wrote it, sim didn't
        "extra_write": classes["extra_write"],  # sim wrote a wrong/extra entity where real wrote
        "fabricated": classes["fabricated"],    # sim invented an entity in a store real never wrote
        "bad_field": classes["bad_field"],      # matched entity, a field value differs
        # Continuous scores over the touched scope. Entity R/P are reported beside F1 for the same
        # reason the field/leaf grains report them: F1 alone cannot say WHICH way a one-sided
        # divergence went (dropped entities cost recall, fabricated/extra ones cost precision), and
        # the two are read against the field/leaf R/P columns. The DIRECTION vocabulary
        # (dropped/extra_write/fabricated) stays the counted signal — these are its rates.
        "entity_recall": d["overall"]["entity"]["recall"],      # matched ÷ real-touched entities
        "entity_precision": d["overall"]["entity"]["precision"],  # matched ÷ sim-touched entities
        "entity_f1": d["overall"]["entity"]["f1"],
        "entity_real": d["overall"]["entity_real"],  # recall denom (entities), for micro pooling
        "entity_sim": d["overall"]["entity_sim"],    # precision denom (entities), for micro pooling
        # Field fidelity: UNCONDITIONAL headline (recall/precision/F1 over ALL cells incl.
        # dropped/fabricated) + macro-over-field; plus the CONDITIONAL matched-only accuracy,
        # kept as a diagnostic only — it is blind to drops/fabrications, so it is not the headline.
        "field_recall": d["overall"]["field_recall"],          # correct ÷ real-touched (required writes reproduced)
        "field_precision": d["overall"]["field_precision"],    # correct ÷ sim-touched (sim's writes that were right)
        "field_f1": d["overall"]["field_f1"],
        "field_accuracy_macro": d["overall"]["field_accuracy_macro"],
        "field_accuracy": d["overall"]["field_accuracy"],  # conditional (matched entities only)
        "field_correct": d["overall"]["correct_cells"],         # touched fields the sim reproduced exactly
        # Scope-split numerators for MICRO pooling: field_correct is over the touched UNION, so it is
        # NOT bounded by either one-sided denominator — pool these instead (see state_diff correct_r/_s).
        "field_correct_real": d["overall"]["correct_cells_real"],   # ⊆ field_touched_real (recall numerator)
        "field_correct_sim": d["overall"]["correct_cells_sim"],     # ⊆ field_touched_sim (precision numerator)
        "field_touched_real": d["overall"]["real_cells"],       # real-touched fields (recall denom, "Touched" col)
        "field_touched_sim": d["overall"]["sim_cells"],         # sim-touched fields (precision denom)
        "field_total": d["overall"]["total_fields"],            # ALL fields on matched entities (context, "Fields" col)
        "field_compared": d["overall"]["fields"],           # touched-union fields (four-part split denom)
        # Leaf-grained twin of the field fidelity — the same Recall/Prec one level finer (a nested
        # field wrong on one sub-value scores its other leaves correct; e.g. flights[].price).
        "leaf_recall": d["overall"]["leaf_recall"],             # correct-leaves ÷ real-touched leaves
        "leaf_precision": d["overall"]["leaf_precision"],       # correct-leaves ÷ sim-touched leaves
        "leaf_f1": d["overall"]["leaf_f1"],
        "leaf_correct": d["overall"]["leaf_correct"],           # leaves changed to the same value on both (numerator)
        "leaf_touched_real": d["overall"]["leaf_real"],         # real-touched leaves (recall denom, leaf "Touched")
        "leaf_touched_sim": d["overall"]["leaf_sim"],           # sim-touched leaves (precision denom)
        "leaf_total": d["overall"]["leaf_total"],               # ALL leaves on matched entities (context, leaf "Fields")
        "bad_by_kind": d["overall"]["bad_by_kind"],         # bad cells scalar/list/dict (granularity signal)
        # Strict full-state bit (== verdict "exact").
        "db_hash_match": hash_match,
        # Normalization applied before scoring (provenance, not a divergence signal).
        "n_reconciled": len(id_map),
        "n_ignored": n_ignored,
        "n_float_noise": d["overall"]["float_noise_cells"],  # cells equal only after float rounding
        "id_map": id_map,  # {sim_id: real_id} — reused by response_diff to reconcile generated ids

        "per_store": {
            s: {"entity_recall": v["entity"]["recall"], "entity_precision": v["entity"]["precision"],
                "entity_f1": v["entity"]["f1"],
                "field_recall": v["field"]["recall"], "field_precision": v["field"]["precision"],
                "leaf_recall": v["leaf"]["recall"], "leaf_precision": v["leaf"]["precision"],
                "field_accuracy": v["field_accuracy"],  # conditional
                "dropped": len(v["missing"]),
                "extra_write": len(cps.get(s, {}).get("extra_write", [])),
                "fabricated": len(cps.get(s, {}).get("fabricated", [])),
                "bad_field": len(v["mismatches"]),
                # Cells forgiven as float noise (⊆ correct, never a failure) — carried into
                # results.json so the report can label them instead of absorbing them into matches.
                "float_noise": v["field"].get("noise", 0)}
            for s, v in d["per_store"].items()
        },
    }


def _harness_status() -> dict[str, Any]:
    """GET the harness's ``/api/v1/simulation`` (via ``SIM_MCP_URL``), or ``{}`` if unset or
    unreachable. Best-effort guardrail — the sim replay surfaces real connection errors."""
    url = os.environ.get("SIM_MCP_URL")
    if not url:
        return {}
    parts = urlsplit(url)
    base = urlunsplit((parts.scheme, parts.netloc, "", "", ""))
    try:
        with urllib.request.urlopen(f"{base}/api/v1/simulation", timeout=5) as r:
            d = json.loads(r.read().decode())
            return d if isinstance(d, dict) else {}
    except Exception:  # noqa: BLE001 — guardrail only
        return {}


def _active_harness_skill() -> Optional[str]:
    """Name of the skill currently active on the harness, or None."""
    return _harness_status().get("name")


# Conditions identified by the harness's two component toggles. `full` is the METHOD. Naming them
# here (rather than in a runner script) means the condition is a property of what the harness was
# serving, not of how the run was invoked.
#
# no_state/no_skill are RETIRED — each changed two variables at once (the store AND its data; the
# contract AND the response-shape description), so their gaps were unattributable. Kept in the map so
# an archived run still reads back under its own name rather than being relabeled. See docs/plans/20.
CONDITIONS = {(True, True): "full", (True, False): "no_state",
              (False, True): "no_skill", (False, False): "spec_only"}

#: Conditions that are a SKILL VARIANT rather than a toggle setting, keyed by the skill-name suffix
#: that identifies them. They run the FULL machinery — same toggles as `full` — and differ only in
#: what the attached skill's SKILL.md says, which is exactly what makes them one-variable ablations.
#: Both carry identical schema.json/db.json to the parent (scripts/make_min_skill.py verifies the
#: bytes), so the store and the seed world are held constant:
#:
#:   -minskill   REDUCED — behavioural contract removed (derivations, errors, idempotency, empty
#:               results, generation rules), request/response SHAPE kept.
#:   -bareskill  MINIMAL — additionally removes the shape description, because the agent can already
#:               read api.json (OpenAPI) and schema.json (JSON Schema) from the skill dir. What is
#:               left is only what the spec cannot supply: operation → collection routing.
#:
#: Nested by construction: bareskill's cut is a superset of minskill's, so the rows read as a ladder.
#:
#: Toggles cannot distinguish these from `full`, so the skill NAME is the discriminator. Read off the
#: harness like everything else here, for the same reason: a run's label must come from what served
#: it, never from what the invocation claimed.
#:   -nullskill  FLOOR — the body is gone entirely: front matter, title, and one line pointing at
#:               schema.json. `use_skill` is still True, so the skills middleware, the readable
#:               filesystem and the multi-step agent graph are identical to `full` — the only rung
#:               that holds the skill MECHANISM constant while its CONTENT goes to ~zero.
#:   -noschema   DIAGNOSTIC, not a ladder rung. `-nullskill` minus the agent-readable
#:               schema.json (its harness runs with HARNESS_ABLATION_WITHHOLD_SCHEMA=1, and the
#:               skill drops the pointer so it does not reference a file it cannot read). The
#:               ladder holds schema.json CONSTANT across every rung, so it cannot attribute
#:               anything to it — yet the schema names all nine Order mutation fields, describes
#:               each, and enumerates the status values, which is most of a behavioural contract.
#:               This asks what remains when structure must be discovered by querying the store.
#:               The store itself is unaffected: StoreRegistry and read_schema both load from the
#:               original skill dir, so only the agent's readable copy is withheld.
#:   -fullnoschema  DIAGNOSTIC. The fourth cell of contract(full|minimal) x schema(read|withheld):
#:               `full`'s contract body byte-for-byte, schema withheld. `full` states its own field
#:               names and types (23 mentions of exchange_items, 35 of payment_history), so it is
#:               self-contained and the withholding leaves nothing dangling. Together with
#:               `-noschema` this separates REDUNDANT from COMPLEMENTARY: if the full contract
#:               survives without the schema while the 281-byte one does not, prose substitutes for
#:               structure and only looks worthless when the schema is also present.
SKILL_VARIANT_CONDITIONS = {"-minskill": "minimal_skill", "-bareskill": "bare_skill",
                            "-nullskill": "null_skill", "-noschema": "no_schema",
                            "-fullnoschema": "full_no_schema",
                            "-behav": "behaviour_only"}


def _condition_of(components: dict[str, Any], active_skill: Optional[str]) -> str:
    """Condition name for the harness's toggles + attached skill.

    A skill variant wins over the toggle-derived name: `tau2-retail-minskill` on a fully-enabled
    harness is `minimal_skill`, not `full`. Without this a variant run would file itself under
    `full` and be compared against the method as if it WERE the method.
    """
    base = CONDITIONS[(bool(components["skill"]), bool(components["state"]))]
    if base == "full" and active_skill:
        for suffix, name in SKILL_VARIANT_CONDITIONS.items():
            if active_skill.endswith(suffix):
                return name
    return base


#: Every condition name a config may declare.
ALL_CONDITIONS = set(CONDITIONS.values()) | set(SKILL_VARIANT_CONDITIONS.values())


def _harness_sampling() -> Optional[dict[str, Any]]:
    """The decoding parameters the harness is serving, or None if it doesn't report them.

    Read from the harness for the same reason ``_harness_condition`` is: a determinism study's
    whole premise is that two runs differed ONLY in temperature, and if that value came from the
    invocation rather than from the process, a run launched against the wrong harness would be
    filed under the temperature it was *supposed* to have. A ``temperature`` of None means the
    harness could not read its own config — reported as unknown, never assumed greedy.
    """
    s = _harness_status().get("sampling")
    return s if isinstance(s, dict) else None


def _harness_condition() -> Optional[dict[str, Any]]:
    """Which configuration the harness is serving, read from its own status endpoint.

    Returns ``{"condition", "skill", "state"}``, or None when the harness predates the
    ``components`` field (then we cannot know, and guessing `full` would silently label an
    ablation as the method).

    Read from the harness rather than passed in by the caller: the run's label then cannot
    disagree with what actually produced it. A mislabeled baseline is worse than an unlabeled
    one — it gets compared against the method as if it were the method.
    """
    status = _harness_status()
    comp = status.get("components")
    if not isinstance(comp, dict) or "skill" not in comp or "state" not in comp:
        return None
    sk, st = bool(comp["skill"]), bool(comp["state"])
    # The attached skill's NAME is part of the identification: a skill-variant condition
    # (`minimal_skill`) carries the same toggles as `full` and is only distinguishable by it.
    return {
        "condition": _condition_of(comp, status.get("name")),
        "skill": sk,
        "state": st,
        "active_skill": status.get("name"),
    }


def _resume_rows(out_dir: Path, tasks: list) -> dict[str, dict]:
    """Already-scored rows in ``out_dir``, keyed by task id — the resume set.

    Exists because the LLM gateway intermittently hangs on a single ``/chat/completions`` call and
    never returns (visible in the harness log as ``Retrying request to /chat/completions`` followed by
    silence; observed gaps of 17-95 minutes). Nothing in the chain times out, so the run stalls
    indefinitely and has to be killed. Without resume that costs every task already paid for — at 104
    tasks, most of an hour and the tokens with it.

    A row is only written after its task is fully scored (see the ``row.json`` write in the task
    loop), so a row's presence means that task needs no further LLM calls. A task killed mid-flight
    has states on disk but no row, and is correctly re-run rather than half-trusted.

    Rows whose task is not in this run's task set are ignored: resuming into a directory captured for
    a different selection would silently mix two samples.
    """
    wanted = {t[0] for t in tasks}
    found: dict[str, dict] = {}
    tasks_dir = out_dir / "tasks"
    if not tasks_dir.is_dir():
        return found
    for p in sorted(tasks_dir.iterdir()):
        if p.name not in wanted:
            continue
        row_file = p / "row.json"
        if not row_file.is_file():
            continue
        try:
            row = json.loads(row_file.read_text())
        except Exception:  # noqa: BLE001 — a truncated row is a partial write; re-run that task
            continue
        if not (isinstance(row, dict) and row.get("task_id") == p.name):
            continue
        # A row is not enough: the HTML report reads each task's drill-down from `final/*.json` on
        # disk, so resuming a row whose files are gone yields a run where results.json is complete
        # while the report says "not scored" for that task. Require the artifacts too, and re-run the
        # task when they are absent — a re-run costs one task, a report that disagrees with its own
        # numbers costs trust in the whole run.
        if row.get("diff") is not None and not (p / "final").is_dir():
            continue
        found[p.name] = row
    if found:
        print(f"  RESUME: {len(found)}/{len(wanted)} task(s) already scored in {out_dir.name} "
              f"— reusing, running the remaining {len(wanted) - len(found)}")
    return found


def _prior_cost(task_dir: Path) -> dict[str, Any]:
    """The cost block a previous live run persisted for this task, or ``{}``.

    Read from ``row.json`` because cost is measured at replay time and is not recoverable from
    the dumped states: a recompute that rebuilt rows without it would report a run as free.
    """
    try:
        prior = json.loads((task_dir / "row.json").read_text())
        cost = prior.get("cost")
        return cost if isinstance(cost, dict) else {}
    except Exception:  # noqa: BLE001 — a run captured before cost accounting simply has none
        return {}


def _read_s0(task_dir: Path) -> Optional[tuple[dict, dict]]:
    """``(real_S0, sim_S0)`` from a resumed task's dumped states, or None if either is absent.

    The seed check is computed once per run from the first task that has both sides. On a resumed run
    that task may never be replayed, so S0 is read back from disk instead — otherwise a resumed run
    would report no seed check at all and read as if the seed had never been verified.
    """
    try:
        real = json.loads((task_dir / "real" / "step-00.json").read_text())
        sim = json.loads((task_dir / "sim" / "step-00.json").read_text())
    except Exception:  # noqa: BLE001 — absent or unreadable: caller falls through to a live capture
        return None
    return (real, sim) if isinstance(real, dict) and isinstance(sim, dict) else None


# --------------------------------------------------------------------------
# Telecom: per-task seed (PUT), real phone, mirror-then-stock-sync, tau2 grading
# --------------------------------------------------------------------------
# Telecom cannot use the MCP replay pair above: every task carries its own initial state (seeded
# into the harness by PUT /database), and the customer's gold calls run on the real phone with the
# agent DB mirrored from the sim between calls. The Phase 1 replay (tau2_kit/telecom/replay.py)
# does all of that and grades each side with tau2's own assertions; this section adapts its result
# to the [S0, Sn] / [{tool, args, response}] shapes the existing diffs and reports read.


def _is_telecom(domain: Optional[str]) -> bool:
    return domain == "telecom"


def _telecom_expected_sim(skill: str) -> str:
    """The name the harness was started with for ``skill`` (what ``GET /simulation`` reports):
    the skill name without a pinned generation stamp — ablations keep their suffix."""
    from .state_transform import _split_generation

    return _split_generation(skill)[0]


def _telecom_backend(url: str, task_id: str, run_id: str, expected_sim: str):
    """The sim backend for one telecom task (module-level so tests can substitute it)."""
    from simulation_evaluation.tau2_kit.telecom.sim_backend import HarnessBackend

    return HarnessBackend(url, task_id=task_id, run_id=run_id, expected_sim=expected_sim)


def _telecom_outcome(real: Any, sim: Any) -> dict[str, Any]:
    """Row fields from the two telecom ``ReplayResult``s (``sim`` None when it never ran).

    Unscored tasks — real pipeline_error, a failed control (real reward != 1.0), a sim
    pipeline_error (transport / seed) — set ``real_error`` / ``sim_error``, the existing
    mechanism: the caller then skips their diffs, so ``_summarize`` / ``summarize_responses``
    exclude them and ``tasks_incomplete`` counts them. ``sim_state_invalid`` stays SCORED, so it
    is NOT a ``sim_error`` (that would count it as an excluded replay error): it is recorded in
    ``status_sim`` / ``sim_invalid`` and graded reward 0.
    """
    from simulation_evaluation.tau2_kit.telecom.replay import unscored_reason

    out: dict[str, Any] = {
        "status_real": real.status,
        "status_sim": sim.status if sim is not None else None,
        "grade_real": real.grade,
        "grade_sim": sim.grade if sim is not None else None,
        "seed_ok": sim.seed_ok if sim is not None else None,
        "sim_invalid": None,
        "real_error": None,
        "sim_error": None,
    }
    reason = unscored_reason(real, sim)
    if reason and reason.startswith("real_"):
        out["real_error"] = f"{real.status}: {real.error}"
    elif reason == "control_failed":
        out["real_error"] = f"control_failed: reward={(real.grade or {}).get('reward')}"
    elif reason == "sim_pipeline_error":
        out["sim_error"] = f"pipeline_error: {sim.error}"
    if sim is not None and sim.status == "sim_state_invalid":
        out["sim_invalid"] = sim.error
        out["grade_sim"] = {"reward": 0.0, "env_assertions": [], "action_ok": None,
                            "error": f"sim_state_invalid: {sim.error}"}
    return out


def _telecom_replay(task: Any, skill: str, sim_url: str, run_id: str, task_dir: Path,
                    row: dict[str, Any], cost: dict[str, Any]):
    """Replay one telecom task on both sides; fill ``row``; return the diff inputs
    ``(real_states, real_responses, sim_states, sim_responses)`` — all None when unscored."""
    from dataclasses import asdict

    from simulation_evaluation.tau2_kit.telecom.replay import (
        ReplayResult, harness_mapping, replay_real as t_replay_real, replay_sim as t_replay_sim,
        to_fidelity_shapes,
    )

    def dump(side: str, res: Any) -> tuple[Optional[list], list]:
        states, responses = to_fidelity_shapes(res)
        d = task_dir / side
        d.mkdir(parents=True, exist_ok=True)
        (d / "replay.json").write_text(json.dumps(asdict(res), indent=2, default=str))
        if states:
            _dump_states(d, states)
        (d / "responses.json").write_text(json.dumps(responses, indent=2, default=str))
        return states, responses

    with cm.timed(cost, "real_replay_s"):
        try:
            real = t_replay_real(task)
        except Exception as exc:  # noqa: BLE001 — one task must not crash the run
            real = ReplayResult(task_id=task.id, side="real", status="pipeline_error", error=repr(exc))
    real_states, real_responses = dump("real", real)
    row["real_steps"] = len(real_states or [])

    sim = None
    sim_states = sim_responses = None
    if real.status == "ok" and (real.grade or {}).get("reward") == 1.0:
        # Only a valid control is worth the simulator's tokens: a failed one is unscored anyway.
        cm.reset_harness_usage(sim_url)
        usage_before = cm.harness_usage(sim_url)
        backend = None
        with cm.timed(cost, "sim_replay_s"):
            try:
                backend = _telecom_backend(sim_url, task.id, run_id, _telecom_expected_sim(skill))
                sim = t_replay_sim(task, backend, harness_mapping(skill))
            except Exception as exc:  # noqa: BLE001 — transport/connection: infra, not infidelity
                sim = ReplayResult(task_id=task.id, side="sim", status="pipeline_error", error=repr(exc))
            finally:
                if backend is not None:
                    backend.close()
        cost.update(cm.priced_usage(cm.usage_delta(usage_before, cm.harness_usage(sim_url))))
        sim_states, sim_responses = dump("sim", sim)
        row["sim_steps"] = len(sim_states or [])

    row.update(_telecom_outcome(real, sim))
    if row["real_error"] or row["sim_error"]:
        return None, None, None, None
    return real_states, real_responses, sim_states, sim_responses


def _telecom_seed_check(rows: list[dict]) -> dict[str, Any]:
    """Telecom's seed check: every task is seeded by its own PUT and verified inside
    ``replay_sim``, so the run-level check is the AND of the per-task ones. Tasks whose sim
    never ran (failed control) carry ``seed_ok`` None and do not count either way."""
    failed = [r["task_id"] for r in rows if r.get("seed_ok") is False]
    ok = not failed
    return {"per_task": True, "ok": ok, "seed_ok": ok, "failed": failed}


def _telecom_summary(rows: list[dict]) -> dict[str, int]:
    """Telecom solve counts: ``solve_real`` = tasks whose control (real replay) earned reward 1.0;
    ``n_scored`` = tasks with no real/sim pipeline error or failed control; ``solve_sim`` = scored
    tasks the sim side solved (sim_state_invalid counts as unsolved)."""
    reward = lambda g: (g or {}).get("reward")  # noqa: E731
    scored = [r for r in rows if not r.get("real_error") and not r.get("sim_error")]
    return {
        "n_scored": len(scored),
        "solve_real": sum(1 for r in rows if reward(r.get("grade_real")) == 1.0),
        "solve_sim": sum(1 for r in scored if reward(r.get("grade_sim")) == 1.0),
        "n_sim_state_invalid": sum(1 for r in scored if r.get("status_sim") == "sim_state_invalid"),
    }


def run_fidelity(cfg: EvalConfig) -> Path:
    """Replay each task's gold actions into the real env and the sim, dump every step's
    state for both, then (by default) transform the real final state into the sim schema
    shape and diff it against the sim final state.

    Real and sim are replayed independently per task, so a failure on one side (e.g. the
    harness being down) still preserves the other side's states. The diff is skipped — and
    the run still succeeds — when ``cfg.diff`` is off, the domain has no transform, or a
    side is missing. Output layout:
    ``<out>/tasks/<id>/{actions.json, real/step-NN.json, sim/step-NN.json, final/*.json}``.
    """
    # Pick the skill: explicit config 'skill' wins; else default to whatever skill the harness is
    # actively serving (so a config need not name it); else fall back to tau2-<domain> (legacy).
    active = _active_harness_skill()
    skill = cfg.skill or active or (f"tau2-{cfg.domain}" if cfg.domain else None)
    if not skill:
        raise ValueError(
            "can't determine the skill: set 'skill' in the config, or point SIM_MCP_URL at a "
            "harness serving a skill, or set 'domain'."
        )
    domain = cfg.domain or domain_of(skill)   # tau2 real env; overlay is keyed by skill
    cfg.skill, cfg.domain = skill, domain      # persist resolved values → config.used.json (report/recompute read them)

    # Guardrail: if the config PINNED a skill, it must match what the harness is serving — else the
    # sim half is compared against the wrong world (the silent-nan trap). When skill was auto-detected
    # from the harness, this is trivially satisfied.
    if active is not None and active != skill:
        raise RuntimeError(
            f"harness is serving skill {active!r}, but this eval is for {skill!r}. "
            f"Activate {skill!r} on the harness (POST /api/v1/simulation/start) and retry."
        )

    ids, num = _select(cfg)
    tasks = gold_actions(domain, ids, num, writes_only=cfg.writes_only, task_split=cfg.task_split)
    telecom = _is_telecom(domain)
    telecom_tasks: dict[str, Any] = {}
    if telecom:
        # The full tau2 Task (initial state + user gold calls): the telecom replay needs both.
        from tau2.runner import get_tasks

        wanted = {t[0] for t in tasks}
        telecom_tasks = {str(t.id): t for t in get_tasks(task_set_name=domain, task_split_name=cfg.task_split,
                                                          task_ids=list(wanted), num_tasks=None)}
    do_diff = cfg.diff and has_transform(skill)
    # The harness this run talks to — same default replay_sim uses, resolved once so the usage
    # reads and the replays cannot end up pointed at different processes.
    sim_url = os.environ.get("SIM_MCP_URL", "http://localhost:8086/mcp/sse")

    # Which configuration the harness is serving. `full` (both components on) is the METHOD; the
    # other three each remove a component from it. Read from the harness rather than passed in, so
    # a run's label cannot disagree with what actually produced it — a mislabeled baseline is worse
    # than an unlabeled one, because it gets compared against the method as if it were the method.
    condition = _harness_condition()
    cond_name = (condition or {}).get("condition", "full")

    # Sampling, same treatment. A temperature>0 run measures a DIFFERENT thing than a greedy one
    # (the spread of the simulator, not its central value), so the two must not pool. It is
    # recorded from the harness, verified against the config when the config declares one, and
    # given its own directory level below.
    sampling = _harness_sampling()
    live_temp = (sampling or {}).get("temperature")

    # A config may DECLARE which condition it is for. Then it is a precondition, not a label: the
    # harness must actually be serving that configuration. Without this check a config named
    # `spec_only` run against a normally-started harness would quietly produce a `full` run under
    # that name — the one error that corrupts a comparison rather than just failing it.
    if cfg.condition:
        if cfg.condition not in ALL_CONDITIONS:
            raise ValueError(
                f"unknown condition {cfg.condition!r}; expected one of {sorted(ALL_CONDITIONS)}"
            )
        if condition is None:
            raise RuntimeError(
                f"config expects condition {cfg.condition!r}, but the harness does not report its "
                f"components (upgrade the harness, or drop `condition` from the config)."
            )
        if condition["condition"] != cfg.condition:
            # The fix differs by KIND of condition: a skill-variant mismatch means the wrong skill is
            # attached (an HTTP swap), a toggle mismatch means the wrong process (a restart). Naming
            # the wrong remedy sends you to restart a harness whose toggles were fine all along.
            if cfg.condition in set(SKILL_VARIANT_CONDITIONS.values()):
                suffix = next(s for s, n in SKILL_VARIANT_CONDITIONS.items() if n == cfg.condition)
                remedy = (
                    f"{cfg.condition!r} is a skill variant: the harness must have a skill ending "
                    f"{suffix!r} attached (it has {condition.get('active_skill')!r}). "
                    f"Run `just fid <domain> <entry> {cfg.condition}`, which attaches it."
                )
            else:
                remedy = (
                    f"Start the harness with HARNESS_ABLATION_SKILL/HARNESS_ABLATION_STATE set for "
                    f"{cfg.condition!r} — `just harness-grid up {cfg.condition}`."
                )
            raise RuntimeError(
                f"config expects condition {cfg.condition!r}, but the harness is serving "
                f"{condition['condition']!r} (skill={condition['skill']}, state={condition['state']}, "
                f"active_skill={condition.get('active_skill')!r}). {remedy}"
            )

    # Same precondition for temperature. Compared with a tolerance because it survives a JSON
    # round-trip as a float; anything coarser than 1e-6 would let 0.7 and 0.700001 read as
    # different harnesses, and anything looser would let 0.0 and 0.1 read as the same one.
    if cfg.temperature is not None:
        if live_temp is None:
            raise RuntimeError(
                f"config expects temperature {cfg.temperature}, but the harness does not report "
                f"its sampling parameters (upgrade the harness, or drop `temperature` from the "
                f"config). Filing a sampled run as greedy would invalidate the comparison."
            )
        if abs(float(live_temp) - float(cfg.temperature)) > 1e-6:
            raise RuntimeError(
                f"config expects temperature {cfg.temperature}, but the harness is serving "
                f"{live_temp}. Start a harness with HARNESS_LLM_TEMPERATURE={cfg.temperature} "
                f"(see `just harness-grid up vary`), or drop `temperature` from the config."
            )

    if cfg.out:
        out_dir = Path(cfg.out)
    else:
        stamp = datetime.now().strftime("%Y-%m-%d-%H%M%S")
        # Condition is a path level, so every run of one condition accumulates in one place and a
        # `full` run files itself beside the ablations rather than in a separate tree.
        #
        # A sampled run gets a further level (`full/t0.7/<stamp>`). Without it, repeats of a
        # variance study would land in the same directory as the greedy runs of that condition, and
        # `abl-report`, which globs a condition's timestamps, would average a sampled spread into
        # the method's headline number. Greedy runs keep the original two-level path, so nothing
        # already on disk moves.
        parts = [cond_name] if not live_temp else [cond_name, f"t{live_temp:g}"]
        # Keyed by GENERATION, with ablations nested inside their parent's draw — the same shape as
        # skills-store and eval-skills. A run therefore records which draw it scored against, and a
        # ladder's cells live together instead of scattered across sibling directories.
        out_dir = (PROJECT_ROOT / "artifacts" / "taubench" / artifact_subpath(skill)
                   / "evals" / "fidelity" / Path(*parts) / stamp)
    out_dir.mkdir(parents=True, exist_ok=True)
    # `used` is the config PLUS the measured condition — the provenance both reports read. Written
    # here and reused for results.json below so the two cannot disagree.
    used = cfg.to_dict()
    if condition is not None:
        used["ablation"] = condition
    # What the harness was ACTUALLY sampling at, beside what the config asked for. The analysis
    # groups repeats by this value, so it has to be the measured one.
    if sampling is not None:
        used["sampling"] = sampling
    (out_dir / "config.used.json").write_text(json.dumps(used, indent=2))  # provenance

    diff_state = "on (touched entities)" if do_diff else ("off (no transform)" if cfg.diff else "off (--no-diff)")
    rows = []
    print(f"\nFidelity — {skill} (real: {domain}) — {len(tasks)} tasks  (diff: {diff_state})\n")
    if do_diff:
        print(_DIFF_HDR)
    else:
        print(f"  {'task':<5} {'acts':>4} {'real':>4} {'sim':>4}  notes")
    seed_s0: Optional[tuple[dict, dict]] = None  # first (real_S0, sim_S0); seed is constant per run
    done = _resume_rows(out_dir, tasks) if cfg.out else {}
    for task_id, actions, init_actions, init_data in tasks:
        task_dir = out_dir / "tasks" / task_id
        # RESUME: a task with a persisted row is already scored — reuse it instead of paying for it
        # again. Only when `out` is pinned: without it every run gets a fresh timestamped directory,
        # so there is nothing to resume into and this is a no-op.
        if task_id in done:
            rows.append(done[task_id])
            if seed_s0 is None and do_diff:
                s0 = _read_s0(task_dir)
                if s0 is not None:
                    seed_s0 = s0
            _print_row(done[task_id], do_diff)
            continue
        task_dir.mkdir(parents=True, exist_ok=True)
        (task_dir / "actions.json").write_text(json.dumps(actions, indent=2))  # interprets step-NN
        row: dict[str, Any] = {
            "task_id": task_id,
            "n_actions": len(actions),
            "real_steps": 0,
            "sim_steps": 0,
            "real_error": None,
            "sim_error": None,
            "response_error": None,  # transport/provider failure inside a response → excluded from fidelity
            "diff": None,
            "diff_skipped": None,
            "diff_error": None,
            "responses": None,        # response-fidelity diff (tool returns); see diff_responses
            # What this task COST: wall-clock per phase + the simulator's token bill. Fidelity
            # runs no agent, so every token here is the harness's — see eval/cost_meter.py.
            "cost": {},
        }
        cost: dict[str, Any] = row["cost"]
        # Capture each side separately so one failing doesn't discard the other's states.
        real_states = sim_states = None
        real_responses = sim_responses = None
        real_resp_err = sim_resp_err = None
        task_watch = cm.Stopwatch.started()
        if telecom:
            real_states, real_responses, sim_states, sim_responses = _telecom_replay(
                telecom_tasks[task_id], skill, sim_url, out_dir.name, task_dir, row, cost)
            real_resp_err = _response_error(real_responses)
            sim_resp_err = _response_error(sim_responses)
        else:
            try:
                with cm.timed(cost, "real_replay_s"):
                    real_states, real_responses = replay_real(domain, actions, init_actions, init_data)
                _dump_states(task_dir / "real", real_states)  # [S0, S1, ..., Sn]
                (task_dir / "real" / "responses.json").write_text(json.dumps(real_responses, indent=2, default=str))
                row["real_steps"] = len(real_states)
                real_resp_err = _response_error(real_responses)
            except Exception as exc:  # noqa: BLE001 — record, keep going
                row["real_error"] = repr(exc)
            try:
                # Zero the harness's usage counter so the read after the replay IS this task's bill,
                # and take an opening reading anyway: on a harness too old to support the reset the
                # counter keeps running, and the before/after difference still gives the right answer.
                cm.reset_harness_usage(sim_url)
                usage_before = cm.harness_usage(sim_url)
                # out_dir.name is this run's own identifier (timestamped, unique), so the
                # harness's traces carry the same id as the folder holding these results.
                with cm.timed(cost, "sim_replay_s"):
                    sim_states, sim_responses = replay_sim(
                        actions, init_actions, task_id=task_id, run_id=out_dir.name
                    )
                _dump_states(task_dir / "sim", sim_states)
                (task_dir / "sim" / "responses.json").write_text(json.dumps(sim_responses, indent=2, default=str))
                row["sim_steps"] = len(sim_states)
                sim_resp_err = _response_error(sim_responses)
            except Exception as exc:  # noqa: BLE001 — record, keep going
                row["sim_error"] = repr(exc)
            # Read the counter even when the replay raised: a task that died at action 6 of 9 still
            # spent what it spent, and dropping that would make a run's total quietly too low.
            cost.update(cm.priced_usage(cm.usage_delta(usage_before, cm.harness_usage(sim_url))))
        # A transport error in either side's responses means the task didn't truly run (infra, not
        # infidelity). Recorded with the side so the report can exclude it from the aggregate.
        if sim_resp_err or real_resp_err:
            row["response_error"] = f"sim: {sim_resp_err}" if sim_resp_err else f"real: {real_resp_err}"

        if do_diff and seed_s0 is None and real_states and sim_states:
            seed_s0 = (real_states[0], sim_states[0])  # capture S0 once for the seed check

        # Transform real→sim and diff against sim — only when asked and both sides exist.
        if not do_diff:
            row["diff_skipped"] = "disabled" if not cfg.diff else "no_transform"
        elif not (real_states and sim_states):
            row["diff_skipped"] = "sim_missing" if not sim_states else "real_missing"
        else:
            try:
                with cm.timed(cost, "diff_s"):
                    row["diff"] = _diff_final(skill, task_dir, real_states, sim_states,
                                              response_error=row["response_error"],
                                              actions=actions)
            except Exception as exc:  # noqa: BLE001 — record, keep states
                row["diff_error"] = repr(exc)

        # Response fidelity — compare the tool RETURNS the agent observed, per gold call.
        # Independent of the state diff (works even with --no-diff), but reuses the state
        # diff's id_map to reconcile server-generated ids when a transform produced one.
        if real_responses is not None and sim_responses is not None:
            id_map = row["diff"].get("id_map", {}) if isinstance(row.get("diff"), dict) else {}
            row["responses"] = diff_responses(
                real_responses, sim_responses, volatile_field_names(skill), id_map)

        task_watch.stop()
        # The task total, not the sum of the phases: it also carries the response diff and the
        # per-step state dumps, and the gap between it and the phases is exactly that overhead.
        cost["task_s"] = task_watch.seconds

        rows.append(row)
        # Persist the row the moment it is scored, so an interrupted run can resume from it. Written
        # per task rather than once at the end because the failure this exists for — the LLM gateway
        # hanging mid-run, see `_resume_rows` — kills the process before the end is reached.
        (task_dir / "row.json").write_text(json.dumps(row, indent=2, default=str))
        _print_row(row, do_diff)

    # What each task WAS, in words → tasks/<id>/task.json, for the report's per-task brief. Best
    # effort: a run whose task set can't be re-read still has all its states and scores.
    try:
        dump_task_briefs(out_dir, domain, cfg.task_split)
    except Exception as exc:  # noqa: BLE001 — cosmetic; never fail a captured run over it
        print(f"  (task briefs unavailable: {exc!r})")

    # Seed (S0) sanity — computed ONCE (the seed is identical for every task). Telecom seeds each
    # task by its own PUT, verified inside its replay: the run's check is the AND of those.
    if telecom:
        seed_check = _telecom_seed_check(rows)
    else:
        seed_check = _seed_check(skill, *seed_s0) if (do_diff and seed_s0 is not None) else None
    if seed_check is not None:
        (out_dir / "seed_check.json").write_text(json.dumps(seed_check, indent=2, default=str))

    summary = _summarize(rows)
    if telecom:
        summary.update(_telecom_summary(rows))
    response_summary = summarize_responses(rows)
    # results.json is a strict superset of the old manifest.json (config + rows + summary + seed_check)
    (out_dir / "results.json").write_text(json.dumps(
        {"config": used, "summary": summary, "response_summary": response_summary,
         "seed_check": seed_check, "rows": rows},
        indent=2, default=str))
    _write_html_report(out_dir)          # state view → results.html
    _write_response_html_report(out_dir)  # response view → responses.html (cross-linked)
    _write_trace_report(out_dir)          # simulator's inner tool calls → trace.{jsonl,html}
    _print_response_summary(response_summary)
    print(f"\n  saved: {out_dir}")
    print("  layout: tasks/<id>/{actions.json, task.json, {real,sim}/{step-NN.json,responses.json},"
          " final/*.json} + seed_check.json + results.{json,html} + responses.html"
          + (" + trace.{jsonl,html}" if (out_dir / "trace.html").exists() else ""))
    if do_diff and summary["n_diffed"]:
        print(f"  compared {summary['n_diffed']} tasks ({summary['n_touched_tasks']} changed the DB)")
        print(f"  MICRO (pooled, paper) — entity R/P/F1 "
              f"{summary['micro_entity_recall']:.4f}/{summary['micro_entity_precision']:.4f}/{summary['micro_entity_f1']:.4f} · "
              f"field R/P/F1 "
              f"{summary['micro_field_recall']:.4f}/{summary['micro_field_precision']:.4f}/{summary['micro_field_f1']:.4f} · "
              f"leaf R/P/F1 "
              f"{summary['micro_leaf_recall']:.4f}/{summary['micro_leaf_precision']:.4f}/{summary['micro_leaf_f1']:.4f}")
        print(f"  macro (per-task mean) — entity R/P/F1 "
              f"{summary['mean_entity_recall_touched']:.4f}/{summary['mean_entity_precision_touched']:.4f}/{summary['mean_entity_f1_touched']:.4f} · "
              f"field R/P/F1 "
              f"{summary['mean_field_recall_touched']:.4f}/{summary['mean_field_precision_touched']:.4f}/{summary['mean_field_f1_touched']:.4f} "
              f"(prec excl. {summary['n_field_vacuous_precision']} vacuous 0/0) | cond.field_acc {summary['mean_field_accuracy_touched']:.4f}")
        print(f"  {summary['tasks_with_divergence']} task(s) diverged — "
              f"dropped {summary['total_dropped']}, extra-write {summary['total_extra_write']}, "
              f"fabricated {summary['total_fabricated']}, bad-field {summary['total_bad_field']}")
        # Cross-check, not a verdict: stricter than `faithful` (it also covers untouched entities), so
        # the gap counts tasks that agree only via our declared concessions — print it beside the hash.
        print(f"  db-hash (full state, tau2-style) matched on "
              f"{summary['tasks_db_hash_match']}/{summary['n_touched_tasks']} write-bearing tasks"
              f" ({summary['tasks_faithful_not_hashed']} faithful without a hash match)")
        if summary.get("tasks_response_error"):
            print(f"  ⚠ {summary['tasks_response_error']} task(s) returned a transport/provider error "
                  f"(e.g. Connection error) — excluded from the aggregate (infra, not infidelity)")
        if summary.get("tasks_incomplete"):
            print(f"  ⚠ {summary['tasks_incomplete']} task(s) had a replay error — "
                  f"excluded from the fidelity aggregate (harness availability, not infidelity)")
    cs = summary.get("cost") or {}
    if (cs.get("task_s") or {}).get("total") is not None:
        tok, usd, wall = cs.get("sim_total_tokens") or {}, cs.get("sim_cost_usd") or {}, cs["task_s"]
        line = f"  cost: {wall['total'] / 60:.1f} min wall ({wall.get('mean', 0):.1f}s/task)"
        if tok.get("total") is not None:
            line += (f" · sim {tok['total']:,} tokens ({tok.get('mean', 0):,.0f}/task,"
                     f" med {tok.get('median', 0):,.0f})")
        if usd.get("total") is not None:
            line += f" · ${usd['total']:.4f}"
        # Say what is NOT measured rather than printing a total that quietly excludes tasks.
        if cs.get("n_missing_sim_tokens"):
            line += f"  ⚠ {cs['n_missing_sim_tokens']} task(s) unmeasured (no harness usage endpoint?)"
        elif cs.get("n_missing_sim_cost"):
            line += f"  ⚠ {cs['n_missing_sim_cost']} task(s) unpriced (unknown model)"
        print(line)

    if seed_check is not None and seed_check.get("per_task"):
        print(f"  seed S0 sanity (per task): "
              + ("all seeds verified" if seed_check["ok"] else
                 f"⚠ SEED FAILED on {len(seed_check['failed'])} task(s) — excluded as pipeline errors: "
                 f"{seed_check['failed']}"))
        if telecom:
            print(f"  telecom: {summary['n_scored']}/{summary['n_tasks']} scored · solve real "
                  f"{summary['solve_real']}/{summary['n_tasks']} · solve sim {summary['solve_sim']}/{summary['n_scored']}"
                  f" · {summary['n_sim_state_invalid']} sim_state_invalid")
    elif seed_check is not None:
        clean = seed_check["seed_ok"]
        # Report entity overlap, NOT the conditional field_accuracy: the latter is 0/0 = 1.0 when
        # no entity matched, so it printed "1.0000" on a completely unseeded sim.
        print(f"  seed S0 sanity: entity_overlap {seed_check['entity_overlap']:.4f} "
              f"field_recall {seed_check['field_recall']:.4f} "
              f"hash_match={'Y' if seed_check['hash_match'] else 'N'}"
              + ("" if clean else f"  ⚠ SEED DIVERGENCE ({seed_check['only_in_real']} entities missing "
                                  f"from sim, {seed_check['only_in_sim']} extra) — the sim DB is not the "
                                  f"eval seed; fidelity numbers below are MEANINGLESS. Run "
                                  f"`just push-db <skill>` and re-capture. See seed_check.json"))
    return out_dir


def recompute_fidelity(run_dir: str | Path) -> Path:
    """Re-run ONLY the diff/scoring phase over an existing run's dumped states — no replay,
    no harness, no LLM, no cost.

    A fidelity run has two phases: (1) replay into real + sim and dump every step's state
    (the expensive part — needs the harness up), and (2) transform + diff those states. This
    redoes ONLY phase 2 over the states already on disk, so after changing the diff logic you
    can re-score captured runs in seconds instead of re-replaying. For each task it reloads
    ``real/step-NN.json`` + ``sim/step-NN.json`` and calls the SAME ``_diff_final`` the live
    run uses (rewriting ``final/*.json`` in place), then rebuilds ``seed_check.json`` and
    ``results.{json,html}``. The raw per-step state dumps are inputs and are never modified;
    only the derived diff/report files are regenerated. Domain comes from ``config.used.json``.
    """
    run_dir = Path(run_dir)
    cfg_raw = json.loads((run_dir / "config.used.json").read_text()) if (run_dir / "config.used.json").exists() else {}
    skill = cfg_raw.get("skill") or (f"tau2-{cfg_raw['domain']}" if cfg_raw.get("domain") else None)
    if not skill:
        raise RuntimeError("config.used.json has neither 'skill' nor 'domain' — cannot recompute")
    # Telecom rows carry fields only the live replay produces (per-side status and tau2 grades,
    # seed_ok, sim_state_invalid) and a per-task seed check; the rebuild below knows none of them and
    # would overwrite results.json/.html with wrong numbers. Refuse before anything is written.
    domain = cfg_raw.get("domain") or domain_of(skill)
    if _is_telecom(domain):
        raise RuntimeError(
            f"eval-recompute does not support telecom runs ({run_dir}): their rows come from the "
            "live per-task replay (grades, status, seed_ok, sim_state_invalid), which recompute "
            "cannot rebuild — nothing was written. Re-run `just fid` instead.")
    if not has_transform(skill):
        raise RuntimeError(f"skill {skill!r} has no transform — the run has nothing to diff")

    tasks_dir = run_dir / "tasks"
    task_ids = sorted((p.name for p in tasks_dir.iterdir() if p.is_dir()), key=lambda s: (len(s), s))
    print(f"\nRecompute (diff only, no replay) — {skill} — {len(task_ids)} tasks in {run_dir}\n")
    print(_DIFF_HDR)
    rows: list[dict[str, Any]] = []
    seed_s0: Optional[tuple[dict, dict]] = None
    for tid in task_ids:
        task_dir = tasks_dir / tid
        real_states, sim_states = _load_states(task_dir / "real"), _load_states(task_dir / "sim")
        actions = json.loads((task_dir / "actions.json").read_text()) if (task_dir / "actions.json").exists() else []
        s_err, r_err = _response_error_in_dir(task_dir / "sim"), _response_error_in_dir(task_dir / "real")
        row: dict[str, Any] = {
            "task_id": tid, "n_actions": len(actions),
            "real_steps": len(real_states), "sim_steps": len(sim_states),
            "real_error": None, "sim_error": None,
            "response_error": (f"sim: {s_err}" if s_err else f"real: {r_err}" if r_err else None),
            "diff": None, "diff_skipped": None, "diff_error": None, "responses": None,
            # Cost is a MEASUREMENT of the original run, not a derivation from its states, so
            # recompute carries it forward from the persisted row instead of recomputing it.
            # Dropping it here would silently zero the cost of every re-scored run.
            "cost": _prior_cost(task_dir),
        }
        if real_states and sim_states:
            if seed_s0 is None:
                seed_s0 = (real_states[0], sim_states[0])
            try:
                row["diff"] = _diff_final(skill, task_dir, real_states, sim_states,
                                          response_error=row["response_error"],
                                          actions=actions)
            except Exception as exc:  # noqa: BLE001 — record, keep going
                row["diff_error"] = repr(exc)
        else:
            row["diff_skipped"] = "sim_missing" if not sim_states else "real_missing"
        # Response fidelity — re-score the dumped tool returns (no replay), reusing the freshly
        # recomputed id_map. Independent of the state diff being present.
        real_resp, sim_resp = _load_responses(task_dir / "real"), _load_responses(task_dir / "sim")
        if real_resp is not None and sim_resp is not None:
            id_map = row["diff"].get("id_map", {}) if isinstance(row.get("diff"), dict) else {}
            row["responses"] = diff_responses(real_resp, sim_resp, volatile_field_names(skill), id_map)
        rows.append(row)
        _print_row(row, True)

    # Backfill the per-task briefs for runs captured before they existed (and refresh any that are
    # missing). Only touched when something is absent, so the usual recompute stays purely local.
    if any(not (tasks_dir / t / "task.json").exists() for t in task_ids):
        try:
            n_b = dump_task_briefs(run_dir, cfg_raw.get("domain") or domain_of(skill), cfg_raw.get("task_split"))
            print(f"\n  task briefs: wrote {n_b} of {len(task_ids)}")
        except Exception as exc:  # noqa: BLE001 — cosmetic; the recompute itself still stands
            print(f"\n  (task briefs unavailable: {exc!r})")

    seed_check = _seed_check(skill, *seed_s0) if seed_s0 is not None else None
    if seed_check is not None:
        (run_dir / "seed_check.json").write_text(json.dumps(seed_check, indent=2, default=str))
    summary = _summarize(rows)
    response_summary = summarize_responses(rows)
    (run_dir / "results.json").write_text(json.dumps(
        {"config": cfg_raw, "summary": summary, "response_summary": response_summary,
         "seed_check": seed_check, "rows": rows},
        indent=2, default=str))
    _write_html_report(run_dir)
    _write_response_html_report(run_dir)
    _print_response_summary(response_summary)
    print(f"\n  recomputed in place: {run_dir}")
    print("  rewrote: tasks/<id>/final/{real_final.transformed,sim_final,diff}.json + seed_check.json + results.{json,html} + responses.html")
    if summary["n_diffed"]:
        print(f"  MICRO (pooled, paper) — "
              f"entity R/P/F1 {summary['micro_entity_recall']:.4f}/{summary['micro_entity_precision']:.4f}/{summary['micro_entity_f1']:.4f} · "
              f"field R/P/F1 {summary['micro_field_recall']:.4f}/{summary['micro_field_precision']:.4f}/{summary['micro_field_f1']:.4f} · "
              f"leaf R/P/F1 {summary['micro_leaf_recall']:.4f}/{summary['micro_leaf_precision']:.4f}/{summary['micro_leaf_f1']:.4f}")
        print(f"  macro (per-task mean) — entity R/P/F1 "
              f"{summary['mean_entity_recall_touched']:.4f}/{summary['mean_entity_precision_touched']:.4f}/{summary['mean_entity_f1_touched']:.4f} · "
              f"field R/P/F1 "
              f"{summary['mean_field_recall_touched']:.4f}/{summary['mean_field_precision_touched']:.4f}/{summary['mean_field_f1_touched']:.4f} "
              f"(prec excl. {summary['n_field_vacuous_precision']} vacuous 0/0)")
        print(f"  {summary['tasks_with_divergence']} task(s) diverged — "
              f"dropped {summary['total_dropped']}, extra-write {summary['total_extra_write']}, "
              f"fabricated {summary['total_fabricated']}, bad-field {summary['total_bad_field']}")
    if summary.get("tasks_response_error"):
        print(f"  ⚠ {summary['tasks_response_error']} task(s) excluded — transport/provider error "
              f"(e.g. Connection error), not infidelity")
    return run_dir


def _sim_invalid_marker(row: dict, limit: int = 80) -> str:
    """``"sim_state_invalid: <error>"`` (truncated) for a telecom row whose sim state could not be
    mapped back, else "". Such a task is SCORED (unsolved), so every view must say why it diverged."""
    if row.get("status_sim") != "sim_state_invalid":
        return ""
    err = str(row.get("sim_invalid") or "")
    return "sim_state_invalid: " + (err if len(err) <= limit else err[: limit - 1] + "…")


def _print_row(row: dict, do_diff: bool) -> None:
    """One terminal line per task: capture step counts + (if diffed) the touched-entity scores.

    Shows the touched/matched entity counts and the 4 disjoint residual counts
    (dropped / extra-write / fabricated / bad-field) plus the verdict — one vocabulary,
    no overlapping missing/spurious aliases.
    """
    base = f"  {row['task_id']:<5} {row['n_actions']:>4} {row['real_steps']:>4} {row['sim_steps']:>4}"
    note = "; ".join(f"{s} FAIL: {e[:30]}" for s, e in (("real", row["real_error"]), ("sim", row["sim_error"])) if e)
    invalid = _sim_invalid_marker(row, 60)
    if invalid:
        note = f"{note}; {invalid}" if note else invalid
    if do_diff:
        d = row["diff"]
        if d and not row.get("response_error"):
            # entities (touched, matched) | dropped extra fabricated bad-field | VERDICT (last)
            base += (f"  {d['n_touched']:>3} {d['matched_entities']:>3}"
                     f" {d.get('dropped', 0):>4} {d.get('extra_write', 0):>4}"
                     f" {d.get('fabricated', 0):>4} {d.get('bad_field', 0):>4}"
                     f"  {d.get('verdict', '?'):<10}")
        else:
            skip = (row.get("response_error") or row["diff_skipped"]
                    or (f"err:{row['diff_error'][:18]}" if row["diff_error"] else ""))
            base += f"  {skip:>44}"
    money = cm.format_cost(row.get("cost"))
    print(base + (f"  {money}" if money else "") + ("  " + note if note else ""))


_DIFF_HDR = (f"  {'task':<5} {'acts':>4} {'real':>4} {'sim':>4}  {'tch':>3} {'mtch':>3}"
             f" {'drop':>4} {'extr':>4} {'fabr':>4} {'bad':>4}  {'verdict':<10}  notes")


def _summarize(rows: list[dict]) -> dict:
    """Aggregate divergence across tasks that produced a (touched-entity) diff.

    Two denominators are reported because they answer different questions:
      * all diffed tasks — every task whose states were captured and diffed.
      * WRITE-bearing subset (``n_touched > 0``) — the honest fidelity headline. Read-only
        tasks change nothing, so they score a vacuous 1.0 on every metric and would inflate
        a mean taken over all diffed tasks; ``*_touched`` excludes them.
    Tasks whose replay ERRORED on either side carry no diff, so they are already absent from
    ``diffed`` and excluded from every aggregate here — they measure harness availability,
    not fidelity. Their count is surfaced as ``tasks_incomplete`` so the denominator is explicit.

    Fidelity is reported at TWO aggregation levels over the write-bearing subset:
      * MICRO (``micro_*``) — pool the raw numerators/denominators across tasks
        (recall = ΣCorrect ÷ ΣTouched·real). This is the ROBUST headline / paper number:
        a 1-cell task can't swing it, and 0/0 never arises at the corpus level.

    All THREE grains — entity / field / leaf — report recall, precision and F1 at both
    aggregations, from the same numerator-over-denominator shape (entity's numerator is
    ``matched_entities``, its denominators ``entity_real`` / ``entity_sim``). Entity precision is
    filtered for vacuous 0/0 exactly like the other two: ``_pr_f1`` scores an empty sim side as a
    per-task 1.0, so a sim that touched no entities would otherwise be rewarded.
      * MACRO (``mean_*_touched``) — mean of the per-task rates (each task weighted equally),
        kept as a dispersion view. Its PRECISION mean excludes VACUOUS tasks (sim wrote
        nothing → 0/0 scored as a per-task 1.0); rewarding silence would inflate it. Recall
        has no vacuous case (real always wrote on a write-bearing task) and F1 is unaffected
        (a vacuous task has recall 0 → per-task F1 0), so only precision is filtered.
        ``n_{field,leaf}_vacuous_precision`` count the excluded tasks so the denominator is explicit.
    """
    # Exclude tasks whose replay returned a transport/provider error payload (response_error):
    # they didn't truly run, so their diff reflects a partial rollout, not sim infidelity.
    diffed = [r["diff"] for r in rows if r.get("diff") and not r.get("response_error")]
    touched = [d for d in diffed if d.get("n_touched", 0) > 0]
    mean = lambda rs, key: (sum(d[key] for d in rs) / len(rs)) if rs else float("nan")  # noqa: E731
    # Verdicts tally over `touched`, the SAME write-bearing subset every rate below uses. Over
    # `diffed` they counted read-only tasks, which change nothing, are vacuously faithful, and so
    # inflate the count exactly as they would inflate a mean — the inflation this module's whole
    # aggregation rule exists to prevent. It was not a small effect: retail read 60/114 instead of
    # 50/104, and telecom 9/10 instead of 0/1, i.e. 90% faithful on a run with ONE write-bearing task
    # that diverged. `touched` is the UNION of both sides' writes, so a write-on-read task (the sim
    # wrote where real did not — airline task 9) is still counted; only genuinely inert tasks drop out.
    tally = lambda v: sum(1 for d in touched if d.get("verdict") == v)  # noqa: E731

    # MICRO (pooled) fidelity over write-bearing tasks — the robust headline: sum the raw
    # numerator/denominator counts, then divide once. Denominator-safe (Σsim > 0 corpus-wide,
    # so no vacuous 0/0) and weighted by amount of change, unlike the per-task MACRO means.
    # `correct_sim_k` names a SEPARATE precision numerator for grains where the reported `correct` is
    # over the touched UNION and so is not bounded by either one-sided denominator (the field grain).
    # Entity/leaf pass one key: their numerator is already ⊆ both denominators (matched, real_t & sim_t).
    def micro(rs: list[dict], correct_k: str, real_k: str, sim_k: str, correct_sim_k: str | None = None) -> dict:
        c = sum(d.get(correct_k, 0) or 0 for d in rs)
        cs = sum(d.get(correct_sim_k, 0) or 0 for d in rs) if correct_sim_k else c
        r = sum(d.get(real_k, 0) or 0 for d in rs)
        s = sum(d.get(sim_k, 0) or 0 for d in rs)
        rec = (c / r) if r else float("nan")
        prec = (cs / s) if s else float("nan")
        f1 = (2 * rec * prec / (rec + prec)) if (r and s and (rec + prec)) else (0.0 if (r or s) else float("nan"))
        return {"recall": rec, "precision": prec, "f1": f1, "correct": c, "correct_sim": cs, "real": r, "sim": s}
    mf = micro(touched, "field_correct_real", "field_touched_real", "field_touched_sim", "field_correct_sim")
    ml = micro(touched, "leaf_correct", "leaf_touched_real", "leaf_touched_sim")
    # Entity grain pooled the SAME way (matched ÷ Σreal-entities, matched ÷ Σsim-entities), so the
    # three grains are comparable line-for-line instead of entity being the one macro-only number.
    me = micro(touched, "matched_entities", "entity_real", "entity_sim")
    # MACRO precision must drop VACUOUS tasks (sim wrote nothing → per-task 0/0 = 1.0, rewarding silence).
    field_prec_tasks = [d for d in touched if (d.get("field_touched_sim", 0) or 0) > 0]
    leaf_prec_tasks = [d for d in touched if (d.get("leaf_touched_sim", 0) or 0) > 0]
    # Entity precision has the identical vacuous case: _pr_f1 scores 0/0 as 1.0 when the sim touched
    # no entities at all, which would reward a sim that wrote nothing. Same filter, same disclosure.
    entity_prec_tasks = [d for d in touched if (d.get("entity_sim", 0) or 0) > 0]
    return {
        "n_tasks": len(rows),
        "n_diffed": len(diffed),
        "n_touched_tasks": len(touched),
        # Verdict tallies (the headline split), over the WRITE-BEARING subset like every rate below:
        # faithful + diverged == n_touched_tasks. Read `n_touched_tasks`, never `n_diffed`, as their
        # denominator — the two differ whenever a run carries read-only tasks (retail: 104 vs 114).
        "tasks_faithful": tally("faithful"),
        "tasks_diverged_verdict": tally("diverged"),
        # Provenance, not a verdict: faithful tasks whose full-state hash still differs, i.e. the
        # worlds differ ONLY through concessions we declared (reconciled ids, volatile fields).
        # Counts our own forgiveness — see `tasks_db_hash_match` and `state_diff.verdict`.
        "tasks_faithful_not_hashed": sum(
            1 for d in touched if d.get("verdict") == "faithful" and not d.get("db_hash_match")),
        # Failure-mode totals (entities) + how many tasks each mode affects — the paper numbers.
        "total_fabricated": sum(d.get("fabricated", 0) for d in diffed),
        "total_extra_write": sum(d.get("extra_write", 0) for d in diffed),
        "total_dropped": sum(d.get("dropped", 0) for d in diffed),
        "total_bad_field": sum(d.get("bad_field", 0) for d in diffed),
        "tasks_fabricated": sum(1 for d in diffed if d.get("fabricated", 0)),
        "tasks_extra_write": sum(1 for d in diffed if d.get("extra_write", 0)),
        "tasks_dropped": sum(1 for d in diffed if d.get("dropped", 0)),
        "tasks_bad_field": sum(1 for d in diffed if d.get("bad_field", 0)),
        # Normalization applied (provenance): entities reconciled, volatile field-instances ignored.
        "total_reconciled": sum(d.get("n_reconciled", 0) for d in diffed),
        "total_ignored": sum(d.get("n_ignored", 0) for d in diffed),
        "tasks_reconciled": sum(1 for d in diffed if d.get("n_reconciled", 0)),
        # Honest headline over WRITE-bearing tasks only (read-only tasks change nothing and would
        # score a vacuous 1.0). Field fidelity headline = UNCONDITIONAL recall/precision/F1 (a
        # dropped/fabricated entity costs its cells); field_accuracy is the CONDITIONAL diagnostic.
        "mean_entity_recall_touched": mean(touched, "entity_recall"),
        "mean_entity_precision_touched": mean(entity_prec_tasks, "entity_precision"),  # vacuous 0/0 excluded
        "mean_entity_f1_touched": mean(touched, "entity_f1"),
        "mean_field_recall_touched": mean(touched, "field_recall"),
        "mean_field_precision_touched": mean(field_prec_tasks, "field_precision"),  # vacuous 0/0 excluded
        "mean_field_f1_touched": mean(touched, "field_f1"),
        "mean_field_accuracy_macro_touched": mean(touched, "field_accuracy_macro"),
        "mean_field_accuracy_touched": mean(touched, "field_accuracy"),  # conditional
        # Leaf-grained twin of the field-fidelity headline — same recall/prec/F1, one grain finer.
        "mean_leaf_recall_touched": mean(touched, "leaf_recall"),
        "mean_leaf_precision_touched": mean(leaf_prec_tasks, "leaf_precision"),  # vacuous 0/0 excluded
        "mean_leaf_f1_touched": mean(touched, "leaf_f1"),
        # MICRO (pooled) fidelity — the robust headline & paper numbers, with denominators.
        "micro_entity_recall": me["recall"], "micro_entity_precision": me["precision"], "micro_entity_f1": me["f1"],
        # `*_correct` at this grain means MATCHED entities; the key spelling matches field/leaf so the
        # report's row builder and any downstream consumer read all three grains with one accessor.
        "micro_entity_correct": me["correct"],
        "micro_entity_touched_real": me["real"], "micro_entity_touched_sim": me["sim"],
        "micro_field_recall": mf["recall"], "micro_field_precision": mf["precision"], "micro_field_f1": mf["f1"],
        # micro_field_correct is the RECALL numerator (⊆ touched_real); the precision numerator is
        # reported separately because the two are over different scopes at this grain.
        "micro_field_correct": mf["correct"], "micro_field_correct_sim": mf["correct_sim"],
        "micro_field_touched_real": mf["real"], "micro_field_touched_sim": mf["sim"],
        "micro_leaf_recall": ml["recall"], "micro_leaf_precision": ml["precision"], "micro_leaf_f1": ml["f1"],
        "micro_leaf_correct": ml["correct"], "micro_leaf_touched_real": ml["real"], "micro_leaf_touched_sim": ml["sim"],
        # Vacuous-precision tasks (sim wrote nothing on matched entities) excluded from the macro precision mean.
        "n_field_vacuous_precision": len(touched) - len(field_prec_tasks),
        "n_leaf_vacuous_precision": len(touched) - len(leaf_prec_tasks),
        "n_entity_vacuous_precision": len(touched) - len(entity_prec_tasks),
        # Bad cells split scalar/list/dict over write-bearing tasks — the granularity signal
        # (mostly scalar ⇒ whole-field comparison is sufficient; mostly nested ⇒ leaf-level would add).
        "total_bad_by_kind": {
            k: sum((d.get("bad_by_kind") or {}).get(k, 0) for d in touched)
            for k in ("scalar", "list", "dict")
        },
        # All-diffed means (include vacuous read-only 1.0s) — kept for continuity.
        "mean_entity_f1": mean(diffed, "entity_f1"),
        "mean_field_f1": mean(diffed, "field_f1"),
        "mean_field_accuracy": mean(diffed, "field_accuracy"),
        # Any residual = any of the 4 disjoint failure modes.
        "tasks_with_divergence": sum(
            1 for d in diffed
            if d.get("dropped") or d.get("extra_write") or d.get("fabricated") or d.get("bad_field")
        ),
        # Canonical full-state DB-hash: how many WRITE-BEARING tasks ended with an identical world
        # (order-insensitive). Agrees with the diff; covers untouched entities too. Same subset as the
        # verdicts it cross-checks — over `diffed` a read-only task contributed a free hash match
        # (retail 60 vs 50, telecom 9 vs 0), making the control read healthiest on the runs that
        # exercised it least.
        "tasks_db_hash_match": sum(1 for d in touched if d.get("db_hash_match")),
        # Replay completeness — rows that errored on a side have NO diff and are excluded
        # from every aggregate above (they reflect harness availability, not fidelity).
        "tasks_incomplete": sum(1 for r in rows if r.get("real_error") or r.get("sim_error")),
        # Tasks whose replay returned but a tool response was a transport/provider error
        # (Connection error, etc.) — also excluded from the aggregate (infra, not infidelity).
        "tasks_response_error": sum(1 for r in rows if r.get("response_error")),
        # What the run COST: wall-clock per phase and the simulator's token bill, totalled and
        # per task. Over EVERY row, including ones excluded from the fidelity aggregate — an
        # errored replay still spent its tokens, and a cost total that omits them understates
        # what the run actually charged.
        "cost": cm.summarize_cost([r.get("cost") or {} for r in rows]),
    }


# --------------------------------------------------------------------------
# 5. HTML report — render results.json into a colored, fully-labeled table
# --------------------------------------------------------------------------
_HTML_CSS = """
  body{font:14px/1.55 -apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;margin:26px;color:#1a1a1a;background:#fafafb}
  h1{font-size:21px;margin:0 0 2px} h2{font-size:15px;margin:22px 0 8px;color:#333}
  .meta{color:#666;margin-bottom:14px;font-size:13px}
  .cards{display:flex;flex-wrap:wrap;gap:10px;margin:14px 0}
  .card{background:#fff;border:1px solid #e4e4e7;border-radius:8px;padding:9px 13px;min-width:120px}
  .card .k{font-size:11px;color:#777;text-transform:uppercase;letter-spacing:.03em}
  .card .v{font-size:18px;font-weight:650;margin-top:2px}
  details.defs{background:#fff;border:1px solid #e4e4e7;border-radius:8px;padding:6px 14px;margin:12px 0}
  details.defs summary{cursor:pointer;font-weight:600;padding:4px 0}
  dl{display:grid;grid-template-columns:max-content 1fr;gap:5px 16px;margin:10px 2px 6px}
  dt{font-weight:650;color:#222} dd{margin:0;color:#444}
  table{border-collapse:collapse;width:100%;background:#fff;font-variant-numeric:tabular-nums;font-size:13px}
  th,td{border:1px solid #ebebef;padding:5px 9px;text-align:right;white-space:nowrap}
  th{background:#f1f3f6;font-size:11px;line-height:1.25;vertical-align:bottom}
  th.grp{background:#e3e7ee;text-align:center;font-size:12px;font-weight:700;letter-spacing:.02em;border-bottom:2px solid #cfd5df;color:#333}
  th.grp,th.gs,td.gs{border-left:2px solid #cdd3dd}
  /* group separators (17 cols): Entities(3) Fields(7) Leaves(12) Verdict(17) */
  tbody td:nth-child(3),tbody td:nth-child(7),tbody td:nth-child(12),tbody td:nth-child(17){border-left:2px solid #cdd3dd}
  /* the tool-outputs twin is 16 cols (Task Calls | Faithful Diverged Empty | 5 field | 5 leaf |
     Verdict), so its groups start at 3·6·11·16 (declared with td.gs above); class-scoped reset of
     the two positions the 17-col rule would otherwise hit mid-group. */
  table.rt tbody td:nth-child(7),table.rt tbody td:nth-child(12){border-left:1px solid #ebebef}
  /* the cost table is 13 cols (Task | 5 time | 5 tokens | tok/call | $), so its groups fall at
     2·7·13; the 17-col rule above would otherwise draw separators mid-group at 3 and 12. */
  table.cost tbody td:nth-child(3),table.cost tbody td:nth-child(12){border-left:1px solid #ebebef}
  table.cost tbody td:nth-child(2),table.cost tbody td:nth-child(7),
  table.cost tbody td:nth-child(13){border-left:2px solid #cdd3dd}
  td.na{color:#c2c2c2}                                        /* NOT measured (never a zero) */
  tr.total td{background:#f1f3f6;font-weight:650;border-top:2px solid #cfd5df}
  td.task,th.task{text-align:left;font-weight:650}
  td.note,th.note{text-align:left;color:#b3261e;white-space:normal;max-width:260px}
  .good{background:#e7f6ea;color:#11692b}
  .warn{background:#fff6e0;color:#8a5a00}
  .bad{background:#fdecec;color:#b3261e;font-weight:650}
  .eq{background:#eaf1fb;color:#1a4d8f;font-weight:650}       /* verdict: equivalent */
  .prov{background:#eef3f8;color:#42607e}                     /* provenance (reconciled / ignored) */
  .zero{color:#c2c2c2}                                        /* a benign 0 count */
  td.verdict,th.verdict{text-align:center;font-weight:650}
  tr.vac td{color:#9aa0a6 !important;background:#fbfbfc !important;font-weight:400 !important}
  tr.skip td{color:#777;background:#f7f7f8;text-align:left}
  caption{caption-side:bottom;color:#8a8a8a;font-size:12px;padding-top:9px;text-align:left}
  .formula{background:#f3f6fb;border:1px solid #d8e0ec;border-radius:8px;padding:10px 14px;margin:12px 0}
  .formula ul{margin:6px 0;padding-left:20px} .formula li{margin:4px 0}
  .formula code{background:#e7edf5;padding:1px 6px;border-radius:4px;font-size:13px}
  .formula .eg{color:#444;margin-top:8px}
  /* ---- headline dashboard ------------------------------------------------ */
  .hero{display:flex;flex-wrap:wrap;gap:12px;margin:16px 0 4px}
  .tile{position:relative;background:#fff;border:1px solid #e4e4e7;border-radius:10px;padding:12px 16px;min-width:150px;flex:1 1 150px}
  .tile .k{font-size:11px;color:#6a6a6a;text-transform:uppercase;letter-spacing:.04em}
  .tile .v{font-size:30px;font-weight:700;line-height:1.1;margin-top:3px;font-variant-numeric:tabular-nums}
  .tile .s{font-size:12px;color:#777;margin-top:3px}
  /* role badge: mark the fidelity metric (primary) vs the gates/rollup you read it through */
  .tile .role{position:absolute;top:10px;right:11px;font-size:9px;font-weight:800;text-transform:uppercase;letter-spacing:.05em;padding:2px 7px;border-radius:99px}
  .tile .role.primary{background:#1a1a1a;color:#fff} .tile .role.gate,.tile .role.summary{background:#eceef2;color:#7a7f87}
  .tile.r-primary{border-color:#c9c9c9;box-shadow:0 0 0 2px #1a1a1a10}
  .herokey{background:#f7f8fa;border:1px solid #e4e4e7;border-radius:8px;padding:9px 13px;margin:8px 0 4px;font-size:12.5px;color:#444;line-height:1.5}
  .herokey b{color:#222}
  .tile.good{border-color:#bfe4c8} .tile.good .v{color:#11692b}
  .tile.warn{border-color:#f0dca6} .tile.warn .v{color:#8a5a00}
  .tile.bad {border-color:#f2c4c0} .tile.bad  .v{color:#b3261e}
  .tile.eq  {border-color:#c3d6f2} .tile.eq   .v{color:#1a4d8f}
  /* ---- four-part stacked bar (composition; status hues, labelled) -------- */
  .split{background:#fff;border:1px solid #e4e4e7;border-radius:10px;padding:14px 16px;margin:10px 0 4px}
  .split .cap,.hcap{font-size:11px;color:#6a6a6a;text-transform:uppercase;letter-spacing:.04em;margin-bottom:8px}
  .bar{display:flex;height:26px;border-radius:5px;overflow:hidden;background:#f0f0f2}
  .bar .seg{height:100%;box-shadow:inset -2px 0 0 #fff;display:flex;align-items:center;justify-content:center;
            color:#fff;font-size:11px;font-weight:650;min-width:0;overflow:hidden}
  .bar .seg:last-child{box-shadow:none}
  .seg.correct{background:#1e8e3e} .seg.extra{background:#1a73e8}
  .seg.missing{background:#e37400} .seg.wrong{background:#c5221f}
  .legend{display:flex;flex-wrap:wrap;gap:16px;margin-top:10px;font-size:12.5px;color:#333}
  .legend .it{display:flex;align-items:center;gap:6px}
  .legend .sw{width:11px;height:11px;border-radius:3px;flex:none}
  .legend b{font-variant-numeric:tabular-nums}
  /* ---- inline mini-bar (correct·extra·missing·wrong composition, on every grade row) ---- */
  .mini{display:inline-flex;height:9px;width:64px;border-radius:2px;overflow:hidden;background:#eee;vertical-align:middle}
  .mini i{height:100%;box-shadow:inset -1px 0 0 #fff}
  /* ---- drill-down mismatch table ----------------------------------------- */
  td.chg{text-align:left;white-space:normal;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px;line-height:1.55;max-width:620px}
  td.chg .ln{margin:1px 0}
  td.chg .p{color:#5a6572} td.chg .r{color:#b3261e;font-weight:650} td.chg .s{color:#11692b;font-weight:650}
  td.chg .arw{color:#b0b0b0;margin:0 6px} td.chg .more{color:#8a8a8a;font-style:italic}
  td.chg .rm{color:#b3261e;font-weight:800} td.chg .ad{color:#11692b;font-weight:800}
  .tag{display:inline-block;padding:0 7px;border-radius:9px;font-size:11px;font-weight:650;background:#eef0f2;color:#556}
  .tag.bad{background:#fdecec;color:#b3261e} .tag.warn{background:#fff6e0;color:#8a5a00} .tag.eq{background:#eaf1fb;color:#1a4d8f}
  /* ---- response report: per-task toggle wrapping per-call comparisons ------ */
  details.tsk{background:#fff;border:1px solid #e4e4e7;border-radius:8px;margin:7px 0}
  details.tsk>summary{cursor:pointer;padding:8px 13px;display:flex;align-items:center;gap:12px;flex-wrap:wrap;
                      font-variant-numeric:tabular-nums;list-style:none}
  details.tsk>summary::-webkit-details-marker{display:none}
  details.tsk>summary::before{content:"▸";color:#9aa0a6;font-size:11px}
  details.tsk[open]>summary::before{content:"▾"}
  details.tsk>summary .tid{font-weight:700;min-width:78px}
  details.tsk .body{border-top:1px solid #eee;padding:2px 13px 10px}
  details.pass{margin:6px 0 0;border:1px dashed #e4e4e7;border-radius:6px;background:#fcfcfd}
  details.pass>summary{cursor:pointer;padding:5px 10px;font-size:12.5px;color:#6a6a6a}
  /* The grade of ONE section, on that section's own summary row. Inline-flex (not flex on the
     summary itself, which would drop the disclosure triangle) so the label still reads first and
     the bar/F1/R/P cluster stays vertically centred against it. */
  details.pass>summary .gr{display:inline-flex;align-items:center;gap:6px;margin-left:10px;
                           flex-wrap:wrap;vertical-align:middle}
  .call{padding:9px 0;border-top:1px dotted #e8e8ea}
  .call:first-child{border-top:none}
  .call .hd{display:flex;align-items:center;gap:10px;flex-wrap:wrap;font-variant-numeric:tabular-nums}
  .call .ix{color:#9aa0a6;font-size:12px;min-width:46px}
  .call .tn{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12.5px;font-weight:650}
  .call .ar{color:#6a6a6a;font-size:12px;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;
            margin:3px 0 5px 46px;word-break:break-all}
  table.cells{margin:2px 0 0 46px;width:calc(100% - 46px)}
  table.cells td{padding:3px 8px;font-size:12.5px;vertical-align:top}
  table.cells td.fld{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;white-space:nowrap;width:1%}
  table.cells tr.ok td{color:#a8adb3}
  /* task brief: prose, not data — left-aligned and WRAPPED (the global td rule is right/nowrap),
     pre-wrap because the originals are multi-paragraph and the line breaks carry the structure. */
  table.cells td.txt{text-align:left;white-space:pre-wrap;color:#333;font-size:12.5px;line-height:1.6;max-width:820px}
  /* brief labels are prose ("why they called"), not field names — plain type, not the mono of .fld */
  table.cells td.lb{font-family:inherit;color:#6a6a6a;font-weight:600}
  .bq{color:#333;font-style:italic}
  table.cells td.mk{width:1%;white-space:nowrap;text-align:center;font-weight:700}
  details.raw{margin:6px 0 0 46px}
  details.raw>summary{cursor:pointer;font-size:12px;color:#6a6a6a}
  /* pre-wrap, not plain pre: _raw_text re-indents JSON, but anything that does not parse stays as
     captured — and the sim's payloads arrive as one COMPACT line — so a block can still be a single
     3 KB line. Wrapping keeps that readable (and leaves indented payloads untouched) instead of
     hiding it behind a horizontal scrollbar. */
  details.raw pre{background:#fbfbfc;border:1px solid #eee;border-radius:6px;padding:8px 10px;overflow:auto;
                  white-space:pre-wrap;word-break:break-word;
                  font-size:11.5px;line-height:1.45;max-height:340px;margin:6px 0}
  details.raw .sd{font-size:11px;color:#8a8a8a;text-transform:uppercase;letter-spacing:.04em}
  /* Divergences inside the raw JSON: red = what REAL returned, green = what the SIM returned. Same
     hues as the field tables (.r/.s), plus a tint — colour alone is easy to miss in a wall of JSON,
     and the tint marks the line's extent when a whole subtree is one-sided. */
  details.raw .r{color:#b3261e;font-weight:650;background:#fdecec;border-radius:2px}
  details.raw .s{color:#11692b;font-weight:650;background:#e7f4ea;border-radius:2px}
  /* AMBER: textually different but scored EQUAL — the same number differing only in JSON type
     (1200.0 vs "1200") or in float rounding (0.04999999999999716 vs 0.05). Deliberately neither red
     nor green — those two mean "this side is wrong", which would contradict the `faithful` verdict
     on the same call. */
  details.raw .eqv{color:#8a5a00;font-weight:650;background:#fff5e0;border-radius:2px}
"""

_HTML_DEFS = [
    ("Verdict", "Per-task faithfulness, two-way. faithful = no residual divergence. diverged = a real "
                "residual (dropped / extra / bad-field) remains. DB-hash is a STRICTER cross-check "
                "reported beside it (cards above), not a third verdict: faithful without a hash match "
                "means the worlds differ only through concessions we declared (reconciled ids, "
                "volatile fields), which is a count of our own forgiveness, not a fidelity grade."),
    ("Changed", "Entities that changed on EITHER side between the start state (S0) and the final "
                "state (Sn). Read-only tasks change nothing → 0 changed (greyed)."),
    ("Matched", "Changed entities present on BOTH sides (after id-reconciliation)."),
    ("Entity Recall / Prec / F1", "The ENTITY-grain twin of the field rates — the unit is a RECORD, not a "
                "cell, and Matched is the numerator. Recall = Matched ÷ changed-entities·real — of the records "
                "REAL touched, how many the sim also has (a shortfall is exactly the Dropped column). Prec = "
                "Matched ÷ changed-entities·sim — of the records the SIM touched, how many real also has (a "
                "shortfall is exactly Extra: fabricated + extra-write). This is the GATE on the field/leaf "
                "numbers: those score content on matched records, so they are only meaningful once the right "
                "records exist to compare. F1 alone cannot tell a drop from a fabrication — read R and P."),
    ("Dropped (only real)", "Entities REAL ended with that the sim did NOT — the sim failed to reproduce a "
                "real write (only_in_real)."),
    ("Extra (only sim)", "Entities the sim invented that real did NOT end with (only_in_sim), whether or not "
                "real wrote that store this task. Includes writes-on-reads (e.g. airline task 9: a flight "
                "search that the sim persists). Real is the oracle for legitimate writes; Dropped + Extra are "
                "disjoint entity-set diffs."),
    ("Touched·real / Touched·sim", "The two field-cell denominators (a cell = one record×field; pk + volatile "
                  "excluded; a whole list/dict is ONE field). Only TOUCHED fields (changed from the seed S0) are "
                  "scored — untouched fields are equal on both sides and would only pad the numbers. Touched·real = "
                  "fields REAL changed (required writes; recall denom) · Touched·sim = fields the SIM changed "
                  "(precision denom). Both are UNCONDITIONAL: they also count the touched fields of dropped (real) / "
                  "extra (sim) entities, so a drop can't inflate the score. (The matched-only touched-union is the "
                  "four-part bar's denominator, not shown as a column.)"),
    ("Correct", "Field-cells BOTH sides ended on the SAME value — the agreement. Shown here is the RECALL "
                  "numerator: cells REAL touched that the sim matched (⊆ Touched·real). Precision uses the "
                  "mirror count over Touched·sim, since a cell can agree while only one side touched it (equal "
                  "seeds) — that cell belongs to one denominator, not both. Recall-misses = Touched·real − Correct."),
    ("Recall / Prec", "The two field-fidelity scores. Recall = Correct ÷ Touched·real — of the writes REAL made, "
                  "how many the sim reproduced exactly (the primary, oracle-grounded number). Prec = Correct ÷ "
                  "Touched·sim — of the fields the SIM changed, how many were right (catches spurious / wrong "
                  "writes). F1 and per-field macro accuracy are kept in each diff.json."),
    ("Leaves (Touched·real, Touched·sim, Correct, Recall, Prec)", "The SAME metric as the field columns, one "
                  "grain finer: a whole list/dict is expanded to its scalar LEAVES, aligned across sides (records "
                  "by an id-like key, e.g. flights by flight_number, else canonical order). A LEAF is touched if "
                  "its value changed from the seed (S0); Correct = leaves changed to the same value on BOTH sides. "
                  "Single Correct, exactly as at field grain. Recall = Correct ÷ Touched·real, Prec = Correct ÷ "
                  "Touched·sim. So a flights list wrong only on flights[].price scores its other leaves as touched-"
                  "and-correct instead of the whole field wrong. fields Recall asks 'was the whole field right', "
                  "leaf Recall asks 'how much of the changed content is right' — leaf is usually HIGHER."),
    ("Bad fields by kind (scalar / list / dict)", "Bad fields split by value type. A whole list/dict counts as one "
                  "field, so if bad fields are mostly nested (list/dict) the whole-field comparison is under-resolving "
                  "them and leaf-level would add signal; mostly scalar ⇒ whole-field is sufficient."),
    ("Derived stores (excluded)", "payments and passengers are pure projections of users/reservations, so "
                                  "they are excluded from BOTH scoring (to avoid double-counting a divergence "
                                  "already scored on users/reservations) and the DB-hash (the transform rebuilds "
                                  "them while the sim carries its seed copy, so they can't hash-match reliably)."),
    ("DB-hash match (summary card only)", "sha256 over the TRUE ids of the scored stores (the derived "
                      "payments/passengers copies are excluded — the transform rebuilds them while the sim "
                      "carries its seed copy, so they can't hash-match even on identical worlds). Shown in the "
                      "summary card + each diff.json, not as a column. Y ⇒ the scored world is byte-identical "
                      "— STRICTER than the verdict, which forgives reconciled ids / ignored fields, and it also "
                      "covers untouched entities the residual diff cannot see. This is why it is a cross-check "
                      "(identity_check asserts on it) rather than a verdict of its own."),
    ("Normalized (summary only)", "Adjustments made before scoring, shown in the cards, not per row: "
                                  "Reconciled = created entities matched across a different id; "
                                  "Ignored = volatile field-instances (e.g. created_at) excluded."),
]


# ---- shared leaf-diff machinery (module level: BOTH report writers use it) ------------------- #
# Hoisted out of _write_html_report so the RESPONSE report renders nested differences with the
# exact same `path: real -> sim` view as the state report, rather than growing a second, drifting
# implementation. Pure: closes over nothing but json/html/_MISS/_list_key.
# ---- drill-down: the concrete LEAF changes behind each field mismatch ----------------------- #
# A whole nested list/dict is one field, so dumping both blobs hides the actual diff (the change is
# usually far past a truncation). Instead we recurse into the two canonical values and surface only
# the leaves that differ, as `path: real → sim`. Lists are pre-sorted by _canonical, so aligning by
# index is meaningful; a benign reorder never shows up (it's already equal).
_MISS = object()

def _leaf(x: Any) -> str:
    if x is _MISS:
        return "∅"
    s = x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)
    # Untruncated (Plan 17, 1b): show the whole value. Leaf values are scalars (the nested
    # diff recurses to them), so this stays short; the cell wraps (white-space:normal) if not.
    return html.escape(s)

def _bag_key(e: Any) -> str:
    """Multiset identity of one keyless list element, for the DISPLAY walks.

    Must match how the SCORER buckets the same element (``state_diff._bag``, which keys on
    ``_canon(_canonical(e))``) or the two disagree about which elements correspond. A raw
    ``json.dumps`` does not: it makes ``{"amount": 0.04999999999999716}`` and ``{"amount": 0.05}``
    distinct keys, so a pair the scorer forgives as float noise renders as one element REMOVED and
    another ADDED — the mirror image of the bug where a forgiven pair rendered as a silent match.

    Keys for ALIGNMENT only. The element itself is still printed verbatim, so the report shows the
    real ``0.04999999999999716`` rather than the rounded value used to line the two sides up.
    """
    return _canon(_canonical(e))


# List alignment (id-like key vs multiset) is shared with the leaf METRIC via state_diff._list_key,
# so the drill-down's `path: real → sim` view and the leaf recall/prec numbers never disagree.
def _delta(r: Any, s: Any, path: str = "") -> list[tuple[str, Any, Any]]:
    if r is _MISS or s is _MISS or type(r) is not type(s):
        return [(path, r, s)]
    # The scorer's equality, not raw `==`: a bare `==` reports a float-noise pair as a divergence the
    # grade says is not there. Covers every branch below at once — scalars here, and dict / keyed-list
    # leaves on the way down (the keyless-list branch aligns via _bag_key for the same reason).
    if _equal(r, s):
        return []
    if isinstance(r, dict):
        out: list[tuple[str, Any, Any]] = []
        for k in sorted(set(r) | set(s), key=str):
            out += _delta(r.get(k, _MISS), s.get(k, _MISS), f"{path}.{k}" if path else str(k))
        return out
    if isinstance(r, list):
        out = []
        kf = _list_key(r, s)
        if kf is not None:  # align by stable key → path reads [HAT136], same item both sides
            r_by = {x[kf]: x for x in r}
            s_by = {x[kf]: x for x in s}
            for kv in sorted(set(r_by) | set(s_by), key=str):
                out += _delta(r_by.get(kv, _MISS), s_by.get(kv, _MISS), f"{path}[{kv}]")
        else:               # no stable key → multiset diff (lists are unordered under _canonical,
            def _bag(lst: list) -> dict:  # so position is meaningless: show added/removed elements)
                b: dict[str, list] = {}
                for e in lst:
                    b.setdefault(_bag_key(e), []).append(e)
                return b
            rb, sb = _bag(r), _bag(s)
            for kk in sorted(set(rb) | set(sb)):
                nr, ns = len(rb.get(kk, [])), len(sb.get(kk, []))
                for _ in range(nr - ns):            # in real, not sim → removed
                    out.append((f"{path}[·]", rb[kk][0], _MISS))
                for _ in range(ns - nr):            # in sim, not real → added
                    out.append((f"{path}[·]", _MISS, sb[kk][0]))
        return out
    return [(path, r, s)]

# ---- shared grade chrome ---------------------------------------------------------------------- #
# State cells (record×field) and response cells (one tool return's fields) are different UNITS, but
# the grade over them has the same shape — recall / precision / F1 plus the correct·extra·missing·
# wrong composition — so it must READ the same everywhere it appears: a call row, a tool row, and
# (since the metrics moved next to what they measure) the state and tool-output toggles of a task.
# Module level precisely so the two reports cannot drift into two dialects of the same number.

def _nan(x: Any) -> bool:
    return x is None or (isinstance(x, float) and x != x)


def _rt(x: Any) -> str:                      # rate → text ("n/a" for an undefined 0/0)
    return "n/a" if _nan(x) else f"{x:.3f}"


def _rcls(x: Any) -> str:
    return "zero" if _nan(x) else ("good" if x >= 0.999 else ("warn" if x >= 0.9 else "bad"))


def _mini(sc: dict) -> str:
    """The composition bar — correct green · extra blue · missing amber · wrong red.

    Same segment colours and order as the headline four-part bar. This is the primary encoding at
    every level: it shows *how* a grade fails, not just how much. A run that only gets values wrong
    reads green+red; one that drops fields reads green+wide-amber.
    """
    tot = sum(sc.get(k, 0) or 0 for k in ("correct", "extra", "missing", "wrong"))
    if not tot:
        return '<span class="mini"></span>'
    segs = "".join(f'<i class="seg {c}" style="width:{(sc.get(c, 0) or 0) / tot * 100:.4g}%"></i>'
                   for c in ("correct", "extra", "missing", "wrong") if sc.get(c, 0))
    return f'<span class="mini">{segs}</span>'


def _rp(sc: Optional[dict]) -> str:
    """Recall and precision alongside F1, ALWAYS — at every level, even when they coincide.

    They coincide exactly when the two field sets match (0 missing, 0 extra), which is itself
    information worth reading off the row rather than inferring from an absence; and a column that
    sometimes vanishes is harder to scan than one that always reports.
    """
    if not sc:
        return ""
    return (f'<span style="color:#6a6a6a;font-size:12px;font-variant-numeric:tabular-nums">'
            f'R {_rt(sc.get("recall"))} · P {_rt(sc.get("precision"))}</span>')


def _grade(sc: Optional[dict]) -> str:
    if not sc:
        return '<span class="zero">—</span>'
    return (f'{_mini(sc)}&nbsp;<b class="{_rcls(sc.get("f1"))}" '
            f'style="padding:1px 6px;border-radius:4px">F1 {_rt(sc.get("f1"))}</b>')


def _both(sc: Optional[dict], lf: Optional[dict]) -> str:
    """Both grains on one row: FIELD (a nested value = 1 cell) and LEAF (expanded to scalars).

    Reported together because they answer different questions and can disagree sharply — a
    ``flights`` list wrong only in ``price`` is 1/1 fields wrong but maybe 2/14 leaves wrong.
    """
    out = (f'{_grade(sc)}{_rp(sc)}') if sc else '<span class="zero">—</span>'
    if lf:
        out += (f'<span style="color:#9aa0a6">|</span>'
                f'<span style="font-size:12px;font-variant-numeric:tabular-nums;color:#444">'
                f'leaf <b class="{_rcls(lf.get("f1"))}" style="padding:1px 5px;border-radius:4px">'
                f'F1 {_rt(lf.get("f1"))}</b> R {_rt(lf.get("recall"))} · '
                f'P {_rt(lf.get("precision"))}</span>')
    return out


def _raw_text(payload: Any) -> tuple[str, int]:
    """One captured tool return as it is DISPLAYED, plus the size of what was actually captured.

    The two sides serialize differently: the real env pretty-prints (``_serialize`` →
    ``model_dump_json(indent=2)`` / ``dumps(indent=2)``) while the harness dumps the sim's dict with
    ``json.dumps(response)`` and no indent. Shown byte-for-byte, one side is a readable tree and the
    other a single 3 KB line — the two cannot be compared by eye, which is the whole point of the
    block. So re-indent anything that parses as JSON; both sides then read the same shape.

    A payload that does NOT parse (an ``ERROR: ...`` string, prose, a truncated capture) is left
    exactly as captured — never reformatted, never repaired. The returned size is the ORIGINAL
    string's, not the re-indented one: that is the number of bytes the agent actually observed.
    """
    if payload is None:
        return "", 0
    raw = payload if isinstance(payload, str) else json.dumps(payload, indent=2, default=str)
    try:
        return json.dumps(json.loads(raw), indent=2, ensure_ascii=False, default=str), len(raw)
    except Exception:  # noqa: BLE001 — not JSON → verbatim, as captured
        return raw, len(raw)


def _unwrap_returns(v: Any) -> Any:
    """The sim wraps its payload in ``{"returns": …}``; the real env returns it bare. Same rule as
    ``response_diff._parse`` (unwrap only when ``returns`` is the SOLE key), so the highlight
    compares exactly the two values the scorer compares."""
    return v["returns"] if isinstance(v, dict) and set(v.keys()) == {"returns"} else v


def _marked_json(v: Any, o: Any, side: str, depth: int = 0,
                 key: Any = None, comma: bool = False) -> list[str]:
    """One side's payload as indented JSON, with whatever DIFFERS from the other side coloured.

    ``o`` is the counterpart value at this position (``_MISS`` when the other side has nothing
    there). Traversal mirrors ``_delta``/``_tree_lines``: canonical equality, ``_list_key``
    alignment for id-bearing lists, multiset comparison otherwise — so a benign list reorder is
    never coloured and the highlight cannot disagree with the score.

    A value the other side lacks entirely is coloured WHOLE (every line of the subtree); a differing
    container is walked instead, so only the leaves that actually moved light up and the surrounding
    keys stay readable. Elements the other side alone has are absent here by construction — they
    show up coloured in ITS block, which is what makes the two colours complementary rather than
    redundant: red is what real returned and the sim did not, green the reverse.
    """
    cls = "r" if side == "real" else "s"
    pad = "  " * depth
    tail = "," if comma else ""
    kq = "" if key is None else json.dumps(str(key), ensure_ascii=False) + ": "
    # quantize=False: this decides HIGHLIGHTING on values that are also PRINTED here, so the
    # comparison must not rewrite them. Float noise is already forgiven upstream at scoring.
    diff = o is _MISS or _canonical(v, quantize=False) != _canonical(o, quantize=False)
    # THREE states, not two. A pair the SCORER forgives is still textually different, so it must stay
    # visible here — this block is the verbatim capture, and silently un-marking it would hide the one
    # place the gap is observable. But red/green means "the sim got this wrong", which contradicts the
    # `faithful` verdict the same call carries. So it gets its own AMBER class: shown, marked forgiven.
    #
    # `_num_equal` is the RESPONSE scorer's own equality, so amber covers both forgiven number cases
    # at once and cannot drift from the grade:
    #   * TYPE     — `1200.0` (real, bare) vs `"1200"` (sim, quoted), tag `numeric_type`;
    #   * ROUNDING — `0.04999999999999716` vs `0.05`, tag `float_noise` (it quantizes to
    #                `_FLOAT_PLACES`, see `response_diff._canon_nums`).
    # Note `diff` above is computed with quantize=False deliberately, so rounding reaches THIS branch
    # (amber) rather than being silently un-marked as identical.
    if diff and o is not _MISS and _num_equal(v, o):
        cls = "eqv"

    def block(hot: bool) -> list[str]:
        """This value dumped whole, every line either plain or coloured."""
        ls = json.dumps(v, indent=2, ensure_ascii=False, default=str).splitlines()
        ls[0] = kq + ls[0]
        out = [f'{pad}<span class="{cls}">{html.escape(ln)}</span>' if hot else f"{pad}{html.escape(ln)}"
               for ln in ls]
        return out[:-1] + [out[-1] + tail]

    if not diff:                                    # identical here → shown in full, uncoloured
        return block(False)
    if isinstance(v, dict) and isinstance(o, dict) and v:
        ks = list(v)                                # this side's own key order, not sorted
        out = [f"{pad}{html.escape(kq)}{{"]
        for i, k in enumerate(ks):
            out += _marked_json(v[k], o.get(k, _MISS), side, depth + 1, k, i < len(ks) - 1)
        return out + [f"{pad}}}{tail}"]
    if isinstance(v, list) and isinstance(o, list) and v:
        kf = _list_key(v, o)
        if kf is not None:                          # id-bearing → align by that key, same item both sides
            o_by = {x[kf]: x for x in o}
            pairs = [(e, o_by.get(e.get(kf), _MISS)) for e in v]
        else:                                       # no stable key → multiset: only SURPLUS copies differ
            bag: dict[str, int] = {}
            for e in o:
                ek = _bag_key(e)
                bag[ek] = bag.get(ek, 0) + 1
            pairs = []
            for e in v:
                ek = _bag_key(e)
                if bag.get(ek):
                    bag[ek] -= 1
                    pairs.append((e, e))            # a matching copy exists on the other side
                else:
                    pairs.append((e, _MISS))        # surplus copy → this side only
        out = [f"{pad}{html.escape(kq)}["]
        for i, (e, oe) in enumerate(pairs):
            out += _marked_json(e, oe, side, depth + 1, None, i < len(pairs) - 1)
        return out + [f"{pad}]{tail}"]
    return block(True)                              # scalar / one-sided / type changed → whole thing


def _raw_pair(real_payload: Any, sim_payload: Any) -> tuple[str, str, int, int]:
    """Both sides of ONE tool return, indented, with the divergences coloured. Sizes as captured.

    Returns ``(real_html, sim_html, real_bytes, sim_bytes)``. If EITHER side is not JSON (an
    ``ERROR: …`` string, prose, a truncated capture) there is nothing to align, so both are shown
    exactly as captured with no colour — a highlight there would be guesswork.
    """
    rt, rn = _raw_text(real_payload)
    st, sn = _raw_text(sim_payload)

    def _val(txt: str) -> Any:
        try:
            return json.loads(txt)
        except Exception:  # noqa: BLE001 — not JSON
            return _MISS

    rv, sv = _val(rt), _val(st)
    if rv is _MISS or sv is _MISS:
        return html.escape(rt), html.escape(st), rn, sn

    def render(v: Any, other: Any, side: str) -> str:
        # The sim's `{"returns": …}` envelope is DROPPED, not printed: it is transport, not content
        # (the harness's generator emits it, the real env returns the payload bare), the scorer
        # already unwraps it before comparing, and leaving it in made the two sides differ by an
        # indent level on every call — the one thing this view exists to let you compare. Only a
        # sole-key `returns` is removed, the same rule the scorer uses, so a tool that genuinely
        # returns a field called `returns` alongside others keeps it.
        return "\n".join(_marked_json(_unwrap_returns(v), _unwrap_returns(other), side))

    return render(rv, sv, "real"), render(sv, rv, "sim"), rn, sn


# Which brief fields to show and in what order: the user's own words first (why they called, what
# they knew, how they were told to act), then the framing around them (persona/ticket), then what
# the task was WRITTEN to test — that last one is authoring intent, useful but not what the agent saw.
_BRIEF_FIELDS = [
    ("reason_for_call", "why they called"),
    ("known_info", "what they know"),
    ("unknown_info", "what they don&rsquo;t know"),
    ("task_instructions", "how they behave"),
    ("instructions", "instructions"),
    ("persona", "persona"),
    ("ticket", "ticket"),
    ("purpose", "what this task tests"),
    ("policies", "relevant policies"),
    ("notes", "notes"),
]


def _brief_short(b: dict, limit: int = 130) -> str:
    """One line for the toggle's own summary row, so the task is identifiable without opening it.

    Prefers the user's reason for calling (what they asked for) over the authoring ``purpose``
    (what the task tests) — the former is what the divergences below are about. The originals are
    multi-paragraph, so whitespace is collapsed and the line is cut at ``limit``.
    """
    for k in ("reason_for_call", "instructions", "ticket", "purpose"):
        v = b.get(k)
        if isinstance(v, str) and v.strip():
            s = " ".join(v.split())
            return s if len(s) <= limit else s[: limit - 1].rstrip(" ,.;:") + "…"
    return ""


def _brief_block(out_dir: Path, tid: Any) -> str:
    """The task in words, as the FIRST toggle of a task — the context for everything under it.

    Read from ``tasks/<id>/task.json`` (written by ``dump_task_briefs``), so a run captured before
    briefs existed, or one whose task set is unavailable, simply has no such toggle instead of an
    empty one. Values are shown WHOLE and verbatim: the multi-paragraph ``task_instructions`` is
    often where the odd behaviour a divergence reflects was actually specified.
    """
    try:
        b = json.loads((out_dir / "tasks" / str(tid) / "task.json").read_text())
    except Exception:  # noqa: BLE001 — no brief captured for this task
        return ""
    if not isinstance(b, dict):
        return ""
    rows = "".join(
        f'<tr><td class="fld lb">{lbl}</td><td class="txt">{html.escape(str(b[k]))}</td></tr>'
        for k, lbl in _BRIEF_FIELDS if b.get(k)
    )
    if not rows:
        return ""
    short = _brief_short(b)
    head = ("what the user wanted" if not short else
            f'task &mdash; <span class="bq">{html.escape(short)}</span>')
    return (f'<details class="pass"><summary>{head}</summary>'
            f'<div style="padding:0 11px 8px"><div class="call">'
            f'<table class="cells"><tbody>{rows}</tbody></table></div></div></details>')


def _brief_val(v: Any) -> str:
    """Compact one-line stand-in for a subtree that is EQUAL on both sides."""
    if isinstance(v, dict):
        return f'{{{len(v)} field{"" if len(v) == 1 else "s"}}}'
    if isinstance(v, list):
        return f'[{len(v)} item{"" if len(v) == 1 else "s"}]'
    return _leaf(v)


def _tree_lines(r: Any, s: Any, label: str = "", depth: int = 0) -> str:
    """The WHOLE value of one field, with the differences highlighted **in place**.

    Showing only the differing leaves (the ``path: real → sim`` list ``_changes`` returns) answers
    "what changed" but strips the context needed to judge it: a bare ``[HAT005].price: 346 → 491``
    never reveals how many flights there were or what else each one carried. This walks the
    structure instead and prints every key, so the reader sees the entire field and the divergences
    inside it at once. BOTH reports render through this now — response cells and state fields.

    Traversal mirrors ``_delta`` exactly — canonical equality, ``_list_key`` alignment for
    id-bearing lists, multiset comparison otherwise — so this view and the scored cells cannot
    disagree about what differs.

    Rendering rules, in priority order:
      * present on ONE side only  → ``−``/``+`` with that side's value (the whole subtree);
      * EQUAL leaf                → its actual value, muted;
      * EQUAL container           → **expanded anyway**, so the table is the complete payload;
      * DIFFERING container       → expanded, recursing into the children;
      * DIFFERING leaf            → ``real → sim``.

    Equal containers are expanded rather than summarised deliberately: collapsing them to
    ``[2 items]`` made the field table look like a filtered view of the tool output and left a
    reader unable to check the parts that MATCHED — which is half of "compare the two outputs".
    Page weight is the cost, and it is worth it; the pages stay well under a megabyte.
    """
    ind = f'style="margin-left:{depth * 15}px"' if depth else ""
    key = f'<span class="p">{html.escape(label)}:</span> ' if label else ""
    if s is _MISS:      # only real had it → the sim dropped this whole subtree
        return f'<div class="ln" {ind}>{key}<span class="rm">−</span> <span class="r">{_leaf(r)}</span></div>'
    if r is _MISS:      # only the sim had it → it invented this whole subtree
        return f'<div class="ln" {ind}>{key}<span class="ad">+</span> <span class="s">{_leaf(s)}</span></div>'
    # Equal LEAF → print the value, muted. An equal CONTAINER falls through to the expansion
    # branches below, where each child is itself equal and prints muted — so a matching nested
    # value is shown in full rather than summarised away.
    if _canonical(r, quantize=False) == _canonical(s, quantize=False) and not (isinstance(r, (dict, list)) and r):
        return f'<div class="ln" {ind}>{key}<span class="zero">{_leaf(r)}</span></div>'
    # A differing container prints its key as a bare header and lets INDENTATION carry the nesting
    # (no opening brace: there is no matching close, since equal subtrees collapse to one line).
    if isinstance(r, dict) and isinstance(s, dict):
        head = f'<div class="ln" {ind}>{key}</div>' if label else ""
        kids = "".join(_tree_lines(r.get(k, _MISS), s.get(k, _MISS), str(k), depth + 1)
                       for k in sorted(set(r) | set(s), key=str))
        return head + kids
    if isinstance(r, list) and isinstance(s, list):
        head = f'<div class="ln" {ind}>{key}</div>' if label else ""
        kf = _list_key(r, s)
        if kf is not None:          # id-bearing elements → align by that key, same item both sides
            r_by = {x[kf]: x for x in r}
            s_by = {x[kf]: x for x in s}
            kids = "".join(_tree_lines(r_by.get(k, _MISS), s_by.get(k, _MISS), f"[{k}]", depth + 1)
                           for k in sorted(set(r_by) | set(s_by), key=str))
        else:                       # no stable key → position is meaningless under _canonical, so
            def _bag(lst: list) -> dict:  # compare as a multiset: which elements were removed/added
                b: dict[str, list] = {}
                for e in lst:
                    b.setdefault(_bag_key(e), []).append(e)
                return b
            rb, sb = _bag(r), _bag(s)
            # Only the SURPLUS copies of a repeated element were dropped: if real returned the same
            # element twice and the sim once, exactly one is missing, not both. Consume a per-element
            # budget while walking real in order (marking every copy would overstate the divergence).
            drop = {k: max(0, len(v) - len(sb.get(k, []))) for k, v in rb.items()}
            # Each element gets a "[·]" header so the boundaries between them are visible. The dot
            # rather than an index is deliberate: without a stable key there is no correspondence
            # between real[i] and sim[i], so numbering them would assert an alignment that does not
            # exist. Matches _delta's "[·]" path notation for the same reason.
            bullet = "[·]" if any(isinstance(e, (dict, list)) for e in (*r, *s)) else ""
            lines = []
            # A matched element is drawn against its COUNTERPART from the other side, not against
            # itself: the two are equal only under the scorer's equivalence, so a float-noise pair
            # would otherwise print the real value twice and the sim's rounded value would never
            # appear. `_tree_lines` renders equal leaves muted either way, so identical elements look
            # exactly as before.
            for e in r:             # every element real returned, in order, marked if the sim lacks it
                k = _bag_key(e)
                if drop.get(k, 0) > 0:
                    drop[k] -= 1
                    lines.append(_tree_lines(e, _MISS, bullet, depth + 1))
                else:
                    twin = (sb.get(k) or [e])[0]
                    lines.append(_tree_lines(e, twin, bullet, depth + 1))
            for k, es in sb.items():                       # then anything only the sim produced
                for e in es[:max(0, len(es) - len(rb.get(k, [])))]:
                    lines.append(_tree_lines(_MISS, e, bullet, depth + 1))
            kids = "".join(lines)
        return head + kids
    return (f'<div class="ln" {ind}>{key}<span class="r">{_leaf(r)}</span>'
            f'<span class="arw">→</span><span class="s">{_leaf(s)}</span></div>')


def _print_response_summary(rs: dict) -> None:
    """Terminal line for RESPONSE fidelity: the pooled grade, then its composition.

    The composition is what distinguishes runs with the same F1 — a run that only gets values
    wrong reads ``0 missing``, while one that drops fields shows the count there.
    """
    sc = rs.get("score") or {}
    if not rs.get("total_calls") or not sc.get("real_cells"):
        return
    lf = rs.get("leaf") or {}
    print(f"  responses: FIELD f1 {sc['f1']:.4f} (recall {sc['recall']:.4f} / "
          f"prec {sc['precision']:.4f}) over {sc['real_cells']} real cells in "
          f"{rs['total_calls']} calls / {rs['n_tasks']} tasks")
    if lf.get("real_leaves"):
        print(f"             LEAF  f1 {lf['f1']:.4f} (recall {lf['recall']:.4f} / "
              f"prec {lf['precision']:.4f}) over {lf['real_leaves']} real leaves")
    print(f"    cells: {sc['correct']} correct, {sc['wrong']} wrong, "
          f"{sc['missing']} missing, {sc['extra']} extra | calls: "
          f"{rs['calls_exact'] + rs['calls_equivalent']} faithful "
          f"({rs['calls_exact']} identical / {rs['calls_equivalent']} rewritten), "
          f"{rs['calls_diverged']} diverged"
          + (f" ({rs['calls_empty']} returned nothing)" if rs.get("calls_empty") else ""))


def _changes(m: dict) -> list[tuple[str, Any, Any]]:
    cat = m.get("cat")
    if cat == "missing":  # field present in real, absent in sim
        return [("", m.get("real"), _MISS)]
    if cat == "extra":    # field present in sim, absent in real
        return [("", _MISS, m.get("sim"))]
    return _delta(_canonical(m.get("real"), quantize=False), _canonical(m.get("sim"), quantize=False))

# Per-field reliability is COMPUTED every run and NOT rendered. Three reasons it stays in the code:
# `field_agg` also accumulates `cell` (the headline four-cell bar) and `task_diffs` (the per-task
# section), the table is wanted again for the field-level reliability analysis, and building it each
# run keeps the f-strings exercised so they cannot rot into something that no longer runs. The report
# now answers "which field diverged" per task, in the drill blocks, next to the value it happened to.
_RENDER_PER_FIELD = False

#: Tool-name substrings that mark a WRITE, for the read/write call mix in the report. A display
#: split only — it decides which count a call is reported in, never whether it is scored. The
#: authoritative write set is tau2's own ``tool_type`` (used by ``writes_only`` for task selection);
#: matching on the name here keeps the report readable from ``results.json`` alone.
_WRITE_TOOL_HINTS = ("modify", "cancel", "return", "exchange", "book", "send", "update", "refuel",
                     "enable", "disable", "suspend", "resume", "transfer")


def _read_write_calls(rows: list[dict[str, Any]]) -> dict[str, int]:
    """Faithful/total tool-call counts split into reads and writes. Every call lands in exactly one."""
    out = {"read": 0, "read_faithful": 0, "write": 0, "write_faithful": 0, "total": 0}
    for r in rows:
        for c in ((r.get("responses") or {}).get("calls") or []):
            tool = c.get("tool") or ""
            side = "write" if any(h in tool for h in _WRITE_TOOL_HINTS) else "read"
            out[side] += 1
            out["total"] += 1
            if c.get("verdict") == "faithful":
                out[f"{side}_faithful"] += 1
    return out


def _write_trace_report(out_dir: Path) -> Optional[Path]:
    """Copy THIS run's simulator trajectories into the run dir and render ``trace.html``.

    The harness dumps every simulated call's full message walk to ``HARNESS_TRACE_DIR``
    (``/tmp/harness-traj/<condition>`` by default, set by ``scripts/harness_grid.sh``). That
    location is chosen at harness STARTUP, long before this run exists, and one long-lived
    harness serves many runs — so the dump is a rolling per-condition file, not a per-run
    artifact. Left there it would be untied to any results folder and gone with /tmp.

    Every record carries the ``run`` id we passed as ``X-Run-Id``, which is ``out_dir.name``.
    So the join is exact: filter the rolling file to this run's records, write them beside
    the results they explain, and render the page from the copy. The copy is what makes the
    run self-contained and archivable; the page is generated from it, so it can be rebuilt
    later with ``scripts/trace_page.py <run_dir>``.

    Best-effort: a missing dump (tracing off, or a harness started before it defaulted on)
    is normal and must not fail a scored run.
    """
    trace_root = Path(os.environ.get("HARNESS_TRACE_DIR") or "/tmp/harness-traj")
    if not trace_root.exists():
        return None
    try:
        mine = []
        # The dump dir may hold one subdir per condition; a run only ever talks to one
        # harness, so at most one contributes records — but scan all and let the filter decide.
        for src in sorted(trace_root.rglob("trajectory.jsonl")):
            for line in src.read_text(errors="ignore").splitlines():
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue  # a run killed mid-write leaves a partial last line
                if rec.get("run") == out_dir.name:
                    mine.append(line)
        if not mine:
            return None

        dest = out_dir / "trace.jsonl"
        dest.write_text("\n".join(mine) + "\n")

        # Render via the same script `just trace` uses — one renderer, not two.
        script = PROJECT_ROOT / "scripts" / "trace_page.py"
        if script.exists():
            subprocess.run(  # noqa: S603 — fixed argv, no shell
                [sys.executable, str(script), str(dest), "-o", str(out_dir / "trace.html")],
                check=False, capture_output=True, timeout=120,
            )
        return dest
    except Exception as exc:  # noqa: BLE001 — diagnostics must never fail a scored run
        print(f"  note: trace report skipped ({exc})")
        return None


def _write_html_report(out_dir: Path) -> Path:
    """Render ``out_dir/results.json`` into a colored, fully-labeled ``results.html``.

    Standalone — reads results.json itself, so it can be re-run on any past run dir. Values come
    from each row; when a row predates the verdict/failure-mode keys they are back-filled from the
    task's ``diff.json`` (which ``eval-recompute`` rewrites alongside the rows).
    """
    results = json.loads((out_dir / "results.json").read_text())
    cfg = results.get("config", {}) or {}
    summary = results.get("summary", {}) or {}
    seed = results.get("seed_check")
    rows = results.get("rows", []) or []
    # ABLATION conditions change what the state numbers MEAN, so the report has to know which one
    # produced this run. With the state store disabled the simulator holds no world at all: S0 is
    # empty, the seed gate fails, every task "diverges" before the first action, and the state
    # scores read as catastrophic failure. None of that is a measurement — there was nothing to
    # measure. Reported as-is it is a strawman, and the seed banner's advice ("reseed the harness")
    # is actively wrong, since there is no store to seed.
    abl = cfg.get("ablation") or {}
    stateless = bool(abl) and not abl.get("state", True)
    # Task-count back-compat. Two generations of stored runs are wrong here in different ways:
    #   * pre-two-way verdicts split the same tasks across `tasks_exact` + `tasks_equivalent`, so the
    #     new keys are simply absent;
    #   * runs written while the tally still ran over EVERY diffed task carry an inflated numerator
    #     (retail 60 where the honest count is 50; telecom 9 against a denominator of 1, i.e. 900%).
    # Both are repaired the same way — recount from the rows over the write-bearing subset — so the
    # counts are ALWAYS derived rather than trusted. Cheap (one pass over rows already in memory) and
    # it removes the class of bug entirely instead of guarding one shape of it.
    if summary and rows:
        _tch = [r["diff"] for r in rows
                if r.get("diff") and not r.get("response_error") and (r["diff"].get("n_touched") or 0) > 0]
        _F = ("faithful", "exact", "equivalent")   # legacy spellings, all meaning "no residual"
        if _tch:
            summary = {**summary,
                       "n_touched_tasks": len(_tch),
                       "tasks_faithful": sum(1 for d in _tch if d.get("verdict") in _F),
                       "tasks_diverged_verdict": sum(1 for d in _tch if d.get("verdict") == "diverged"),
                       "tasks_db_hash_match": sum(1 for d in _tch if d.get("db_hash_match")),
                       "tasks_faithful_not_hashed": sum(
                           1 for d in _tch if d.get("verdict") in _F and not d.get("db_hash_match"))}
    # Response grade is read up here, not at the doc assembly: the headline tiles, the per-task
    # tool-outputs table and the drill-block link all key off it, and reading `response_summary`
    # three times invited three different `or {}` spellings of "this run has no responses".
    rsum = results.get("response_summary") or {}
    # `defects` postdates most stored results.json. Derive it from the rows rather than `.get`-ing a
    # key that will be absent — a missing key here renders as "no defects", i.e. a clean bill of
    # health for a run full of them. (Same trap that made the Faithful column read 0 on every row.)
    if rsum and not rsum.get("defects"):
        try:
            rsum = {**rsum, "defects": summarize_responses(rows).get("defects") or []}
        except Exception:  # noqa: BLE001 — a defect list is a nice-to-have, never worth failing the report
            pass
    domain = cfg.get("domain", "?")

    # Verdicts stored before they went two-way. Both legacy values meant "no residual", so both map
    # to `faithful`; the distinction they carried (whether the full-state hash also matched) is
    # already on the row as `db_hash_match`, and is summarized as `tasks_faithful_not_hashed`.
    _LEGACY_VERDICT = {"exact": "faithful", "equivalent": "faithful"}

    def _enrich(task_id: Any, diff: dict) -> dict:
        """Row is the source of truth; fall back to the task's diff.json for the verdict /
        failure-mode / provenance keys when an older row lacks them (best-effort)."""
        if diff.get("verdict") is not None:
            v = diff["verdict"]
            return {**diff, "verdict": _LEGACY_VERDICT[v]} if v in _LEGACY_VERDICT else diff
        try:
            dj = json.loads((out_dir / "tasks" / str(task_id) / "final" / "diff.json").read_text())
            sm = dj.get("summary", {}) or {}  # direction + failure-mode counts (replaces residual_classes)
            ov = dj["diff"]["overall"]
            return {**diff,
                    # Same legacy mapping as above: a diff.json old enough to be the fallback is
                    # exactly the vintage that stored `exact` / `equivalent`.
                    "verdict": _LEGACY_VERDICT.get(dj.get("verdict"), dj.get("verdict")),
                    "matched_entities": diff.get("matched_entities", ov.get("matched")),
                    # Entity R/P + their denominators. An OLD diff.json predates entity_real/_sim, so
                    # the .get falls back to None → the rate renders blank and the micro pooling
                    # contributes 0 for that task rather than crashing; a recompute fills them in.
                    "entity_recall": diff.get("entity_recall", (ov.get("entity") or {}).get("recall")),
                    "entity_precision": diff.get("entity_precision", (ov.get("entity") or {}).get("precision")),
                    "entity_real": diff.get("entity_real", ov.get("entity_real")),
                    "entity_sim": diff.get("entity_sim", ov.get("entity_sim")),
                    "n_reconciled": len(dj.get("id_map", {}) or {}),
                    "n_ignored": ov.get("ignored_field_instances", 0),
                    "field_recall": diff.get("field_recall", ov.get("field_recall")),
                    "field_precision": diff.get("field_precision", ov.get("field_precision")),
                    "field_f1": diff.get("field_f1", ov.get("field_f1")),
                    "field_accuracy": diff.get("field_accuracy", ov.get("field_accuracy")),
                    "field_correct": diff.get("field_correct", ov.get("correct_cells")),
                    # Scope-split rate numerators. A pre-fix diff.json has neither key; fall back to
                    # the union `correct` so old runs still pool (they were the inflated ones — a
                    # recompute regenerates the split counts and the corrected rates).
                    "field_correct_real": diff.get("field_correct_real",
                                                   ov.get("correct_cells_real", ov.get("correct_cells"))),
                    "field_correct_sim": diff.get("field_correct_sim",
                                                  ov.get("correct_cells_sim", ov.get("correct_cells"))),
                    "field_touched_real": diff.get("field_touched_real", ov.get("real_cells")),
                    "field_touched_sim": diff.get("field_touched_sim", ov.get("sim_cells")),
                    "field_total": diff.get("field_total", ov.get("total_fields")),
                    "field_compared": diff.get("field_compared", ov.get("fields")),
                    # Leaf-grained twin (older diff.json without leaf keys → the .get falls back to None,
                    # rendered blank; a recompute regenerates them alongside the whole-field numbers).
                    "leaf_recall": diff.get("leaf_recall", ov.get("leaf_recall")),
                    "leaf_precision": diff.get("leaf_precision", ov.get("leaf_precision")),
                    "leaf_f1": diff.get("leaf_f1", ov.get("leaf_f1")),
                    "leaf_correct": diff.get("leaf_correct", ov.get("leaf_correct")),
                    "leaf_touched_real": diff.get("leaf_touched_real", ov.get("leaf_real")),
                    "leaf_touched_sim": diff.get("leaf_touched_sim", ov.get("leaf_sim")),
                    "leaf_total": diff.get("leaf_total", ov.get("leaf_total")),
                    "fabricated": sm.get("fabricated", 0), "extra_write": sm.get("extra_write", 0),
                    "dropped": sm.get("dropped", 0), "bad_field": sm.get("bad_field", ov.get("mismatched_fields", 0))}
        except Exception:  # noqa: BLE001 — best-effort enrichment
            return diff

    def plain(val: Any, cls: str = "") -> str:
        return f'<td class="num {cls}">{val if val is not None else ""}</td>'

    def dcount(val: Any) -> str:  # primary divergence: GREEN when clean (0), red when >0
        return f'<td class="num {"bad" if val else "good"}">{val if val is not None else 0}</td>'

    def dcount_u(val: Any) -> str:
        """``dcount`` that distinguishes UNMEASURED (None) from a clean zero.

        `dcount` renders None as a green 0, which for a metric a run predates is a false all-clear —
        "we found no empty returns" when the truth is "this run never looked". Blank + grey says so."""
        if val is None:
            return '<td class="num zero" title="not measured for this run">&mdash;</td>'
        return dcount(val)

    def rcount(val: Any, on: str, cls: str = "") -> str:
        """A call-verdict count, coloured in its own verdict's hue only when non-zero (Exact green,
        Equiv blue), grey at 0 — the reading `responses.html`'s per-tool table already uses. Diverged
        goes through `dcount` instead: like Dropped / Extra above, 0 is the GOOD outcome, not a null."""
        n = val or 0
        return f'<td class="num {cls} {on if n else "zero"}">{n}</td>'

    def frate(val: Any) -> str:  # continuous field rate in [0,1]: green ~perfect, amber, red
        if val is None:
            return '<td class="num"></td>'
        cls = "good" if val >= 0.999 else ("warn" if val >= 0.9 else "bad")
        return f'<td class="num {cls}">{val:.3f}</td>'

    def frate_d(val: Any, denom: Any) -> str:  # rate whose denominator can be 0 (recall/precision):
        # a 0/0 is VACUOUS (e.g. sim wrote nothing → precision "1.0" rewards silence). Show n/a, don't
        # colour it, and — critically — it is already excluded from the micro/macro aggregates above.
        if not denom:
            return '<td class="num zero" title="denominator 0 — rate undefined (excluded from aggregates)">n/a</td>'
        return frate(val)

    def minibar(correct: int, extra: int, missing: int, wrong: int) -> str:
        """Inline stacked mini-bar for one field's cell split (order matches the headline bar:
        correct green · extra blue · missing amber · wrong red — green never adjacent to red)."""
        tot = correct + extra + missing + wrong
        if not tot:
            return '<span class="mini"></span>'
        segs = "".join(
            f'<i class="seg {c}" style="width:{n / tot * 100:.4g}%"></i>'
            for c, n in (("correct", correct), ("extra", extra), ("missing", missing), ("wrong", wrong)) if n
        )
        return f'<span class="mini">{segs}</span>'

    # Verdicts are two-way now (`faithful` / `diverged`, plus `errored` = not scored). `exact` and
    # `equivalent` are kept ONLY so a results.json written before that change still colours its rows
    # instead of rendering them unstyled — both were faithful, so both read green/blue as they did.
    _VCLS = {"faithful": "good", "diverged": "bad", "errored": "warn",
             "exact": "good", "equivalent": "eq"}

    def verdict_cell(v: Any, cls: str = "") -> str:
        return f'<td class="verdict {cls} {_VCLS.get(v, "")}">{html.escape(str(v)) if v else "—"}</td>'

    body = []
    for row in rows:
        tid = html.escape(str(row.get("task_id")))
        # A transport/provider error means the task didn't truly run — render it as errored (not
        # scored), so a flaky rollout never reads as sim infidelity.
        resp_err = row.get("response_error")
        diff = None if resp_err else row.get("diff")
        note = "; ".join(
            f"{s} FAIL: {e}" for s, e in (("real", row.get("real_error")), ("sim", row.get("sim_error"))) if e
        )
        invalid = _sim_invalid_marker(row)
        # Telecom: a scored task whose sim state could not be mapped back — say so beside its id.
        tid_cell = tid + (f'<br><span class="tag bad" title="scored, unsolved">{html.escape(invalid)}</span>'
                          if invalid else "")
        if diff:
            diff = _enrich(row.get("task_id"), diff)
            tch = diff.get("n_touched", 0)
            body.append(
                f'<tr class="{"vac" if tch == 0 else ""}">'
                f'<td class="task">{tid_cell}</td>'
                f'{plain(row.get("n_actions"))}'
                # ENTITIES (the set): touched, matched, then the two set-diffs — Dropped (only in real)
                # and Extra (only in sim, = extra_write + fabricated collapsed). | FIELD fidelity (content).
                f'{plain(tch)}{plain(diff.get("matched_entities"))}'
                f'{dcount(diff.get("dropped", 0))}'
                f'{dcount((diff.get("extra_write", 0) or 0) + (diff.get("fabricated", 0) or 0))}'
                # FIELD fidelity (whole-field): Touched·real · Touched·sim · Correct · Recall · Prec.
                f'{plain(diff.get("field_touched_real"))}'
                f'{plain(diff.get("field_touched_sim"))}'
                # Correct = the RECALL numerator (⊆ Touched·real), so Correct ÷ Touched·real reads off
                # the row. The union count (which can exceed Touched·real) stays in diff.json.
                f'{plain(diff.get("field_correct_real", diff.get("field_correct")))}'
                f'{frate_d(diff.get("field_recall"), diff.get("field_touched_real"))}'
                f'{frate_d(diff.get("field_precision"), diff.get("field_touched_sim"))}'
                # LEAVES (finer twin): Touched·real · Touched·sim · Correct · Recall · Prec (same as fields).
                f'{plain(diff.get("leaf_touched_real"))}'
                f'{plain(diff.get("leaf_touched_sim"))}'
                f'{plain(diff.get("leaf_correct"))}'
                f'{frate_d(diff.get("leaf_recall"), diff.get("leaf_touched_real"))}'
                f'{frate_d(diff.get("leaf_precision"), diff.get("leaf_touched_sim"))}'
                f'{verdict_cell(diff.get("verdict"))}'
                f'</tr>'
            )
        else:
            skip = (f"errored — {resp_err}" if resp_err
                    else row.get("diff_skipped") or row.get("diff_error") or note or "—")
            body.append(
                f'<tr class="skip"><td class="task">{tid_cell}</td>'
                f'{plain(row.get("n_actions"))}'
                f'<td colspan="15">{html.escape(str(skip))}</td></tr>'
            )

    def card(k: str, v: str) -> str:
        return f'<div class="card"><div class="k">{k}</div><div class="v">{v}</div></div>'

    cards = []
    if summary:
        nt = summary.get("n_touched_tasks")
        tasks_v = f'{summary.get("n_diffed", 0)} of {summary.get("n_tasks", 0)}'
        if nt is not None:
            tasks_v += f' · {nt} changed the DB'
        cards.append(card("Tasks compared", tasks_v))
        cards.append(card("Verdict (faithful / diverged)",
                          f'{summary.get("tasks_faithful", 0)}'
                          f' / {summary.get("tasks_diverged_verdict", 0)}'))
        # Divergence totals, matching the row columns. Extra = extra_write + fabricated (both only-in-sim).
        cards.append(card("Dropped (only real)", str(summary.get("total_dropped", 0))))
        cards.append(card("Extra (only sim)",
                          str((summary.get("total_extra_write", 0) or 0)
                              + (summary.get("total_fabricated", 0) or 0))))
        cards.append(card("Bad fields", str(summary.get("total_bad_field", 0))))
        # Field fidelity headline (mean over write-bearing tasks): UNCONDITIONAL recall/precision/F1
        # over all cells (a dropped/fabricated entity costs its cells) + the conditional diagnostic.
        _fr, _fp, _ff = (summary.get("mean_field_recall_touched"),
                         summary.get("mean_field_precision_touched"),
                         summary.get("mean_field_f1_touched"))
        if _ff is not None:
            # Entity card FIRST, in the same "F1 (recall / prec)" shape as the two content grains:
            # it is the gate, so it reads before the field/leaf numbers it qualifies.
            _er, _ep, _ef = (summary.get("mean_entity_recall_touched"),
                             summary.get("mean_entity_precision_touched"),
                             summary.get("mean_entity_f1_touched"))
            if _ef is not None:
                cards.append(card("Entity F1 (recall / prec)",
                                  f'{_ef:.3f}  ({_er:.3f} / {_ep:.3f})'))
            cards.append(card("Field F1 (recall / prec)",
                              f'{_ff:.3f}  ({_fr:.3f} / {_fp:.3f})'))
            # Leaf-grained twin — the same F1 one level finer (partial credit within nested fields).
            _lr, _lp, _lf = (summary.get("mean_leaf_recall_touched"),
                             summary.get("mean_leaf_precision_touched"),
                             summary.get("mean_leaf_f1_touched"))
            if _lf is not None:
                cards.append(card("Leaf F1 (recall / prec)",
                                  f'{_lf:.3f}  ({_lr:.3f} / {_lp:.3f})'))
            cards.append(card("Field acc (macro / cond.)",
                              f'{summary.get("mean_field_accuracy_macro_touched", float("nan")):.3f}'
                              f' / {summary.get("mean_field_accuracy_touched", float("nan")):.3f}'))
        bk = summary.get("total_bad_by_kind") or {}
        if bk:
            cards.append(card("Bad fields (scalar/list/dict)",
                              f'{bk.get("scalar",0)} / {bk.get("list",0)} / {bk.get("dict",0)}'))
        # Denominator is the write-bearing subset, matching the verdict card above and the tally.
        cards.append(card("DB-hash matched",
                          f'{summary.get("tasks_db_hash_match",0)} / {summary.get("n_touched_tasks", summary.get("n_diffed",0))}'))
        # Normalization audit (applied before scoring; not shown per row). `faithful not hash-matched`
        # belongs here, not with the verdicts: it counts tasks that agree only through concessions we
        # declared, which is the same kind of quantity as reconciled / ignored.
        cards.append(card("Normalized (audit)",
                          f'{summary.get("total_reconciled", 0)} reconciled · {summary.get("total_ignored", 0)} ignored'
                          f' · {summary.get("tasks_faithful_not_hashed", 0)} faithful w/o hash'))
        if summary.get("tasks_response_error"):
            cards.append(card("Errored (excluded)",
                              f'{summary["tasks_response_error"]} — transport/provider failures'))
        if summary.get("tasks_incomplete"):
            cards.append(card("Replay errors", f'{summary["tasks_incomplete"]} excluded'))
    cs = summary.get("cost") or {}
    tok, usd, wall = cs.get("sim_total_tokens") or {}, cs.get("sim_cost_usd") or {}, cs.get("task_s") or {}
    if tok.get("total") is not None:
        cards.append(card("Sim tokens",
                          f'{tok["total"]:,.0f} total · {tok.get("mean", 0):,.0f}/task'
                          + (f' (med {tok["median"]:,.0f})' if tok.get("median") is not None else "")))
    if usd.get("total") is not None:
        cards.append(card("Sim cost", f'${usd["total"]:,.4f} total · ${usd.get("mean", 0):,.4f}/task'))
    if wall.get("total") is not None:
        cards.append(card("Wall clock",
                          f'{wall["total"] / 60:,.1f} min total · {wall.get("mean", 0):,.1f}s/task'))
    if summary and "n_scored" in summary:
        # Telecom: control/sim solve counts, and the scored tasks whose sim state was unusable.
        cards.append(card("Telecom (scored / solved)",
                          f'{summary["n_scored"]}/{summary.get("n_tasks", 0)} scored · solve real '
                          f'{summary.get("solve_real", 0)} · solve sim {summary.get("solve_sim", 0)} · '
                          f'{summary.get("n_sim_state_invalid", 0)} sim_state_invalid'))
    if seed and seed.get("per_task"):
        # Telecom: every task seeded by its own PUT and verified inside its replay.
        cards.append(card("Seed S0 sanity",
                          "✓ every task's seed verified" if _seed_ok(seed)
                          else f'⚠ seed failed on {len(seed.get("failed") or [])} task(s) (excluded)'))
    elif seed:
        ok = _seed_ok(seed)
        # Show entity overlap, not the conditional field_accuracy (0/0 = 1.0 with nothing matched).
        cards.append(card("Seed S0 sanity",
                          f'{"✓ clean" if ok else "⚠ DIVERGED"} '
                          f'(entity overlap {seed.get("entity_overlap", seed.get("entity_recall", float("nan"))):.4f}, '
                          f'hash {"Y" if seed.get("hash_match") else "N"})'))

    defs = "".join(f"<dt>{html.escape(k)}</dt><dd>{html.escape(v)}</dd>" for k, v in _HTML_DEFS)
    generated = datetime.now().strftime("%Y-%m-%d %H:%M")
    writes = " · writes-only" if cfg.get("writes_only") else ""
    # Two-row header: group bands on top, columns underneath. Column ORDER (17 cols, must match the body
    # cells): Task | Actions | Changed Matched Dropped Extra | Touched·real Touched·sim Correct Recall
    # Prec (FIELDS) | Touched·real Touched·sim Correct Recall Prec (LEAVES) | Verdict. Leaves is the
    # SAME metric one grain finer — leaf-level touched (leaf changed from seed), single Correct.
    # Recall = Correct÷Touched·real, Prec = Correct÷Touched·sim (both UNCONDITIONAL — the denominators
    # include dropped/extra entities' touched cells, so they can't be gamed by dropping). No union column
    # (that scope is matched-only, shown in the four-part bar); leaves omit Correct (it differs recall vs
    # precision side).
    # A field-cell = one (record, field) value. Touched·real = fields REAL changed (required writes,
    # recall denom); Touched·sim = fields SIM changed (precision denom); Touched·union = either side
    # (all cells in play); Correct = both sides changed it to the SAME value; Recall = Correct ÷ real,
    # Prec = Correct ÷ sim. LEAVES is the finer twin (a nested field expanded to scalar leaves).
    _sub = lambda t: f"<br><span style='font-weight:400;color:#888'>{t}</span>"  # noqa: E731
    head_html = (
        "<tr>"
        "<th class='task' rowspan='2'>Task</th>"
        "<th rowspan='2'>Actions</th>"
        "<th class='grp' colspan='4'>Entities &mdash; the set</th>"
        "<th class='grp' colspan='5'>Field fidelity &mdash; fields</th>"
        "<th class='grp' colspan='5'>&hellip; leaves</th>"
        "<th class='verdict gs' rowspan='2'>Verdict</th>"
        "</tr>"
        "<tr>"
        f"<th class='gs'>Changed{_sub('entities')}</th><th>Matched</th>"
        f"<th>Dropped{_sub('only real')}</th>"
        f"<th>Extra{_sub('only sim')}</th>"
        # FIELD fidelity — one field-cell (record × field) per count; three touched denominators + correct + rates.
        f"<th class='gs'>Touched&middot;real{_sub('req. writes')}</th>"
        f"<th>Touched&middot;sim{_sub('sim writes')}</th>"
        f"<th>Correct{_sub('agree')}</th>"
        f"<th>Recall{_sub('&divide; real')}</th>"
        f"<th>Prec{_sub('&divide; sim')}</th>"
        # LEAVES — the finer twin: identical structure to fields, one grain finer. A leaf is touched if
        # its value changed from the seed; Correct = changed to the same value on both (single-valued,
        # exactly as at field grain). Recall = Correct ÷ Touched·real, Prec = Correct ÷ Touched·sim.
        f"<th class='gs'>Touched&middot;real{_sub('leaf req.')}</th>"
        f"<th>Touched&middot;sim{_sub('leaf sim')}</th>"
        f"<th>Correct{_sub('leaf agree')}</th>"
        f"<th>Recall{_sub('leaf')}</th>"
        f"<th>Prec{_sub('leaf')}</th>"
        "</tr>"
    )

    # ---- the tool-outputs TWIN of the table above ------------------------------------------------ #
    # Same tasks, same order, same grammar, one link earlier in the chain: what each gold call
    # RETURNED, not what it wrote. Defined here, beside `head_html`, because the twin claim is only
    # true if the two <thead>s stay in step — reading one without the other is how they drift apart.
    # 16 cols (no Dropped/Extra: both sides replay the SAME gold calls, so the call sets align by
    # construction and Faithful+Diverged = Calls exactly. Empty is a SUBSET of Diverged, so it sits
    # inside that group and does not disturb the sum.)
    resp_table_html = ""
    if rsum.get("total_calls"):
        rhead_html = (
            "<tr>"
            "<th class='task' rowspan='2'>Task</th>"
            "<th rowspan='2'>Calls</th>"
            "<th class='grp' colspan='3'>Calls &mdash; same or different</th>"
            "<th class='grp' colspan='5'>Return fidelity &mdash; fields</th>"
            "<th class='grp' colspan='5'>&hellip; leaves</th>"
            "<th class='verdict gs' rowspan='2'>Verdict</th>"
            "</tr>"
            "<tr>"
            # CALL verdicts — disjoint and exhaustive over the task's calls, and two-way by
            # construction (see `response_diff`): byte-exactness is a BIT beside the verdict, not a
            # grade. Its boundary is JSON spelling (null ≡ absent, `1200.0` vs `"1200"`, reconciled
            # ids), all of which the normalizations already declared non-divergences — so it moves
            # with the serializer, not with fidelity. Counted per-tool in responses.html, where the
            # question it answers (is our serializer drifting from tau2's?) actually belongs.
            f"<th class='gs'>Faithful{_sub('same thing')}</th>"
            f"<th>Diverged{_sub('differ')}</th>"
            # EMPTY — inside this group because it is a SUBSET of Diverged, not a third bucket. The
            # one failure the rates below cannot show (sim returned nothing → precision has a 0
            # denominator → n/a → dropped from the aggregates).
            f"<th>Empty{_sub('sim returned nothing')}</th>"
            # RETURN fidelity — one return-cell (one top-level field of one call's return) per count.
            f"<th class='gs'>Cells&middot;real{_sub('real returned')}</th>"
            f"<th>Cells&middot;sim{_sub('sim returned')}</th>"
            f"<th>Correct{_sub('agree')}</th>"
            f"<th>Recall{_sub('&divide; real')}</th>"
            f"<th>Prec{_sub('&divide; sim')}</th>"
            # LEAVES — the same one grain finer, and the primary grain for returns.
            f"<th class='gs'>Leaves&middot;real{_sub('leaf real')}</th>"
            f"<th>Leaves&middot;sim{_sub('leaf sim')}</th>"
            f"<th>Correct{_sub('leaf agree')}</th>"
            f"<th>Recall{_sub('leaf')}</th>"
            f"<th>Prec{_sub('leaf')}</th>"
            "</tr>"
        )
        rbody = []
        # Raw `rows` order, exactly as the state table's body loop iterates it — row parity with the
        # table above is the whole point, so this must NOT sort. (The drill blocks and responses.html
        # sort by `_task_key`; that divergence predates this table and is not fixed here.)
        for row in rows:
            rtid = html.escape(str(row.get("task_id")))
            rp = row.get("responses") or {}
            sc = rp.get("score") or {}
            lf = rp.get("leaf") or {}
            # DERIVED, never read: `faithful` and `empty` postdate most stored results.json, and a
            # `.get` miss would render a silent 0 — indistinguishable from a real zero, which is
            # exactly how the Faithful column first shipped reading 0 on every row. exact+equivalent
            # is the derivation that holds on BOTH formats: pre-two-way runs stored them as disjoint
            # verdict counts summing to faithful, and current runs store `equivalent` as the derived
            # remainder `faithful - exact`, so the sum is `faithful` either way. `empty` has no such
            # fallback, so it counts the per-call flags and stays None (blank, not 0) on runs with
            # neither. Same reason the headline tile recomputes `_cf` instead of reading it.
            r_faithful = (rp.get("exact") or 0) + (rp.get("equivalent") or 0)
            r_empty = rp.get("empty")
            if r_empty is None:
                calls = rp.get("calls") or []
                r_empty = (sum(bool(c.get("empty")) for c in calls)
                           if any("empty" in c for c in calls) else None)
            if not rp.get("n_calls"):
                # Still gets a row — never omit one, or the two tables stop reading line against line.
                why = (row.get("response_error")
                       or ("no gold tool calls in this task" if rp else "no responses captured"))
                rbody.append(
                    f'<tr class="skip"><td class="task">{rtid}</td>'
                    f'{plain(0)}'
                    f'<td colspan="14">{html.escape(str(why))}</td></tr>'  # 16 cols − Task − Calls
                )
                continue
            rbody.append(
                f'<tr>'
                f'<td class="task">{rtid}</td>'
                f'{plain(rp.get("n_calls"))}'
                # Faithful grey at 0 (a count with nothing to celebrate); Diverged / Empty are
                # green at 0 and red above, since 0 is the GOOD outcome for both.
                f'{rcount(r_faithful, "good", "gs")}'
                f'{dcount(rp.get("diverged"))}'
                f'{dcount_u(r_empty)}'
                # RETURN fidelity (field grain): pooled over the task's calls, never a mean of rates.
                f'{plain(sc.get("real_cells"), "gs")}'
                f'{plain(sc.get("sim_cells"))}'
                f'{plain(sc.get("correct"))}'
                f'{frate_d(sc.get("recall"), sc.get("real_cells"))}'
                f'{frate_d(sc.get("precision"), sc.get("sim_cells"))}'
                # LEAVES (finer twin): identical structure, one grain down.
                f'{plain(lf.get("real_leaves"), "gs")}'
                f'{plain(lf.get("sim_leaves"))}'
                f'{plain(lf.get("correct"))}'
                f'{frate_d(lf.get("recall"), lf.get("real_leaves"))}'
                f'{frate_d(lf.get("precision"), lf.get("sim_leaves"))}'
                # Recomputed from the diverged COUNT rather than read from `verdict`, so rows written
                # before the verdict went two-way (when a row could read "Faithful 5 / Diverged 0"
                # yet say "equivalent") still render in step with the Faithful column beside it.
                f'{verdict_cell("diverged" if rp.get("diverged") else "faithful", "gs")}'
                f'</tr>'
            )
        _rsc = rsum.get("score") or {}
        # Run totals are sums of non-negative per-task counts, so 0 missing + 0 extra for the run
        # means 0 on every row — the "R = P on every row" claim below is then exact, not a guess.
        _rp_eq = _rsc.get("missing") == 0 and _rsc.get("extra") == 0
        resp_table_html = (
            "<h2>Per-task tool outputs</h2>"
            # Deliberately the same length and shape as the state table's intro above (~90 words):
            # column definitions only. The REASONING (why the verdict is two-way and byte-exactness is
            # only a bit, why Empty is broken out) belongs in DECISIONS.md — a caption that argues for
            # its own metric is how this one grew to 286 words.
            "<p style='color:#555;margin:2px 2px 8px'>Same tasks, same order as above, one link "
            "earlier: what each gold call <b>RETURNED</b>, not what it wrote. All counts below are "
            "<b>return-cells</b> (one top-level field of one call's return; a whole nested list/dict = "
            "ONE cell), <b>pooled</b> over the task's calls. &nbsp;<b>Calls</b>: <b>Faithful</b> = the "
            "sim said the same thing · <b>Diverged</b> = it did not · <b>Empty</b> = it said nothing "
            "(a subset of Diverged). &nbsp;<b>Fields</b>: <b>Cells&middot;real</b> = cells real "
            "returned · <b>Cells&middot;sim</b> = cells the sim returned · <b>Correct</b> = both "
            "returned the same value · <b>Recall</b> = Correct&divide;Cells&middot;real · <b>Prec</b> "
            "= Correct&divide;Cells&middot;sim. &nbsp;<b>Leaves</b> = the same, one grain finer "
            "(nested cell &rarr; scalar leaves) and the primary grain here. Per-call detail: "
            "<a href='responses.html'>responses.html</a>.</p>"
            f"<table class='rt'><thead>{rhead_html}</thead><tbody>{''.join(rbody)}</tbody>"
            "<caption>Verdict: green = every call faithful · red = at least one diverged. Independent "
            "of the state verdict above &mdash; a wrong price can still leave a matching DB. "
            "Diverged / Empty: green = 0 (clean), red = &gt;0, as Dropped / Extra are above. "
            "<b>n/a</b> = a 0 denominator (that side returned nothing) &mdash; never 1.000. "
            "Grey rows = no calls to compare."
            # Kept (short) because a reader WILL notice two identical columns and suspect a bug.
            + (" Field Recall = Prec on every row here: 0 missing + 0 extra, so both reduce to "
               "<code>Correct&divide;(Correct+wrong)</code>. Leaves still separate." if _rp_eq else "")
            + "</caption></table>"
        )

    # Per-field reliability (aggregated across write-bearing tasks) — which fields does the sim
    # get wrong? Built from each task's diff.json (per_store.<store>.field.by_field). Conditional
    # on the entity matching (comparing a field value needs both sides), so it is the diagnostic
    # companion to the unconditional recall/precision headline above.
    field_agg: dict[tuple, dict[str, Any]] = {}
    cell = {"correct": 0, "wrong": 0, "missing": 0, "extra": 0}  # four-cell totals over matched entities
    task_diffs: dict[str, dict[str, Any]] = {}                   # task id → its whole diff.json (per-task section)
    for r in rows:
        if r.get("response_error") or not r.get("diff"):
            continue
        try:
            dj = json.loads((out_dir / "tasks" / str(r.get("task_id")) / "final" / "diff.json").read_text())
            ps = (dj.get("diff") or {}).get("per_store", {}) or {}
        except Exception:  # noqa: BLE001 — best-effort
            continue
        task_diffs[str(r.get("task_id"))] = dj
        for store, st in ps.items():
            for fname, bf in ((st.get("field") or {}).get("by_field") or {}).items():
                a = field_agg.setdefault(
                    (store, fname),
                    {"compared": 0, "correct": 0, "wrong": 0, "missing": 0, "extra": 0,
                     "kind": bf.get("kind", "scalar")})
                for kk in ("compared", "correct", "wrong", "missing", "extra"):
                    a[kk] += bf.get(kk, 0)
                    if kk in cell:
                        cell[kk] += bf.get(kk, 0)
    field_rows = sorted(
        ((s, f, v["compared"], v["correct"], v["wrong"], v["missing"], v["extra"], v["kind"])
         for (s, f), v in field_agg.items() if v["compared"] - v["correct"] > 0),
        key=lambda t: (t[3] / t[2] if t[2] else 0.0, -(t[2] - t[3])),  # accuracy asc, then more-bad first
    )
    n_perfect = sum(1 for v in field_agg.values() if v["compared"] and v["compared"] == v["correct"])
    def acc_cell(comp: int, corr: int, extra: int, miss: int, wrong: int) -> str:
        acc = corr / comp if comp else 1.0
        clr = "#11692b" if acc >= 0.999 else ("#8a5a00" if acc >= 0.9 else "#b3261e")
        return (f'<td style="text-align:left;white-space:nowrap">{minibar(corr, extra, miss, wrong)}'
                f'&nbsp;<b style="font-variant-numeric:tabular-nums;color:{clr}">{acc:.3f}</b></td>')

    # Built unconditionally, rendered only when `_RENDER_PER_FIELD` (module level, see the flag's note).
    if field_rows:
        pf_body = "".join(
            f'<tr><td class="task">{html.escape(s)}</td><td class="task">{html.escape(f)}</td>'
            f'<td class="num">{kind}</td><td class="num">{comp}</td>'
            f'{acc_cell(comp, corr, extra, miss, wrong)}'
            f'<td class="num {"bad" if wrong else "zero"}">{wrong}</td>'
            f'<td class="num {"warn" if miss else "zero"}">{miss}</td>'
            f'<td class="num {"eq" if extra else "zero"}">{extra}</td></tr>'
            for (s, f, comp, corr, wrong, miss, extra, kind) in field_rows
        )
        per_field_html = (
            "<h2>Per-field reliability &mdash; which fields the sim gets wrong</h2>"
            "<p style='color:#666;margin:2px 2px 8px'>Over TOUCHED fields (changed from the seed) of matched "
            f"entities across all write-bearing tasks. {n_perfect} field(s) reproduced perfectly are "
            "omitted. Worst accuracy first; Kind = value type (a whole list/dict is one field). The three "
            "failure columns are disjoint: <b>Value-wrong</b> = present on both sides, values differ · "
            "<b>Missing</b> = in real, absent in sim · <b>Extra</b> = in sim, absent in real.</p>"
            "<table><thead><tr><th class='task'>Store</th><th class='task'>Field</th><th>Kind</th>"
            "<th>Compared</th><th class='task'>Accuracy</th><th>Value<br>wrong</th>"
            "<th>Missing</th><th>Extra</th></tr></thead>"
            f"<tbody>{pf_body}</tbody></table>"
        )
    else:
        per_field_html = ("<h2>Per-field reliability</h2><p style='color:#11692b'>Every compared field "
                          "matched on all matched entities — no field-value divergence.</p>")

    # ---- headline dashboard: the 4-5 numbers that matter, big and status-colored ---------------- #
    def scls(x: float | None) -> str:  # score -> status class (green ~perfect, amber, red)
        # nan is UNMEASURED, not bad: every comparison against nan is False, so without this guard a
        # missing rate would fall through to the red `bad` class and read as a hard failure.
        if x is None or x != x:
            return ""
        return "good" if x >= 0.999 else ("warn" if x >= 0.9 else "bad")

    # role marks which tiles are the fidelity metric vs the gates you read them through.
    _ROLE = {"primary": "the metric", "gate": "gate", "summary": "rollup"}

    def tile(k: str, v: str, sub: str = "", cls: str = "", role: str = "") -> str:
        s = f'<div class="s">{sub}</div>' if sub else ""
        r = f'<div class="role {role}">{_ROLE.get(role, "")}</div>' if role else ""
        return f'<div class="tile {cls} r-{role}"><div class="k">{k}</div>{r}<div class="v">{v}</div>{s}</div>'

    def hcap(t: str) -> str:  # group label above a tile row — .split .cap typography, no card around it
        return f'<div class="hcap" style="margin-bottom:0">{t}</div>'   # .hero already brings 16px top

    _mr = lambda v: (f"{v:.3f}" if v is not None and v == v else "—")  # nan-safe  # noqa: E731
    hero_a = hero_b = ""
    if summary and summary.get("n_diffed"):
        # Entity grain, MICRO — grain-matched to the write tiles below (which are micro), so the gate
        # and the metric it gates are pooled the same way. R and P are shown beside F1 because F1
        # hides the DIRECTION of a one-sided entity divergence: recall < 1 means the sim DROPPED
        # records real wrote, precision < 1 means it INVENTED records real never had. Those are two
        # different bugs and the counted vocabulary (dropped vs fabricated/extra_write) splits them.
        erec = summary.get("micro_entity_recall")
        eprec = summary.get("micro_entity_precision")
        ef1 = summary.get("micro_entity_f1")
        # Headline = MICRO (pooled) recall/precision — the robust, paper-facing number (a 1-cell task
        # can't swing it; no vacuous 0/0). Shown at leaf grain (partial credit on nested fields, which
        # is where ~95% of this domain's writes live); the field-grain twin sits in the aggregate table.
        frec = summary.get("micro_leaf_recall")
        fprec = summary.get("micro_leaf_precision")
        # WRITE-BEARING denominator, matching the tally that produced `tasks_faithful` and every rate
        # in this tile group. Falls back to `n_diffed` only for a stored run that predates the key.
        n_diff = summary.get("n_touched_tasks", summary.get("n_diffed", 0)) or 0
        # FAITHFUL, not byte-exact: the tile is a rollup of the reported verdict, and the hash is a
        # cross-check reported in the cards. A headline built on the hash would move with the
        # serializer (see `state_diff.verdict`) — the same reason the response tile reports faithful.
        n_faithful = summary.get("tasks_faithful", 0)
        faithful_rate = (n_faithful / n_diff) if n_diff else 0.0
        # Role marks the priority: Write recall + precision (MICRO, leaf) ARE the fidelity metric
        # (recall primary); Entity F1 and Seed are gates you read them through; Tasks faithful is a rollup.
        # With no state store every tile below is a 0-over-nothing, and a red "0.000" is read as a
        # measured failure. Render the whole group as n/a instead: the condition was never asked to
        # hold a world, so there is no state fidelity to report — only response fidelity applies.
        if stateless:
            tiles = [tile(t, "n/a", sub, "eq", role=role) for t, sub, role in (
                ("Entity R/P", "no state store — nothing to compare", "gate"),
                ("Entity F1", "no state store — nothing to compare", "gate"),
                ("Write recall", "no state store — nothing to compare", "primary"),
                ("Write precision", "no state store — nothing to compare", "primary"),
                ("Tasks faithful", "not applicable without a state store", "summary"),
            )]
        else:
            tiles = [
                tile("Entity R/P", f"{_mr(erec)}&thinsp;/&thinsp;{_mr(eprec)}",
                     "records reproduced / records right (micro)",
                     scls(min(x for x in (erec, eprec) if x is not None and x == x)
                          if any(x is not None and x == x for x in (erec, eprec)) else None),
                     role="gate"),
                tile("Entity F1", _mr(ef1),
                     "did the sim create the right records", scls(ef1), role="gate"),
                tile("Write recall", _mr(frec),
                     "of real's writes, how many reproduced (leaf · micro)", scls(frec), role="primary"),
                tile("Write precision", _mr(fprec),
                     "of the sim's writes, how many were right (leaf · micro)", scls(fprec), role="primary"),
                tile("Tasks faithful", f"{faithful_rate * 100:.0f}%",
                     f"{n_faithful} of {n_diff} with no residual",
                     "good" if faithful_rate >= 0.999 else "eq", role="summary"),
            ]
        if seed:
            ok = _seed_ok(seed)
            if stateless:
                # A "diverged" seed here is the condition, not a defect: no store means no S0 to
                # match. Flagging it red would put a failure marker on a control that behaved
                # exactly as designed, and send the reader looking for a bug that is not there.
                tiles.append(tile("Seed sanity", "n/a", "no state store in this condition",
                                  "eq", role="gate"))
            else:
                tiles.append(tile("Seed sanity", "✓ clean" if ok else "⚠ diverged",
                                  "transform(real S0) vs sim S0", "good" if ok else "bad", role="gate"))
        hero_a = (f'{hcap("state divergence &mdash; what the writes left behind")}'
                  f'<div class="hero">{"".join(tiles)}</div>')
        # A failed seed gate INVALIDATES every number in this report: the two sides never held the
        # same starting world, so each "divergence" is a seeding artifact, not sim infidelity. The
        # tile alone was too easy to skim past (a 12KB placeholder DB scored against a 2.3MB seed
        # still rendered a full, plausible-looking verdict), so say it once, unmissably, up top.
        if stateless:
            # An ablation with no state store. The seed gate necessarily fails and every state
            # number below is vacuous — but this is the CONDITION, not a defect, so it gets its own
            # banner. Emitting the seed-diverged one here would tell the reader to reseed a harness
            # that has no store to seed, and would frame a deliberate baseline as a broken run.
            hero_a = (
                '<div class="herokey" style="border-color:#cbd5e1;background:#f8fafc">'
                '<b>ABLATION: no state store &mdash; the state numbers below are not applicable.</b> '
                'This condition runs the simulator without a seed database or persistence, so it '
                'holds no world: S<sub>0</sub> is empty, every task diverges before the first gold '
                'action, and the state scores measure the ABSENCE of a store rather than any failure '
                'to reproduce a state. Do not read them as fidelity and do not reseed &mdash; there '
                'is no store to seed. Compare this condition on <b>response fidelity</b> (the second '
                'group below), which is defined for every condition because both sides replay the '
                'same gold call sequence.</div>'
            ) + hero_a
        elif seed and not _seed_ok(seed):
            n_miss, n_extra = seed.get("only_in_real"), seed.get("only_in_sim")
            hero_a = (
                '<div class="herokey" style="border-color:#f2c4c0;background:#fdf3f2">'
                '<b>&#9888; SEED DIVERGED &mdash; the fidelity numbers below are not measuring '
                'simulation fidelity.</b> The sim\'s starting world (S0) is not the eval seed: '
                f'<b>{n_miss}</b> entities the real seed has are absent from the sim'
                + (f' and <b>{n_extra}</b> are present only in the sim' if n_extra else '')
                + '. Every task therefore diverges before the first gold action, so the scores below '
                'reflect a wrong database, not the skill. Reseed the harness '
                '(<code>just push-db &lt;skill&gt;</code>) and re-capture; see '
                '<code>seed_check.json</code>.</div>'
            ) + hero_a

    # Second group: the SAME grade (recall/precision, pooled) over a DIFFERENT unit — one cell is one
    # field of one tool RETURN, not one record×field of the DB — so it mirrors group A tile-for-tile
    # and role-for-role instead of inventing a second vocabulary. LEAF grain for two reasons: grain
    # parity with group A (which says leaf · micro), and it is the response report's own declared
    # primary grade. At FIELD grain recall and precision collapse to one number whenever the sim
    # returns real's field set (both 0.908 in the current artifact) — two tiles showing one number is
    # worse than one tile. Pooled by construction = MICRO; say "micro", never "average".
    # No `gate` role here: call sets are aligned by construction (same tool, same args), so nothing
    # plays the part a state gate plays.
    # The summary tiles report FAITHFUL, not byte-exact: with faithful + diverged = calls the two
    # summary tiles are complements, which is the honest shape — the old "Calls exact" tile put a
    # SERIALIZER-dependent number in the headline (the same 103 airline calls read 34 exact under one
    # serializer and 6 under another, with faithful barely moving). See the Faithful column.
    # The whole group VANISHES without responses: an unmeasured dimension rendering as "0%" is
    # worse than no tile at all. Side effect worth knowing: a run with responses but n_diffed == 0
    # used to render no hero and now renders group B; a run with neither still renders hero = "".
    if rsum.get("total_calls"):
        _tc = rsum["total_calls"]
        _cd = rsum.get("calls_diverged", 0) or 0
        _cemp = rsum.get("calls_empty", 0) or 0
        # Recomputed, not read, so a results.json written before `calls_faithful` existed still works.
        # exact+equivalent sums to faithful under both storage formats — see `r_faithful` above.
        _cf = (rsum.get("calls_exact", 0) or 0) + (rsum.get("calls_equivalent", 0) or 0)
        _cer = _cf / _tc if _tc else 0.0
        _rl, _rpr = (rsum.get("leaf") or {}).get("recall"), (rsum.get("leaf") or {}).get("precision")
        # MODULE-level _rcls, not the local scls: _rcls maps nan → `zero` (unmeasured), scls(nan) → `bad`.
        rtiles = [
            tile("Calls faithful", f"{_cer * 100:.0f}%",
                 f"{_cf} of {_tc} returns said the same thing",
                 "good" if _cer >= 0.999 else "eq", role="summary"),
            tile("Return recall", _mr(_rl),
                 "of what real returned, how much the sim reproduced (leaf &middot; micro)",
                 _rcls(_rl), role="primary"),
            tile("Return precision", _mr(_rpr),
                 "of what the sim returned, how much was right (leaf &middot; micro)",
                 _rcls(_rpr), role="primary"),
            tile("Calls diverged", f"{_cd}",
                 f"of {_tc}" + (f" &middot; {_cemp} returned nothing at all" if _cemp else ""),
                 "good" if not _cd else "bad", role="summary"),
        ]
        hero_b = (f'{hcap("tool outputs &mdash; what the calls returned")}'
                  f'<div class="hero">{"".join(rtiles)}</div>')

    # The note explains BOTH groups, state sentences first so its order matches the groups'.
    note = ""
    if hero_a or hero_b:
        note = ("<div class='herokey'><b>Write recall &amp; precision</b> are STATE fidelity's metric "
                "(recall primary — of what real writes, how much the sim reproduces), shown "
                "<b>micro-averaged</b> (pooled over all touched cells) at leaf grain. Read them only when "
                "the two <b>gates</b> are healthy: <b>Seed</b> clean (the transform is trustworthy) and "
                "<b>Entity R/P/F1</b> high (the right records exist to compare &mdash; entity <i>recall</i> "
                "below 1 means the sim DROPPED records real wrote, entity <i>precision</i> below 1 means it "
                "INVENTED records real never had). Tasks faithful is a coarse rollup. "
                "The <b>Aggregate state metrics</b> table below gives the entity/field/leaf &times; micro/macro grid."
                + (" <b>Return recall &amp; precision</b> are the same grade over a different unit &mdash; one cell = "
                   "one field of one tool RETURN, pooled over the run's calls &mdash; so the two groups are read side "
                   "by side and never summed: a call can quote a wrong price and still leave a matching DB, and a "
                   "faithful return can still be written wrong. The <b>Aggregate tool-output metrics</b> table below "
                   "gives their own field/leaf &times; micro/macro grid. Per task, see <b>Per-task tool outputs</b> "
                   "below; per call, <a href='responses.html'>responses.html</a>." if hero_b else "")
                + "</div>")
    hero = hero_a + hero_b + note

    # ---- aggregate metrics table: the field/leaf × micro/macro grid (the paper-facing table) ---- #
    # MICRO pools raw counts (ΣCorrect ÷ ΣTouched); MACRO means the per-task rates. Leaf·micro is the
    # recommended paper metric: robust to small denominators and (leaf) credits partial nested writes.
    agg_html = ""
    if summary and summary.get("n_touched_tasks"):
        nt = summary.get("n_touched_tasks", 0)
        f3 = lambda v: (f"{v:.3f}" if isinstance(v, (int, float)) and v == v else "—")  # nan-safe  # noqa: E731
        def _micro_row(grain: str, key: str, paper: bool) -> str:
            r, p, f = (summary.get(f"micro_{key}_recall"), summary.get(f"micro_{key}_precision"),
                       summary.get(f"micro_{key}_f1"))
            c, tr, ts = (summary.get(f"micro_{key}_correct"), summary.get(f"micro_{key}_touched_real"),
                         summary.get(f"micro_{key}_touched_sim"))
            tag = ' <span class="tag eq">paper</span>' if paper else ""
            hl = ' style="background:#f3f8ff"' if paper else ""
            # Recall is the emphasized column (it is the primary rate) — but STATUS-coloured, not
            # hardcoded red: a perfect entity recall rendered in the red `bad` class read as a failure.
            return (f'<tr{hl}><td class="task">{grain}{tag}</td><td class="task">micro <span style="color:#888">(pooled)</span></td>'
                    f'<td class="num {scls(r)}" style="font-weight:650">{f3(r)}</td><td class="num">{f3(p)}</td>'
                    f'<td class="num">{f3(f)}</td><td class="num">{c}</td><td class="num">{tr}</td><td class="num">{ts}</td></tr>')
        def _macro_row(grain: str, key: str, vac: int) -> str:
            r, p, f = (summary.get(f"mean_{key}_recall_touched"), summary.get(f"mean_{key}_precision_touched"),
                       summary.get(f"mean_{key}_f1_touched"))
            pnote = f'{f3(p)}<span style="color:#8a8a8a"> *</span>' if vac else f3(p)
            # Macro's "denominator" is the number of tasks averaged, not cells: recall over ALL write-bearing
            # tasks (nt), precision over the non-vacuous subset (nt − vac). Shown with a "t" so it never reads
            # as a cell count (the micro rows above). Correct has no macro analog (a mean of rates, no numerator).
            _t = lambda n: f'{n}<span style="color:#8a8a8a"> t</span>'  # noqa: E731
            return (f'<tr><td class="task">{grain}</td><td class="task">macro <span style="color:#888">(task mean)</span></td>'
                    f'<td class="num">{f3(r)}</td><td class="num">{pnote}</td><td class="num">{f3(f)}</td>'
                    f'<td class="num zero">—</td><td class="num zero">{_t(nt)}</td><td class="num zero">{_t(nt - vac)}</td></tr>')
        vf, vl = summary.get("n_field_vacuous_precision", 0), summary.get("n_leaf_vacuous_precision", 0)
        ve = summary.get("n_entity_vacuous_precision", 0)
        # Entity rows sit LAST, after leaf and field: it is the coarsest grain and a GATE (do the
        # records exist to compare at all?) rather than the fidelity metric, so it reads as the
        # precondition under the two content grains, not as a third competing headline. Its Correct
        # column counts MATCHED ENTITIES and its denominators are entity counts, not cells — said
        # explicitly in the caption, because the column headers are shared with the cell rows.
        rows_agg = (
            _micro_row("Leaf", "leaf", paper=True)
            + _micro_row("Field", "field", paper=False)
            + _macro_row("Leaf", "leaf", vl)
            + _macro_row("Field", "field", vf)
            + _micro_row("Entity", "entity", paper=False)
            + _macro_row("Entity", "entity", ve)
        )
        vac_note = ""
        if vf or vl or ve:
            _vparts = ", ".join(f"{n} at {g} grain" for n, g in ((vf, "field"), (vl, "leaf"), (ve, "entity")) if n)
            vac_note = (f" &nbsp;<b>*</b> macro precision excludes vacuous 0/0 tasks "
                        f"(sim wrote nothing): {_vparts}.")
        agg_html = (
            "<h2>Aggregate state fidelity metrics</h2>"
            f"<p style='color:#666;margin:2px 2px 8px'>Over the <b>{nt}</b> write-bearing tasks. "
            "<b>Micro</b> pools the raw counts (Recall = &Sigma;Correct &divide; &Sigma;Touched&middot;real) — the "
            "robust, denominator-safe headline; <b>macro</b> means the per-task rates (each task weighted "
            "equally), a dispersion view. <b>Leaf&middot;micro</b> is the recommended paper metric; the "
            "<b>Entity</b> rows are the <i>gate</i> &mdash; whether the records exist to compare at all.</p>"
            "<table><thead><tr><th class='task'>Grain</th><th class='task'>Aggregation</th>"
            "<th>Recall</th><th>Precision</th><th>F1</th><th>Correct</th>"
            "<th>Touched&middot;real</th><th>Touched&middot;sim</th></tr></thead>"
            f"<tbody>{rows_agg}</tbody>"
            f"<caption>Recall = of real's writes, how many reproduced (primary) · Precision = of the "
            f"sim's writes, how many right. Last three columns are the denominators: <b>cells</b> on "
            f"micro rows, <b>tasks</b> averaged (<b>t</b>) on macro rows. <b>Entity</b> rows count "
            f"<b>records</b>, not cells &mdash; a recall shortfall = <b>dropped</b>, a precision "
            f"shortfall = <b>fabricated</b>/<b>extra-write</b>.{vac_note}</caption></table>"
        )

    # ---- the tool-outputs TWIN of the grid above: field/leaf × micro/macro over CALLS ----------- #
    # Row for row and column for column the same table, one link earlier in the chain: the unit is a
    # return-cell/leaf, not a written one. Row ORDER matches the state grid (leaf·micro first) so the
    # two read line against line. The primary row is LEAF&middot;micro — the word `primary` is the
    # response report's own (`_write_response_html_report`'s formula box: "LEAF is the primary
    # grade"), NOT the state grid's `paper`, because inventing a third label for the same idea is how
    # the two halves of this page drift apart. Absent entirely without responses.
    ragg_html = ""
    if rsum.get("total_calls"):
        rnt = rsum.get("n_tasks", 0)
        f3 = lambda v: (f"{v:.3f}" if isinstance(v, (int, float)) and v == v else "—")  # nan-safe  # noqa: E731
        _t = lambda n: f'{n}<span style="color:#8a8a8a"> t</span>'  # noqa: E731
        def _rmicro_row(grain: str, g: dict[str, Any], unit: str, primary: bool) -> str:
            tag = ' <span class="tag eq">primary</span>' if primary else ""
            hl = ' style="background:#f3f8ff"' if primary else ""
            return (f'<tr{hl}><td class="task">{grain}{tag}</td><td class="task">micro <span style="color:#888">(pooled)</span></td>'
                    # Colour BY VALUE (`_rcls`), never hardcoded: this cell said `bad` unconditionally,
                    # so retail's 0.981 leaf recall — the headline primary — rendered red like a
                    # failure. Same fix the state grid's twin row already carries.
                    f'<td class="num {_rcls(g.get("recall"))}" style="font-weight:650">{f3(g.get("recall"))}</td>'
                    f'<td class="num">{f3(g.get("precision"))}</td>'
                    f'<td class="num">{f3(g.get("f1"))}</td><td class="num">{g.get("correct")}</td>'
                    f'<td class="num">{g.get(f"real_{unit}")}</td><td class="num">{g.get(f"sim_{unit}")}</td></tr>')
        def _rmacro_row(grain: str, key: str, vac: int) -> str:
            r, p, f = (rsum.get(f"macro_{key}recall"), rsum.get(f"macro_{key}precision"),
                       rsum.get(f"macro_{key}f1"))
            pnote = f'{f3(p)}<span style="color:#8a8a8a"> *</span>' if vac else f3(p)
            # Macro's "denominator" is the number of TASKS averaged, not cells/leaves: recall over
            # every scored task (rnt), precision over the non-vacuous subset. Same grey "t" as the
            # state grid so it can never be read as a cell count. Correct has no macro analog.
            return (f'<tr><td class="task">{grain}</td><td class="task">macro <span style="color:#888">(task mean)</span></td>'
                    f'<td class="num">{f3(r)}</td><td class="num">{pnote}</td><td class="num">{f3(f)}</td>'
                    f'<td class="num zero">—</td><td class="num zero">{_t(rnt)}</td><td class="num zero">{_t(rnt - vac)}</td></tr>')
        rvf, rvl = rsum.get("n_vacuous_precision", 0), rsum.get("n_vacuous_leaf_precision", 0)
        rrows_agg = (
            _rmicro_row("Leaf", rsum.get("leaf") or {}, "leaves", primary=True)
            + _rmicro_row("Field", rsum.get("score") or {}, "cells", primary=False)
            + _rmacro_row("Leaf", "leaf_", rvl)
            + _rmacro_row("Field", "", rvf)
        )
        rvac_note = ""
        if rvf or rvl:
            rvac_note = (f" &nbsp;<b>*</b> macro precision excludes vacuous 0/0 tasks "
                         f"(the sim returned nothing): {rvf} at field grain, {rvl} at leaf.")
        # The read/write mix, stated up front. In a write-bearing task set most calls are the reads
        # that lead up to the write (find user -> get order -> modify), and a read is "fetch it from
        # the store and echo it back" — which any store-backed configuration gets right. On retail
        # that is ~2/3 of the calls at ~.95 faithful in every condition, so a pooled call-faithful
        # rate is dominated by the easy majority and moves very little between conditions. Reported
        # here so the headline is read as composition, not as difficulty.
        _rw = _read_write_calls(rows)
        _mix = ""
        if _rw["total"]:
            _mix = (
                f" <b>Mix:</b> {_rw['read']} of these are reads "
                f"({_rw['read'] / _rw['total']:.0%}, {_rw['read_faithful']}/{_rw['read']} faithful) "
                f"and {_rw['write']} are writes "
                f"({_rw['write_faithful']}/{_rw['write']} faithful) &mdash; a read only has to echo "
                f"the store, so a pooled rate over both is dominated by the reads. Compare "
                f"configurations on the <b>write</b> figure."
            )
        ragg_html = (
            "<h2>Aggregate tool-output metrics</h2>"
            f"<p style='color:#666;margin:2px 2px 8px'>Over the run's <b>{rsum['total_calls']}</b> tool calls.{_mix} "
            "<b>Micro</b> pools the raw counts over every scored call (Recall = &Sigma;Correct &divide; "
            "&Sigma;Returned&middot;real); <b>macro</b> means the per-task rates (each task weighted equally). "
            "A return <b>cell</b> is one top-level field of one call's return (a whole nested list/dict = ONE "
            "cell); a <b>leaf</b> is one scalar inside it. <b>Leaf</b> is the primary grain here.</p>"
            "<table><thead><tr><th class='task'>Grain</th><th class='task'>Aggregation</th>"
            "<th>Recall</th><th>Precision</th><th>F1</th><th>Correct</th>"
            "<th>Returned&middot;real</th><th>Returned&middot;sim</th></tr></thead>"
            f"<tbody>{rrows_agg}</tbody>"
            f"<caption>Recall = of what real returned, how much the sim reproduced (primary) · "
            f"Precision = of what the sim returned, how much was right. Last three columns are the "
            f"denominators: <b>cells</b> or <b>leaves</b> on micro rows (by grain), <b>tasks</b> "
            f"averaged (<b>t</b>) on macro rows.{rvac_note}</caption></table>"
        )

    # ---- DEFECTS: the same failures counted as root causes, not occurrences --------------------- #
    # The grade answers "how unfaithful"; a generator fix is scoped by "how many things are broken",
    # and the two numbers differ by an order of magnitude (retail 281 failing cells → 16 defects).
    # Rendered right after the grade so the reader gets both readings of the same failures.
    # Cells here sum EXACTLY to the grade's wrong+missing+extra (asserted in test_response_diff).
    defects_html = ""
    _dfx = rsum.get("defects") or []
    if _dfx:
        _dtot = sum(x["cells"] for x in _dfx)
        _drows = "".join(
            f'<tr><td class="num">{x["cells"]}</td><td class="num">{x["calls"]}</td>'
            f'<td class="task">{html.escape(x["tool"])}</td>'
            f'<td class="{"bad" if x["cat"] == "wrong" else ("prov" if x["cat"] == "extra" else "warn")}"'
            f' style="text-align:left">{x["cat"]}</td>'
            f'<td class="note" style="color:#333;white-space:normal">'
            f'{html.escape(", ".join(x["fields"]))}</td>'
            f'<td class="num zero" style="font-size:11px">'
            f'{html.escape(" ".join(f"{t}#{i}" for t, i in x["examples"]))}</td></tr>'
            for x in _dfx)
        defects_html = (
            # "those divergences" was ambiguous: this table groups TOOL-RETURN cells, but it renders
            # under the state-fidelity tables, so the antecedent read as the state numbers. Say the
            # unit in the heading — the fields it names (payment_history, exchange_items) exist in
            # both a return and the DB, so the row content cannot disambiguate it either.
            "<h2>Defects &mdash; distinct causes behind the diverging TOOL RETURNS</h2>"
            f"<p style='color:#666;margin:2px 2px 8px'>The same failures as above, grouped: "
            f"<b>{_dtot}</b> failing cells trace to <b>{len(_dfx)}</b> defects. One row = one likely "
            f"cause &mdash; same tool, same category, same set of failing calls. Fields that always "
            f"fail <i>together</i> are one bug seen from several angles; the same field failing under "
            f"two tools stays two rows (two code paths). Worst first &mdash; fix from the top."
            # The cell count is Calls x Fields, so ONE defect that emits four spurious fields on 37
            # calls contributes 148 cells and dominates the headline. Reading the total as "148
            # things went wrong" overstates it by 4x; the top row is where the real magnitude is.
            f" <b>Read the row count, not the cell total</b>: a defect spanning several fields "
            f"multiplies its cells (top row here is {_dfx[0]['cells']} cells from "
            f"{_dfx[0]['calls']} call(s) &times; {len(_dfx[0]['fields'])} field(s)), so one bug can "
            f"look like many.</p>"
            "<table><thead><tr><th>Cells</th><th>Calls</th><th class='task'>Tool</th>"
            "<th style='text-align:left'>Kind</th><th class='note'>Fields</th>"
            "<th>e.g. task#call</th></tr></thead>"
            f"<tbody>{_drows}</tbody>"
            "<caption><b>wrong</b> = both sides returned the field, values differ · "
            "<b>extra</b> = the sim returned a field real did not · <b>missing</b> = the sim dropped "
            "one. <b>Cells</b> = Calls &times; Fields, and the column sums to the grade's "
            "wrong + missing + extra. Open the task in the drill-down below to see the values."
            "</caption></table>"
        )

    # ---- TWO stacked bars: recall over real's fields, precision over the sim's ------------------ #
    #
    # One bar over correct+extra+missing+wrong is not a rate of anything. That total mixes the two
    # sides: `extra` are fields the SIM invented, so adding them to the denominator invents a
    # population neither side has. On the retail bare_skill run it read "679 compared, 72% correct"
    # while real had written 526 fields (recall .930) and the sim 664 (precision .736) — a headline
    # percentage matching neither number in the tiles directly above it.
    #
    # So: one bar per side, each over a population that exists.
    #   recall    = correct / (correct + missing + wrong)   — of what real wrote, how much came back
    #   precision = correct / (correct + extra   + wrong)   — of what the sim wrote, how much was right
    # `wrong` is in both denominators by construction: the field is present on both sides with
    # different values, so it is simultaneously a real field not reproduced and a sim field not right.
    # Denominators come from `summary` — the SAME numbers the tiles and the aggregate grid show —
    # not from the `cell` tally accumulated above. `cell` is re-derived by walking every task's
    # diff.json, and that second path disagreed with the summary by a field (527 vs 526), so a report
    # drawn from it could contradict its own headline. One source of truth for a quantity, always;
    # `cell` stays for the per-field table, which is the thing it was built for.
    split_html = ""
    _real_den = summary.get("micro_field_touched_real") or 0
    _sim_den = summary.get("micro_field_touched_sim") or 0
    _correct = summary.get("micro_field_correct") or 0
    # Split the shortfall on each side into its named causes, scaled to that side's denominator so
    # the segments sum to it exactly. `wrong` is charged to both sides (present on both, values
    # differ); `missing` only shortens real's side, `extra` only the sim's.
    cell = {
        "correct": _correct,
        "wrong": cell["wrong"],
        "missing": max(_real_den - _correct - cell["wrong"], 0),
        "extra": max(_sim_den - _correct - cell["wrong"], 0),
    }
    if _real_den or _sim_den:
        def _bar(den: int, segs_spec: list, cap: str, rate_lbl: str) -> str:
            if not den:
                return ""
            segs = "".join(
                f'<div class="seg {k}" style="width:{cell[k] / den * 100:.4g}%" title="{lbl}: {cell[k]:,}">'
                f'{f"{cell[k] / den * 100:.0f}%" if cell[k] / den >= 0.06 else ""}</div>'
                for k, lbl, _ in segs_spec if cell[k]
            )
            legend = "".join(
                f'<span class="it"><span class="sw" style="background:{clr}"></span>{lbl} '
                f'<b>{cell[k]:,}</b> <span style="color:#888">({cell[k] / den * 100:.1f}%)</span></span>'
                for k, lbl, clr in segs_spec
            )
            return (f'<div class="split"><div class="cap">{cap} — {den:,} fields · '
                    f'{rate_lbl} {cell["correct"] / den:.3f}</div>'
                    f'<div class="bar">{segs}</div><div class="legend">{legend}</div></div>')

        # Heading required: these bars are DATABASE fields, and they render directly after the
        # tool-output tiles. Without a label the reader carries the wrong unit down the page — the
        # numbers here (526/664 state fields) are not the numbers above them (3055/3203 return cells).
        split_html = (
            "<h2>State fidelity, by field &mdash; where the write cells went</h2>"
            "<p style='color:#666;margin:2px 2px 8px'>Unit: one <b>database</b> field on an entity "
            "both sides wrote (not a tool return &mdash; those are further down). Two bars because "
            "there are two populations, and one bar over their union would be a rate of nothing: "
            "<b>recall</b> asks what fraction of <i>real's</i> fields came back, <b>precision</b> "
            "what fraction of <i>the sim's</i> were right. A field present on both sides with "
            "differing values counts against both.</p>"
            + _bar(_real_den,
                   [("correct", "Correct", "#1e8e3e"), ("wrong", "Value-wrong", "#c5221f"),
                    ("missing", "Missing (sim dropped it)", "#e37400")],
                   "Of what REAL wrote, on matched entities", "recall")
            + _bar(_sim_den,
                   [("correct", "Correct", "#1e8e3e"), ("wrong", "Value-wrong", "#c5221f"),
                    ("extra", "Extra (sim invented it)", "#1a73e8")],
                   "Of what the SIM wrote, on matched entities", "precision")
        )



    def _task_key(t: Any) -> tuple:
        s = str(t)
        return (0, int(s)) if s.isdigit() else (1, s)  # numeric ids first, in numeric order

    # ---- Per task: the divergences, grouped by the entity they live on, with the tool outputs
    # ---- that produced them. Replaces the old flat mismatch table (Task|Store|Field|Type|What
    # ---- changed): the same content — every captured mismatch, untruncated — but grouped by task
    # ---- and rendered in the RESPONSE report's grammar, i.e. the WHOLE field value with its
    # ---- divergences marked in place (_tree_lines) rather than only the differing leaves, so each
    # ---- change is judged in context. Tasks render CLOSED; the counts on each summary row are what
    # ---- let you pick which to open. Task order is stable (never worst-first) so two runs of the
    # ---- same corpus can be read side by side.
    try:                    # store → primary key: needed to fetch a dropped/extra record by its id
        _PKM = pk_map_for(str(cfg.get("skill") or ""))
    except Exception:       # noqa: BLE001 — unknown/absent skill only costs the whole-record lookup
        _PKM = {}

    _dump_cache: dict[tuple[str, str], dict] = {}

    def _entity(tid: Any, side: str, store: str, pk: Any) -> Any:
        """The WHOLE record behind a dropped / extra id, from that side's final state dump.

        Only ids are recorded per store (``only_in_real`` / ``only_in_sim``), so the body has to be
        read back from the dump — which is multi-MB, hence lazy + cached: a run whose tasks all
        matched their entity sets never opens one.
        """
        key = (str(tid), side)
        if key not in _dump_cache:
            fn = "real_final.transformed.json" if side == "real" else "sim_final.json"
            try:
                _dump_cache[key] = json.loads((out_dir / "tasks" / str(tid) / "final" / fn).read_text())
            except Exception:  # noqa: BLE001 — a missing dump just means no whole-record view
                _dump_cache[key] = {}
        return _index((_dump_cache[key] or {}).get(store), _PKM.get(store, "id")).get(str(pk))

    # Same marker vocabulary as the response report: ≠ differs on both sides · − only real (dropped)
    # · + only sim (invented). Category and value kind stay as tags, as in the old Type column.
    _MARK = {"wrong": "&ne;", "missing": '<span class="rm">&minus;</span>',
             "extra": '<span class="ad">+</span>'}

    def _mkind(v: Any) -> str:  # value type — a whole list/dict is ONE field
        return "dict" if isinstance(v, dict) else ("list" if isinstance(v, list) else "scalar")

    _CCLS = {"wrong": "bad", "missing": "warn", "extra": "eq"}

    def _cat_tags(ms: list[dict]) -> str:
        """Tag an entity by the DISTINCT divergence classes and value kinds it carries — an entity
        with one wrong list and one missing scalar must read as both, not as whichever came first."""
        cats = [c for c in ("wrong", "missing", "extra") if any(m.get("cat") == c for m in ms)]
        kinds = [k for k in ("scalar", "list", "dict")
                 if any(_mkind(m.get("real") if m.get("real") is not None else m.get("sim")) == k
                        for m in ms)]
        return ("".join(f'<span class="tag {_CCLS[c]}">{c}</span> ' for c in cats)
                + "".join(f'<span class="tag">{k}</span> ' for k in kinds))

    def _one_sided(v: Any, side: str) -> str:
        """A value only ONE side has. The marker column already carries the −/+, so the value is not
        prefixed with it again; a CONTAINER is still enumerated element-by-element (diffed against
        the empty container of its own type) rather than dumped as one JSON blob."""
        cv = _canonical(v, quantize=False)   # display: canonicalize order, never rewrite a value
        if isinstance(cv, (dict, list)):
            empty: Any = {} if isinstance(cv, dict) else []
            return _tree_lines(cv, empty) if side == "real" else _tree_lines(empty, cv)
        return f'<div class="ln"><span class="{"r" if side == "real" else "s"}">{_leaf(cv)}</span></div>'

    def _field_row(m: dict) -> str:
        """One diverging field of one entity: name · marker · the whole value, differences in place.

        Canonicalized first (lists are multisets at every depth for state fidelity), so this view
        and the scored cells agree about what differs — exactly what the old leaf-only view did.
        ``quantize=False``: canonicalize for ALIGNMENT only, never rewriting a displayed value. With
        quantization on, a real ``0.04999999999999716`` would be printed as ``0.05`` — the report
        would show the rounded number as if the environment had produced it.
        """
        cat = m.get("cat")
        if cat in ("missing", "extra"):      # present on one side only — no pair to diff
            val = _one_sided(m.get("real") if cat == "missing" else m.get("sim"),
                             "real" if cat == "missing" else "sim")
        else:
            val = _tree_lines(_canonical(m.get("real"), quantize=False),
                              _canonical(m.get("sim"), quantize=False))
        return (f'<tr><td class="fld">{html.escape(str(m.get("field")))}</td>'
                f'<td class="mk">{_MARK.get(cat, "?")}</td>'
                f'<td class="chg">{val}</td></tr>')

    def _ent_block(store: str, pk: Any, tags: str, body_rows: str) -> str:
        """One entity: which store + which record it is, then its diverging fields."""
        return (f'<div class="call"><div class="hd"><span class="ix">{html.escape(str(store))}</span>'
                f'<span class="tn">{html.escape(str(pk))}</span>{tags}</div>'
                f'<table class="cells"><tbody>{body_rows}</tbody></table></div>')

    def _whole_ent_block(tid: Any, store: str, pk: Any, side: str) -> str:
        """A dropped (real-only) or extra (sim-only) entity, shown WHOLE — there is no field-level
        diff to draw when one side has no record at all, and the counts in the table above say
        only how many. ``side`` is the side that HAS it."""
        rec = _entity(tid, side, store, pk)
        cat, cls = ("dropped &mdash; only real", "warn") if side == "real" else ("extra &mdash; only sim", "eq")
        tags = f'<span class="tag {cls}">{cat}</span>'
        if rec is None:
            inner = ('<tr><td colspan="3"><span class="zero">record not found in the final state '
                     'dump &mdash; id only</span></td></tr>')
        else:
            inner = (f'<tr><td class="fld">&lt;whole record&gt;</td>'
                     f'<td class="mk">{_MARK["missing" if side == "real" else "extra"]}</td>'
                     f'<td class="chg">{_one_sided(rec, side)}</td></tr>')
        return _ent_block(store, pk, tags, inner)

    def _tools_block(tid: Any, resp: dict) -> str:
        """Every gold tool call of this task with its return on BOTH sides, as captured — graded.

        The state divergences beside it are what these calls LEFT BEHIND; this is what they SAID,
        which is usually where the cause is visible (a wrong price quoted in the return shows up in
        the reservation it writes). Read from ``tasks/<id>/{real,sim}/responses.json``, collapsed —
        payloads are KBs each.

        ``resp`` is the row's RESPONSE grade (``diff_responses``), whose unit is a tool call — a
        different unit from the state grade next door, which is why it belongs on THIS summary row
        and not on the task's. Cell-level grading of each call still lives in ``responses.html``;
        here the numbers only say how far the returns as a whole drifted.
        """
        sides: dict[str, list] = {}
        for side in ("real", "sim"):
            try:
                sides[side] = json.loads((out_dir / "tasks" / str(tid) / side / "responses.json").read_text())
            except Exception:  # noqa: BLE001 — a missing/malformed capture just means no raw view
                sides[side] = []
        n = max(len(sides["real"] or []), len(sides["sim"] or []))
        if not n:
            return ""
        calls = []
        for i in range(n):
            rc = sides["real"][i] if i < len(sides["real"] or []) else {}
            sc_ = sides["sim"][i] if i < len(sides["sim"] or []) else {}
            tool = rc.get("tool") or sc_.get("tool") or "?"
            args = rc.get("args") if rc.get("args") is not None else sc_.get("args")
            argl = (f'<div class="ar">args: {html.escape(json.dumps(args, default=str))}</div>'
                    if args else "")
            rh, sh, rn, sn = _raw_pair(rc.get("response"), sc_.get("response"))
            parts = "".join(f'<div class="sd">{lbl}</div><pre>{body or "∅"}</pre>'
                            for lbl, body in (("real (oracle)", rh), ("sim", sh)))
            calls.append(f'<div class="call"><div class="hd"><span class="ix">#{i}</span>'
                         f'<span class="tn">{html.escape(str(tool))}</span></div>{argl}'
                         f'<details class="raw"><summary>raw tool return &mdash; differences in '
                         f'<span class="r">red (real)</span> / <span class="s">green (sim)</span>, '
                         f'<span class="eqv">amber = same number, type or rounding only (scored equal)</span> '
                         f'(real (oracle) {rn / 1024:.1f} KB / sim {sn / 1024:.1f} KB as captured)'
                         f'</summary>{parts}</details></div>')
        nd = resp.get("diverged") or 0
        head = (f'tool outputs &mdash; {n} call{"" if n == 1 else "s"}'
                + (f', {nd} diverged' if nd else "") + ", real vs sim")
        return (f'<details class="pass"><summary>{head}'
                f'<span class="gr">{_both(resp.get("score"), resp.get("leaf"))}</span></summary>'
                f'<div style="padding:0 11px 8px">{"".join(calls)}</div></details>')

    def _state_block(blocks: list[str], n_fld: int, tch: int, tags: str,
                     fsc: dict, lsc: dict) -> str:
        """The state half of a task, as a toggle — PEER to the tool-outputs one, not a wall above it.

        The two halves answer different questions ("what ended up wrong in the world" vs "what did
        the tools say"), and either can be the one you want; with the state inline and only the
        outputs collapsed, the page silently made state the default and buried the outputs under it.
        Both closed, both labelled with their counts, so the summary row alone tells you which to open.

        Everything state-derived rides THIS row: the counts (``tch`` entities changed on either side,
        of which ``len(blocks)`` diverge over ``n_fld`` fields), the failure-mode ``tags``, and the
        grade at both grains (``fsc`` field-cell, ``lsc`` leaf). They used to sit on the task's own
        summary row, where — once tool outputs became a sibling — "4 bad fields" no longer said
        WHICH of the two it counted. A number that needs a caption belongs on the thing it counts.
        """
        n_ent = len(blocks)
        # Three clean states, said once each: nothing written at all, written and matched, or wrong.
        # ("no divergence" plus an "all match" tag was the same claim twice.)
        head = ("state &mdash; no writes (read-only task)" if not blocks and not tch else
                "state &mdash; no divergence" if not blocks else
                f'state divergences &mdash; {n_ent} entit{"y" if n_ent == 1 else "ies"}'
                # 0 fields is not a rounding artefact: a dropped/extra entity has no field pair to
                # diff, so a task can have diverging entities and no diverging fields at all.
                + (f', {n_fld} field{"" if n_fld == 1 else "s"}' if n_fld else ""))
        # Touched is the DENOMINATOR the divergences are read against (2 of the 5 entities this task
        # wrote are wrong reads very differently from 2 of 2), so it is stated, not implied.
        ctx = (f'<span style="color:#9aa0a6;font-size:12px">&nbsp;&middot; {tch} entit'
               f'{"y" if tch == 1 else "ies"} changed</span>' if tch else "")
        return (f'<details class="pass"><summary>{head}{ctx}{tags}'
                f'<span class="gr">{_both(fsc, lsc)}</span></summary>'
                f'<div style="padding:0 11px 8px">{"".join(blocks) or _NO_DIV}</div></details>')

    n_shown = 0                       # mismatches actually rendered, vs the run's uncapped total
    _NO_DIV = '<div class="call"><span class="zero">No state divergence on this task.</span></div>'
    _has_resp = bool(rsum.get("total_calls"))
    task_blocks = []
    for r in sorted(rows, key=lambda r: _task_key(r.get("task_id"))):
        tid = r.get("task_id")
        dj = task_diffs.get(str(tid))
        brief = _brief_block(out_dir, tid)
        # `or {}` not `or None`: a task whose responses were never diffed (response_error, or a run
        # with no response capture) still shows its raw returns — ungraded, with an em dash.
        tools = _tools_block(tid, r.get("responses") or {})
        if dj is None:                # errored / not diffed — say why, but still show what it returned
            why = (r.get("response_error") or r.get("diff_skipped") or r.get("diff_error")
                   or "; ".join(f"{s} FAIL: {e}" for s, e in
                                (("real", r.get("real_error")), ("sim", r.get("sim_error"))) if e)
                   or "no diff for this task")
            if _sim_invalid_marker(r):
                why = f"{_sim_invalid_marker(r)} · {why}"
            task_blocks.append(
                f'<details class="tsk" id="s{html.escape(str(tid))}"><summary>'
                f'<span class="tid">task {html.escape(str(tid))}</span>'
                f'<span class="tag warn">not scored</span>'
                f'<span style="color:#6a6a6a;font-size:12.5px">{html.escape(str(why))}</span></summary>'
                f'<div class="body">{brief}{tools}</div></details>')
            continue
        ps = (dj.get("diff") or {}).get("per_store", {}) or {}
        sm = dj.get("summary", {}) or {}
        # Mismatches grouped store → entity, so a record's diverging fields read together (one
        # reservation's flights + payment_history side by side, not two rows a screen apart).
        blocks, n_fld = [], 0
        for store in sorted(ps):
            st = ps[store]
            by_pk: dict[str, list] = {}
            for m in (st.get("mismatches") or []):
                by_pk.setdefault(str(m.get("pk")), []).append(m)
            for pk in sorted(by_pk):
                ms = by_pk[pk]
                n_shown += len(ms)
                n_fld += len(ms)
                extra_n = f'<span class="tag">{len(ms)} fields</span>' if len(ms) > 1 else ""
                blocks.append(_ent_block(store, pk, f"{_cat_tags(ms)}{extra_n}",
                                         "".join(_field_row(m) for m in ms)))
            # Cells that scored CORRECT only because floats were quantized. Shown beside the real
            # divergences — labelled, and scored correct — so the forgiveness is visible on the page
            # rather than silently folded into the match count. Without this a reader cannot tell
            # from a report that a value was rounded to make the two sides agree.
            for n in (st.get("noise_cells") or []):
                blocks.append(_ent_block(
                    store, str(n.get("pk")),
                    '<span class="tag eq">float noise</span>'
                    '<span class="tag">forgiven &mdash; scored correct</span>',
                    _field_row({**n, "cat": "wrong"})))
        # Entity-set residuals: real ended with a record the sim never wrote (dropped), or the sim
        # invented one real never had (extra) — shown whole, since there is no field pair to diff.
        for store in sorted(ps):
            for pk in (ps[store].get("only_in_real") or []):
                blocks.append(_whole_ent_block(tid, store, pk, "real"))
            for pk in (ps[store].get("only_in_sim") or []):
                blocks.append(_whole_ent_block(tid, store, pk, "sim"))

        d = _enrich(tid, r.get("diff") or {})
        tch = d.get("n_touched", 0)
        n_extra = (sm.get("extra_write", 0) or 0) + (sm.get("fabricated", 0) or 0)
        # Failure MODES only — no "N bad fields" tag and no all-match/read-only fallback: these ride
        # the state toggle now, whose label already counts the diverging fields and names the
        # no-write / no-divergence cases. Dropped and extra stay because the field count cannot say
        # them: an entity one side never wrote has no field pair to diff, so it contributes 0 fields.
        tags = "".join(t for t in (
            f'<span class="tag warn">{sm.get("dropped", 0)} dropped</span>' if sm.get("dropped") else "",
            f'<span class="tag eq">{n_extra} extra</span>' if n_extra else "",
        ) if t)
        vcls = _VCLS.get(d.get("verdict"), "")
        cs = {k: 0 for k in ("correct", "wrong", "missing", "extra")}
        for st in ps.values():
            for bf in ((st.get("field") or {}).get("by_field") or {}).values():
                for k in cs:
                    cs[k] += bf.get(k, 0)
        # The state grade at both grains, shaped for the shared chrome: the composition counts come
        # from the per-field tallies, the rates from the row's own numbers (never recomputed here —
        # one arithmetic, in `_enrich`). It rides the state toggle, not this row; see `_state_block`.
        fsc = {"f1": d.get("field_f1"), "recall": d.get("field_recall"),
               "precision": d.get("field_precision"), **cs}
        lsc = {"f1": d.get("leaf_f1"), "recall": d.get("leaf_recall"),
               "precision": d.get("leaf_precision")}
        # The task row keeps only what is about the TASK: its id and its one-word verdict — labelled
        # `state`, because that is what it is computed from (the diff + the DB hash), and the tool
        # outputs below carry a verdict of their own. Counts and modes moved onto the state toggle.
        task_blocks.append(
            f'<details class="tsk" id="s{html.escape(str(tid))}"><summary>'
            f'<span class="tid">task {html.escape(str(tid))}</span>'
            f'<span class="tag {vcls}">state {html.escape(str(d.get("verdict") or "—"))}</span>'
            f'</summary><div class="body">'
            f'{brief}{_state_block(blocks, n_fld, tch, tags, fsc, lsc)}{tools}</div></details>')

    capped = summary.get("total_bad_field")
    more = (f"<p style='color:#8a5a00;margin:2px 2px 8px'>Note: {n_shown} mismatches shown, but the "
            f"run counted {capped} bad fields — some per-store lists were capped upstream "
            "(diff_states, 50/store). Recompute after raising the cap to see the rest.</p>"
            if isinstance(capped, int) and capped > n_shown else "")
    drill_html = (
        "<h2>Per task &mdash; open a task to see its divergences and the tool outputs behind them</h2>"
        # Trimmed from 243w: dropped the paragraph defending WHERE each grade is placed (a layout
        # rationale the reader can see for themselves) and kept only what they need to read a toggle.
        "<p style='color:#666;margin:2px 2px 8px'>One toggle per task, in task order, holding three "
        "more: <b>task</b> &mdash; what the user asked for, so a divergence is read in context; "
        "<b>state divergences</b> &mdash; diverging fields grouped by the entity they live on, then "
        "the entities only one side has; and <b>tool outputs</b> &mdash; each gold call's raw return "
        "on both sides, differences in "
        "<span style='color:#b3261e;font-weight:650'>red (real)</span> / "
        "<span style='color:#11692b;font-weight:650'>green (sim)</span>. Returns are shown as the "
        "agent reads them: the sim's <code>{&quot;returns&quot;: …}</code> envelope is dropped (the "
        "scorer ignores it too), so both sides start at the same key. Byte sizes include the envelope. "
        "All closed by default, nothing truncated &mdash; pick by the counts on each summary row. "
        "Cell-level grading of the returns lives in "
        + ("<a href='responses.html'>responses.html</a>" if _has_resp else "<code>responses.html</code>")
        + ".</p>" + more +
        "<div class='split' style='padding:10px 14px'><div class='cap'>How to read a field</div>"
        "<div style='font-size:12.5px;color:#333;line-height:1.7'>"
        "One row per DIVERGING field, showing its <b>whole value</b> with the divergences marked in "
        "place, so they can be judged in context (a bare <code>[HAT005].price: 346 &rarr; 491</code> "
        "never reveals how many flights there were or what else each carried):<br>"
        "&nbsp;&nbsp;<code>&ne;</code> the field differs &mdash; every key is still listed; changed "
        "leaves read <span class='r'>real</span><span class='arw'>&rarr;</span><span class='s'>sim</span>, "
        "and a nested value equal on both sides collapses to <code>{n fields}</code> / "
        "<code>[n items]</code><br>"
        "&nbsp;&nbsp;<span class='rm'>&minus;</span> only real has it (the sim dropped it) "
        "&nbsp;·&nbsp; <span class='ad'>+</span> only the sim has it (it invented it)<br>"
        "&nbsp;&nbsp;Each entity is tagged by its divergence class (<span class='tag bad'>wrong</span> "
        "<span class='tag warn'>missing</span> <span class='tag eq'>extra</span>) and value kind &mdash; "
        "a whole list/dict is ONE field. Lists are compared as multisets at every depth, so a benign "
        "reorder never shows as a change.</div></div>"
        + "".join(task_blocks)
    )

    # Response fidelity now lives in its own report (responses.html) — just link to it here so
    # the state report stays about entities/state and isn't cluttered with a second unit (calls).
    resp_link = " · <a href='responses.html'>response fidelity &rarr;</a>" if rsum.get("total_calls") else ""

    # Name the ablation condition in the TITLE, not only in a banner further down. Four conditions
    # produce four near-identical reports; opening one from the file tree with no idea which
    # component was disabled is how a baseline gets read as the method. Empty for a normal run.
    _abl_title = ""
    if abl:
        _abl_title = (f" · ablation: {html.escape(str(abl.get('condition', '?')))}"
                      f" (skill {'on' if abl.get('skill') else 'off'},"
                      f" state {'on' if abl.get('state') else 'off'})")

    # WHAT THE CONDITION ACTUALLY IS, on the page that reports its numbers. A condition name in the
    # title says which cell this is, not what was removed to make it — and for the skill-variant
    # conditions the difference is the whole result. Stated here so a reader of one report does not
    # have to hold the ablation design in their head, or infer it from the skill's name.
    _COND_BLURB = {
        "full": (
            "The <b>method</b>, nothing removed: the compiled skill with its per-operation "
            "behavioural contract (derivation rules, error conditions, idempotency, empty-result "
            "contracts, generation rules) plus the seed database and the session state store."),
        "minimal_skill": (
            "<b>Behaviour removed, shape kept.</b> Every operation still states its inputs, its "
            "store writes and its exact response fields; the derivation rules, error conditions, "
            "idempotency contracts and generation rules are gone. Store and seed data unchanged, "
            "and <code>schema.json</code>/<code>db.json</code> are byte-identical to the parent "
            "skill's, so the only variable is the contract prose."),
        "bare_skill": (
            "<b>Routing only.</b> Operation-to-collection mapping and a one-line purpose; all "
            "behavioural <i>and</i> per-operation shape description removed. The skill's shared "
            "preamble is retained, and it directs the simulator to <code>schema.json</code> for "
            "collection shapes &mdash; so this condition removes what the skill adds <i>over the "
            "schema</i>, not the schema itself. Store, seed data and "
            "<code>schema.json</code>/<code>db.json</code> are byte-identical to the parent's. "
            "One known imprecision: on write operations the retained <code>Store access</code> "
            "section still lists which fields to update, which is a write contract rather than "
            "routing &mdash; cutting inside a section would mean pattern-matching prose, which is "
            "how a mechanical filter becomes an authored one. So this is fully minimal for reads "
            "and near-minimal for writes, and the residue works <i>against</i> reading a win here "
            "as evidence that no contract is needed."),
        "null_skill": (
            "<b>The floor &mdash; skill mechanism on, skill content ~zero.</b> The whole body is "
            "gone: front matter, title, and one line saying to simulate the API and that collection "
            "shapes are in <code>schema.json</code> (217 bytes for retail, against 75,321). No "
            "operations, no collection list, no principles. Store, seed data and "
            "<code>schema.json</code>/<code>db.json</code> byte-identical to the parent's. "
            "Naming no collections is not a handicap: a wrong <code>store</code> argument raises "
            "<code>UnknownStoreError(store, list(keys))</code>, so the collection list is "
            "recoverable at runtime from one bad guess &mdash; it costs a round trip, not the "
            "information. Crucially <code>use_skill</code> is still on, so the skills middleware, "
            "the read-only filesystem and the multi-step agent graph match <b>full</b> exactly. "
            "This is the only condition that isolates skill CONTENT from skill MECHANISM; "
            "<b>spec_only</b> cannot, because it also drops the middleware, the filesystem and the "
            "agentic loop."),
        "spec_only": (
            "<b>Baseline, not an ablation</b> &mdash; the prior-art floor (ToolEmu-style "
            "spec-driven emulation). No skill and no state store: the OpenAPI spec is inlined into "
            "every call's prompt and the simulator has no persistent world. Changes more than one "
            "variable at once, which is acceptable because its job is to bound the comparison from "
            "below rather than to attribute anything."),
    }
    _cond_html = ""
    _cond = str(abl.get("condition", "")) if abl else ""
    if _cond in _COND_BLURB:
        _cond_html = (
            "<div style='margin:10px 2px 14px;padding:9px 12px;border-left:3px solid #c9d3e0;"
            "background:#f7f9fc;color:#3c4043;font-size:13px;line-height:1.5'>"
            f"<b>Condition &mdash; {html.escape(_cond)}.</b> {_COND_BLURB[_cond]}"
            " <span style='color:#888'>Variants are generated mechanically by "
            "<code>scripts/make_min_skill.py</code> (section-name filter, everything else copied "
            "byte-for-byte) so a gap cannot be attributed to a different author having written a "
            "worse skill. See <code>docs/plans/20-ablation-redesign.md</code>.</span></div>"
        )

    doc = (
        "<!doctype html><html><head><meta charset='utf-8'>"
        f"<title>Fidelity report — {html.escape(domain)}{_abl_title}</title>"
        f"<style>{_HTML_CSS}</style></head><body>"
        f"<h1>Fidelity report — {html.escape(domain)}{_abl_title}</h1>"
        f"<div class='meta'>{summary.get('n_tasks', len(rows))} tasks{writes}"
        + (f" · {rsum['total_calls']} tool calls" if rsum.get("total_calls") else "")
        + f"{resp_link} · "
        f"source <code>{html.escape(out_dir.name)}</code> · generated {generated}</div>"
        + _cond_html + hero + split_html + agg_html + ragg_html + defects_html +
        "<details class='defs'><summary>All summary counts &amp; state column definitions</summary>"
        f"<div class='cards'>{''.join(cards)}</div>"
        f"<dl>{defs}</dl>"
        "<div class='formula'>"
        "<b>How to read a row</b> — the detail first, the conclusion last: <i>the entity set</i> "
        "(Changed, of which Matched are on both sides; the rest split into Dropped / Extra) → "
        "<i>the content</i> (of the fields real touched, how many the sim reproduced = Recall; of the fields the "
        "sim touched, how many were right = Prec) → <i>the overall conclusion</i> (Verdict)."
        "<div class='eg' style='margin:6px 0'><b>Entities — the set</b> (real is the oracle for legitimate "
        "writes): <b>Dropped</b> = real ended with an entity the sim did NOT (only in real) · <b>Extra</b> = "
        "the sim invented an entity real did NOT end with (only in sim — whether or not real wrote that store "
        "this task). Dropped + Extra are disjoint; on top of the set, <b>Bad-field</b> = a field value differs "
        "on a Matched entity (content, not set).</div>"
        "<div class='eg'><b>Verdict</b> (the conclusion): <code>faithful</code> = no residual · "
        "<code>diverged</code> = any residual (Dropped / Extra / Bad-field) is non-zero. The strict full-state "
        "<b>DB-hash</b> is a STRICTER cross-check reported in the cards above, not a third verdict: it also "
        "covers entities this task never touched, which is why <code>identity_check</code> asserts on it. "
        "<code>faithful</code> without a hash match means the worlds differ only in reconciled ids / ignored "
        "fields &mdash; a count of our own concessions, so it sits with <b>Normalized</b> (reconciled ids, "
        "ignored volatile fields like <code>created_at</code>) in the cards, not per row.</div>"
        "<div class='eg'><b>Field fidelity</b> scores CONTENT only over the fields the task <b>TOUCHED</b> "
        "(changed from the seed S0; pk + volatile excluded; a whole list/dict = ONE field). Untouched fields "
        "are identical on both sides, so scoring them would just pad the numbers. The counts are field-cells: "
        "<b>Touched&middot;real</b> = fields <i>real</i> changed (required writes) · <b>Touched&middot;sim</b> = "
        "fields the <i>sim</i> changed · <b>Correct</b> "
        "= both changed to the same value. <b>Recall</b> = Correct&divide;Touched&middot;real (of the required "
        "writes, how many reproduced — the primary, oracle-grounded number). <b>Prec</b> = "
        "Correct&divide;Touched&middot;sim (of the sim's writes, how many right — catches spurious/wrong writes). "
        "All conditional on the entity matching, so Dropped / Extra get their own columns to the left. The "
        "<b>Leaves</b> columns are the same, one grain finer. WHICH field diverged is shown per task in "
        "<b>Per task</b> below, grouped by the entity it lives on.</div>"
        "<div class='eg'><b>Worked example — task 9:</b> the gold action is a READ "
        "(<code>search_direct_flight</code>) that real answers with <code>[]</code>; the sim invents 3 flights "
        "and persists them → 3 <b>Extra</b> (real never wrote flights — a write-on-read) → verdict "
        "<b>diverged</b>.</div>"
        "<div class='eg'><b>Derived stores:</b> <code>payments</code> and <code>passengers</code> are pure "
        "projections of <code>users</code>/<code>reservations</code>, so they are excluded from these counts "
        "AND from the DB-hash (a divergence there is already scored on users/reservations; and the transform "
        "rebuilds these copies while the sim carries its seed copy, so they can't hash-match reliably).</div>"
        "</div>"
        "<p style='color:#666;margin:6px 2px 2px'>Counts are over <b>changed</b> entities; <b>DB-hash</b> is "
        "over the full true-id state. Read-only tasks (0 changed) are greyed.</p></details>"
        "<h2>Per-task state</h2>"
        "<p style='color:#555;margin:2px 2px 8px'>All counts below are <b>field-cells</b> (one value per "
        "record&times;field), over fields <b>touched</b> (changed from the seed). <b>Entities</b>: Changed = "
        "records that moved · Dropped = only real · Extra = only sim. &nbsp;<b>Fields</b>: <b>Touched&middot;real</b> "
        "= fields real changed (required writes) · <b>Touched&middot;sim</b> = fields the sim changed · "
        "<b>Correct</b> = both changed to the same value · "
        "<b>Recall</b> = Correct&divide;Touched&middot;real (of the required writes, how many reproduced) · "
        "<b>Prec</b> = Correct&divide;Touched&middot;sim (of the sim's writes, how many right). &nbsp;<b>Leaves</b> "
        "= the same, one grain finer (nested field &rarr; scalar leaves; partial credit).</p>"
        f"<table><thead>{head_html}</thead><tbody>{''.join(body)}</tbody>"
        "<caption>Verdict: green = faithful · red = diverged · amber = errored (not scored). "
        "Dropped (only real) / Extra (only sim): green = 0 (clean), red = &gt;0 — entity-set diffs. "
        "Field fidelity counts are field-cells over TOUCHED fields: Correct&divide;Touched&middot;real = "
        "<b>Recall</b>, Correct&divide;Touched&middot;sim = <b>Prec</b>. Leaves = the finer (per sub-value) twin. "
        "Grey rows = read-only.</caption></table>"
        + _cost_table_html(rows, summary)
        + (per_field_html if _RENDER_PER_FIELD else "") + resp_table_html + drill_html +
        "</body></html>"
    )
    path = out_dir / "results.html"
    path.write_text(doc)
    return path

def _cost_table_html(rows: list[dict], summary: dict) -> str:
    """The per-task cost table (tokens · time · money) plus a totals row.

    A SEPARATE table rather than extra columns on the per-task state table: that table declares
    a strict 17-column header/body contract ("must match the body cells"), and widening it in two
    places is exactly the edit that silently misaligns a report. Nothing is lost — the task ids
    line up row for row.

    Renders nothing at all when no task has any cost recorded, so runs captured before cost
    accounting (and runs against a harness with no usage endpoint) look untouched instead of
    growing a table of dashes.
    """
    costs = [(r.get("task_id"), r.get("cost") or {}) for r in rows]
    if not any(c for _, c in costs):
        return ""

    def num(v: Any, fmt: str = "{:,.0f}", cls: str = "") -> str:
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            return f"<td class='{cls} na'>&mdash;</td>"     # missing, NOT zero
        return f"<td class='{cls}'>{fmt.format(v)}</td>"

    body = []
    for tid, c in costs:
        body.append(
            "<tr>"
            f"<td class='task'>{html.escape(str(tid))}</td>"
            + num(c.get("task_s"), "{:,.1f}")
            + num(c.get("real_replay_s"), "{:,.2f}")
            + num(c.get("sim_replay_s"), "{:,.1f}")
            + num(c.get("sim_llm_s"), "{:,.1f}")
            + num(c.get("diff_s"), "{:,.2f}")
            + num(c.get("sim_calls"))
            + num(c.get("sim_input_tokens"))
            + num(c.get("sim_output_tokens"))
            + num(c.get("sim_cached_input_tokens"))
            + num(c.get("sim_total_tokens"))
            + num(c.get("sim_tokens_per_call"), "{:,.0f}")
            + num(c.get("sim_cost_usd"), "${:,.4f}")
            + "</tr>"
        )

    cs = summary.get("cost") or {}

    def tot(key: str, fmt: str = "{:,.0f}") -> str:
        v = (cs.get(key) or {}).get("total")
        return num(v, fmt, cls="tot")

    body.append(
        "<tr class='total'>"
        "<td class='task'>TOTAL</td>"
        + tot("task_s", "{:,.0f}") + tot("real_replay_s", "{:,.0f}") + tot("sim_replay_s", "{:,.0f}")
        + tot("sim_llm_s", "{:,.0f}") + tot("diff_s", "{:,.1f}") + tot("sim_calls")
        + tot("sim_input_tokens") + tot("sim_output_tokens") + tot("sim_cached_input_tokens")
        + tot("sim_total_tokens")
        + "<td class='tot na'>&mdash;</td>"                 # a per-call rate does not total
        + tot("sim_cost_usd", "${:,.4f}")
        + "</tr>"
    )

    models = ", ".join(html.escape(m) for m in (cs.get("sim_models") or [])) or "unknown"
    missing = cs.get("n_missing_sim_cost") or 0
    med = (cs.get("sim_total_tokens") or {}).get("median")
    mean = (cs.get("sim_total_tokens") or {}).get("mean")
    spread = (
        f" Median {med:,.0f} tokens/task vs mean {mean:,.0f}"
        if isinstance(med, (int, float)) and isinstance(mean, (int, float)) else ""
    )
    return (
        "<h2>Per-task cost</h2>"
        "<p style='color:#555;margin:2px 2px 8px'>Fidelity replays gold actions and runs no agent, "
        "so every token here is the <b>simulator's</b>: the harness's own LLM fabricating tool "
        "returns. <b>real</b> is deterministic tau2 logic (no LLM) — the gap between it and "
        "<b>sim</b> is the price of simulating. <b>llm</b> is time spent inside the harness's LLM "
        "calls; <b>sim</b> minus <b>llm</b> is harness overhead. <b>cached</b> input tokens are "
        "included in <b>in</b>. A dash means <i>not measured</i> (no usage endpoint, or an "
        "unpriceable model) — never zero."
        " <b>These totals cover every task, including ones the fidelity aggregate excludes</b> "
        "(a replay that errored, a transport failure): the task still spent its tokens, so omitting "
        "it would understate what the run charged — which means the cost denominator here can be "
        "larger than the fidelity one above."
        f" Model: {models}."
        + (f" {missing} task(s) unpriced." if missing else "")
        + spread +
        "</p>"
        "<table class='cost'><thead><tr>"
        "<th>Task</th><th>total s</th><th>real s</th><th>sim s</th><th>llm s</th><th>diff s</th>"
        "<th>calls</th><th>in tok</th><th>out tok</th><th>cached</th><th>tok</th>"
        "<th>tok/call</th><th>$</th>"
        "</tr></thead><tbody>" + "".join(body) + "</tbody></table>"
    )


def _write_response_html_report(out_dir: Path) -> Optional[Path]:
    """Render the RESPONSE-fidelity view of ``out_dir/results.json`` into a standalone
    ``responses.html`` (sibling of the state ``results.html``, cross-linked).

    The report answers ONE question — *for the same tool call, does the sim return what the real
    env returned?* — so the real-vs-sim comparison IS the body, and the metric annotates it. One
    grade (recall / precision / F1 over response field cells) is computed identically at three
    levels of one spine, ``call → task → run``, plus a per-tool cross-cut; see ``response_diff``.

    Layout: the run GRADE, then **Per task** (one toggle per task: its grade on the summary row,
    its diverging calls inside, matching calls behind a nested toggle), then **Per tool** as a
    cross-cutting diagnostic. Tasks render CLOSED — on a run where 25 of 26 tasks diverge,
    auto-expanding is a wall of text; the grade on each summary row is what lets you choose which
    to open. Nothing is truncated: every call, every cell, every differing leaf is present, and
    the verbatim payloads sit one click away (read from ``tasks/<id>/{real,sim}/responses.json``,
    which ``results.json`` does not duplicate).

    Kept a SEPARATE page from the state report on purpose: responses are scored per tool CALL, a
    different unit than entities. Returns None when the run captured no responses (or carries a
    pre-grade ``results.json``, i.e. one written before response grading existed).
    """
    results = json.loads((out_dir / "results.json").read_text())
    cfg = results.get("config", {}) or {}
    rsum = results.get("response_summary") or {}
    rows = results.get("rows", []) or []
    # Per-CALL verdicts stored before they went two-way. `exact` / `equivalent` both meant faithful;
    # the strict bit they encoded is already on the call as `exact`, which is what the per-tool
    # column and `response_audit` read. Rewritten on the way in so every downstream renderer sees
    # one vocabulary instead of each having to know the old one.
    for _r in rows:
        for _c in ((_r.get("responses") or {}).get("calls") or []):
            if _c.get("verdict") in ("exact", "equivalent"):
                _c["exact"] = _c.get("exact", _c["verdict"] == "exact")
                _c["verdict"] = "faithful"
    domain = cfg.get("domain") or cfg.get("skill") or "?"
    # Same reason as the state report: four ablation conditions produce four near-identical
    # response reports, and response fidelity is the axis they are actually COMPARED on, so the
    # condition has to be legible without opening results.json. Unlike the state view this report
    # needs no caveat banner — response fidelity is valid in every condition, because both sides
    # replay the same gold call sequence whether or not the sim holds a world.
    _abl = cfg.get("ablation") or {}
    _abl_title = (f" · ablation: {html.escape(str(_abl.get('condition', '?')))}"
                  f" (skill {'on' if _abl.get('skill') else 'off'},"
                  f" state {'on' if _abl.get('state') else 'off'})") if _abl else ""
    run_score = rsum.get("score") or {}
    if not rsum.get("total_calls") or not run_score.get("real_cells"):
        return None

    # Grade chrome (_mini / _grade / _rp / _both / _rt / _rcls) is module level — shared verbatim
    # with the state report's per-task toggles so one number never renders two ways.

    # Two-way, plus `exact` for the strict BIT rendered beside a faithful call (see `_exact_tag`).
    _VT = {"faithful": "tag", "exact": "tag", "diverged": "tag bad"}

    def _brief(v: Any) -> str:
        """Compact descriptor for a MATCHING value: scalars in full, containers by size.

        Only ever used where the two sides are equal, so nothing diagnostic is withheld — and the
        verbatim payloads are one toggle away. Divergences are never abbreviated.
        """
        if isinstance(v, dict):
            return f'<span class="zero">{{{len(v)} field{"" if len(v) == 1 else "s"}}}</span>'
        if isinstance(v, list):
            return f'<span class="zero">[{len(v)} item{"" if len(v) == 1 else "s"}]</span>'
        return f'<span class="zero">{_leaf(v)}</span>'

    _MK = {"correct": "=", "wrong": "≠",
           "missing": '<span class="rm">−</span>', "extra": '<span class="ad">+</span>'}

    def cell_row(c: dict) -> str:
        """One field of one response: name · marker · what differs (or a muted matching value)."""
        cat = c.get("cat")
        fld = f'<td class="fld">{html.escape(str(c.get("field")))}</td>'
        mk = f'<td class="mk">{_MK.get(cat, "?")}</td>'
        if cat == "correct":
            # Correct ONLY because floats were quantized: draw it like a difference (both sides, with
            # the values highlighted) and label it. The muted single-value row below would render the
            # REAL value twice and the sim's 0.05 would never appear on the page at all — the reader
            # could not tell the forgiveness happened. Scored correct either way; this is display.
            if c.get("noise"):
                return (f'<tr class="ok">{fld}<td class="mk">~</td><td class="chg">'
                        f'<span class="zero">float noise &mdash; forgiven, scored correct</span>'
                        f'{_tree_lines(c.get("real"), c.get("sim"))}</td></tr>')
            # Matching fields are shown IN FULL too (muted), not as a "[2 items]" summary — being
            # able to check what agreed is half of comparing two outputs, and a summarised row made
            # the table look like a filtered view of the payload.
            return f'<tr class="ok">{fld}{mk}<td class="chg">{_tree_lines(c.get("real"), c.get("real"))}</td></tr>'
        # wrong / missing / extra → the WHOLE field value with its differences highlighted in
        # place (_tree_lines), not just the differing leaves: a bare "[HAT005].price: 346 → 491"
        # hides how many flights there were and what else each carried. Same traversal as the
        # scorer, so the view and the grade agree about what differs.
        r = c.get("real") if cat != "extra" else _MISS
        s = c.get("sim") if cat != "missing" else _MISS
        # A field can DIVERGE and still contain a leaf that rounding forgave. The call-level tag slot
        # is taken by the divergence (correctly — that is the headline), so the note rides the cell:
        # otherwise the leaf rates were moved by rounding with nothing on the page saying so.
        note = ('<div><span class="zero">contains float noise &mdash; forgiven at leaf grain'
                '</span></div>' if c.get("noise") else "")
        return f'<tr>{fld}{mk}<td class="chg">{note}{_tree_lines(r, s)}</td></tr>'

    def raw_block(raw: dict, idx: int) -> str:
        """The captured payloads for one call, collapsed. The ground truth behind every row above."""
        def payload(side: str) -> Any:
            lst = raw.get(side) or []
            return lst[idx].get("response") if isinstance(idx, int) and idx < len(lst) else None

        rh, sh, rn, sn = _raw_pair(payload("real"), payload("sim"))
        parts = "".join(f'<div class="sd">{lbl}</div><pre>{body or "∅"}</pre>'
                        for lbl, body in (("real (oracle)", rh), ("sim", sh)))
        return (f'<details class="raw"><summary>raw tool return &mdash; differences in '
                f'<span class="r">red (real)</span> / <span class="s">green (sim)</span>, '
                f'<span class="eqv">amber = same number, type or rounding only (scored equal)</span> '
                f'(real (oracle) {rn / 1024:.1f} KB / sim {sn / 1024:.1f} KB as captured)'
                f'</summary>{parts}</details>')

    def call_block(c: dict, raw: dict) -> str:
        idx = c.get("index")
        # Tag colour follows the verdict it accompanies: on a diverged call the tag names the failure
        # mode, so it reads as a warning; on a faithful one it names a normalization we declared
        # (`numeric_type` = the same number written differently, `float_noise` = values rounded to
        # compare equal), which is a note, not a failure.
        tcls = "eq" if c.get("verdict") == "faithful" else "warn"
        tag = (f'<span class="tag {tcls}">{html.escape(str(c["tag"]))}</span>'
               if c.get("tag") else "")
        # The strict bit beside the verdict, never instead of it: byte-equal modulo the envelope. Shown
        # only when true (its absence on a faithful call is exactly what `tag` already explains).
        tag = (f'<span class="tag">exact</span>' if c.get("exact") else "") + tag
        args = c.get("args")
        argl = (f'<div class="ar">args: {html.escape(json.dumps(args, default=str))}</div>'
                if args else "")
        cells = "".join(cell_row(x) for x in (c.get("cells") or []))
        # Fields the payload carried but scoring excluded, shown explicitly rather than dropped —
        # so the table is visibly the WHOLE tool output, not a silently filtered view of it.
        _WHY = {"volatile": "ignored &mdash; volatile field",
                "null": "ignored &mdash; null / absent on both sides"}
        cells += "".join(
            f'<tr class="ok"><td class="fld">{html.escape(str(g["field"]))}</td>'
            f'<td class="mk">·</td><td><span class="zero">{_WHY.get(g["why"], "ignored")}</span></td></tr>'
            for g in (c.get("ignored") or []))
        return (f'<div class="call"><div class="hd"><span class="ix">#{idx}</span>'
                f'<span class="tn">{html.escape(str(c.get("tool")))}</span>'
                f'{_both(c.get("score"), c.get("leaf"))}'
                f'<span class="{_VT.get(c.get("verdict"), "tag")}">{html.escape(str(c.get("verdict")))}</span>'
                f'{tag}</div>{argl}'
                f'<table class="cells"><tbody>{cells}</tbody></table>'
                f'{raw_block(raw, idx) if isinstance(idx, int) else ""}</div>')

    def _task_key(t: Any) -> tuple:
        s = str(t)
        return (0, int(s)) if s.isdigit() else (1, s)  # numeric ids first, numerically

    # ---- Per task: the body. Stable task order so two runs can be read side by side; the bars
    # ---- carry the eye to the bad ones (sorting worst-first would break cross-run comparison).
    task_blocks = []
    graded = [r for r in rows if r.get("responses") and not r.get("response_error")]
    for r in sorted(graded, key=lambda r: _task_key(r.get("task_id"))):
        resp, tid = r["responses"], r.get("task_id")
        raw = {}
        for side in ("real", "sim"):
            p = out_dir / "tasks" / str(tid) / side / "responses.json"
            try:
                raw[side] = json.loads(p.read_text())
            except Exception:  # noqa: BLE001 — a missing/malformed capture just means no raw view
                raw[side] = []
        bad = [c for c in resp["calls"] if c.get("verdict") == "diverged"]
        ok = [c for c in resp["calls"] if c.get("verdict") != "diverged"]
        note = (f'<span class="tag bad">{len(bad)} differ</span>' if bad
                else '<span class="tag">all match</span>')
        passes = (f'<details class="pass"><summary>{len(ok)} faithful call'
                  f'{"" if len(ok) == 1 else "s"}</summary>'
                  f'{"".join(call_block(c, raw) for c in ok)}</details>') if ok else ""
        task_blocks.append(
            f'<details class="tsk" id="t{html.escape(str(tid))}"><summary>'
            f'<span class="tid">task {html.escape(str(tid))}</span>'
            f'<span style="color:#6a6a6a;font-size:12.5px">{resp.get("n_calls", 0)} calls</span>'
            f'{_both(resp.get("score"), resp.get("leaf"))}{note}</summary>'
            f'<div class="body">{_brief_block(out_dir, tid)}'
            f'{"".join(call_block(c, raw) for c in bad)}{passes}</div></details>')

    # ---- Per tool: cross-cutting diagnostic — "is this tool systematically unfaithful?"
    pt = rsum.get("per_tool", {})

    def _pt_faithful(v: dict) -> int:
        """Faithful calls for one tool, from whichever shape this run stored (see the row below)."""
        if v.get("faithful") is not None:
            return v["faithful"]
        return (v.get("exact") or 0) + (v.get("equivalent") or 0)

    tool_rows = "".join(
        f'<tr><td class="task">{html.escape(t)}</td><td class="num">{v["calls"]}</td>'
        f'<td style="text-align:left;white-space:nowrap">{_grade(v.get("score"))}</td>'
        f'<td class="num {_rcls((v.get("score") or {}).get("recall"))}">'
        f'{_rt((v.get("score") or {}).get("recall"))}</td>'
        f'<td class="num {_rcls((v.get("score") or {}).get("precision"))}">'
        f'{_rt((v.get("score") or {}).get("precision"))}</td>'
        f'<td style="text-align:left;white-space:nowrap">{_grade(v.get("leaf"))}</td>'
        f'<td class="num {_rcls((v.get("leaf") or {}).get("recall"))}">'
        f'{_rt((v.get("leaf") or {}).get("recall"))}</td>'
        f'<td class="num {_rcls((v.get("leaf") or {}).get("precision"))}">'
        f'{_rt((v.get("leaf") or {}).get("precision"))}</td>'
        f'<td class="num {"bad" if v["diverged"] else "good"}">{v["diverged"]}</td>'
        # "—" not 0 when the run predates `empty`: a green 0 would claim an all-clear we never checked.
        + (f'<td class="num {"bad" if v["empty"] else "good"}">{v["empty"]}</td>' if "empty" in v
           else '<td class="num zero" title="not measured for this run">&mdash;</td>')
        # Faithful, then the strict `exact` subset of it — the serializer-drift pair. `faithful` is
        # derived so a results.json written before the verdict went two-way still renders (there it was
        # stored as the disjoint exact/equivalent verdict counts, which sum to the same total).
        + f'<td class="num {"good" if _pt_faithful(v) else "zero"}">{_pt_faithful(v)}</td>'
        f'<td class="num {"eq" if v["exact"] else "zero"}">{v["exact"]}</td></tr>'
        for t, v in sorted(pt.items(),
                           key=lambda kv: ((kv[1].get("score") or {}).get("f1") if not _nan(
                               (kv[1].get("score") or {}).get("f1")) else 2, kv[0]))
    )

    sc = run_score
    lf = rsum.get("leaf") or {}
    tc = rsum["total_calls"]
    words = (f'reproduced <b>{sc["correct"]} of the {sc["real_cells"]}</b> fields the real env '
             f'returned ({sc["recall"] * 100:.0f}%) · of the <b>{sc["sim_cells"]}</b> it emitted, '
             f'<b>{sc["correct"]}</b> were right ({sc["precision"] * 100:.0f}%)')
    comp = " · ".join(f'{sc[k]} {k}' for k in ("correct", "wrong", "missing", "extra"))
    generated = datetime.now().strftime("%Y-%m-%d %H:%M")
    doc = (
        "<!doctype html><html><head><meta charset='utf-8'>"
        f"<title>Response fidelity — {html.escape(str(domain))}{_abl_title}</title>"
        f"<style>{_HTML_CSS}</style></head><body>"
        f"<h1>Response fidelity — {html.escape(str(domain))}{_abl_title}</h1>"
        f"<div class='meta'><a href='results.html'>&larr; state fidelity</a> · source "
        f"<code>{html.escape(out_dir.name)}</code> · generated {generated}</div>"
        "<p style='color:#444;margin:2px 2px 12px;max-width:78ch'>For each gold tool call, does the "
        "sim return what the REAL env returned &mdash; the output the agent actually observes? The "
        "sim's <code>{&quot;returns&quot;: …}</code> envelope is unwrapped, server-generated ids are "
        "reconciled via the state diff, volatile fields (e.g. <code>created_at</code>) are ignored, "
        "a <code>null</code> field counts as equal to an absent one, and the same number written "
        "differently counts as equal (real <code>1200.0</code> vs sim <code>&quot;1200&quot;</code>, "
        "tagged <code>numeric_type</code> &mdash; exact to the last digit, so a rounding error still "
        "diverges), so only genuine content differences score. "
        "<b>Recall</b> = of the fields real returned, how many the sim reproduced. "
        "<b>Precision</b> = of the fields the sim returned, how many were right. The same grade is "
        "computed per call, per task, and for the run. Complements state fidelity: a call can diverge "
        "(a wrong price quoted) even when the final DB still matches.</p>"
        "<p style='color:#444;margin:2px 2px 12px;max-width:78ch'><b>These are tool RETURN values, "
        "not database state.</b> Every row comes from <code>tasks/&lt;id&gt;/{real,sim}/responses.json"
        "</code> &mdash; the value each gold call handed back &mdash; never from the state dumps the "
        "<a href='results.html'>state report</a> diffs. Payloads often <i>look</i> record-shaped "
        "because that is the tools' contract: tau2's write tools (<code>update_reservation_flights</code>, "
        "<code>cancel_reservation</code>, …) return the full updated entity, so a record-shaped "
        "response is exactly what the agent observes.</p>"
        f"<div class='split'><div class='cap'>Grade &mdash; all tasks</div>"
        f"<div style='display:flex;align-items:center;gap:14px;flex-wrap:wrap;margin-bottom:4px'>"
        f"<span class='tag' style='background:#e7f6ea;color:#11692b'>PRIMARY</span>"
        f"<span style='font-size:11px;color:#777;min-width:34px'>LEAF</span>"
        f"<span style='font-size:25px;font-weight:700' class='{_rcls(lf['f1'])}'"
        f" >&nbsp;F1 {_rt(lf['f1'])}&nbsp;</span>"
        f"<span style='font-size:13px;color:#333;font-variant-numeric:tabular-nums'>recall "
        f"{_rt(lf['recall'])} · precision {_rt(lf['precision'])}</span>"
        f"<span style='font-size:12px;color:#777'>every field expanded to its scalar leaves "
        f"({lf['real_leaves']} real / {lf['sim_leaves']} sim) &mdash; how much of the CONTENT "
        f"was right</span></div>"
        f"<div style='display:flex;align-items:center;gap:14px;flex-wrap:wrap;margin-bottom:9px'>"
        f"<span class='tag'>breadth</span>"
        f"<span style='font-size:11px;color:#777;min-width:34px'>FIELD</span>"
        f"<span style='font-size:19px;font-weight:700' class='{_rcls(sc['f1'])}'"
        f" >&nbsp;F1 {_rt(sc['f1'])}&nbsp;</span>"
        f"<span style='font-size:13px;color:#333;font-variant-numeric:tabular-nums'>recall "
        f"{_rt(sc['recall'])} · precision {_rt(sc['precision'])}</span>"
        f"<span style='font-size:12px;color:#777'>a whole nested list/dict counts as ONE cell "
        f"&mdash; how many FIELDS were completely right</span>"
        + (f"<span class='tag' title='real_cells == sim_cells, so all three collapse to "
           f"correct/(correct+wrong)'>R = P = F1 &mdash; field sets match exactly "
           f"(0 missing, 0 extra)</span>" if sc["missing"] == 0 and sc["extra"] == 0 else "")
        + f"</div>"
        f"<div class='bar'>" + "".join(
            f'<i class="seg {c}" style="width:{sc[c] / max(sum(sc[k] for k in ("correct", "wrong", "missing", "extra")), 1) * 100:.4g}%">'
            f'{sc[c] if sc[c] else ""}</i>'
            for c in ("correct", "extra", "missing", "wrong") if sc[c]) +
        f"</div><div class='legend'><span class='it'>{words}</span></div>"
        # This is the drill-down report, so the strict `exact` subset is spelled out here (in
        # parentheses, under the faithful total) — it is the serializer-drift question, and this is
        # where someone chasing it is already looking. The per-task table in results.html shows
        # faithful only. Derived, not read, so pre-two-way runs still render (see `_pt_faithful`).
        f"<div class='legend'><span class='it'>{rsum['n_tasks']} tasks · {tc} calls · "
        f"{rsum['calls_exact'] + rsum['calls_equivalent']} faithful "
        f"({rsum['calls_exact']} byte-identical / {rsum['calls_equivalent']} same but written "
        f"differently) / {rsum['calls_diverged']} diverged</span>"
        + (f"<span class='it'>{rsum['calls_empty']} of those returned NOTHING (no sim cells, so "
           f"their precision is n/a and excluded)</span>" if rsum.get("calls_empty") else "")
        + f"<span class='it'>cells: {comp}</span></div></div>"
        "<div class='formula'><b>How the grade is computed</b> &mdash; one metric, four levels, "
        "nothing but counting.<ul>"
        "<li>Compare the two returns for a call <b>field by field</b>. Each top-level field is one "
        "<b>cell</b> in exactly one bucket: <b>correct</b> (both sides, equal after the "
        "normalizations above) &middot; "
        "<b>wrong</b> (both sides, differ) &middot; <b>missing</b> (real only) &middot; "
        "<b>extra</b> (sim only). A whole nested list/dict is ONE cell. A non-dict return (scalar, "
        "top-level list) is one whole-value cell. Volatile fields, and fields null/absent on both "
        "sides, are excluded.</li>"
        "<li><code>real_cells = correct + wrong + missing</code> &mdash; what the real env put on the "
        "table &middot; <code>sim_cells = correct + wrong + extra</code> &mdash; what the sim did.</li>"
        "<li><code>recall = correct / real_cells</code> &mdash; of what real returned, how much the "
        "sim reproduced. Falls when the sim <b>drops or corrupts</b> a field.</li>"
        "<li><code>precision = correct / sim_cells</code> &mdash; of what the sim returned, how much "
        "was right. Falls when the sim <b>invents or corrupts</b> a field.</li>"
        "<li><code>F1 = 2&middot;recall&middot;precision / (recall + precision)</code> &mdash; their "
        "harmonic mean, the single grade.</li>"
        "<li>A <b>task</b>, a <b>tool</b> and the <b>run</b> grade by POOLING their calls' cells: "
        "sum the four counts, divide once &mdash; never average per-call rates. So a 14-field "
        "response weighs 14&times; a 1-field one, and the levels cannot disagree.</li>"
        "<li>A 0/0 rate reads <code>n/a</code>, never 1.0 &mdash; a sim that returns nothing must "
        "not score perfect.</li>"
        "<li><b>Two grains, same arithmetic &mdash; LEAF is the primary grade.</b> <b>FIELD</b> counts "
        "one cell per top-level field, so a <code>flights</code> list differing only in one price is "
        "entirely wrong; it answers <i>how many fields were completely right</i> (breadth). "
        "<b>LEAF</b> expands every field to its scalar leaves and aligns them (dicts by key, lists by "
        "an id-like key when one exists, else as a multiset), so matching leaves get credit; it "
        "answers <i>how much of the content was right</i>. Leaf leads because field grain errs in "
        "BOTH directions depending on the shape of a divergence &mdash; it overstates when a large "
        "field is mostly wrong (retail: field 0.81 vs leaf 0.46) and understates when a large field "
        "is wrong in one leaf. Leaf's own uncertainty is bounded: its only free parameter is the "
        "keyless-list rule, measured at &le;0.01 F1 (see <code>response_audit</code>).</li></ul>"
        f"<div class='eg'><b>This run:</b> {sc['correct']} correct + {sc['wrong']} wrong + "
        f"{sc['missing']} missing = <b>{sc['real_cells']}</b> real cells &rArr; recall = "
        f"{sc['correct']}/{sc['real_cells']} = <b>{_rt(sc['recall'])}</b>. "
        f"{sc['correct']} + {sc['wrong']} + {sc['extra']} extra = <b>{sc['sim_cells']}</b> sim cells "
        f"&rArr; precision = {sc['correct']}/{sc['sim_cells']} = <b>{_rt(sc['precision'])}</b>. "
        f"F1 = <b>{_rt(sc['f1'])}</b>. At LEAF grain the same counting over "
        f"{lf['real_leaves']} real / {lf['sim_leaves']} sim scalar leaves gives recall "
        f"<b>{_rt(lf['recall'])}</b>, precision <b>{_rt(lf['precision'])}</b>, F1 "
        f"<b>{_rt(lf['f1'])}</b>."
        + ("  Recall and precision are <b>equal</b> here because the sim returned exactly the same "
           "field SET as real (0 missing, 0 extra): every divergence is a wrong value, never a "
           "dropped or invented field."
           if sc["missing"] == 0 and sc["extra"] == 0 else
           f"  They differ because the field sets do: {sc['missing']} field(s) real returned are "
           f"absent from the sim's replies, and {sc['extra']} the sim returned are absent from "
           f"real's.") + "</div></div>"
        "<h2>Per task &mdash; open a task to compare its tool outputs</h2>"
        "<p style='color:#666;margin:2px 2px 8px'>Each task's grade is its calls' cells pooled, and "
        "every row reports <b>F1, recall and precision</b> at both grains &mdash; at task level and "
        "per call. "
        + ("<b>Field-grain R, P and F1 are identical on every row of this run</b>, which is a "
           "property of the data, not a bug: with 0 missing and 0 extra the two field sets are the "
           "same size, so all three reduce to <code>correct/(correct+wrong)</code>. The LEAF columns "
           "do separate &mdash; the sim returns real's field names but not always the same number of "
           "values inside them. "
           if sc["missing"] == 0 and sc["extra"] == 0 else "")
        +
        "Diverging calls are listed first; matching ones sit behind a nested toggle so the page "
        "stays a complete record of what the agent observed. Nothing is truncated.</p>"
        "<div class='split' style='padding:10px 14px'><div class='cap'>How to read a field</div>"
        "<div style='font-size:12.5px;color:#333;line-height:1.7'>"
        "One row per field of the response, and <b>every field is shown in full</b> &mdash; nested "
        "values are expanded whether they match or not, so the table IS the complete tool output:<br>"
        "&nbsp;&nbsp;<code>=</code> the two sides match &mdash; the whole value, muted<br>"
        "&nbsp;&nbsp;<code>&ne;</code> the field differs &mdash; every key still listed; "
        "changed leaves read <span class='r'>real</span><span class='arw'>&rarr;</span>"
        "<span class='s'>sim</span><br>"
        "&nbsp;&nbsp;<span class='rm'>&minus;</span> only real returned it (the sim dropped it) "
        "&nbsp;·&nbsp; <span class='ad'>+</span> only the sim returned it (it invented it)<br>"
        "&nbsp;&nbsp;<code>·</code> present in the payload but excluded from scoring "
        "(volatile, or null on both sides)<br>"
        "&nbsp;&nbsp;List elements are headed <code>[HAT005]</code> when they carry a stable id to "
        "align on, or <code>[&middot;]</code> when they do not &mdash; an unkeyed list is compared as a "
        "multiset, so there is no real[i]&harr;sim[i] correspondence to number them by.</div></div>"
        + "".join(task_blocks) +
        "<h2>Per tool &mdash; across all tasks</h2>"
        "<p style='color:#666;margin:2px 2px 8px'>The cross-cutting view: is a tool "
        "<i>systematically</i> unfaithful, regardless of which task called it? Worst grade first.</p>"
        "<table><thead><tr><th class='task' rowspan='2'>Tool</th><th rowspan='2'>Calls</th>"
        "<th class='task' colspan='3'>Field grain</th><th class='task' colspan='3'>Leaf grain</th>"
        "<th rowspan='2'>Diverged</th>"
        "<th rowspan='2' title='sim returned nothing — a subset of Diverged; these calls have no "
        "sim cells, so their Prec is n/a and excluded from the grade'>Empty</th>"
        "<th rowspan='2'>Faithful</th>"
        "<th rowspan='2' title='byte-identical modulo the envelope — a SUBSET of Faithful, not a "
        "verdict. The gap between the two is our own normalizations (reconciled ids, volatile "
        "fields, number spelling), so it tracks serializer drift, not fidelity'>&hellip; exact</th></tr>"
        "<tr><th class='task'>Grade</th><th>Recall</th><th>Prec</th>"
        "<th class='task'>Grade</th><th>Recall</th><th>Prec</th></tr></thead>"
        f"<tbody>{tool_rows}</tbody>"
        "<caption>Faithful + Diverged = Calls. <b>&hellip; exact</b> is a subset of Faithful "
        "(byte-identical), not a third bucket &mdash; see its tooltip.</caption></table>"
        "</body></html>"
    )
    path = out_dir / "responses.html"
    path.write_text(doc)
    return path
