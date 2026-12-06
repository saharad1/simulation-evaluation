"""
agreement_capture — save the two things an `agreement` run must be comparable on.

Per RUN, per TASK, both sides (sim and real) write the SAME two files, so any downstream
comparison is a diff of like against like and no analysis code has to know which side it
is reading::

    S0.json                        # the seeded world, once per run (not telecom, see below)
    tasks/<task_id>-trial<N>/
        calls.json                 # ordered tool calls: [{tool, arguments}, ...]
        state.json                 # world after this task, in SIM shape
        state.real-shape.json      # real side only: the pre-transform capture
        S0.json                    # telecom only: THIS task's starting world, in SIM shape
        S0.real-shape.json         # telecom, real side only: its pre-transform capture

Telecom seeds every task with its own starting world (the task's initial state: per-task PUT on
the sim, ``set_state`` on the real env), so a run-level S0 would be the static seed no task
starts from. Each task's S0 is saved beside its state instead, after the initial-state setup
and before any call, and ``compare.py`` scopes that task's state diff with it.

Two asymmetries, both deliberate:

**Traces need no transform.** Tool names and argument schemas belong to the tau2 DOMAIN,
not to whichever backend executes them, so both sides already record
``{"tool": ..., "arguments": {...}}`` identically (verified 2026-09-01 on a retail sim run
and an airline real run). ``calls.json`` is a projection of ``trajectory.json``, extracted
because the alternative is every future analysis re-walking a 20-message transcript to
rediscover the 5 calls that matter.

**State needs a transform, real → sim.** The two sides do not share a shape: real retail
has 3 stores with variants nested inside products; the sim overlay has 4 with 591 variants
flattened to top level, plus nullable order fields materialized as null. ``state_transform``
already maps real → sim per skill and is the path fidelity's published numbers come from, so
we diff in SIM space and transform the real side. Writing an inverse would mean re-nesting
591 variants and dropping the null fields — a second mapping to keep in sync, for no gain.

Verified on the seed (``test_agreement_capture.py``): for ``tau2-retail``,
``transform_real_state(real_db) == eval-skills/tau2-retail/db.json`` exactly, all 4 stores /
2141 rows. Both sides provably start from the same world in sim space.

**Why capture is not optional.** The harness resets between tasks (``runner.py`` calls
``_reset_harness`` each trial), so a task's final world exists only in the window between
that task ending and the next reset. Missing the window loses it irrecoverably, and
recovering it costs a full re-run at LLM prices. Everything else in the agreement pipeline
is reproducible from what this module saves.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

# The captured-state contract. A state we would refuse to compare must be recorded as a
# FAILURE, never written as a valid world — on 2026-08-23 an unseeded harness answered
# "not found" to every call and a 104-task grid scored 0/104 with errored=0, because an
# empty store is not an error. An empty dict here is that same shape.
_EMPTY_STATE = "empty state — refusing to record {} as a valid world"
_NO_ROWS = "state has stores but zero rows — not a seeded world"


def describe_state(state: Any) -> tuple[bool, str]:
    """``(ok, description)`` for a captured world. ``ok=False`` means do not treat it as data.

    Rejects the two shapes that read as a clean zero downstream rather than as the failure
    they are: an empty/non-dict payload, and stores that exist but hold no rows.
    """
    if not isinstance(state, dict) or not state:
        return False, _EMPTY_STATE
    rows = sum(len(v) for v in state.values() if isinstance(v, (list, dict)))
    if rows == 0:
        return False, _NO_ROWS
    return True, f"{len(state)} stores, {rows} rows"


def extract_calls(messages: Any) -> list[dict[str, Any]]:
    """Ordered ``[{tool, arguments}, ...]`` from a task's messages.

    Reads the same ``tool_calls`` path on both sides. Accepts tau2 message objects or the
    plain dicts ``trajectory.json`` holds, and tolerates either ``arguments`` or ``args``
    (tau2's own field is ``arguments``; some of our writers normalize to ``args``).
    """
    out: list[dict[str, Any]] = []
    for m in messages or []:
        calls = m.get("tool_calls") if isinstance(m, dict) else getattr(m, "tool_calls", None)
        for c in calls or []:
            get = c.get if isinstance(c, dict) else lambda k, d=None: getattr(c, k, d)
            tool = get("tool") or get("name")
            if not tool:
                continue  # not a tool call we can attribute — skip rather than emit a null tool
            args = get("arguments")
            if args is None:
                args = get("args")
            out.append({"tool": tool, "arguments": dict(args or {})})
    return out


def task_dir(run_dir: Path, task_id: str, trial: int) -> Path:
    """``<run>/tasks/<task_id>-trial<N>/``, created. Task ids can contain ``/`` (telecom
    ids carry ``[PERSONA:...]`` and other punctuation), so they are sanitized to stay one
    path segment."""
    safe = str(task_id).replace("/", "_").replace(" ", "_")
    d = run_dir / "tasks" / f"{safe}-trial{trial}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _dump(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, default=str))


def save_calls(run_dir: Path, task_id: str, trial: int, messages: Any) -> int:
    """Write ``calls.json`` for one task. Returns the number of calls written."""
    calls = extract_calls(messages)
    _dump(task_dir(run_dir, task_id, trial) / "calls.json", calls)
    return len(calls)


def save_cost(run_dir: Path, task_id: str, trial: int, cost: dict[str, Any]) -> str:
    """Write ``cost.json`` for one task — tokens, wall-clock and dollars (see eval/cost_meter.py).

    A third per-task file beside ``calls.json`` and ``state.json``, and here rather than in the
    runner for the same reason as those two: never raises. Cost is a by-product of a run that has
    already spent real money, so losing the accounting must never cost the run itself. Returns a
    short verdict for the caller to print.
    """
    try:
        if not cost:
            return "skipped (nothing measured)"
        _dump(task_dir(run_dir, task_id, trial) / "cost.json", cost)
        return "saved"
    except Exception as exc:  # noqa: BLE001 — accounting must not abort a paid run
        return f"FAILED — {type(exc).__name__}: {exc}"


def save_conversation(run_dir: Path, task_id: str, trial: int, conv: dict[str, Any]) -> str:
    """Write ``conversation.json`` for one task — the readable transcript plus how it ended.

    ``conv`` is one entry of ``trajectory.json`` (``transcript.build_trajectory``'s shape) with
    ``termination`` added. Saved per task, as soon as the task ends, because ``trajectory.json``
    is written only at the END of a run: on 2026-10-18 a 104-task cell was killed twice by the
    gateway-stall watchdog and every finished task kept its calls and state but lost its
    transcript — the tool RESULTS and user turns that behavioural comparison reads, and the
    termination reason that tells a gateway failure from a real ending. Never raises, for the
    same reason as ``save_cost``.
    """
    try:
        path = task_dir(run_dir, task_id, trial) / "conversation.json"
        path.write_text(json.dumps(conv, indent=2, default=str))
        return "saved"
    except Exception as exc:  # noqa: BLE001 — a transcript must not abort a paid run
        return f"FAILED — {type(exc).__name__}: {exc}"


def load_conversations(run_dir: Path) -> list[dict[str, Any]]:
    """Every task's saved ``conversation.json`` under ``run_dir``, in task order.

    The per-task counterpart of ``trajectory.json``'s ``tasks`` list, so a run killed before
    its end-of-run write is still readable in full. Tasks with no conversation (killed
    mid-flight) are absent rather than empty.
    """
    def order(d: Path) -> tuple:
        tid, _, trial = d.name.rpartition("-trial")
        return (0, int(tid), int(trial or 0)) if tid.isdigit() else (1, tid, int(trial or 0))

    root = Path(run_dir) / "tasks"
    dirs = sorted((d for d in root.glob("*") if (d / "conversation.json").exists()), key=order)
    return [json.loads((d / "conversation.json").read_text()) for d in dirs]


def save_state(
    run_dir: Path,
    task_id: str,
    trial: int,
    state: Any,
    *,
    skill: Optional[str] = None,
    transform: bool = False,
) -> str:
    """Write ``state.json`` for one task, in SIM shape. Returns a human-readable verdict.

    ``transform=True`` (the real side) runs ``state`` through the skill's real→sim transform
    and keeps the pre-transform capture as ``state.real-shape.json`` — so a transform bug is
    debuggable without paying for another run.

    Never raises: a capture failure must not abort a run that has already spent real tokens.
    The verdict string is returned for the caller to print and record, and a rejected state
    is written to ``state.INVALID.json`` instead of ``state.json`` — present for debugging,
    but impossible to mistake for data.
    """
    return _save_world(task_dir(run_dir, task_id, trial), "state", state, skill=skill, transform=transform)


def save_task_s0(run_dir: Path, task_id: str, trial: int, state: Any, *,
                 skill: Optional[str] = None, transform: bool = False) -> str:
    """Write ``S0.json`` for one task (telecom: every task starts from its own world), in SIM
    shape, beside its ``state.json``. Same contract as ``save_state`` (``S0.real-shape.json`` /
    ``S0.INVALID.json``); unlike the run-level ``save_s0`` a re-run task overwrites it, since its
    seed is re-applied."""
    return _save_world(task_dir(run_dir, task_id, trial), "S0", state, skill=skill, transform=transform)


def _save_world(d: Path, stem: str, state: Any, *, skill: Optional[str], transform: bool) -> str:
    """``<d>/<stem>.json`` (SIM shape) — see ``save_state``."""
    try:
        ok, desc = describe_state(state)
        if not ok:
            _dump(d / f"{stem}.INVALID.json", state)
            return f"INVALID — {desc}"

        if transform:
            if not skill:
                return "INVALID — transform requested without a skill"
            _dump(d / f"{stem}.real-shape.json", state)
            from simulation_evaluation.tau2_kit.eval.state_transform import transform_real_state

            state = transform_real_state(skill, state)
            ok, desc = describe_state(state)
            if not ok:
                _dump(d / f"{stem}.INVALID.json", state)
                return f"INVALID after transform — {desc}"

        _dump(d / f"{stem}.json", state)
        return desc
    except Exception as exc:  # noqa: BLE001 — never abort a paid run over a snapshot
        return f"FAILED — {type(exc).__name__}: {exc}"


def save_s0(run_dir: Path, state: Any, *, skill: Optional[str] = None,
            transform: bool = False) -> str:
    """Write ``S0.json`` (the seeded world) once per run, in SIM shape. Same contract as
    ``save_state``.

    Stored rather than inferred from ``eval-skills/<skill>/db.json`` so a run stays
    self-contained: that overlay is regenerated when a skill changes, and a run whose
    starting world can no longer be reconstructed is not reproducible.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    # On RESUME the cell already holds the S0 its earlier tasks were measured against. Overwriting it
    # with a fresh snapshot would silently re-base the run: tasks captured before the restart would be
    # scored against a different starting world than the ones after it, and the S0-equality check
    # would pass while comparing apples to oranges. First write wins.
    if (run_dir / "S0.json").exists():
        try:
            existing = json.loads((run_dir / "S0.json").read_text())
            ok, desc = describe_state(existing)
            return f"{desc} (kept existing S0)" if ok else f"INVALID existing S0 — {desc}"
        except Exception as exc:  # noqa: BLE001
            return f"FAILED reading existing S0 — {type(exc).__name__}: {exc}"
    try:
        ok, desc = describe_state(state)
        if not ok:
            _dump(run_dir / "S0.INVALID.json", state)
            return f"INVALID — {desc}"
        if transform:
            if not skill:
                return "INVALID — transform requested without a skill"
            _dump(run_dir / "S0.real-shape.json", state)
            from simulation_evaluation.tau2_kit.eval.state_transform import transform_real_state

            state = transform_real_state(skill, state)
            ok, desc = describe_state(state)
            if not ok:
                _dump(run_dir / "S0.INVALID.json", state)
                return f"INVALID after transform — {desc}"
        _dump(run_dir / "S0.json", state)
        return desc
    except Exception as exc:  # noqa: BLE001
        return f"FAILED — {type(exc).__name__}: {exc}"


# ── run layout ───────────────────────────────────────────────────────────────

#: The real side is filed under this pseudo-condition rather than duplicated per rung.
#: ``run_real`` talks to an in-process tau2 env and never touches the harness, so a real run
#: is condition-independent and one run legitimately pairs against every ladder rung. Filing
#: it beside them keeps both halves of a pairing under one ``agreement/`` tree and makes
#: "which real run was this compared against" a path rather than a convention.
REAL_SIDE = "real"


#: The agent model is part of a cell's IDENTITY, not just its metadata. Two models of one condition
#: are two different experiments — the agent makes different calls, so they cannot be repeats of each
#: other and must not land in one directory. Kept out of the path only for the DEFAULT model, so the
#: seven cells captured before this axis existed still resolve at their original paths.
DEFAULT_MODEL_SLUG = "claude-haiku-4-5-20251001"


def model_slug(model: Optional[str]) -> str:
    """Path-safe short name for a litellm model id.

    ``litellm_proxy/Azure/gpt-4.1`` -> ``gpt-4.1``. The provider prefix is routing, not identity, and
    a slash would silently create an extra path level.
    """
    if not model:
        return "unknown-model"
    leaf = str(model).rstrip("/").split("/")[-1]
    return "".join(c if (c.isalnum() or c in "-._") else "-" for c in leaf) or "unknown-model"


def run_dir(skill: str, condition: str, *, root: Optional[Path] = None,
            stamp: Optional[str] = None, model: Optional[str] = None) -> Path:
    """``artifacts/taubench/<skill>/evals/agreement/<condition>[/m-<model>]/<stamp>/``, created.

    Mirrors ``fidelity``'s layout (``fidelity.py:981``) — keyed by SKILL, with the condition as a path
    level. Skill-keyed because ``tau2-retail`` and ``tau2-retail-minskill`` are different simulators;
    condition as a path level because otherwise three ladder rungs of the same task set land in one
    directory, distinguishable only by inferring a port from ``pipeline.json``.

    **Model is a further level, for the same reason and only when it is not the default.** A sonnet
    run and a haiku run of one condition are different experiments, and sharing a directory would make
    them look like two repeats — the report takes the newest cell per condition, so one would silently
    replace the other. The default model stays at the two-level path so cells captured before this axis
    existed keep resolving; fidelity does the same for its sampled runs (`full/t0.7/<stamp>`).
    """
    from datetime import datetime

    from simulation_evaluation.tau2_kit.eval.state_transform import artifact_subpath

    root = root or (Path(__file__).resolve().parents[4] / "artifacts" / "taubench")
    stamp = stamp or datetime.now().strftime("%Y-%m-%d-%H%M%S")
    parts = [condition]
    slug = model_slug(model)
    if model and slug != DEFAULT_MODEL_SLUG:
        parts.append(f"m-{slug}")
    d = Path(root) / artifact_subpath(skill) / "evals" / "agreement" / Path(*parts) / stamp
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_config_used(run_dir_path: Path, cfg: dict[str, Any]) -> None:
    """Write ``config.used.json`` — the provenance every reader trusts.

    Same filename and role as fidelity's (``fidelity.py:993``), so one convention covers both
    experiments. Callers are expected to include ``side``, ``skill``, ``condition`` (read off the
    LIVE harness, never authored) and ``seed_check``, which together make a directory
    self-describing: what ran, against what, and whether the world was right.
    """
    (Path(run_dir_path) / "config.used.json").write_text(json.dumps(cfg, indent=2, default=str))


def live_condition(sim_url: str) -> dict[str, Any]:
    """The condition the harness is ACTUALLY serving, via fidelity's own reader.

    Delegates to ``fidelity._harness_condition`` rather than re-deriving the toggle→name map: two
    readers would eventually disagree, and the failure mode is a run labelled as the method when
    it was an ablation. Returns ``{}`` when the harness cannot be read — unknown, never guessed.
    """
    import os

    prev = os.environ.get("SIM_MCP_URL")
    os.environ["SIM_MCP_URL"] = sim_url
    try:
        from simulation_evaluation.tau2_kit.eval.fidelity import _harness_condition

        return _harness_condition() or {}
    except Exception:  # noqa: BLE001 — provenance is best-effort; the run is still valid
        return {}
    finally:
        if prev is None:
            os.environ.pop("SIM_MCP_URL", None)
        else:
            os.environ["SIM_MCP_URL"] = prev


def live_provenance(sim_url: str, *, timeout: int = 10) -> dict[str, Any]:
    """What produced the sim's answers, as the harness reports it (``GET /simulation`` →
    ``provenance``): the skill generation loaded, the harness commit and whether it was dirty, and
    its LLM settings. Read off the LIVE harness for the same reason as ``live_condition`` — the
    eval never looks inside the harness checkout. ``{}`` when it cannot be read."""
    import urllib.request
    from urllib.parse import urlsplit, urlunsplit

    parts = urlsplit(sim_url)
    base = urlunsplit((parts.scheme, parts.netloc, "", "", ""))
    try:
        with urllib.request.urlopen(f"{base}/api/v1/simulation", timeout=timeout) as r:
            return json.loads(r.read()).get("provenance") or {}
    except Exception:  # noqa: BLE001 — unknown is recorded as unknown, never guessed
        return {}


def eval_provenance() -> dict[str, Any]:
    """This checkout's commit and dirtiness, and the agent's per-call LLM timeout."""
    import os
    import subprocess

    repo = Path(__file__).resolve().parents[4]
    try:
        commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True,
                                text=True, check=True, timeout=10).stdout.strip()
        dirty = bool(subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True, text=True, check=True, timeout=10).stdout.strip())
    except (OSError, subprocess.SubprocessError):
        commit, dirty = None, None
    return {"eval_commit": commit, "eval_dirty": dirty,
            "agent_llm_timeout_s": os.environ.get("TAU2_LLM_TIMEOUT_S")}


#: Provenance keys a resumed cell must keep: a change in either means the remaining tasks would be
#: answered by a different simulator than the ones already captured.
_RESUME_PINNED = ("skill_generation", "harness_commit")


def provenance_conflict(prev: dict[str, Any], now: dict[str, Any]) -> str | None:
    """Why ``now`` cannot resume a cell recorded with ``prev``, or None. Keys missing on either
    side (a cell from before provenance existed) are not a conflict — nothing to compare."""
    was, cur = (prev or {}).get("sim") or {}, (now or {}).get("sim") or {}
    diffs = [f"{k}: cell has {was[k]!r}, harness now serves {cur[k]!r}"
             for k in _RESUME_PINNED if was.get(k) and cur.get(k) and was[k] != cur[k]]
    return "; ".join(diffs) or None


# ── the two state sources ────────────────────────────────────────────────────


def fetch_sim_state(sim_url: str, *, timeout: int = 60) -> Any:
    """The harness's current world via ``GET /simulation/state`` (the endpoint
    ``fidelity.py`` reads). Returns None on any transport failure — the caller records that
    as a capture failure rather than as an empty world."""
    import urllib.request
    from urllib.parse import urlsplit, urlunsplit

    parts = urlsplit(sim_url)
    base = urlunsplit((parts.scheme, parts.netloc, "", "", ""))
    try:
        url = f"{base}/api/v1/simulation/state?thread_id=default"
        with urllib.request.urlopen(url, timeout=timeout) as r:  # noqa: S310 (trusted local)
            return json.loads(r.read().decode())
    except Exception:  # noqa: BLE001 — None means "could not capture"
        return None


def snapshot_real_env(bench: Any) -> Any:
    """The real tau2 env's world as JSON-comparable data.

    ``mode="json"`` is required, not cosmetic: telecom's model carries real ``datetime``/
    ``date`` fields, and without it they serialize as Python objects that compare unequal to
    the sim's ISO strings — divergence everywhere, from the dump call rather than the
    simulator. Same call ``replay_real`` uses.
    """
    db = bench.env.tools.db
    return db.model_dump(mode="json") if hasattr(db, "model_dump") else {}
