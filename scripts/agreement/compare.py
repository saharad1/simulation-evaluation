#!/usr/bin/env python3
"""Compare an `agreement` cell's SIM side against its REAL side, per task.

    scripts/agreement/compare.py <sim_cell_dir> [real_cell_dir]
    scripts/agreement/compare.py --skill tau2-retail --condition full   # newest cell of each
    scripts/agreement/compare.py --self-check

No LLM, no harness, no tau2 — reads only the artifacts a cell already saved, so it is free to
re-run and safe to iterate on. Writes ``compare.json`` into the sim cell and prints a table.

TWO AXES, because a closed loop can diverge on either independently:

**Calls.** Both sides record ``{tool, arguments}`` in one shape (the tool namespace belongs to
the tau2 domain, not to the backend), so no transform is needed. Reported three ways, because
they answer different questions:

  * ``exact``      — identical ordered sequence. The strictest reading.
  * ``write_set``  — same WRITE calls with the same arguments, order-insensitive. A closed loop
                     legitimately reorders reads (the agent may check the product before or after
                     the order), and reordered reads are not a fidelity failure. Writes are what
                     change the world, so this is the axis that tracks outcome.
  * ``prefix``     — how many calls matched before the first divergence. Localizes WHERE the sim
                     sent the agent off course, which an aggregate rate cannot.

**State.** Both sides' final worlds, already in sim shape (the real side was transformed at
capture time — see ``eval/agreement_capture.py``), diffed with the same ``diff_states`` that
produces fidelity's published numbers, with the same per-skill primary keys and volatile-field
exclusions. Reusing it means an agreement state number and a fidelity state number are computed
the same way and can sit in one table.

S0 is passed as ``real0``/``sim0`` so scoring is restricted to fields this task TOUCHED. Both
sides start from the same seed, so an untouched field is trivially equal and would pad accuracy
toward 1.0 — the same denominator choice fidelity makes. Telecom seeds every task with its own
world, so its cells carry a per-task ``tasks/<id>-trial<N>/S0.json`` on each side instead of the
run-level one; when both sides have it, that task is scoped with its own S0s (``real0`` = the
real side's, ``sim0`` = the sim side's) and ``s0_equal`` is the AND of the per-task checks.

**What this does NOT claim.** A matching final state does not prove the simulator is faithful:
two runs can reach one world by different routes, which is exactly why calls are reported beside
state rather than folded into a single score. And with the user simulator in the loop there is a
second stochastic LLM in the path, so a divergence is attributable to *the simulator plus the
drift it induced*, never to the simulator alone.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling import: report_html
sys.path.insert(0, str(REPO / "src"))


def _load(path: Path) -> Any:
    return json.loads(path.read_text())


def _compare_cost(sim_dir: Path, real_dir: Path) -> dict[str, Any]:
    """One task's cost on both sides, plus the sim-vs-real ratio.

    Empty (``{}``) when neither side recorded a cost — cells captured before cost accounting, or
    run against a harness with no usage endpoint, therefore compare exactly as they did before.

    The ratio is over TOTAL dollars: the sim side pays for the agent AND for the simulator
    fabricating tool returns, the real side only for the agent, so the quotient is the multiple
    that simulating costs. It is ``None`` rather than a number when either side is unpriced —
    dividing by a partially-known total would give a confident wrong answer.
    """
    def read(d: Path) -> dict[str, Any]:
        p = d / "cost.json"
        try:
            data = json.loads(p.read_text())
            return data if isinstance(data, dict) else {}
        except Exception:  # noqa: BLE001 — an unmeasured task is not an error
            return {}

    sim, real = read(sim_dir), read(real_dir)
    if not sim and not real:
        return {}

    def usd(c: dict[str, Any]) -> Optional[float]:
        vals = [v for k, v in c.items()
                if k.endswith("_cost_usd") and isinstance(v, (int, float))]
        return round(sum(vals), 6) if vals else None

    sim_usd, real_usd = usd(sim), usd(real)
    return {
        "sim": sim,
        "real": real,
        "sim_usd": sim_usd,
        "real_usd": real_usd,
        "sim_vs_real_cost": (round(sim_usd / real_usd, 2)
                             if isinstance(sim_usd, float) and isinstance(real_usd, float)
                             and real_usd else None),
        "sim_vs_real_seconds": (round(sim["task_s"] / real["task_s"], 2)
                                if isinstance(sim.get("task_s"), (int, float))
                                and isinstance(real.get("task_s"), (int, float))
                                and real["task_s"] else None),
    }


def _task_dirs(cell: Path) -> dict[str, Path]:
    """``{task_key: dir}`` for a cell, keyed by ``<task_id>-trial<N>`` (the capture layout)."""
    tasks = cell / "tasks"
    if not tasks.is_dir():
        return {}
    return {d.name: d for d in sorted(tasks.iterdir()) if d.is_dir()}


# ── calls ────────────────────────────────────────────────────────────────────


def _canon_call(c: dict) -> tuple:
    """A call as a comparable, hashable value. Arguments are canonicalized by sorted key so
    ``{a:1,b:2}`` and ``{b:2,a:1}`` compare equal — JSON object order is not meaningful."""
    return (c.get("tool"), json.dumps(c.get("arguments") or {}, sort_keys=True, default=str))


def compare_calls(sim: list[dict], real: list[dict],
                  write_tools: Optional[set[str]] = None) -> dict[str, Any]:
    """Call-level agreement between two trajectories. See the module docstring for the three axes."""
    s, r = [_canon_call(c) for c in sim], [_canon_call(c) for c in real]

    # Prefix: how far the two agreed before diverging. Reported as a count AND as the first
    # differing position, which is the join key back to per-step response diffs.
    prefix = 0
    for a, b in zip(s, r):
        if a != b:
            break
        prefix += 1
    first_div = None if (prefix == len(s) == len(r)) else prefix

    out: dict[str, Any] = {
        "n_sim": len(s),
        "n_real": len(r),
        "exact": s == r,
        "prefix_match": prefix,
        "first_divergence": first_div,
        "sim_tools": [c.get("tool") for c in sim],
        "real_tools": [c.get("tool") for c in real],
    }

    if write_tools is not None:
        # Multisets, not sets: calling a write twice is not the same as calling it once, and a
        # duplicated write is a real divergence that set comparison would hide.
        sw = sorted(c for c in s if c[0] in write_tools)
        rw = sorted(c for c in r if c[0] in write_tools)
        out["write_set_match"] = sw == rw
        out["n_writes_sim"], out["n_writes_real"] = len(sw), len(rw)
        out["writes_only_in_sim"] = [t for t, _ in sw if (t, _) not in rw] if sw != rw else []
        out["writes_missing_in_sim"] = [t for t, _ in rw if (t, _) not in sw] if sw != rw else []
    return out


# ── state ────────────────────────────────────────────────────────────────────


def compare_state(sim_state: dict, real_state: dict, s0: Optional[dict], skill: str,
                  s0_real: Optional[dict] = None) -> dict[str, Any]:
    """Final-world agreement, via fidelity's own ``diff_states``.

    Both inputs are already in sim shape. ``s0`` scopes field scoring to touched fields; omitting
    it scores every field of every matched entity, which pads accuracy toward 1.0. ``s0_real``
    (telecom's per-task S0, real side) scopes the real side separately; omitted, ``s0`` serves both.
    """
    from simulation_evaluation.tau2_kit.eval.fidelity import (
        derived_stores_for,
        pk_map_for,
        volatile_fields_for,
    )
    from simulation_evaluation.tau2_kit.eval import state_diff
    from simulation_evaluation.tau2_kit.eval.state_diff import db_hash, diff_states

    # Lists are matched by CONTENT at the leaf grain (protocol amendment 2026-10-22). The shared
    # default picks an id-like key per state, so a retail payment_history that gains a row on the
    # same card switches from keyed paths (seed: the id is unique) to index paths (final: it repeats)
    # and one new row counts as 9 changed leaves. Content paths are the same in every state. Set here,
    # for agreement only: fidelity keeps its own reported configuration.
    state_diff.SIMPLE_LISTS = True

    # Derived stores are pure projections of other stores, so scoring them double-counts a
    # divergence already scored on the parent — dropped here for the same reason fidelity drops them.
    drop = derived_stores_for(skill)
    strip = lambda st: {k: v for k, v in st.items() if k not in drop}
    sim_state, real_state = strip(sim_state), strip(real_state)
    s0 = strip(s0) if s0 else None
    real0 = strip(s0_real) if s0_real else s0

    d = diff_states(
        real_state, sim_state,
        pk_map_for(skill),
        volatile_fields_for(skill),
        real0=real0, sim0=s0,
    )
    # `mismatches` is diff_states' flat per-cell divergence list: {pk, field, cat, real, sim}.
    # Read it directly rather than recomposing from per-field aggregates — it already carries the
    # concrete values, which is what makes a gap diagnosable rather than just quantified.
    divergences = [
        {"store": store, **m}
        for store, v in d["per_store"].items()
        for m in (v.get("mismatches") or [])
    ]
    return {
        "identical": db_hash(real_state) == db_hash(sim_state),
        "entity_f1": d["overall"]["entity"]["f1"],
        "field_accuracy": d["overall"]["field_accuracy"],
        # The counts behind field_accuracy: fields this task changed on records present on both
        # sides, and how many of them ended with the same value. Kept so a report can say
        # "6 of 7 fields" instead of a bare ratio.
        "n_fields": d["overall"]["fields"],
        "n_fields_same": round(d["overall"]["field_accuracy"] * d["overall"]["fields"]),
        # Field- and leaf-grain recall / precision, as diff_states defines them: recall over the
        # fields (leaves) the REAL run changed, precision over those the SIM run changed, each
        # counting the ones that ended with the same value. Counts kept so a report can pool them.
        "state_prf": {
            grain: {
                "recall": o[f"{grain}_recall"], "precision": o[f"{grain}_precision"],
                "f1": o[f"{grain}_f1"],
                "real": o[real_k], "sim": o[sim_k],
                "correct_real": o[cr_k], "correct_sim": o[cs_k],
            }
            for grain, real_k, sim_k, cr_k, cs_k in (
                ("field", "real_cells", "sim_cells", "correct_cells_real", "correct_cells_sim"),
                ("leaf", "leaf_real", "leaf_sim", "leaf_correct", "leaf_correct"),
            )
            for o in (d["overall"],)
        },
        "per_store": {
            store: {
                "equal": not (v.get("missing") or v.get("spurious") or v.get("mismatches")),
                "missing": len(v.get("missing") or []),
                "spurious": len(v.get("spurious") or []),
                "mismatches": len(v.get("mismatches") or []),
                "field_accuracy": v.get("field_accuracy"),
            }
            for store, v in d["per_store"].items()
        },
        "n_divergences": len(divergences),
        # Capped in the saved report: a systematic gap repeats, and the first 50 show the pattern.
        # n_divergences above keeps the true count, so a cap can never read as "only 50 problems".
        "divergences": divergences[:50],
    }


# ── cell ─────────────────────────────────────────────────────────────────────


def _write_tools(domain: str) -> Optional[set[str]]:
    """Write-tool names for a domain, from tau2's own tool metadata. None if tau2 is unavailable,
    in which case write-set agreement is skipped rather than guessed."""
    try:
        from simulation_evaluation.tau2_kit.eval.fidelity import _write_tool_names

        return _write_tool_names(domain)
    except Exception:  # noqa: BLE001 — optional axis
        return None


def compare_cell(sim_cell: Path, real_cell: Path) -> dict[str, Any]:
    """Compare every task both cells share. Refuses on mismatched provenance."""
    sim_cfg, real_cfg = _load(sim_cell / "config.used.json"), _load(real_cell / "config.used.json")

    # A pairing is only a result if both sides ran the same thing. Comparing a sim run against a
    # real run of a different task set / model / seed produces a normal-looking number that means
    # nothing, so it is refused rather than warned about.
    for key in ("skill", "task_ids", "seed", "model"):
        if sim_cfg.get(key) != real_cfg.get(key):
            raise SystemExit(
                f"refusing to compare: {key} differs — sim has {sim_cfg.get(key)!r}, "
                f"real has {real_cfg.get(key)!r}. These runs are not a pair."
            )
    skill = sim_cfg["skill"]
    from outcome import resolve_domain  # sibling; never defaults — see its docstring

    domain = resolve_domain(sim_cfg)

    sim_tasks, real_tasks = _task_dirs(sim_cell), _task_dirs(real_cell)
    shared = sorted(set(sim_tasks) & set(real_tasks))
    only_sim, only_real = sorted(set(sim_tasks) - set(real_tasks)), sorted(set(real_tasks) - set(sim_tasks))
    if not shared:
        raise SystemExit(f"no tasks in common (sim: {len(sim_tasks)}, real: {len(real_tasks)})")

    s0 = _load(sim_cell / "S0.json") if (sim_cell / "S0.json").exists() else None
    s0_real = _load(real_cell / "S0.json") if (real_cell / "S0.json").exists() else None
    # If the two sides did not start from one world, every state number below measures the
    # difference in starting points. Reported rather than fatal, because the call axis is still
    # valid and worth seeing.
    s0_equal = (s0 == s0_real) if (s0 and s0_real) else None

    wt = _write_tools(domain)
    rows = []
    for key in shared:
        sd, rd = sim_tasks[key], real_tasks[key]
        row: dict[str, Any] = {"task": key}
        try:
            row["calls"] = compare_calls(_load(sd / "calls.json"), _load(rd / "calls.json"), wt)
        except FileNotFoundError as e:
            row["calls"] = {"error": f"missing {Path(e.filename).name}"}
        # A task whose state capture was rejected has no state.json (only state.INVALID.json) —
        # recorded as uncomparable, never scored as a zero.
        # Telecom: this task's own S0 on each side (see the module docstring); else the run's.
        task_s0 = (_load(sd / "S0.json"), _load(rd / "S0.json")) \
            if (sd / "S0.json").exists() and (rd / "S0.json").exists() else None
        if task_s0 is not None:
            row["s0_equal"] = task_s0[0] == task_s0[1]
        if task_s0 is None and domain.startswith("telecom"):
            # No run-level S0 to fall back on: scoring unscoped would count a world never seeded.
            row["state"] = {"error": "no per-task S0.json on one side (seed failed)"}
        elif (sd / "state.json").exists() and (rd / "state.json").exists():
            try:
                row["state"] = (compare_state(_load(sd / "state.json"), _load(rd / "state.json"),
                                              task_s0[0], skill, s0_real=task_s0[1])
                                if task_s0 is not None else
                                compare_state(_load(sd / "state.json"), _load(rd / "state.json"), s0, skill))
            except Exception as exc:  # noqa: BLE001 — one bad task must not kill the report
                row["state"] = {"error": f"{type(exc).__name__}: {exc}"}
        else:
            row["state"] = {"error": "no state.json on one side (capture failed or was rejected)"}
        # Cost, both sides, from the per-task cost.json each run wrote (eval/cost_meter.py). This
        # is the pairing that makes the numbers mean something: the SAME task and the SAME agent,
        # once against the simulator and once against the real env. `sim_vs_real_cost` is what the
        # simulator costs relative to the thing it stands in for.
        row["cost"] = _compare_cost(sd, rd)
        rows.append(row)

    per_task_s0 = [r["s0_equal"] for r in rows if "s0_equal" in r]
    if per_task_s0:
        s0_equal = all(per_task_s0)
    scored = [r for r in rows if "error" not in r["state"]]
    n = len(scored) or 1
    # A ROW is a (task, trial) pair, so len(rows) is the number of RUNS, not of tasks. Reporting the
    # row count as "tasks" inflated a 10-task x 3-trial cell to "30 task(s)" — the trials are repeat
    # measurements of the same task, and calling them tasks misrepresents the sample size the rates
    # are over. Both are reported: n_tasks is what the sample is, n_runs is what the rates divide by.
    n_tasks = len({r["task"].rsplit("-trial", 1)[0] for r in rows})
    summary = {
        "skill": skill,
        "domain": domain,
        "condition": sim_cfg.get("condition"),
        # The agent MODEL identifies the experiment as much as the condition does: a different agent
        # makes different calls, so two models of one condition are not repeats. The report groups on
        # this, and without it a second model would silently replace the first.
        "model": sim_cfg.get("model"),
        "n_tasks": n_tasks,
        "n_runs": len(rows),
        "num_trials": sim_cfg.get("num_trials", 1),
        "n_state_scored": len(scored),
        "s0_equal": s0_equal,
        **({"s0_scope": "per_task", "n_s0_differs": per_task_s0.count(False)} if per_task_s0 else {}),
        "seed_check": sim_cfg.get("seed_check"),
        "calls_exact_rate": sum(1 for r in rows if r["calls"].get("exact")) / (len(rows) or 1),
        "state_identical_rate": sum(1 for r in scored if r["state"]["identical"]) / n,
        "mean_field_accuracy": sum(r["state"]["field_accuracy"] for r in scored) / n if scored else None,
        "mean_entity_f1": sum(r["state"]["entity_f1"] for r in scored) / n if scored else None,
    }
    if wt is not None:
        summary["write_set_match_rate"] = (
            sum(1 for r in rows if r["calls"].get("write_set_match")) / (len(rows) or 1))
    # Cost of the cell, both sides. Only added when something was measured, so a cell compared
    # before cost accounting keeps its exact summary shape.
    costed = [r["cost"] for r in rows if r.get("cost")]
    if costed:
        from simulation_evaluation.tau2_kit.eval.cost_meter import summarize_cost

        sim_roll = summarize_cost([c.get("sim") or {} for c in costed])
        real_roll = summarize_cost([c.get("real") or {} for c in costed])
        ratios = [c["sim_vs_real_cost"] for c in costed
                  if isinstance(c.get("sim_vs_real_cost"), (int, float))]
        summary["cost"] = {
            "sim": sim_roll,
            "real": real_roll,
            "n_costed_runs": len(costed),
            # Mean of the per-task ratios, not a ratio of the totals: one long task would
            # otherwise decide the headline for the whole cell.
            "mean_sim_vs_real_cost": round(sum(ratios) / len(ratios), 2) if ratios else None,
            "n_ratio_known": len(ratios),
        }
    if only_sim or only_real:
        # Named, not silently dropped: an unpaired task looks like a smaller n otherwise.
        summary["unpaired"] = {"only_sim": only_sim, "only_real": only_real}
    return {"summary": summary, "tasks": rows,
            "sim_cell": str(sim_cell), "real_cell": str(real_cell)}


def _print_report(out: dict[str, Any]) -> None:
    s = out["summary"]
    trials = s.get("num_trials") or 1
    shape = (f"{s['n_tasks']} task(s)" if trials == 1
             else f"{s['n_tasks']} task(s) x {trials} trial(s) = {s.get('n_runs')} run(s)")
    print(f"\n=== agreement: {s['skill']} / {s['condition']} — {shape} ===")
    if s["s0_equal"] is False:
        print("  ⚠️  S0 DIFFERS between sides — state numbers below measure the starting-point gap,"
              " not the simulator")
    print(f"  seed check: {s.get('seed_check')}")
    print()
    print(f"  {'task':<16} {'calls':<22} {'writes':<8} {'state':<10} {'field acc':>9}")
    for r in out["tasks"]:
        c, st = r["calls"], r["state"]
        if "error" in c:
            calls = c["error"]
        elif c["exact"]:
            calls = f"exact ({c['n_sim']})"
        else:
            calls = f"{c['prefix_match']}/{max(c['n_sim'], c['n_real'])} then diverge"
        writes = "-" if "write_set_match" not in c else ("same" if c["write_set_match"] else "DIFF")
        if "error" in st:
            print(f"  {r['task']:<16} {calls:<22} {writes:<8} {st['error'][:30]}")
            continue
        verdict = "identical" if st["identical"] else "DIVERGED"
        print(f"  {r['task']:<16} {calls:<22} {writes:<8} {verdict:<10} {st['field_accuracy']:>9.3f}")

    print()
    print(f"  calls exact:      {s['calls_exact_rate']:.1%}")
    if "write_set_match_rate" in s:
        print(f"  write set match:  {s['write_set_match_rate']:.1%}")
    print(f"  state identical:  {s['state_identical_rate']:.1%}  ({s['n_state_scored']} scored)")
    if s["mean_field_accuracy"] is not None:
        print(f"  mean field acc:   {s['mean_field_accuracy']:.3f}   entity f1: {s['mean_entity_f1']:.3f}")
    if s.get("unpaired"):
        print(f"  ⚠️  unpaired tasks: {s['unpaired']}")

    # What the two sides cost. The ratio is the headline the whole experiment implies: on the same
    # tasks with the same agent, what does simulating cost relative to the real thing.
    cost = s.get("cost") or {}
    if cost:
        def tot(side: str, field: str, stat: str = "total"):
            return ((cost.get(side) or {}).get(field) or {}).get(stat)

        # Every dollar on each side, via the one summing rule — simulator + agent + user simulator.
        # Hand-picking components here is what made the printed total disagree with the ratio below.
        from simulation_evaluation.tau2_kit.eval.cost_meter import rollup_usd

        sim_usd, real_usd = rollup_usd(cost.get("sim")), rollup_usd(cost.get("real"))
        print(f"\n  cost ({cost['n_costed_runs']} run(s) measured)")
        print(f"    sim side:   {tot('sim', 'task_s') or 0:.0f}s"
              + (f" · simulator {tot('sim', 'sim_total_tokens'):,} tok" if tot("sim", "sim_total_tokens") else "")
              + (f" · agent {tot('sim', 'agent_total_tokens'):,} tok" if tot("sim", "agent_total_tokens") else "")
              + (f" · user {tot('sim', 'user_total_tokens'):,} tok" if tot("sim", "user_total_tokens") else "")
              + (f" · ${sim_usd:.4f}" if sim_usd is not None else ""))
        print(f"    real side:  {tot('real', 'task_s') or 0:.0f}s"
              + (f" · agent {tot('real', 'agent_total_tokens'):,} tok" if tot("real", "agent_total_tokens") else "")
              + (f" · user {tot('real', 'user_total_tokens'):,} tok" if tot("real", "user_total_tokens") else "")
              + (f" · ${real_usd:.4f}" if real_usd is not None else "")
              + "  (no simulator — the baseline)")
        if cost.get("mean_sim_vs_real_cost") is not None:
            print(f"    sim costs {cost['mean_sim_vs_real_cost']}x real per task "
                  f"(mean over {cost['n_ratio_known']} priced pair(s))")
        elif cost.get("n_ratio_known") == 0:
            print("    ratio unavailable — a side is unpriced (unknown model); tokens above still stand")

    # The divergences themselves — the point of the whole exercise.
    div = [(r["task"], d) for r in out["tasks"] for d in (r["state"].get("divergences") or [])]
    total = sum(r["state"].get("n_divergences", 0) for r in out["tasks"] if "error" not in r["state"])
    if div:
        print(f"\n  state divergences ({total}):")
        for task, d in div[:20]:
            print(f"    {task}  {d['store']}/{d.get('pk')}  {d['field']} [{d.get('cat')}]: "
                  f"real={json.dumps(d.get('real'), default=str)[:50]}  "
                  f"sim={json.dumps(d.get('sim'), default=str)[:50]}")
        if total > len(div):
            print(f"    … {total - len(div)} more not listed (per-task cap; see compare.json)")

        # Which FIELDS drive the gap. On one task this is noise; across 10+ it separates a
        # systematic contract failure from a one-off, which is the question a per-task table
        # cannot answer.
        by_field: dict[str, int] = {}
        for _, d in div:
            by_field[f"{d['store']}.{d['field']}"] = by_field.get(f"{d['store']}.{d['field']}", 0) + 1
        if len(by_field) > 1 or len(div) > 1:
            print("\n  divergences by field:")
            for name, count in sorted(by_field.items(), key=lambda kv: -kv[1]):
                print(f"    {count:>4}x  {name}")


def _newest(skill: str, condition: str) -> Path:
    # Same resolver the writer uses (agreement_capture), so a generation-stamped tree is found.
    from simulation_evaluation.tau2_kit.eval.state_transform import artifact_subpath

    root = REPO / "artifacts" / "taubench" / artifact_subpath(skill) / "evals" / "agreement" / condition
    cells = sorted((d for d in root.iterdir() if d.is_dir()), reverse=True) if root.is_dir() else []
    if not cells:
        raise SystemExit(f"no cells under {root}")
    return cells[0]


def _self_check() -> None:
    """Pure checks on the call axis — the logic that is not just delegation to diff_states."""
    # Leaf grain on a list that GAINS a row whose id-like value repeats (retail task 3: a price
    # difference charged as a second payment on the same card). Under keyed-with-fallback matching
    # the seed's one row is keyed by payment_method_id and the final two rows by index, so the one
    # new row counted as 9 changed leaves. Content matching keeps the old row's path: 1 + 3 = 4.
    pay = {"amount": 2772.44, "payment_method_id": "cc_1", "transaction_type": "payment"}
    order = lambda status, rows: {"orders": [{"order_id": "#W1", "status": status,
                                              "payment_history": rows}]}
    s0 = order("pending", [pay])
    real = order("pending (item modified)", [pay, {**pay, "amount": 0.05}])
    sim = order("pending (item modified)", [pay])
    leaf = compare_state(sim, real, s0, "tau2-retail")["state_prf"]["leaf"]
    assert (leaf["real"], leaf["sim"], leaf["correct_real"]) == (4, 1, 1), leaf
    assert leaf["recall"] == 0.25 and leaf["precision"] == 1.0, leaf

    mk = lambda *pairs: [{"tool": t, "arguments": a} for t, a in pairs]
    a = mk(("read", {"i": 1}), ("write", {"x": 2}))

    assert compare_calls(a, a)["exact"]
    assert compare_calls(a, a)["first_divergence"] is None

    # Argument key order is not meaningful.
    assert compare_calls([{"tool": "t", "arguments": {"a": 1, "b": 2}}],
                         [{"tool": "t", "arguments": {"b": 2, "a": 1}}])["exact"]

    # Reordered READS with the same writes: not exact, but the write set matches — the whole
    # reason write_set is reported separately.
    r1 = mk(("readA", {}), ("readB", {}), ("write", {"x": 1}))
    r2 = mk(("readB", {}), ("readA", {}), ("write", {"x": 1}))
    c = compare_calls(r1, r2, {"write"})
    assert not c["exact"] and c["write_set_match"], c

    # A missing write is a real divergence.
    c = compare_calls(mk(("readA", {})), mk(("readA", {}), ("write", {"x": 1})), {"write"})
    assert not c["write_set_match"] and c["writes_missing_in_sim"] == ["write"], c

    # A duplicated write must not compare equal to a single one (multiset, not set).
    c = compare_calls(mk(("write", {"x": 1}), ("write", {"x": 1})), mk(("write", {"x": 1})), {"write"})
    assert not c["write_set_match"], c

    # Prefix localizes the divergence.
    c = compare_calls(mk(("a", {}), ("b", {}), ("c", {})), mk(("a", {}), ("X", {}), ("c", {})))
    assert c["prefix_match"] == 1 and c["first_divergence"] == 1, c

    # A truncated sim run (agent gave up early) — prefix matches, lengths differ.
    c = compare_calls(mk(("a", {})), mk(("a", {}), ("b", {})))
    assert c["prefix_match"] == 1 and not c["exact"] and c["first_divergence"] == 1, c

    # ── cost pairing ──────────────────────────────────────────────────────────────────────
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        sim_d, real_d = Path(tmp) / "sim", Path(tmp) / "real"
        sim_d.mkdir()
        real_d.mkdir()

        # Neither side measured: the comparison must be untouched, not full of nulls.
        assert _compare_cost(sim_d, real_d) == {}

        (sim_d / "cost.json").write_text(json.dumps(
            {"task_s": 40.0, "sim_cost_usd": 0.08, "agent_cost_usd": 0.02,
             "sim_total_tokens": 90000, "agent_total_tokens": 4000}))
        (real_d / "cost.json").write_text(json.dumps(
            {"task_s": 10.0, "agent_cost_usd": 0.02, "agent_total_tokens": 4000}))
        c = _compare_cost(sim_d, real_d)
        # Sim pays for the agent AND the simulator ($0.10) against real's agent-only ($0.02).
        assert c["sim_usd"] == 0.10 and c["real_usd"] == 0.02, c
        assert c["sim_vs_real_cost"] == 5.0, c
        assert c["sim_vs_real_seconds"] == 4.0, c

        # An unpriced side yields no ratio, rather than a confident wrong one.
        (sim_d / "cost.json").write_text(json.dumps({"task_s": 40.0, "sim_total_tokens": 90000}))
        c = _compare_cost(sim_d, real_d)
        assert c["sim_usd"] is None and c["sim_vs_real_cost"] is None, c
        assert c["sim_vs_real_seconds"] == 4.0, c        # time is still comparable

        # A malformed cost.json is an unmeasured task, not a crash.
        (sim_d / "cost.json").write_text("{not json")
        assert _compare_cost(sim_d, real_d)["sim"] == {}

    print("self-check OK: exact / arg-order / write-set reorder / missing / duplicate / prefix"
          " / cost pairing")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sim_cell", nargs="?", help="sim cell dir (evals/agreement/<condition>/<stamp>)")
    ap.add_argument("real_cell", nargs="?", help="real cell dir; default: the run named in the sim "
                                                 "cell's stamp under agreement/real/")
    ap.add_argument("--skill", help="with --condition: use the newest cell of each")
    ap.add_argument("--condition", default="full")
    ap.add_argument("--self-check", action="store_true")
    args = ap.parse_args()

    if args.self_check:
        _self_check()
        return 0

    if args.sim_cell:
        sim_cell = Path(args.sim_cell)
    elif args.skill:
        sim_cell = _newest(args.skill, args.condition)
    else:
        ap.error("give a sim cell dir, or --skill <skill> [--condition <cond>]")

    if args.real_cell:
        real_cell = Path(args.real_cell)
    else:
        # Both sides of a cell share a timestamp (run_agreement stamps them together), so the real
        # side is found by name rather than by "newest", which could pick an unrelated run.
        real_cell = sim_cell.parent.parent / "real" / sim_cell.name
        if not real_cell.is_dir():
            # A cell run with --real-run REUSED an older real side, so the timestamps do not match.
            # Recover it from the sim cell's own config: match on the provenance the comparison
            # requires anyway (skill / task ids / seed / model). Picked by exact match rather than
            # by "newest", so a reused real side is found and an unrelated one never is.
            want = _load(sim_cell / "config.used.json")
            keys = ("skill", "task_ids", "seed", "model")
            cands = [
                d for d in sorted((sim_cell.parent.parent / "real").glob("*"), reverse=True)
                if (d / "config.used.json").exists()
                and all(_load(d / "config.used.json").get(k) == want.get(k) for k in keys)
            ]
            if not cands:
                raise SystemExit(
                    f"no real side at {real_cell}, and no other real cell matches this one's "
                    f"skill/task_ids/seed/model — pass the real cell explicitly")
            real_cell = cands[0]
            print(f"  (real side reused: {real_cell.name})")

    out = compare_cell(sim_cell, real_cell)
    (sim_cell / "compare.json").write_text(json.dumps(out, indent=2, default=str))
    _print_report(out)
    print(f"\n  written: {sim_cell / 'compare.json'}")

    # The browsable view, alongside the JSON — same pairing fidelity has (results.json +
    # results.html). Rendered here so it can never be stale relative to the JSON beside it.
    try:
        from report_html import render

        (sim_cell / "compare.html").write_text(render(out))
        print(f"           {sim_cell / 'compare.html'}")
    except Exception as exc:  # noqa: BLE001 — the JSON is the source of truth; HTML is convenience
        print(f"  ⚠️  could not write compare.html ({type(exc).__name__}: {exc}) — "
              f"compare.json is unaffected")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
