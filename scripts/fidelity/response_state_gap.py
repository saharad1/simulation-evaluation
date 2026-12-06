#!/usr/bin/env python3
"""Does the twin SAY the right thing while WRITING the wrong thing?

    python3 scripts/fidelity/response_state_gap.py <run_dir> [--latex] [--json]
    python3 scripts/fidelity/response_state_gap.py --self-check

The airline run grades .888 leaf recall on tool responses and .542 on final state. Both numbers
are already in the paper, in adjacent tables, unexplained. Two readings, with opposite
consequences for whether the twin is usable:

    benign      the twin reports and writes equally well; responses just ask an easier question
    dangerous   the twin returns plausible values while corrupting the store behind them

The second is the failure a rehearsal harness cannot survive: an agent that reads a correct
confirmation has no signal that the world it will act on next is wrong. So the question is not
which rate is higher — it is whether the two DISAGREE per task, and in which direction.

WHY THE TWO RATES ARE NOT COMPARABLE AS NUMBERS
State cells come only from entities a WRITE touched. Response cells come from every call, and
gold plans are read-heavy (airline: 103 calls over 26 tasks, most of them reads). So the
denominators are different populations and the gap between .888 and .542 is partly just that
reads are easier than writes. Subtracting them would be meaningless. What IS meaningful:

  1. the 2x2 verdict pairing — how many tasks are response-faithful AND state-diverged;
  2. the same pairing restricted to WRITE calls, where the response is an echo of the write and
     the two grades finally describe the same event;
  3. whether response fidelity PREDICTS state fidelity, which is what decides if a cheap
     response check could stand in for the expensive state diff. If it does not, response
     fidelity is not a proxy, and a framework reporting only it is reporting nothing about
     state.

The read/write split is the load-bearing part. Write tools come from tau2's own ``tool_type``
metadata via ``_write_tool_names``, never a hardcoded list.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))


def _pool(scores: list[Optional[dict]], num: str, *dens: str) -> dict[str, Any]:
    """Pool cell counts across scores, then take the rate — never average the rates.

    An empty denominator returns None, not 1.0: no cells means NO EVIDENCE, and a vacuous 1.0
    here would read as perfect fidelity on a population that was never measured. (The one place
    an empty denominator legitimately means 1.0 is the achievable ceiling; see seed_ceiling.py.)
    """
    out: dict[str, Any] = {}
    kept = [s for s in scores if s]
    n = sum(s.get(num) or 0 for s in kept)
    out["correct"] = n
    for d in dens:
        tot = sum(s.get(d) or 0 for s in kept)
        out[d] = tot
        out[f"rate_{d}"] = (n / tot) if tot else None
    out["n"] = len(kept)
    return out


def pair_tasks(rows: list[dict], write_tools: set[str]) -> list[dict[str, Any]]:
    """One record per task that has BOTH a state diff and a response diff.

    A task missing either side is dropped rather than scored as faithful on the missing one: an
    absent measurement is not a passing measurement. Tasks with a transport ``response_error``
    are excluded exactly as the live aggregates exclude them — they did not truly run.
    """
    out = []
    for r in rows:
        if r.get("response_error") or not r.get("diff") or not r.get("responses"):
            continue
        d, resp = r["diff"], r["responses"]
        # Split the task's calls into the ones that could move state and the ones that could not.
        rw: dict[str, list[dict]] = {"write": [], "read": []}
        for c in resp["calls"]:
            rw["write" if c.get("tool") in write_tools else "read"].append(c)
        out.append({
            "task_id": str(r.get("task_id")),
            "state_verdict": d["verdict"],
            "resp_verdict": resp["verdict"],
            "state_leaf_recall": d.get("leaf_recall"),
            "resp_leaf_recall": (resp.get("leaf") or {}).get("recall"),
            "n_calls": resp["n_calls"],
            "n_write_calls": len(rw["write"]),
            "n_empty": resp.get("empty") or 0,
            # Per-task verdicts restricted to each call class. "faithful" only if every call of
            # that class was faithful; None if the task made no call of that class at all, which
            # is different from making them and passing.
            "write_resp_verdict": _class_verdict(rw["write"]),
            "read_resp_verdict": _class_verdict(rw["read"]),
            "write_resp_leaf": _pool([c.get("leaf") for c in rw["write"]],
                                     "correct", "real_leaves", "sim_leaves"),
            "read_resp_leaf": _pool([c.get("leaf") for c in rw["read"]],
                                    "correct", "real_leaves", "sim_leaves"),
            "state_leaf": {"correct": d.get("leaf_correct"),
                           "real_leaves": d.get("leaf_touched_real"),
                           "sim_leaves": d.get("leaf_touched_sim")},
        })
    return out


def _class_verdict(calls: list[dict]) -> Optional[str]:
    if not calls:
        return None
    return "diverged" if any(c["verdict"] == "diverged" for c in calls) else "faithful"


def contingency(tasks: list[dict], resp_key: str) -> dict[str, Any]:
    """The 2x2 of response verdict against state verdict, plus the cell that matters.

    ``silent`` — response faithful, state diverged — is the dangerous cell: the agent observed
    a correct return over a store that had already been corrupted. ``loud`` is its mirror (the
    response was visibly wrong but state survived), which is the benign case: rehearsal would
    have caught it.
    """
    cells: Counter[str] = Counter()
    for t in tasks:
        rv = t[resp_key]
        if rv is None:
            continue
        cells[f"{rv}/{t['state_verdict']}"] += 1
    n = sum(cells.values())
    silent = cells["faithful/diverged"]
    loud = cells["diverged/faithful"]
    return {
        "n": n,
        "cells": dict(cells.most_common()),
        "silent": silent,
        "loud": loud,
        "silent_share": (silent / n) if n else None,
        # Do the verdicts agree at all? Agreement here is the ONLY thing that would justify
        # using a cheap response check as a stand-in for the state diff.
        "agreement": ((cells["faithful/faithful"] + cells["diverged/diverged"]) / n) if n else None,
    }


def analyze(run_dir: Path) -> dict[str, Any]:
    from simulation_evaluation.tau2_kit.eval.fidelity import _write_tool_names

    results = json.loads((run_dir / "results.json").read_text())
    cfg = results.get("config") or json.loads((run_dir / "config.used.json").read_text())
    skill = cfg.get("skill") or f"tau2-{cfg.get('domain')}"
    domain = cfg.get("domain") or skill.removeprefix("tau2-")
    tasks = pair_tasks(results.get("rows") or [], _write_tool_names(domain))

    return {
        "run_dir": str(run_dir),
        "skill": skill,
        "condition": run_dir.parent.name,
        "n_paired_tasks": len(tasks),
        # All calls, then split. The write row is the honest comparison: there, the response is
        # the write's own echo, so response and state grades describe the same event.
        "by_all_calls": contingency(tasks, "resp_verdict"),
        "by_write_calls": contingency(tasks, "write_resp_verdict"),
        "by_read_calls": contingency(tasks, "read_resp_verdict"),
        "pooled": {
            "state_leaf": _pool([t["state_leaf"] for t in tasks],
                                "correct", "real_leaves", "sim_leaves"),
            "resp_leaf_write": _pool([t["write_resp_leaf"] for t in tasks],
                                     "correct", "real_leaves", "sim_leaves"),
            "resp_leaf_read": _pool([t["read_resp_leaf"] for t in tasks],
                                    "correct", "real_leaves", "sim_leaves"),
        },
        "n_calls": sum(t["n_calls"] for t in tasks),
        "n_write_calls": sum(t["n_write_calls"] for t in tasks),
        "n_empty": sum(t["n_empty"] for t in tasks),
        "tasks": tasks,
    }


def _fmt(v: Optional[float]) -> str:
    return "  n/a" if v is None else f"{v:.3f}"


def print_report(res: dict[str, Any]) -> None:
    print(f"\n=== Response vs state — {res['skill']} [{res['condition']}] "
          f"({res['n_paired_tasks']} tasks scored on both) ===")
    print(f"  {res['n_calls']} calls, of which {res['n_write_calls']} could move state; "
          f"{res['n_empty']} returned empty")

    print("\n  pooled leaf recall, by the population each rate is actually measured over:")
    p = res["pooled"]
    for label, key in (("responses to reads", "resp_leaf_read"),
                       ("responses to writes", "resp_leaf_write"),
                       ("final state", "state_leaf")):
        s = p[key]
        print(f"    {label:<22}{_fmt(s['rate_real_leaves']):>8}   "
              f"({s['correct']}/{s['real_leaves']} leaves)")
    print("  These are different populations, not a progression: subtracting them is meaningless.\n"
          "  The read row is why the headline response rate looks high — most calls are reads.")

    for label, key in (("all calls", "by_all_calls"),
                       ("WRITE calls only", "by_write_calls"),
                       ("read calls only", "by_read_calls")):
        c = res[key]
        if not c["n"]:
            continue
        print(f"\n  response verdict x state verdict — {label} (n={c['n']}):")
        for cell, n in c["cells"].items():
            rv, sv = cell.split("/")
            print(f"    response {rv:<9} + state {sv:<9}{n:>4}")
        print(f"    agreement {_fmt(c['agreement'])}   "
              f"silent (said right, wrote wrong) {c['silent']}"
              f" = {_fmt(c['silent_share'])}   loud {c['loud']}")

    w = res["by_write_calls"]
    if w["n"]:
        print("\n  Read the WRITE row: there the response is the write's own echo, so both grades\n"
              "  describe one event. A large `silent` count there means the twin confirms writes\n"
              "  it performed wrong — the one failure a rehearsal harness cannot detect from\n"
              "  observations alone, and the reason response fidelity cannot substitute for the\n"
              "  state diff.")


def latex(res: dict[str, Any]) -> str:
    rows = []
    for label, key in (("Reads", "by_read_calls"), ("Writes", "by_write_calls"),
                       ("All calls", "by_all_calls")):
        c = res[key]
        if not c["n"]:
            continue
        rows.append(f"{label} & {c['n']} & {c['silent']} & {c['loud']} & "
                    f"{c['agreement']:.3f} \\\\")
    p = res["pooled"]
    pooled = []
    for label, key in (("reads", "resp_leaf_read"), ("writes", "resp_leaf_write"),
                       ("state", "state_leaf")):
        s = p[key]
        if s["rate_real_leaves"] is not None:
            pooled.append(f"{label} {s['rate_real_leaves']:.3f}")
    return "\n".join([
        r"\begin{table}[t]", r"\centering\small",
        r"\begin{tabular}{lrrrr}", r"\toprule",
        r"Call class & Tasks & Silent & Loud & Agree \\", r"\midrule", *rows,
        r"\bottomrule", r"\end{tabular}",
        r"\caption{Response fidelity against state fidelity, per task. \emph{Silent} counts tasks "
        r"whose tool responses were faithful while the final state diverged --- the twin reported "
        r"correctly over a store it had corrupted, which no observation-only check can catch. "
        r"\emph{Loud} is the mirror (visibly wrong response, intact state) and is benign. "
        r"\emph{Agree} is the share of tasks where the two verdicts coincide, and bounds how well "
        r"a cheap response check could stand in for the state diff. The rates are not comparable "
        r"in magnitude --- state leaves come only from written entities while response leaves come "
        r"from every call, and gold plans are read-heavy (pooled leaf recall: "
        + ", ".join(pooled) + r") --- so we report the per-task verdict pairing rather than a "
        r"difference of rates. The write row is the controlled comparison: there a response is the "
        r"echo of the write beside it, so both grades describe the same event.}",
        r"\label{tab:respstate}", r"\end{table}",
    ])


def self_check() -> None:
    """Pure-logic checks on the pairing, the class split, and the pooling. No run dir needed."""
    WRITES = {"book", "cancel"}
    rows = [
        # said right everywhere, wrote wrong -> the silent cell, and it is a WRITE echo
        {"task_id": 1, "diff": {"verdict": "diverged", "leaf_recall": 0.5, "leaf_correct": 1,
                                "leaf_touched_real": 2, "leaf_touched_sim": 2},
         "responses": {"verdict": "faithful", "n_calls": 2, "empty": 0, "leaf": {"recall": 1.0},
                       "calls": [
                           {"tool": "get", "verdict": "faithful",
                            "leaf": {"correct": 3, "real_leaves": 3, "sim_leaves": 3}},
                           {"tool": "book", "verdict": "faithful",
                            "leaf": {"correct": 4, "real_leaves": 4, "sim_leaves": 4}}]}},
        # visibly wrong read, intact state -> loud, and the WRITE class is clean
        {"task_id": 2, "diff": {"verdict": "faithful", "leaf_recall": 1.0, "leaf_correct": 2,
                                "leaf_touched_real": 2, "leaf_touched_sim": 2},
         "responses": {"verdict": "diverged", "n_calls": 2, "empty": 1, "leaf": {"recall": 0.5},
                       "calls": [
                           {"tool": "get", "verdict": "diverged",
                            "leaf": {"correct": 0, "real_leaves": 2, "sim_leaves": 0}},
                           {"tool": "book", "verdict": "faithful",
                            "leaf": {"correct": 1, "real_leaves": 1, "sim_leaves": 1}}]}},
        # excluded: transport error means the task did not run
        {"task_id": 3, "response_error": "sim: Connection error.",
         "diff": {"verdict": "diverged"}, "responses": {"verdict": "diverged", "calls": []}},
        # excluded: one side unmeasured -> must not be scored as faithful on it
        {"task_id": 4, "diff": {"verdict": "faithful"}, "responses": None},
    ]
    tasks = pair_tasks(rows, WRITES)
    assert [t["task_id"] for t in tasks] == ["1", "2"], tasks
    assert tasks[0]["n_write_calls"] == 1 and tasks[0]["write_resp_verdict"] == "faithful"
    assert tasks[1]["read_resp_verdict"] == "diverged"
    assert tasks[1]["write_resp_verdict"] == "faithful"

    # A task with no call of a class gets None there, NOT "faithful".
    assert _class_verdict([]) is None
    none_write = pair_tasks([dict(rows[0], responses=dict(
        rows[0]["responses"], calls=[rows[0]["responses"]["calls"][0]]))], WRITES)
    assert none_write[0]["write_resp_verdict"] is None

    all_c = contingency(tasks, "resp_verdict")
    assert all_c["n"] == 2 and all_c["silent"] == 1 and all_c["loud"] == 1
    assert all_c["agreement"] == 0.0                      # neither task's verdicts agree

    # Restricted to writes both tasks look faithful, but one had corrupt state: silent = 1 of 2.
    wr = contingency(tasks, "write_resp_verdict")
    assert wr["n"] == 2 and wr["silent"] == 1 and wr["silent_share"] == 0.5, wr
    # Tasks with no call of the class leave the denominator, they are not counted as agreeing.
    assert contingency([{"write_resp_verdict": None, "state_verdict": "diverged"}],
                       "write_resp_verdict")["n"] == 0

    # Pooling is over CELLS, and an empty denominator is None (no evidence), never 1.0.
    p = _pool([t["read_resp_leaf"] for t in tasks], "correct", "real_leaves", "sim_leaves")
    assert p["correct"] == 3 and p["real_leaves"] == 5 and p["rate_real_leaves"] == 0.6, p
    assert _pool([], "correct", "real_leaves")["rate_real_leaves"] is None
    assert _pool([{"correct": 0, "real_leaves": 0}], "correct", "real_leaves"
                 )["rate_real_leaves"] is None
    print("self-check OK")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dir", nargs="?", help="a fidelity run directory (holds results.json)")
    ap.add_argument("--latex", action="store_true", help="also emit the LaTeX table")
    ap.add_argument("--json", action="store_true", help="print the full JSON to stdout")
    ap.add_argument("--self-check", action="store_true", help="run logic checks and exit")
    args = ap.parse_args()

    if args.self_check:
        self_check()
        return 0
    if not args.run_dir:
        ap.error("run_dir is required (or use --self-check)")

    run_dir = Path(args.run_dir)
    if not (run_dir / "results.json").exists():
        print(f"! {run_dir} has no results.json — not a scored fidelity run", file=sys.stderr)
        return 1

    res = analyze(run_dir)
    if not res["n_paired_tasks"]:
        print("! no task was scored on both state and responses — nothing to pair", file=sys.stderr)
        return 1
    print_report(res)
    out = run_dir / "response_state_gap.json"
    out.write_text(json.dumps(res, indent=2, default=str))
    print(f"\nwrote {out}")
    if args.latex:
        print("\n" + latex(res))
    if args.json:
        print(json.dumps(res, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
