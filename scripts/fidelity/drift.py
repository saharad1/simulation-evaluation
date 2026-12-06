#!/usr/bin/env python3
"""WHERE does a twin first diverge? Score the write prefixes of a captured run until each
task's first divergence, and report the distribution of that ordinal.

    python3 scripts/fidelity/drift.py <run_dir> [--latex] [--json]
    python3 scripts/fidelity/drift.py --self-check

No replay, no harness, no LLM, no cost. A fidelity run already dumps every step's state
(``tasks/<id>/{real,sim}/step-NN.json``) and only ever diffs the last one; this re-scores the
prefixes that were captured and thrown away, calling the same ``_diff_final`` the live run
calls, so this script and the headline table can never disagree about what a divergence is.

WHY FIRST DIVERGENCE AND NOT A DEPTH CURVE
The obvious experiment is fidelity-versus-write-depth: does the m-th write degrade given m-1
prior writes? It is not answerable on this corpus. tau2 gold plans are shallow (airline: 13 of
26 write-bearing tasks have exactly ONE write; retail 60 of 104; telecom caps at 2), and, worse,
almost every task diverges immediately — 24 of 26 airline tasks at write 1. A depth-m rate is
therefore measured over states that were ALREADY wrong when they got there, so a decline with
depth is equally explained by an early error propagating as by accumulation. Separating the two
needs conditioning on "faithful at depth m-1", which leaves 2 airline tasks. We do not report a
depth-stratified rate, because we cannot attribute it.

What survives the same measurement is the ORDINAL: how far into a plan the twin stays faithful.
That needs no attribution — a task either held to write m or it did not — and it is the
quantity that decides whether the twin is usable for REHEARSAL. A twin that holds until the
last write can still expose a misordered plan; one that diverges on write 1 validates nothing
downstream of it. So this is reported as a survival curve over write ordinals, plus the tool
and failure mode at the breaking point, which is what says *how* it broke.

THE X-AXIS IS WRITE INDEX, NOT STEP INDEX
Most gold tasks are read-heavy (retail task 2: 11 reads, 1 write). On step index every task
reads as flat-perfect until its last step, and the aggregate measures the read/write ratio of
the corpus rather than the simulator. Only a write can move state. Reads are not ignored — a
read that invents state is a `fabricated` entity and is scored inside whichever prefix it falls
in — they just do not get an axis.

Scoring stops at each task's first divergence: nothing past it is used, and for a corpus that
mostly breaks on write 1 that is most of the work skipped. Write tools come from tau2's own
``tool_type`` metadata via ``_write_tool_names``, so a domain that adds one needs no edit here.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

# Failure modes carried from the diff, in the disjoint vocabulary the scorer defines. Reported
# at the breaking point only: a mode counted over every prefix would double-count one defect
# across the prefixes that inherit it.
MODES = ("dropped", "extra_write", "fabricated", "bad_field")


def write_indices(actions: list[dict], write_tools: set[str]) -> list[int]:
    """Indices into `actions` of the state-mutating calls, in order."""
    return [i for i, a in enumerate(actions) if a.get("tool") in write_tools]


def scan_task(
    skill: str, real_states: list, sim_states: list, actions: list[dict], write_tools: set[str]
) -> Optional[dict[str, Any]]:
    """Score write prefixes until the first divergence. Returns the task's outcome, or None if
    it had no scorable write.

    A prefix ending at action index j is the state list truncated to j+2 entries: step-00 is
    S0, so the state AFTER action j sits at index j+1. `_diff_final` writes artifacts into the
    directory it is handed, so it gets a throwaway one — the run's own final/ belongs to the
    live run and is never touched here.

    ``n_writes`` counts the writes that were SCORABLE, which is what the survival denominator
    needs: a task whose replay stopped early cannot be said to have survived the writes it
    never reached.
    """
    n = min(len(real_states), len(sim_states))
    scored = 0
    with tempfile.TemporaryDirectory() as tmp:
        for m, j in enumerate(write_indices(actions, write_tools), start=1):
            end = j + 2
            if end > n:  # replay stopped early (transport error) — no state to score
                break
            d = _diff_final(skill, Path(tmp), real_states[:end], sim_states[:end])
            scored = m
            if d["verdict"] != "faithful":
                return {"n_writes": scored, "first_divergence": m, "verdict": d["verdict"],
                        "tool": actions[j]["tool"], "action_index": j,
                        "modes": {k: d.get(k) or 0 for k in MODES}}
    if not scored:
        return None
    return {"n_writes": scored, "first_divergence": None, "verdict": "faithful",
            "tool": None, "action_index": None, "modes": {k: 0 for k in MODES}}


def survival(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Fraction of tasks still faithful after m writes, over the tasks that HAVE an m-th write.

    Conditioning the denominator on reaching depth m is the whole point: dividing by the full
    corpus would make the curve fall simply because shallow tasks ran out of writes, reporting
    plan length as infidelity. A task that survived all of its own writes is faithful at every
    depth it reached, and is counted in the numerator there.
    """
    if not tasks:
        return []
    out = []
    for m in range(1, max(t["n_writes"] for t in tasks) + 1):
        at_risk = [t for t in tasks if t["n_writes"] >= m]
        held = [t for t in at_risk if t["first_divergence"] is None or t["first_divergence"] > m]
        out.append({"write": m, "at_risk": len(at_risk), "held": len(held),
                    "rate": len(held) / len(at_risk) if at_risk else 0.0})
    return out


def analyze(run_dir: Path) -> dict[str, Any]:
    cfg = json.loads((run_dir / "config.used.json").read_text())
    skill = cfg.get("skill") or f"tau2-{cfg['domain']}"
    domain = cfg.get("domain") or skill.removeprefix("tau2-")
    write_tools = _write_tool_names(domain)

    tasks: list[dict[str, Any]] = []
    tasks_dir = run_dir / "tasks"
    task_ids = sorted((p.name for p in tasks_dir.iterdir() if p.is_dir()), key=lambda s: (len(s), s))
    for tid in task_ids:
        td = tasks_dir / tid
        real, sim = _load_states(td / "real"), _load_states(td / "sim")
        if not real or not sim:
            continue
        actions = json.loads((td / "actions.json").read_text())
        res = scan_task(skill, real, sim, actions, write_tools)
        if res is None:
            continue
        tasks.append({"task_id": tid, **res})
        fd = res["first_divergence"]
        print(f"  {tid:>4}  writes={res['n_writes']}  "
              f"first_div={fd if fd else '-':>4}  {res['tool'] or ''}", flush=True)

    firsts: Counter[str] = Counter(
        str(t["first_divergence"]) if t["first_divergence"] else "never" for t in tasks)
    # Tool and mode at the breaking point, over diverged tasks only.
    broke = [t for t in tasks if t["first_divergence"]]
    by_tool: Counter[str] = Counter(t["tool"] for t in broke)
    by_mode: Counter[str] = Counter()
    for t in broke:
        for k, v in t["modes"].items():
            by_mode[k] += v

    return {
        "run_dir": str(run_dir),
        "skill": skill,
        "condition": run_dir.parent.name,
        "n_tasks_scored": len(tasks),
        "n_diverged": len(broke),
        "first_divergence": dict(sorted(firsts.items(), key=lambda kv: (kv[0] == "never", kv[0]))),
        "survival": survival(tasks),
        "breaking_tool": dict(by_tool.most_common()),
        "breaking_mode": dict(by_mode.most_common()),
        "tasks": tasks,
    }


def print_report(res: dict[str, Any]) -> None:
    n = res["n_tasks_scored"] or 1
    print(f"\n=== First divergence — {res['skill']} [{res['condition']}] "
          f"({res['n_tasks_scored']} tasks with a scorable write) ===")
    for k, v in res["first_divergence"].items():
        label = "never diverged" if k == "never" else f"write {k}"
        print(f"  {label:<16}{v:>4}  ({100 * v / n:>5.1f}%)  {'#' * v}")

    print("\n  survival — tasks still faithful after the m-th write, over those that have one:")
    for row in res["survival"]:
        print(f"    after write {row['write']}:  {row['held']:>3}/{row['at_risk']:<3} "
              f"= {row['rate']:.3f}")
    print("  The denominator drops with m because plans are short; that is why it is "
          "conditioned on\n  reaching depth m rather than taken over the corpus.")

    if res["breaking_tool"]:
        print("\n  the call it broke on:")
        for tool, c in res["breaking_tool"].items():
            print(f"    {tool:<34}{c:>4}")
        print("  and the failure mode there (disjoint; counted at the breaking point only):")
        for mode, c in res["breaking_mode"].items():
            if c:
                print(f"    {mode:<34}{c:>4}")


def latex(res: dict[str, Any]) -> str:
    """The survival table. Populations are IN the table, not the caption: a reader must not have
    to hunt for the fact that a late row rests on two tasks."""
    lines = [
        r"\begin{table}[t]", r"\centering\small",
        r"\begin{tabular}{lrrr}", r"\toprule",
        r"After write & At risk & Faithful & Rate \\", r"\midrule",
    ]
    for row in res["survival"]:
        lines.append(f"{row['write']} & {row['at_risk']} & {row['held']} & {row['rate']:.3f} \\\\")
    never = res["first_divergence"].get("never", 0)
    lines += [
        r"\bottomrule", r"\end{tabular}",
        r"\caption{How far into a plan the twin stays faithful. \emph{At risk} counts tasks "
        r"whose gold plan reaches an $m$-th state-mutating call, so the denominator shrinks with "
        r"depth because plans are short rather than because tasks failed; conditioning on it is "
        r"what keeps plan length from reading as infidelity. \emph{Faithful} counts those with no "
        f"divergence through that write. {never} of {res['n_tasks_scored']} tasks never diverge at "
        r"any depth. We report the ordinal rather than a depth-stratified fidelity rate: with most "
        r"tasks diverging on the first write, a rate at depth $m$ is measured over states already "
        r"wrong on arrival, and a decline with depth cannot be attributed to accumulation rather "
        r"than to propagation of the initial error.}",
        r"\label{tab:firstdiv}", r"\end{table}",
    ]
    return "\n".join(lines)


def self_check() -> None:
    """Pure-logic checks: write selection, survival conditioning. No run directory needed."""
    acts = [{"tool": "read_a"}, {"tool": "write_x"}, {"tool": "read_b"}, {"tool": "write_y"}]
    assert write_indices(acts, {"write_x", "write_y"}) == [1, 3]
    assert write_indices(acts, set()) == []

    # Survival denominators are conditioned on reaching depth m, so a 1-write task that held
    # must NOT drag down the after-write-2 rate — it was never at risk there.
    t = [{"n_writes": 1, "first_divergence": None},
         {"n_writes": 3, "first_divergence": 2},
         {"n_writes": 3, "first_divergence": None}]
    s = survival(t)
    assert [r["at_risk"] for r in s] == [3, 2, 2], s
    # m=1: all three held (the one that breaks does so at 2). m=2: only the survivor holds.
    assert [r["held"] for r in s] == [3, 1, 1], s
    assert s[0]["rate"] == 1.0 and s[1]["rate"] == 0.5

    # A task diverging at its own last write is not counted as holding there.
    assert survival([{"n_writes": 1, "first_divergence": 1}])[0]["held"] == 0
    assert survival([]) == []
    print("self-check OK")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dir", nargs="?", help="a fidelity run directory (holds config.used.json)")
    ap.add_argument("--latex", action="store_true", help="also emit the LaTeX survival table")
    ap.add_argument("--json", action="store_true", help="print the full JSON to stdout")
    ap.add_argument("--self-check", action="store_true", help="run logic checks and exit")
    args = ap.parse_args()

    if args.self_check:
        self_check()
        return 0
    if not args.run_dir:
        ap.error("run_dir is required (or use --self-check)")

    run_dir = Path(args.run_dir)
    if not (run_dir / "config.used.json").exists():
        print(f"! {run_dir} has no config.used.json — not a fidelity run", file=sys.stderr)
        return 1

    print(f"\nWrite-prefix scan to first divergence (no replay) — {run_dir}\n")
    res = analyze(run_dir)
    if not res["n_tasks_scored"]:
        print("! no task had a scorable write — nothing to report", file=sys.stderr)
        return 1
    print_report(res)

    out = run_dir / "first_divergence.json"
    out.write_text(json.dumps(res, indent=2, default=str))
    print(f"\nwrote {out}")
    if args.latex:
        print("\n" + latex(res))
    if args.json:
        print(json.dumps(res, indent=2, default=str))
    return 0


if __name__ == "__main__":
    # Imported lazily so --self-check needs neither tau2 nor the eval package.
    if "--self-check" not in sys.argv:
        from simulation_evaluation.tau2_kit.eval.fidelity import (  # noqa: E402
            _diff_final, _load_states, _write_tool_names,
        )
    raise SystemExit(main())
