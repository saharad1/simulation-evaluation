#!/usr/bin/env python3
"""Cross-condition report for `agreement` cells — the counterpart to ``ablation_report.py``.

    scripts/agreement/report.py tau2-retail             # newest cell per condition
    scripts/agreement/report.py tau2-retail --all       # every cell
    scripts/agreement/report.py tau2-retail --tasks     # + the per-task table
    scripts/agreement/report.py --self-check

Reads each cell's ``compare.json`` (written by ``agreement_compare.py``) and tabulates conditions
against each other. No LLM, no harness, no runs — pure aggregation over saved artifacts.

WHY THIS IS A DIFFERENT REPORT FROM ``abl-report``, not a column added to it: fidelity replays a
fixed gold sequence, so its unit is "did the sim return the right field for call *i*". Agreement
lets the agent choose, so the same task can produce a different number of calls on each side and a
task's outcome is a *pair* of trajectories. Those two things do not share a denominator, and putting
them in one table would invite averaging a per-call rate with a per-task rate.

TWO AXES, REPORTED SIDE BY SIDE, NEVER MERGED. A closed loop can diverge on calls while reaching
the same world (reordered reads), or match on calls and diverge on state (the simulator computed a
field wrong). Collapsing them into one score destroys exactly the distinction that makes this
experiment worth running — observed live: task 2 of the 2026-09-01 retail cell had divergent calls
and an identical final state, while task 7 matched 7 of 8 calls and diverged on the write.

REFUSALS (a wrong number here is worse than a missing one):
  * cells whose two sides are not a pair are already refused by ``agreement_compare.py``;
  * a task set that differs between conditions makes the grid NOT comparable — reported loudly,
    because a rate over 10 tasks must not sit beside a rate over 104;
  * conditions with no store have no final state, so their state columns read ``n/a``, never 0.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

REPO = Path(__file__).resolve().parents[2]

# Same order and labels as ablation_report.py so the two reports read as one family. `real` is not a
# condition — it is the reference side every cell is compared against.
ORDER = ["full", "minimal_skill", "bare_skill", "null_skill", "no_schema", "no_skill", "spec_only"]
LABEL = {
    "full": ("Full method", "on", "on"),
    "minimal_skill": ("-- behaviour (shape kept)", "red", "on"),
    "bare_skill": ("-- behaviour + shape", "bare", "on"),
    "null_skill": ("-- all content (floor)", "null", "on"),
    "no_schema": ("-- schema", "nosch", "on"),
    "no_skill": ("No skill (raw api.json)", "off", "on"),
    "spec_only": ("Spec only (no store)", "off", "off"),
}
#: The trimming ladder (plan 21). A grid missing a middle rung is reported PARTIAL rather than read
#: as a two-point result — monotonicity across three rungs is the claim, and two points cannot make it.
LADDER = ("full", "minimal_skill", "bare_skill")


def _task_sort_key(name: str) -> tuple:
    """Sort key for a ``<task_id>-trial<N>`` label, NUMERIC where the id is numeric.

    Plain string sort puts "11" before "2", which scattered the 52-task table so a reader could not
    scan down it or find a task by number. Retail/airline ids are numeric; telecom ids are strings
    like ``[mobile_data_issue]...`` — so numeric ids sort as numbers and everything else falls back to
    the string, with trial as the secondary key so a task's trials stay adjacent.
    """
    task, _, trial = name.partition("-trial")
    numeric = task.isdigit()
    return (0 if numeric else 1, int(task) if numeric else 0, "" if numeric else task,
            int(trial) if trial.isdigit() else 0)


def _fmt(x: Any, nd: int = 3) -> str:
    """Rate formatted, with None/nan as n/a — never 0.000, which reads as a measurement."""
    if x is None:
        return "n/a"
    try:
        f = float(x)
    except (TypeError, ValueError):
        return "n/a"
    return "n/a" if f != f else f"{f:.{nd}f}"


def _model(x: Any) -> str:
    """Short model label for the grid. The full litellm id lives in each cell's config.used.json."""
    leaf = str(x or "?").rstrip("/").split("/")[-1]
    return leaf[:18]


def _pct(x: Any) -> str:
    return "n/a" if x is None else f"{float(x) * 100:.0f}%"


def load_cells(skill: str, *, all_cells: bool = False) -> dict[tuple, list[dict[str, Any]]]:
    """``{(condition, model): [compare.json, ...]}`` newest first.

    Keyed by (condition, MODEL), not condition alone: a different agent model is a different
    experiment, not a repeat, so grouping by condition would make one model silently replace the
    other when only the newest cell per group is kept.

    Finds cells at any depth under a condition, so both the two-level default-model layout
    (``<condition>/<stamp>/``) and the three-level explicit-model layout
    (``<condition>/m-<model>/<stamp>/``) resolve. Cells without a compare.json are reported, so an
    uncompared cell never reads as a missing condition.
    """
    # Same resolver the writer uses (agreement_capture), so a generation-stamped tree is found.
    from simulation_evaluation.tau2_kit.eval.state_transform import artifact_subpath

    root = REPO / "artifacts" / "taubench" / artifact_subpath(skill) / "evals" / "agreement"
    if not root.is_dir():
        raise SystemExit(f"no agreement runs for {skill!r} (looked in {root})")

    found: dict[tuple, list[dict[str, Any]]] = {}
    uncompared: list[str] = []
    for cfg_path in sorted(root.rglob("config.used.json"), key=lambda q: q.parent.name, reverse=True):
        cell = cfg_path.parent
        # `real` is the reference side every cell is compared against, not a condition of its own.
        if "real" in cell.relative_to(root).parts[:1]:
            continue
        cmp_path = cell / "compare.json"
        if not cmp_path.exists():
            uncompared.append(str(cell.relative_to(root)))
            continue
        data = json.loads(cmp_path.read_text())
        s = data["summary"]
        key = (s.get("condition") or "unknown", s.get("model") or "?",
               int(s.get("num_trials") or 1))
        data["_cell"] = cell.name
        data["_path"] = str(cell.relative_to(root))
        if all_cells or key not in found:
            found.setdefault(key, []).append(data)
    if uncompared:
        print(f"NOTE: {len(uncompared)} cell(s) have no compare.json — run `just agree-cmp` on them:")
        for u in uncompared[:5]:
            print(f"        {u}")
        print()
    return found


def _rows(cells: dict[tuple, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """One row per (condition, model, cell) — ORDER first, then model name."""
    rows = []
    order = {c: i for i, c in enumerate(ORDER)}
    for key in sorted(cells, key=lambda k: (order.get(k[0], len(ORDER)), k[0], k[1], k[2])):
        cond, model = key[0], key[1]
        for cell in cells[key]:
            s = cell["summary"]
            rows.append({
                "condition": cond,
                "model": model,
                "cell": cell["_cell"],
                "n_tasks": s["n_tasks"],
                "n_runs": s.get("n_runs", s["n_tasks"]),
                "num_trials": s.get("num_trials", 1),
                "task_ids": tuple(sorted(t["task"] for t in cell["tasks"])),
                "calls_exact": s.get("calls_exact_rate"),
                "write_set": s.get("write_set_match_rate"),
                "state_identical": s.get("state_identical_rate"),
                "field_acc": s.get("mean_field_accuracy"),
                "entity_f1": s.get("mean_entity_f1"),
                "s0_equal": s.get("s0_equal"),
                "n_div": sum(t["state"].get("n_divergences", 0)
                             for t in cell["tasks"] if "error" not in t["state"]),
                "n_state_scored": s.get("n_state_scored"),
                "cost": s.get("cost") or {},
                "tasks": cell["tasks"],
            })
    return rows


def print_report(skill: str, rows: list[dict[str, Any]], *, show_tasks: bool = False) -> None:
    head = f"# {skill}: agreement — agent-driven, sim vs real"
    print(head)
    models = sorted({r["model"] for r in rows})
    if len(models) > 1:
        print(f"{len(models)} MODELS present: {', '.join(_model(m) for m in models)}. Compare within "
              f"one model — a different agent makes different calls, so a cross-model gap is not a "
              f"simulator result.")
    # Per model: a complete ladder for one model plus a single rung for another is not a partial
    # ladder, and saying so would be wrong in the opposite direction.
    for m in models:
        present = {r["condition"] for r in rows if r["model"] == m}
        missing = [c for c in LADDER if c not in present]
        if missing:
            print(f"PARTIAL LADDER ({_model(m)}) — missing {missing}. The monotonicity claim needs "
                  f"all of {list(LADDER)}; read those rows as independent points, not a curve.")

    # A rate over 10 tasks must not be read beside a rate over 104. This is the same guard
    # abl-report applies to mixed task sets, and for the same reason.
    task_sets = {r["task_ids"] for r in rows}
    if len(task_sets) > 1:
        print(f"NOT COMPARABLE — conditions ran DIFFERENT task sets ({len(task_sets)} distinct). "
              f"A gap between different task sets is not a result. Re-run the odd condition on the "
              f"same entry.")
    bad_s0 = [r["condition"] for r in rows if r["s0_equal"] is False]
    if bad_s0:
        print(f"⚠️  S0 DIFFERS between sides for {bad_s0} — their state columns measure the "
              f"starting-world gap, not the simulator.")

    print()
    print("CALL AGREEMENT — did the agent behave the same way?")
    print("(exact = identical ordered calls; write set = same writes, order-insensitive —")
    print(" a closed loop legitimately reorders READS, which is not a fidelity failure)")
    print()
    print(f"  {'condition':<28}{'model':<19}{'tasks':>6}{'k':>3}{'exact':>8}{'write set':>11}")
    print(f"  {'-' * 75}")
    for r in rows:
        label = LABEL.get(r["condition"], (r["condition"],))[0]
        print(f"  {label:<28}{_model(r['model']):<19}{r['n_tasks']:>6}{r['num_trials']:>3}"
              f"{_pct(r['calls_exact']):>8}{_pct(r['write_set']):>11}")

    print()
    print("STATE AGREEMENT — did the agent leave the world in the same place?")
    print("(both sides' final DBs in sim shape; field accuracy scored over TOUCHED fields only,")
    print(" since both start from one seed and an untouched field is trivially equal)")
    print()
    print(f"  {'condition':<28}{'model':<19}{'tasks':>6}{'identical':>11}{'field acc':>11}"
          f"{'entity f1':>11}{'divs':>7}")
    print(f"  {'-' * 94}")
    for r in rows:
        label = LABEL.get(r["condition"], (r["condition"],))[0]
        _, _, st = LABEL.get(r["condition"], ("", "", "on"))
        if st == "off":
            # No store means no final state. Reporting 0 here would be a strawman, not a measurement
            # — the same distinction fidelity.py makes for spec_only.
            print(f"  {label:<28}{_model(r['model']):<19}{r['n_tasks']:>6}{'n/a':>11}{'n/a':>11}"
                  f"{'n/a':>11}{'n/a':>7}   (no store → no final state)")
            continue
        print(f"  {label:<28}{_model(r['model']):<19}{r['n_state_scored']:>6}"
              f"{_pct(r['state_identical']):>11}{_fmt(r['field_acc']):>11}"
              f"{_fmt(r['entity_f1']):>11}{r['n_div']:>7}")

    # COST — the axis that turns "which condition agrees best" into "what does agreeing cost".
    # Printed only when at least one cell measured it, so a pre-cost report is unchanged.
    def _cost(r: dict[str, Any], side: str, field: str, stat: str = "mean"):
        return (((r["cost"].get(side) or {}).get(field) or {})).get(stat)

    if any(r["cost"] for r in rows):
        print()
        print("COST — what each side spent, per task")
        print("(sim side pays for the agent AND the simulator; real side pays for the agent only,")
        print(" so sim/real is the multiple that simulating costs. A dash is NOT MEASURED.)")
        print()
        print(f"  {'condition':<28}{'model':<19}{'sim tok':>10}{'sim $':>10}{'real $':>10}"
              f"{'sim/real':>10}{'sim s':>8}{'real s':>8}")
        print(f"  {'-' * 103}")
        for r in rows:
            label = LABEL.get(r["condition"], (r["condition"],))[0]
            if not r["cost"]:
                print(f"  {label:<28}{_model(r['model']):<19}{'—':>10}{'—':>10}{'—':>10}"
                      f"{'—':>10}{'—':>8}{'—':>8}   (not measured)")
                continue
            # One summing rule (every *_cost_usd component) — the same one the ratio and the HTML
            # cards use. Summing simulator+agent here left out the user simulator and judge, so the
            # printed side totals disagreed with the sim/real column beside them.
            from simulation_evaluation.tau2_kit.eval.cost_meter import rollup_usd

            sim_side = rollup_usd(r["cost"].get("sim"), stat="mean")
            real_usd = rollup_usd(r["cost"].get("real"), stat="mean")
            tok = _cost(r, "sim", "sim_total_tokens")
            ratio = r["cost"].get("mean_sim_vs_real_cost")
            fmt = lambda v, f: (f.format(v) if isinstance(v, (int, float)) else "—")  # noqa: E731
            print(f"  {label:<28}{_model(r['model']):<19}"
                  f"{fmt(tok, '{:,.0f}'):>10}{fmt(sim_side, '${:,.4f}'):>10}"
                  f"{fmt(real_usd, '${:,.4f}'):>10}{fmt(ratio, '{:,.2f}x'):>10}"
                  f"{fmt(_cost(r, 'sim', 'task_s'), '{:,.0f}'):>8}"
                  f"{fmt(_cost(r, 'real', 'task_s'), '{:,.0f}'):>8}")

    # Which fields drive the gap, per condition. This is the mechanism view — the "where is the
    # contract load-bearing" question that an aggregate rate cannot answer.
    print()
    print("WHERE THE STATES DIVERGE — divergence count by field")
    print("(cat: wrong = both wrote, different value · extra = sim wrote, real did not ·")
    print(" missing = real wrote, sim did not)")
    for r in rows:
        label = LABEL.get(r["condition"], (r["condition"],))[0]
        by_field: dict[str, dict[str, int]] = {}
        for t in r["tasks"]:
            for d in (t["state"].get("divergences") or []):
                key = f"{d['store']}.{d['field']}"
                by_field.setdefault(key, {})
                cat = d.get("cat", "?")
                by_field[key][cat] = by_field[key].get(cat, 0) + 1
        print()
        print(f"  {label} ({r['cell']}):")
        if not by_field:
            print("    no state divergences")
            continue
        for key, cats in sorted(by_field.items(), key=lambda kv: -sum(kv[1].values())):
            detail = " ".join(f"{c}={n}" for c, n in sorted(cats.items()))
            print(f"    {sum(cats.values()):>4}x  {key:<40} {detail}")

    if show_tasks:
        print()
        print("PER TASK")
        for r in rows:
            label = LABEL.get(r["condition"], (r["condition"],))[0]
            print(f"\n  {label} ({r['cell']}):")
            print(f"    {'task':<14}{'calls':<24}{'writes':<9}{'state':<11}{'field acc':>9}")
            for t in sorted(r["tasks"], key=lambda x: _task_sort_key(x["task"])):
                c, stt = t["calls"], t["state"]
                if "error" in c:
                    calls = c["error"][:22]
                elif c.get("exact"):
                    calls = f"exact ({c['n_sim']})"
                else:
                    calls = f"{c['prefix_match']}/{max(c['n_sim'], c['n_real'])} then diverge"
                writes = "-" if "write_set_match" not in c else ("same" if c["write_set_match"] else "DIFF")
                if "error" in stt:
                    print(f"    {t['task']:<14}{calls:<24}{writes:<9}{stt['error'][:28]}")
                else:
                    verdict = "identical" if stt["identical"] else "DIVERGED"
                    print(f"    {t['task']:<14}{calls:<24}{writes:<9}{verdict:<11}"
                          f"{stt['field_accuracy']:>9.3f}")

    print()
    print("Not a fidelity number: agreement lets the agent choose its calls, so its denominator is")
    print("TASKS, not gold calls. The user simulator is a second stochastic LLM in the loop, so a")
    print("divergence is attributable to the simulator PLUS the drift it induced — never the")
    print("simulator alone. Compare within one task set, at one model, one temperature.")


def _self_check() -> None:
    """Formatting guards. The aggregation itself is exercised by running on real cells."""
    assert _fmt(None) == "n/a" and _fmt(float("nan")) == "n/a", "nan must never render as 0.000"
    assert _fmt(0.7462) == "0.746"
    assert _pct(0.5) == "50%" and _pct(None) == "n/a"
    assert _fmt(0) == "0.000", "a real zero must still render as a measurement"
    # A storeless condition is n/a on state, never 0 — the strawman fidelity.py warns about.
    assert LABEL["spec_only"][2] == "off"
    # The ladder must be a strict subset of ORDER, or a missing rung would go unreported.
    assert set(LADDER) <= set(ORDER)
    print("self-check OK: nan/None → n/a, real zero preserved, storeless is state-n/a, ladder in ORDER")


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("skill", nargs="?", default="tau2-retail")
    ap.add_argument("--all", action="store_true", help="every cell, not just the newest per condition")
    ap.add_argument("--tasks", action="store_true", help="also print the per-task table")
    ap.add_argument("--self-check", action="store_true")
    args = ap.parse_args(argv)

    if args.self_check:
        _self_check()
        return 0

    cells = load_cells(args.skill, all_cells=args.all)
    if not cells:
        raise SystemExit(f"no compared cells for {args.skill!r} — run `just agree-cmp {args.skill} <cond>`")
    print_report(args.skill, _rows(cells), show_tasks=args.tasks)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
