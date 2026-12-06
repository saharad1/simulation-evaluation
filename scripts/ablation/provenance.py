#!/usr/bin/env python3
"""Re-score stored fidelity runs with the provenance partition — no LLM, no harness.

    uv run python scripts/ablation/provenance.py

Reads each run's per-task artifacts (`real/step-00.json`, `final/*.json`, `actions.json`) and
re-runs the REAL scorer (`state_diff.diff_states`) so the numbers are the eval's own, not a
reimplementation. The pooled column is printed alongside so any drift from the run's stored
`results.json` is visible rather than silent.

The partition splits the SAME cell denominator three ways by where each touched value came from:

  seed_copy  it introduced no value parts absent from its own S0 record (moved/duplicated)
  arg_copy   every introduced part was handed over in a gold request argument
  novel      at least one introduced part came from neither — the simulator had to PRODUCE it

`novel` is the discriminating subset. On tau2-retail ~42% of touched cells are copies, credit any
condition earns from the tool signature alone, which compresses the visible range: a 30-line rule
with no LLM scores pooled ~0.77 and the whole four-rung contract ladder spans ~0.05.
"""

from __future__ import annotations

import collections
import glob
import json
import sys

sys.path.insert(0, "src")

from simulation_evaluation.tau2_kit.eval.fidelity import (  # noqa: E402
    _arg_values,
    _project,
    derived_stores_for,
    pk_map_for,
    volatile_fields_for,
)
from simulation_evaluation.tau2_kit.eval.state_diff import diff_states  # noqa: E402
from simulation_evaluation.tau2_kit.eval.state_transform import transform_real_state  # noqa: E402

# PINNED run directories, not `sorted(glob)[-1]`. A condition accumulates run directories and the
# newest is usually a 1-task smoke run — `full` has 14, of which only 2026-08-31-155914 is the
# 102-task `writes` run. Globbing for the newest silently reported `full` on 1 task; picking the
# largest instead selects an AUGUST generation, i.e. a different skill. Neither is recoverable
# automatically, so the map is explicit and changing a run means editing this list.
#
# All seven are the post-patch-D generation (2026-08-31T10:40:36Z) except `no_skill`, which attaches
# no skill at all. See docs/meetings/2026-09-03/README.md.
RUNS = [
    ("full", "tau2-retail", "full", "2026-08-31-155914"),
    ("minimal_skill", "tau2-retail-minskill", "minimal_skill", "2026-08-31-190241"),
    ("bare_skill", "tau2-retail-bareskill", "bare_skill", "2026-08-31-205032"),
    ("null_skill", "tau2-retail-nullskill", "null_skill", "2026-09-01-102515"),
    ("no_schema", "tau2-retail-noschema", "no_schema", "2026-09-01-153553"),
    ("full_no_schema", "tau2-retail-fullnoschema", "full_no_schema", "2026-09-01-192411"),
    ("no_skill", "tau2-retail", "no_skill", "2026-09-03-113008"),
]
CLASSES = ("seed_copy", "arg_copy", "novel")


def _touched(before: dict, after: dict, pk_map: dict) -> dict:
    """Entities that changed between S0 and Sn, per store — the scorer's own scope rule."""
    out: dict[str, set] = {}
    for store in set(before) | set(after):
        pk = pk_map.get(store)
        if not pk:
            continue
        z = {e[pk]: e for e in before.get(store, []) if isinstance(e, dict) and pk in e}
        ids = {
            e[pk]
            for e in after.get(store, [])
            if isinstance(e, dict) and pk in e and e != z.get(e[pk])
        }
        if ids:
            out[store] = ids
    return out


def rescore(run_dir: str, skill: str) -> tuple[collections.Counter, int, int]:
    pk_map = pk_map_for(skill)
    volatile = volatile_fields_for(skill)
    derived = set(derived_stores_for(skill) or [])
    agg: collections.Counter = collections.Counter()
    scored = skipped = 0

    for task in sorted(glob.glob(f"{run_dir}/tasks/*/")):
        try:
            actions = json.load(open(task + "actions.json"))
            real_0 = json.load(open(task + "real/step-00.json"))
            real_n = json.load(open(task + "final/real_final.transformed.json"))
            sim_0 = json.load(open(task + "sim/step-00.json"))
            sim_n = json.load(open(task + "final/sim_final.json"))
        except (OSError, json.JSONDecodeError):
            skipped += 1
            continue

        # real/step-NN.json is the RAW tau2 state (its own 3-store shape); only
        # final/real_final.transformed.json is pre-transformed. Put S0 in the sim schema shape
        # first or the touched-scope and provenance seed comparisons are against the wrong world —
        # which silently dropped 94 of `full`'s 104 tasks before this was caught.
        real_0 = transform_real_state(skill, real_0)

        # sim states are served by the harness and may be wrapped; real states are already plain.
        sim_0 = sim_0.get("database", sim_0)
        sim_n = sim_n.get("database", sim_n)
        # Derived stores are pure projections — excluded from the scored diff, as in fidelity.py.
        # Build a list, not a generator: unpacking a lazy genexp rebinds real_0 before the later
        # elements are evaluated, so each subsequent dict is filtered against an already-rebound
        # name. That silently emptied most stores and dropped 103 of `full`'s 104 tasks.
        real_0, real_n, sim_0, sim_n = [
            {k: v for k, v in d.items() if k not in derived}
            for d in (real_0, real_n, sim_0, sim_n)
        ]

        touched = _touched(real_0, real_n, pk_map)
        for store, ids in _touched(sim_0, sim_n, pk_map).items():
            touched[store] = touched.get(store, set()) | ids
        if not touched:
            continue

        try:
            d = diff_states(
                _project(real_n, touched, pk_map),
                _project(sim_n, touched, pk_map),
                pk_map,
                volatile,
                real0=real_0,
                sim0=sim_0,
                arg_values=_arg_values(actions),
            )
        except Exception:  # noqa: BLE001 — a scorer failure on one task must not lose the rest
            skipped += 1
            continue

        o = d["overall"]
        scored += 1
        agg["real"] += o["real_cells"]
        agg["sim"] += o["sim_cells"]
        agg["cr"] += o["correct_cells_real"]
        agg["cs"] += o["correct_cells_sim"]
        for cls, v in o["provenance"].items():
            agg[cls + "_real"] += v["real_cells"]
            agg[cls + "_sim"] += v["sim_cells"]
            agg[cls + "_cr"] += v["correct_real"]
            agg[cls + "_cs"] += v["correct_sim"]
    return agg, scored, skipped


def f1(recall: float, precision: float) -> float:
    return 2 * recall * precision / (recall + precision) if recall + precision else 0.0


def main() -> int:
    head = f"{'condition':16}{'tasks':>6}{'skip':>5}  {'POOLED':>14}"
    head += "".join(f"  {c:>18}" for c in CLASSES)
    print(head)
    print("-" * len(head))
    for label, skill, cond, stamp in RUNS:
        run = f"artifacts/taubench/{skill}/evals/fidelity/{cond}/{stamp}"
        if not glob.glob(run):
            print(f"{label:16}  (pinned run missing: {run})")
            continue
        agg, scored, skipped = rescore(run, skill)
        pooled = f1(
            agg["cr"] / agg["real"] if agg["real"] else 0.0,
            agg["cs"] / agg["sim"] if agg["sim"] else 0.0,
        )
        cols = []
        for cls in CLASSES:
            R, S = agg[cls + "_real"], agg[cls + "_sim"]
            rec = agg[cls + "_cr"] / R if R else 0.0
            pre = agg[cls + "_cs"] / S if S else 0.0
            cols.append(f"{f1(rec, pre):.3f} (n={R})")
        row = f"{label:16}{scored:>6}{skipped:>5}  {pooled:>8.3f} (n={agg['real']})"
        print(row + "".join(f"  {c:>18}" for c in cols))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
