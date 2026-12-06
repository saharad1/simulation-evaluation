#!/usr/bin/env python3
"""Counterfactual: what if the simulator never over-wrote?

For every touched entity present on both sides, wherever REAL left a field ``null`` and SIM
wrote a value, set SIM's field to ``null`` too — then re-score with the SAME ``_diff_final``
the run used. Nothing else changes: real side untouched, wrong-value and under-write
divergences left in place, no replay, no LLM.

The masked row isolates the excess-write mechanism: recall is unmovable by construction (the
real-touched denominator is untouched), so every delta is precision / leaf-precision / faithful.

    python scripts/ablation/excess_write_counterfactual.py <run_dir> [<run_dir> ...]

Writes nothing into the run dirs; prints a table and dumps
``docs/reports/excess_write_counterfactual.json``.
"""
from __future__ import annotations

import copy
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from simulation_evaluation.tau2_kit.eval.fidelity import (  # noqa: E402
    _diff_final, _load_states, _summarize,
)
from simulation_evaluation.tau2_kit.eval.state_diff import _index  # noqa: E402
from simulation_evaluation.tau2_kit.eval.state_transform import transform_real_state  # noqa: E402
from simulation_evaluation.tau2_kit.eval.fidelity import pk_map_for  # noqa: E402


def mask_over_writes(real_n: dict, sim_n: dict, pk_map: dict) -> int:
    """Null out every SIM field whose REAL counterpart is null. Mutates ``sim_n``; returns
    the number of cells masked. Entity-matched by primary key — an entity only one side has
    is left alone (it is a dropped/fabricated finding, not an over-write)."""
    n = 0
    for store, rows in sim_n.items():
        pk = pk_map.get(store, "id")
        ridx = _index(real_n.get(store), pk)
        if not ridx:
            continue
        for ent in rows if isinstance(rows, list) else rows.values():
            if not isinstance(ent, dict):
                continue
            r = ridx.get(ent.get(pk))
            if not isinstance(r, dict):
                continue
            for field, val in ent.items():
                if field != pk and val is not None and field in r and r[field] is None:
                    ent[field] = None
                    n += 1
    return n


def rescore(run_dir: Path) -> tuple[dict, dict, int]:
    """(observed summary, masked summary, cells masked) for one run."""
    cfg = json.loads((run_dir / "config.used.json").read_text())
    skill = cfg["skill"]
    pk_map = pk_map_for(skill)
    observed = json.loads((run_dir / "results.json").read_text())["summary"]

    rows, masked = [], 0
    with tempfile.TemporaryDirectory() as tmp:
        for task_dir in sorted((run_dir / "tasks").iterdir()):
            if not task_dir.is_dir():
                continue
            real_states = _load_states(task_dir / "real")
            sim_states = _load_states(task_dir / "sim")
            if not (real_states and sim_states):
                continue
            sim_states = copy.deepcopy(sim_states)
            masked += mask_over_writes(
                transform_real_state(skill, copy.deepcopy(real_states[-1])),
                sim_states[-1], pk_map)
            shadow = Path(tmp) / task_dir.name
            shadow.mkdir(parents=True, exist_ok=True)
            # response_error carried over verbatim: the same tasks stay excluded from the aggregate.
            resp_err = json.loads((task_dir / "row.json").read_text()).get("response_error") \
                if (task_dir / "row.json").exists() else None
            rows.append({"task_id": task_dir.name, "response_error": resp_err, "diff": _diff_final(
                skill, shadow, real_states, sim_states, response_error=resp_err)})
    return observed, _summarize(rows), masked


KEYS = [("micro_field_recall", "recall"), ("micro_field_precision", "precision"),
        ("micro_field_f1", "field F1"), ("micro_leaf_f1", "leaf F1"),
        ("micro_field_touched_sim", "sim wrote"), ("total_bad_field", "bad fields"),
        ("tasks_faithful", "faithful")]


def main(dirs: list[str]) -> None:
    out = {}
    for d in dirs:
        run = Path(d)
        obs, msk, n = rescore(run)
        cond = json.loads((run / "config.used.json").read_text())["condition"]
        out[cond] = {"run": str(run), "cells_masked": n, "observed": obs, "masked": msk}
        print(f"\n{cond}  ({n} cells masked, {msk['n_diffed']} tasks diffed)")
        print(f"  {'metric':<12} {'observed':>10} {'masked':>10}   delta")
        for k, label in KEYS:
            a, b = obs.get(k), msk.get(k)
            dv = f"{b - a:+.4f}" if isinstance(a, float) else f"{b - a:+d}"
            fmt = (lambda v: f"{v:.4f}") if isinstance(a, float) else str
            print(f"  {label:<12} {fmt(a):>10} {fmt(b):>10}   {dv}")

    dest = Path(__file__).resolve().parents[2] / "docs/reports/excess_write_counterfactual.json"
    dest.write_text(json.dumps(out, indent=2, default=str))
    print(f"\n  → {dest}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
