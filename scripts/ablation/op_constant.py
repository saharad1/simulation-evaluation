#!/usr/bin/env python3
"""Split the `novel` provenance class into `op_constant` and `computed`.

    uv run python scripts/ablation/op_constant.py

WHY
`novel` (a value the simulator had to produce, rather than copy from the request or from elsewhere in
the record) still bundles two very different difficulties. `status` is 138 of retail's 299 novel cells
and is a per-operation CONSTANT — `exchange_delivered_order_items` always ends at
`"exchange requested"` — which is far easier than computing a refund amount. So `novel` is a generous
bound on "hard", and the genuinely discriminating subset is smaller than it looks.

THE RULE, and why it is domain-agnostic
A (operation, field) pair is **operation-implied** when REAL writes the SAME value for it on every
task that calls that operation. Learned from REAL's own behaviour — no field names, no per-domain
lists, no knowledge of what "cancel" means. Runs unchanged on airline or telecom.

ATTRIBUTION IS PER CALL, NOT PER TASK
An earlier version attributed every field change in a task to the task's last write call. That
misfires two ways: it credited `calculate` (a read-only arithmetic helper) with setting
`status: "return requested"`, and it had to SKIP 44 of 104 tasks whose trajectory contains more than
one write call — breaking the partition property, since unclassifiable cells cannot sum back to the
pooled denominator.

Per-step states are on disk (`real/step-NN.json`), and `step-i+1` is the state after action `i`
(verified: len(steps) == len(actions) + 1). So each field change is attributed to the exact call that
produced it, every task is usable, and a read-only call is credited with nothing because it changes
nothing.

Two passes: learn the constants from all runs' REAL states, then classify.
"""

from __future__ import annotations

import collections
import glob
import json
import sys

sys.path.insert(0, "src")

from simulation_evaluation.tau2_kit.eval.fidelity import pk_map_for  # noqa: E402
from simulation_evaluation.tau2_kit.eval.state_transform import transform_real_state  # noqa: E402

# Pinned runs — see scripts/ablation/provenance.py for why globbing for the newest is wrong.
RUNS = [
    ("full", "tau2-retail", "full", "2026-08-31-155914"),
    ("minimal_skill", "tau2-retail-minskill", "minimal_skill", "2026-08-31-190241"),
    ("bare_skill", "tau2-retail-bareskill", "bare_skill", "2026-08-31-205032"),
    ("null_skill", "tau2-retail-nullskill", "null_skill", "2026-09-01-102515"),
    ("no_schema", "tau2-retail-noschema", "no_schema", "2026-09-01-153553"),
    ("full_no_schema", "tau2-retail-fullnoschema", "full_no_schema", "2026-09-01-192411"),
    ("no_skill", "tau2-retail", "no_skill", "2026-09-03-113008"),
]

#: A pair must be seen this many times before "always the same value" means anything rather than
#: being an accident of one observation.
MIN_OBSERVATIONS = 3


def _index(state: dict, store: str, pk: str) -> dict:
    return {e[pk]: e for e in state.get(store, []) if isinstance(e, dict) and pk in e}


def _step_changes(run: str, skill: str, side: str):
    """Yield ``(operation, store, field, value)`` for each field change, attributed to the call.

    ``side`` is "real" or "sim". Real states need transforming into the sim schema shape; sim states
    are already in it (and may be wrapped in a "database" key).
    """
    pk_map = pk_map_for(skill)
    for task in sorted(glob.glob(f"{run}/tasks/*/")):
        try:
            actions = json.load(open(task + "actions.json"))
            steps = sorted(glob.glob(f"{task}{side}/step-*.json"))
        except (OSError, json.JSONDecodeError):
            continue
        if len(steps) != len(actions) + 1:
            continue  # a truncated task cannot be attributed; skip rather than guess

        def load(path: str) -> dict:
            d = json.load(open(path))
            d = d.get("database", d)
            return transform_real_state(skill, d) if side == "real" else d

        prev = load(steps[0])
        for i, action in enumerate(actions):
            cur = load(steps[i + 1])
            op = action.get("tool")
            for store, pk in pk_map.items():
                before, after = _index(prev, store, pk), _index(cur, store, pk)
                for key, ent in after.items():
                    was = before.get(key)
                    if was is None:
                        continue  # created entity: no before-value to diff a field against
                    for field, value in ent.items():
                        if value != was.get(field):
                            yield op, store, field, value
            prev = cur


def learn_constants(runs) -> set[tuple[str, str, str]]:
    """(operation, store, field) triples REAL always writes to one value. Learned from REAL only."""
    seen: dict[tuple[str, str, str], collections.Counter] = collections.defaultdict(
        collections.Counter
    )
    for _label, skill, cond, stamp in runs:
        run = f"artifacts/taubench/{skill}/evals/fidelity/{cond}/{stamp}"
        if not glob.glob(run):
            continue
        for op, store, field, value in _step_changes(run, skill, "real"):
            seen[(op, store, field)][json.dumps(value, sort_keys=True, default=str)] += 1
    return {
        k
        for k, values in seen.items()
        if len(values) == 1 and sum(values.values()) >= MIN_OBSERVATIONS
    }


def main() -> int:
    print("learning operation-implied constants from REAL across all runs…")
    const = learn_constants(RUNS)
    print(f"  {len(const)} (operation, store, field) triples always take one value:")
    for op, store, field in sorted(const):
        print(f"     {op:34} {store}.{field}")

    print()
    print(f"{'condition':16}{'op_constant':>26}{'computed':>26}")
    print("-" * 68)
    for label, skill, cond, stamp in RUNS:
        run = f"artifacts/taubench/{skill}/evals/fidelity/{cond}/{stamp}"
        if not glob.glob(run):
            print(f"{label:16}  (pinned run missing)")
            continue
        # Recall only: a per-call attribution gives REAL's required writes and whether SIM reached
        # the same value. Precision would need SIM's own step attribution, which is a separate pass.
        real = collections.Counter()
        got = collections.Counter()
        sim_final = {}
        for op, store, field, value in _step_changes(run, skill, "sim"):
            sim_final[(op, store, field)] = value
        for op, store, field, value in _step_changes(run, skill, "real"):
            cls = "op_constant" if (op, store, field) in const else "computed"
            real[cls] += 1
            if sim_final.get((op, store, field)) == value:
                got[cls] += 1
        cells = []
        for cls in ("op_constant", "computed"):
            r = real[cls]
            cells.append(f"{got[cls]/r:.3f} (n={r})" if r else "— (n=0)")
        print(f"{label:16}{cells[0]:>26}{cells[1]:>26}")
    print()
    print("Recall on REAL's required writes, attributed per call. `computed` is the discriminating")
    print("subset: values neither copied nor implied by the operation name.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
