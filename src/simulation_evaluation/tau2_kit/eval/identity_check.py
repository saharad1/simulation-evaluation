"""Evaluator identity / oracle test — is the fidelity SCORER itself trustworthy?

Plan 17, Phase 1a. The fidelity run says 24/26 write tasks diverge. Before we trust
that number (and blame the skill), we must rule out the opposite failure: the scorer
manufacturing divergence that isn't there.

Method: feed the scorer a **perfect sim** and confirm it says ``faithful`` AND that the
full-state hash matches (``db_hash_match``). The hash is the stricter half and the reason this
check is stated on it: ``faithful`` only says no residual remains among the entities the task
touched, while the hash also covers the ones it didn't.

    real_states = replay the task's gold actions in the REAL tau2 env
    perfect_sim = transform_real_state(real_states)   # exactly what a faithful sim emits
    _diff_final(real_states, perfect_sim)             # the SAME production scoring path

``_diff_final`` transforms the real side and takes the sim side raw, so a perfect sim is
``transform_real_state(real)``. Diffing that against the (also-transformed) real side
runs the whole production path — ``match_and_remap``, touched-entity projection,
volatile/derived handling, ``db_hash``, ``verdict`` — end to end. A correct scorer MUST
return a clean result on every task. Any task that doesn't is a scorer/transform bug that is
inflating the real run's divergence, and must be fixed before Phase 2.

Coverage / limits (be honest about what this does NOT prove):
  - It exercises the full scoring path on real POST-WRITE states, one level beyond the
    existing S0 ``seed_check`` (which already passes at 1.0).
  - It does NOT exercise cross-side id-reconciliation: both sides carry identical real
    ids here, so ``id_map`` is empty. Reconciliation of divergent generated ids is
    covered by inspecting the live run's ``id_map`` (seen working on sampled tasks).

Runs against the REAL env only — no harness / MCP server required.

    python -m simulation_evaluation.tau2_kit.eval.identity_check --skill tau2-airline-george
"""

from __future__ import annotations

import argparse
import copy
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional

from .fidelity import _diff_final, gold_actions, replay_real
from .state_transform import domain_of, has_transform, transform_real_state


def _perfect_sim(skill: str, real_states: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The states a perfectly faithful sim would produce: the real states reshaped into
    the sim schema. Deep-copied so the transform can't mutate the captured real states."""
    return [transform_real_state(skill, copy.deepcopy(s)) for s in real_states]


def run_identity_check(
    skill: str,
    domain: Optional[str] = None,
    ids: Optional[list[str]] = None,
    num_tasks: Optional[int] = None,
    writes_only: bool = True,
) -> int:
    """Score a perfect sim for each task and report any the scorer fails to call clean.

    Returns a process exit code: 0 if every task is faithful with a matching hash, 1 otherwise.
    """
    if not has_transform(skill):
        print(f"skill {skill!r} has no real→sim transform — nothing to validate.")
        return 2
    domain = domain or domain_of(skill)
    tasks = gold_actions(domain, ids, num_tasks, writes_only=writes_only)

    print(f"\nIdentity check — {skill} (real: {domain}) — {len(tasks)} tasks")
    print("  perfect sim = transform_real_state(real); scorer MUST return 'faithful' + hash match\n")
    hdr = f"  {'task':<6} {'verdict':<10} {'touched':>7} {'ff1':>5} {'lf1':>5} " \
          f"{'drop':>4} {'extra':>5} {'fab':>4} {'bad':>4} {'hash':>5}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))

    bad_tasks: list[tuple[str, dict]] = []
    with tempfile.TemporaryDirectory(prefix="identity-check-") as tmp:
        tmp_root = Path(tmp)
        for task_id, actions, init_actions, init_data in tasks:
            real_states, _ = replay_real(domain, actions, init_actions, init_data)
            sim_states = _perfect_sim(skill, real_states)
            d = _diff_final(skill, tmp_root / task_id, real_states, sim_states)

            clean = (
                d["verdict"] == "faithful"
                # The strict bit is the load-bearing half of this assertion: `faithful` only means no
                # residual, while `db_hash_match` also covers untouched entities. Both, always.
                and d["dropped"] == 0 and d["extra_write"] == 0
                and d["fabricated"] == 0 and d["bad_field"] == 0
                and d["db_hash_match"]
            )
            flag = "" if clean else "  <-- SCORER FLAGGED A PERFECT SIM"
            print(f"  {task_id:<6} {d['verdict']:<10} {d['n_touched']:>7} "
                  f"{d['field_f1']:>5.2f} {d['leaf_f1']:>5.2f} "
                  f"{d['dropped']:>4} {d['extra_write']:>5} {d['fabricated']:>4} "
                  f"{d['bad_field']:>4} {str(d['db_hash_match']):>5}{flag}")
            if not clean:
                bad_tasks.append((task_id, d))

    n = len(tasks)
    n_bad = len(bad_tasks)
    print()
    if n_bad == 0:
        print(f"  PASS — all {n} tasks faithful with a matching hash. The scorer does not inflate divergence;")
        print("         the live run's divergences are genuine simulation infidelity.")
        return 0
    print(f"  FAIL — {n_bad}/{n} tasks: the scorer flagged a PERFECT sim as divergent.")
    print("         These divergences in the live run are (partly) eval artifacts, not skill bugs.")
    for task_id, d in bad_tasks:
        print(f"    task {task_id}: verdict={d['verdict']} dropped={d['dropped']} "
              f"extra={d['extra_write']} fab={d['fabricated']} bad_field={d['bad_field']} "
              f"bad_by_kind={d['bad_by_kind']} hash_match={d['db_hash_match']}")
    return 1


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(
        prog="identity_check",
        description="Validate the fidelity scorer: a perfect sim (transformed real) must score faithful + hash-match.",
    )
    p.add_argument("--skill", default="tau2-airline-george",
                   help="Skill folder under eval-skills/ (default: tau2-airline-george).")
    p.add_argument("--domain", "-d", default=None,
                   help="Real tau2 domain; default: derived from the skill's meta.json.")
    p.add_argument("--task-id", nargs="+", default=None, metavar="ID",
                   help="Specific task ids; default: selected by --num-tasks / all write tasks.")
    p.add_argument("--num-tasks", "-n", type=int, default=None,
                   help="First N tasks; ignored if --task-id is set.")
    p.add_argument("--all", action="store_true",
                   help="Include no-op tasks too (default: write-bearing tasks only, matching the run).")
    args = p.parse_args(argv)
    return run_identity_check(
        skill=args.skill, domain=args.domain, ids=args.task_id,
        num_tasks=args.num_tasks, writes_only=not args.all,
    )


if __name__ == "__main__":
    sys.exit(main())
