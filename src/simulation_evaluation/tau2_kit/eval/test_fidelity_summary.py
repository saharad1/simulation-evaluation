"""
Unit tests for ``fidelity._summarize`` — pure, no tau2 / MCP / harness needed.

Scope is deliberately narrow: the DENOMINATOR every task count is reported against. Read-only
tasks change nothing, so they are vacuously faithful and vacuously hash-matching; counting them
inflates the counts exactly as it would inflate a mean, which is the inflation this module's
whole aggregation rule exists to prevent.

Run:  python -m simulation_evaluation.tau2_kit.eval.test_fidelity_summary
"""

from __future__ import annotations

from .fidelity import _summarize


# The per-task rate keys `_summarize` averages. A read-only task really does score a vacuous 1.0
# on every one of them — which is precisely why counting such tasks inflates the aggregate.
_RATES = {"entity_recall": 1.0, "entity_precision": 1.0, "entity_f1": 1.0,
          "field_recall": 1.0, "field_precision": 1.0, "field_f1": 1.0,
          "field_accuracy": 1.0, "field_accuracy_macro": 1.0,
          "leaf_recall": 1.0, "leaf_precision": 1.0, "leaf_f1": 1.0}


def _row(task_id, verdict, n_touched, hash_match=False, **diff):
    """One results.json row, with the keys `_summarize` reads. Rates default to a vacuous 1.0."""
    return {"task_id": task_id,
            "diff": {**_RATES,
                     "verdict": verdict, "n_touched": n_touched, "db_hash_match": hash_match,
                     "dropped": 0, "extra_write": 0, "fabricated": 0, "bad_field": 0,
                     "matched_entities": n_touched, "entity_real": n_touched, "entity_sim": n_touched,
                     **diff}}


def test_task_counts_use_the_write_bearing_denominator():
    """Verdict / hash counts must be over write-bearing tasks, like every rate beside them.

    The shape that motivated this: telecom 2026-08-06 had 10 tasks, 9 read-only and 1 write-bearing
    that DIVERGED. Tallied over all diffed tasks it read "9/10 faithful" — 90% on a run whose only
    real task failed. The read-only tasks are inert, not evidence.
    """
    rows = [_row("1", "diverged", 3),
            _row("2", "faithful", 2, hash_match=True)] + \
           [_row(str(i), "faithful", 0, hash_match=True) for i in range(3, 12)]  # 9 read-only
    s = _summarize(rows)
    assert s["n_diffed"] == 11 and s["n_touched_tasks"] == 2
    # 1 of the 2 write-bearing tasks is faithful — NOT 10 of 11.
    assert s["tasks_faithful"] == 1
    assert s["tasks_diverged_verdict"] == 1
    # The verdicts partition the write-bearing subset exactly; that is what makes them a "split".
    assert s["tasks_faithful"] + s["tasks_diverged_verdict"] == s["n_touched_tasks"]
    # The hash cross-check uses the same subset, or it reads healthiest on the runs that exercised
    # it least (a read-only task hash-matches for free).
    assert s["tasks_db_hash_match"] == 1


def test_write_on_read_task_is_still_counted():
    """`touched` is the UNION of both sides' writes, so a sim that wrote where real did not stays in.

    This is the airline task-9 pathology (the sim persisted 3 flights on a read-only gold action) and
    the single most interesting failure a generative simulator has. Filtering on "real wrote" instead
    of the union would silently drop it from every count.
    """
    rows = [_row("9", "diverged", 3, fabricated=3),   # sim wrote, real did not
            _row("10", "faithful", 0, hash_match=True)]
    s = _summarize(rows)
    assert s["n_touched_tasks"] == 1
    assert s["tasks_diverged_verdict"] == 1
    assert s["total_fabricated"] == 3


def test_faithful_without_hash_match_is_counted_as_provenance():
    """`tasks_faithful_not_hashed` counts tasks agreeing only through concessions we declared."""
    rows = [_row("1", "faithful", 2, hash_match=False),   # reconciled ids / volatile fields only
            _row("2", "faithful", 2, hash_match=True)]
    s = _summarize(rows)
    assert s["tasks_faithful"] == 2 and s["tasks_db_hash_match"] == 1
    assert s["tasks_faithful_not_hashed"] == 1


def test_no_write_bearing_tasks_does_not_divide_by_zero():
    """A run of only read-only tasks has nothing to report, and must say so rather than crash."""
    s = _summarize([_row("1", "faithful", 0, hash_match=True)])
    assert s["n_touched_tasks"] == 0
    assert s["tasks_faithful"] == 0 and s["tasks_diverged_verdict"] == 0


def _run() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"  ok   {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"  FAIL {t.__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    import sys

    sys.exit(_run())
