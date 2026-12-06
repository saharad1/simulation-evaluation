#!/usr/bin/env python3
"""Do the row counts of the SERVED database match the seed overlay? Read by fidelity.sh.

    curl .../api/v1/simulation/database | python3 scripts/_seed_match.py eval-skills/<skill>/db.json
    python3 scripts/_seed_match.py --self-check

Prints `OK <n> stores` or `MISMATCH <store>: served X, seed has Y; ...`. Counts, not a content hash:
a stub world or a stale domain differs by orders of magnitude, while a hash would also fire on float
drift left by a previous run's writes — which is not a wrong world.
"""
import json
import sys


def compare(want: dict, got: dict) -> str:
    bad = [f"{s}: served {len(got.get(s) or [])}, seed has {len(rows)}"
           for s, rows in want.items() if len(rows) != len(got.get(s) or [])]
    return f"OK {len(want)} stores" if not bad else "MISMATCH " + "; ".join(bad)


def _self_check() -> None:
    seed = {"users": [1, 2, 3], "orders": [1, 2]}
    assert compare(seed, {"users": [1, 2, 3], "orders": [1, 2]}).startswith("OK")
    assert "served 0" in compare(seed, {"users": [1, 2, 3]})          # store absent entirely
    assert "served 1" in compare(seed, {"users": [1], "orders": [1, 2]})  # stub world
    # Extra stores the seed does not name are not a mismatch: the harness may add its own.
    assert compare(seed, {"users": [1, 2, 3], "orders": [1, 2], "extra": [9]}).startswith("OK")
    print("self-check OK: stub, missing store and extra store all handled")


if __name__ == "__main__":
    if "--self-check" in sys.argv:
        _self_check()
        raise SystemExit(0)
    try:
        served = json.load(sys.stdin)
    except Exception:
        print("UNREADABLE served database")
        raise SystemExit(0)
    print(compare(json.load(open(sys.argv[1])), served))
