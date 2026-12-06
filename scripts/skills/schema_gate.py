#!/usr/bin/env python3
"""Is a generated schema capable of representing its own domain?

Skill generation is non-deterministic at the DATA MODEL level, not just in prose. The 2026-08-23
retail regeneration decomposed Order into 8 top-level collections instead of 5, promoting
`order_payments` with `x-primary-key: payment_method_id`. tau2's refund shares that key with the
payment it reverses:

    {"transaction_type": "payment", "amount": 608.91, "payment_method_id": "paypal_5716091"}
    {"transaction_type": "refund",  "amount": 608.91, "payment_method_id": "paypal_5716091"}

so the two rows collide and the refund is UNREPRESENTABLE. A skill built on that schema cannot pass
a cancellation task no matter how good its prose.

This gate is a CORRECTNESS check, deliberately independent of any fidelity score, so it can be used
to accept or reject a regeneration without selecting on the outcome we are measuring.

    scripts/skills/schema_gate.py <skill-dir> [--against <real-db.json>]

Exit 0 = usable, 1 = reject and regenerate.
"""
import argparse, json, pathlib, sys
from collections import Counter


def _hashable(v):
    """PK values must be hashable to index a store. tau2's Fulfillment.tracking_id is an ARRAY, so a
    schema declaring it as the primary key is broken in a second way: unhashable, not merely
    non-unique. Report that instead of crashing on it."""
    return not isinstance(v, (list, dict, set))


def load(p):
    return json.loads(pathlib.Path(p).read_text())


def collections_of(schema):
    """Collection name -> (defs-name, declared primary key)."""
    out = {}
    for name, spec in (schema.get("properties") or {}).items():
        ref = (spec.get("items") or {}).get("$ref", "")
        defn = ref.split("/")[-1]
        d = (schema.get("$defs") or {}).get(defn) or {}
        out[name] = (defn, d.get("x-primary-key"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("skill_dir")
    ap.add_argument("--against", help="a real db.json the schema must be able to hold")
    a = ap.parse_args()
    d = pathlib.Path(a.skill_dir)
    schema = load(d / "schema.json")
    cols = collections_of(schema)
    fails = []

    print(f"schema: {len(cols)} collections")
    for name, (defn, pk) in sorted(cols.items()):
        print(f"  {name:18} -> {defn:14} pk={pk}")
        if not pk:
            fails.append(f"{name}: no x-primary-key declared")

    # CHECK 1 — the skill's own seed must not collide on its declared keys. A generated db.json that
    # already violates its own PK means the decomposition is wrong, not the data.
    seed_path = d / "db.json"
    if seed_path.exists():
        seed = load(seed_path)
        for name, (_, pk) in cols.items():
            rows = seed.get(name)
            if not isinstance(rows, list) or not pk:
                continue
            keys = [r.get(pk) for r in rows if isinstance(r, dict)]
            bad = [k for k in keys if not _hashable(k)]
            if bad:
                fails.append(f"{name}: pk '{pk}' is a {type(bad[0]).__name__}, not a scalar — "
                             f"cannot index a store")
                continue
            dup = [k for k, n in Counter(keys).items() if n > 1]
            if dup:
                fails.append(f"{name}: pk '{pk}' is NOT unique in its own seed "
                             f"({len(dup)} duplicated, e.g. {dup[:3]})")

    # CHECK 2 — the schema must accept the real domain data the eval will seed it with.
    if a.against:
        real = load(a.against)
        extra = sorted(set(real) - set(cols))
        missing = sorted(set(cols) - set(real))
        if extra:
            fails.append(f"real db has collections the schema rejects: {extra}")
        if missing:
            print(f"  note: schema declares collections absent from the real db: {missing}")
        for name, (_, pk) in cols.items():
            rows = real.get(name)
            rows = rows if isinstance(rows, list) else (list(rows.values()) if isinstance(rows, dict) else None)
            if not rows or not pk:
                continue
            keys = [r.get(pk) for r in rows if isinstance(r, dict)]
            bad = [k for k in keys if not _hashable(k)]
            if bad:
                fails.append(f"{name}: pk '{pk}' is a {type(bad[0]).__name__} in the REAL data — "
                             f"cannot index a store")
                continue
            dup = [k for k, n in Counter(keys).items() if n > 1]
            if dup:
                fails.append(f"{name}: pk '{pk}' collides in the REAL data "
                             f"({len(dup)} duplicated, e.g. {dup[:3]})")

    print()
    if fails:
        print("REJECT — this schema cannot represent its domain:")
        for f in fails:
            print(f"  ✗ {f}")
        return 1
    print("ACCEPT — keys unique, real data representable")
    return 0


if __name__ == "__main__":
    sys.exit(main())
