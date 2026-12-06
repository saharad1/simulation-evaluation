#!/usr/bin/env python3
"""Is a generated schema's `x-primary-key` actually a key in the REAL source data?

The schema stage picks `x-primary-key` from field shape, with no evidence from the data the
schema is meant to describe. When it picks wrong, `transform.py` cannot honour the schema:
the transform reads `x-primary-key` back off the schema and asserts uniqueness, so a key that
repeats in tau2's source makes `regen-db` unsatisfiable — there is no correct transform to
write, only lossy ones.

Observed: a draw that promoted the embedded `address` object to a top-level `addresses` store
keyed on `address1`. tau2 has 1500 address objects, 667 distinct `address1`, and 31 keys whose
records genuinely conflict (same street, different city/state). Not fixable downstream.

Run this BEFORE writing a transform for a new schema, and before spending grid compute.

    scripts/skills/schema_pk_check.py <schema.json> --source vendor/tau2-bench/data/tau2/domains/retail/db.json

Exit 0 = every declared key is unique in the source (or the store has no source to check).
Exit 1 = at least one key is contradicted by the data; the schema needs regenerating or the
         schema stage needs a uniqueness check.
"""
import argparse
import collections
import json
import pathlib
import sys


def records(coll):
    """tau2 collections arrive as id-keyed maps or as lists."""
    if isinstance(coll, dict):
        return list(coll.values())
    return coll if isinstance(coll, list) else []


def store_defs(schema):
    """store name -> (def name, x-primary-key) for every top-level store."""
    defs = schema.get("$defs", {})
    out = {}
    for name, node in schema.get("properties", {}).items():
        ref = (node.get("items") or node).get("$ref", "")
        dn = ref.split("/")[-1] if ref else None
        out[name] = (dn, defs.get(dn, {}).get("x-primary-key") if dn else None)
    return out


def candidates(source, store, pk):
    """Rows in the source that this store plausibly comes from.

    Direct hit when the source has a same-named collection. Otherwise the store may be a
    projection of an EMBEDDED object (the `addresses` case: `users[].address` and
    `orders[].address`) — which is exactly where a fabricated key hides, so this path is the
    one that matters.

    Rather than guess the singular form of the store name (English plurals do not invert
    reliably: naive stripping turns "addresses" into "addresse"), probe the data: any nested
    dict field whose own keys include the declared primary key is a candidate origin. That
    keys off the schema's own claim instead of orthography, and it finds embedded objects
    whose field name is unrelated to the store name.
    """
    if store in source:
        return records(source[store]), f"source.{store}"
    found, origins = [], []
    for sname, coll in source.items():
        for row in records(coll):
            if not isinstance(row, dict):
                continue
            for field, val in row.items():
                # A dict-of-records (id-keyed map) or a single embedded record.
                nested = [val] if isinstance(val, dict) and pk in val else []
                if isinstance(val, dict) and not nested:
                    nested = [v for v in val.values() if isinstance(v, dict) and pk in v]
                if isinstance(val, list):
                    nested = [v for v in val if isinstance(v, dict) and pk in v]
                if nested:
                    found += nested
                    tag = f"{sname}[].{field}"
                    if tag not in origins:
                        origins.append(tag)
    return found, " + ".join(origins) or "no direct source"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("schema")
    ap.add_argument("--source", required=True, help="the REAL tau2 domain db.json")
    a = ap.parse_args()

    schema = json.loads(pathlib.Path(a.schema).read_text())
    source = json.loads(pathlib.Path(a.source).read_text())

    bad = 0
    print(f"{'store':18} {'primary key':14} {'rows':>6} {'distinct':>9} {'conflicts':>10}  origin")
    for store, (defname, pk) in sorted(store_defs(schema).items()):
        if not pk:
            print(f"  {store:16} {'(none declared)':14}")
            continue
        rows, origin = candidates(source, store, pk)
        # Probing by "any nested dict carrying the pk" also picks up REFERENCES to a store's
        # rows, not just the rows themselves: tau2's `orders[].items` are order line items
        # that cite an `item_id` and carry different fields (name/product_id) from the
        # `products[].variants` rows the store is actually built from. Counting both makes a
        # sound key look duplicated (591 variants + 2978 line refs). Keep only the origin
        # whose field set best matches the schema's declared properties.
        declared = set((schema.get("$defs", {}).get(defname) or {}).get("properties", {}))
        if declared and " + " in origin:
            best, best_rows, best_score = None, [], -1.0
            for tag in origin.split(" + "):
                sname, field = tag.split("[].")
                group = [r for r in rows if isinstance(r, dict)]
                # Re-derive this origin's rows alone so the groups stay separable.
                sub = []
                for row in records(source.get(sname, {})):
                    if not isinstance(row, dict):
                        continue
                    val = row.get(field)
                    if isinstance(val, dict):
                        sub += [val] if pk in val else [
                            v for v in val.values() if isinstance(v, dict) and pk in v]
                    elif isinstance(val, list):
                        sub += [v for v in val if isinstance(v, dict) and pk in v]
                if not sub:
                    continue
                score = len(declared & set(sub[0])) / max(len(declared | set(sub[0])), 1)
                if score > best_score:
                    best, best_rows, best_score = tag, sub, score
            if best:
                origin, rows = f"{best} (best of: {origin})", best_rows
        if not rows:
            # A store the transform builds by projecting leaves (e.g. items from
            # product variants) has no directly comparable source rows. Not a failure —
            # just not checkable here.
            print(f"  {store:16} {pk:14} {'-':>6} {'-':>9} {'unchecked':>10}  no direct source")
            continue
        keyed = [r for r in rows if isinstance(r, dict) and pk in r]
        vals = [r[pk] for r in keyed]
        counts = collections.Counter(vals)
        # The decisive test is not "does the value repeat" but "do rows sharing a value
        # disagree". Repeats of an identical record collapse harmlessly; disagreements
        # cannot be represented at all.
        groups = collections.defaultdict(set)
        for r in keyed:
            groups[r[pk]].add(json.dumps(r, sort_keys=True))
        conflicts = {k: v for k, v in groups.items() if len(v) > 1}
        flag = "" if not conflicts else "  <-- NOT A KEY"
        if conflicts:
            bad += 1
        print(f"  {store:16} {pk:14} {len(keyed):6} {len(counts):9} {len(conflicts):10}"
              f"  {origin}{flag}")
        for k, v in list(conflicts.items())[:2]:
            print(f"      {k!r} has {len(v)} distinct records:")
            for j in list(v)[:2]:
                print(f"        {j[:120]}")

    if bad:
        print(f"\n{bad} store(s) declare a primary key the source data contradicts.")
        print("The transform cannot satisfy this schema. Regenerate, or add a uniqueness")
        print("check to the harness schema stage — do NOT hand-edit the schema: it is the")
        print("artifact under evaluation.")
        return 1
    print("\nall declared primary keys hold in the source data")
    return 0


if __name__ == "__main__":
    sys.exit(main())
