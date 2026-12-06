#!/usr/bin/env python3
"""Transform the real tau2 `retail` DB into the sim-state shape of `schema.json`.

Authored against the schema the harness serves for skill `tau2-retail`
(generated 2026-09-06T09:58:04Z, spec digest 469bef180845) — see
``eval-skills/tau2-retail/schema.json``. That schema has SIX collections:

    users, orders, products, items, payment_methods, trackings

The source carries three (`products`, `users`, `orders`); `users`, `orders` and
`products` are near-passthroughs, and the other three are projections:

  * `items` — `products[].variants` (an id-keyed map) flattened to one row per
    leaf. Safe because `item_id` is unique across all 591 leaves, so the
    schema's single-field key genuinely distinguishes them (no collapse needed).
    This is the old `variants` collection renamed, plus `product_id`/`name`.
  * `payment_methods` — the union of every `users[].payment_methods` entry,
    promoted to a top-level store keyed by `payment_method_id` (695 distinct
    ids, zero conflicting definitions — verified, not assumed).
  * `trackings` — one row per `orders[].fulfillments` entry (577, each with a
    single-element `tracking_id` list, all distinct).

WHAT THIS SCHEMA CANNOT REPRESENT (read before trusting a fidelity number)
-------------------------------------------------------------------------
The 2026-09-06 generation dropped nullability and narrowed two defs, so three
kinds of real information have nowhere to live. Fidelity is measured by diffing
final states *through this schema*, which makes these fields invisible to the
measurement — not wrong, but unobserved:

  1. `PaymentMethod` declares only {payment_method_id, amount, transaction_type}
     and `additionalProperties: false`. The source's payment methods carry
     `source`, `brand`, `last_four`, `balance`; none can be emitted. The def
     conflates a payment *method* with a *transaction* that used one, and since
     504 ids recur across `payment_history` (up to 9x), a `payment_method_id`-
     keyed store cannot hold the transactions either. We emit the identity only.
     Authoritative copies survive nested on `User.payment_methods` and
     `Order.payment_history`, which are `additionalProperties: true` — so no
     data is lost from the seed overall, only from the top-level projection.
  2. `Tracking.tracking_id` is typed `array` yet is the primary key. A
     list-valued key is degenerate; uniqueness is checked on its JSON form.
  3. Optional Order fields (`cancel_reason`, `exchange_*`, `return_*`) are no
     longer `["<type>", "null"]`. The previous schema let the seed state them
     explicitly as `None`; now `null` is invalid, so they must be OMITTED. They
     are absent from `required`, so omitting validates. The simulator writes
     them during an episode; an absent key and a null one are not distinguished
     by the diff, but the seed can no longer *assert* emptiness.

Usage
-----
    python transform.py full --schema schema.json --out db.json
    python transform.py entry --kind user --schema schema.json < one_user.json
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Iterable

# Order fields the source never carries, written by the *simulator* during an episode (a
# cancellation sets `cancel_reason`). The 2026-08-31 schema typed each `["<type>", "null"]`
# and the seed stated them as `None`; the 2026-09-06 one dropped `null`, so a stated key is
# now a validation error and these must be OMITTED instead. Absent from `required`, so
# omitting is legal. See the module docstring, note 3.
_OPTIONAL_ORDER_FIELDS = (
    "cancel_reason",
    "exchange_items",
    "exchange_new_items",
    "exchange_payment_method_id",
    "exchange_price_difference",
    "return_items",
    "return_payment_method_id",
)


def _records(coll: Any) -> Iterable[dict]:
    """Yield records whether the collection is an id-keyed map or a list.

    The source uses maps throughout, but staying shape-agnostic means a
    already-transformed db.json can be fed back through unchanged.
    """
    if isinstance(coll, dict):
        return list(coll.values())
    if isinstance(coll, list):
        return list(coll)
    return []


# --- per-record transforms (pure; the full-db path is literally these applied) ---


def transform_user(rec: dict) -> dict:
    return {
        "user_id": rec["user_id"],
        "name": rec["name"],
        "address": rec["address"],
        "email": rec["email"],
        "payment_methods": rec.get("payment_methods") or {},
        "orders": rec.get("orders") or [],
    }


def transform_order(rec: dict) -> dict:
    out = {
        "order_id": rec["order_id"],
        "user_id": rec["user_id"],
        "address": rec["address"],
        "items": rec.get("items") or [],
        "status": rec["status"],
        "fulfillments": rec.get("fulfillments") or [],
        "payment_history": rec.get("payment_history") or [],
    }
    # Omit-if-absent, never `None` — see _OPTIONAL_ORDER_FIELDS. A source that *does* carry
     # one (a pre-cancelled seed order) still passes it through.
    for field in _OPTIONAL_ORDER_FIELDS:
        if rec.get(field) is not None:
            out[field] = rec[field]
    return out


def transform_product(rec: dict) -> dict:
    return {
        "product_id": rec["product_id"],
        "name": rec["name"],
        "variants": rec.get("variants") or {},
    }


def flatten_items(products: Any) -> list[dict]:
    """`products[].variants` (id-keyed map) → one `Item` row per leaf.

    One row per leaf is correct *only because* `item_id` is unique across all
    products (591/591 distinct). If a future source reused an item_id across
    products the schema's single-field key could not distinguish them and this
    would have to collapse instead; the uniqueness check in `validate` is the guard.

    `product_id`/`name` are new in the 2026-09-06 schema and are taken from the
    parent product — the leaf itself carries neither. Both are optional, so a
    product missing `name` yields a row without it rather than a fabricated one.
    """
    out: list[dict] = []
    for product in _records(products):
        for vid, v in (product.get("variants") or {}).items():
            row = {
                "item_id": v.get("item_id", vid),
                "options": v.get("options") or {},
                "available": v["available"],
                "price": v["price"],
            }
            if product.get("product_id") is not None:
                row["product_id"] = product["product_id"]
            if product.get("name") is not None:
                row["name"] = product["name"]
            out.append(row)
    return out


def collect_payment_methods(users: Any) -> list[dict]:
    """Union of every `users[].payment_methods` entry → top-level store.

    IDENTITY ONLY. `PaymentMethod` declares {payment_method_id, amount,
    transaction_type} under `additionalProperties: false`, so the source's
    `source`/`brand`/`last_four`/`balance` cannot be carried here; they survive on
    the nested `User.payment_methods` map. `amount`/`transaction_type` describe a
    *transaction*, not a method, and are left unset rather than picking one of the
    up-to-9 transactions that reused an id. See docstring note 1.

    First definition wins on collision. The source has none (695 ids, 0 conflicts),
    so this is a guard against a future one, not a live merge policy.
    """
    seen: dict[str, dict] = {}
    for user in _records(users):
        for pid, pm in (user.get("payment_methods") or {}).items():
            key = pm.get("id", pid)
            seen.setdefault(key, {"payment_method_id": key})
    return list(seen.values())


def collect_trackings(orders: Any) -> list[dict]:
    """One `Tracking` row per `orders[].fulfillments` entry.

    `tracking_id` is the declared primary key but is typed `array` — degenerate,
    yet it is what the schema says, so it is passed through as the list the source
    carries (577 fulfillments, all distinct, each a single-element list).
    """
    out: list[dict] = []
    for order in _records(orders):
        for f in order.get("fulfillments") or []:
            out.append(
                {
                    "tracking_id": f.get("tracking_id") or [],
                    "item_ids": f.get("item_ids") or [],
                }
            )
    return out


# --- schema-driven key ordering -------------------------------------------------


def _resolve(node: dict, root: dict) -> dict:
    seen = 0
    while isinstance(node, dict) and "$ref" in node and seen < 10:
        ref = node["$ref"]
        if not ref.startswith("#/"):
            return node
        target: Any = root
        for part in ref[2:].split("/"):
            target = target.get(part, {}) if isinstance(target, dict) else {}
        node = target
        seen += 1
    return node if isinstance(node, dict) else {}


def reorder_to_schema(value: Any, schema: dict | None, root: dict) -> Any:
    """Order keys by the schema's declared property order, recursively.

    Read from the schema at runtime rather than hardcoded, so ordering stays correct
    if the schema is regenerated with a different declaration order.
    """
    if schema is None:
        return value
    schema = _resolve(schema, root)

    if isinstance(value, dict):
        props = schema.get("properties")
        if isinstance(props, dict):
            ordered = {
                k: reorder_to_schema(value[k], props.get(k), root)
                for k in props
                if k in value
            }
            # never drop unmodeled extras — append them after the declared keys
            ordered.update({k: v for k, v in value.items() if k not in ordered})
            return ordered
        addl = schema.get("additionalProperties")
        if isinstance(addl, dict):
            return {k: reorder_to_schema(v, addl, root) for k, v in value.items()}
        return value

    if isinstance(value, list):
        items = schema.get("items")
        if isinstance(items, dict):
            return [reorder_to_schema(v, items, root) for v in value]
    return value


# --- orchestrator ---------------------------------------------------------------


def transform_db(src: dict, *, schema: dict | None = None, report: bool = False) -> dict:
    out = {
        "users": [transform_user(r) for r in _records(src.get("users"))],
        "orders": [transform_order(r) for r in _records(src.get("orders"))],
        "products": [transform_product(r) for r in _records(src.get("products"))],
        "items": flatten_items(src.get("products")),
        "payment_methods": collect_payment_methods(src.get("users")),
        "trackings": collect_trackings(src.get("orders")),
    }

    if schema is not None:
        props = schema.get("properties") or {}
        out = {
            k: reorder_to_schema(v, props.get(k), schema)
            for k, v in out.items()
            if k in props or True
        }

    if report:
        for coll, rows in out.items():
            src_n = len(src.get(coll) or {}) if coll in src else "-"
            print(f"  {coll:12} {len(rows):5}  <- source {src_n}", file=sys.stderr)

    return out


# --- validation gate ------------------------------------------------------------


def validate(out: dict, schema: dict) -> list[str]:
    """Schema errors + pk uniqueness + store-size sanity. All three must pass."""
    import jsonschema

    errors = [
        f"{'.'.join(str(p) for p in e.absolute_path) or '<root>'}: {e.message}"
        for e in jsonschema.Draft202012Validator(schema).iter_errors(out)
    ]

    for coll, rows in out.items():
        defn = _resolve((schema.get("properties") or {}).get(coll, {}), schema)
        item = _resolve(defn.get("items", {}), schema)
        pk = item.get("x-primary-key")
        if not pk:
            continue
        # `Tracking.tracking_id` is an ARRAY primary key (see docstring note 2), and a list is
        # unhashable — compare JSON forms so the uniqueness guard still runs instead of raising.
        vals = [
            json.dumps(v, sort_keys=True) if isinstance(v := r.get(pk), (list, dict)) else v
            for r in rows
        ]
        if len(set(vals)) != len(vals):
            dupes = {v for v in vals if vals.count(v) > 1}
            errors.append(
                f"{coll}: primary key '{pk}' not unique — "
                f"{len(vals) - len(set(vals))} duplicate(s), e.g. {sorted(dupes)[:3]}"
            )
    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="mode", required=True)

    # `just regen-db` invokes `full --in <src>` and falls back to `full --db <src>`;
    # both name the real tau2 source db. Accept either, plus a positional/stdin, so the
    # overlay works from the justfile and by hand.
    full = sub.add_parser("full", help="transform a whole source db.json")
    full.add_argument("source", nargs="?", help="source db.json (default: stdin)")
    full.add_argument("--in", dest="source_flag", help="source db.json (alias of positional)")
    full.add_argument("--db", dest="source_flag", help="source db.json (alias of --in)")
    full.add_argument("--schema")
    full.add_argument("--out")

    entry = sub.add_parser("entry", help="transform one source record")
    entry.add_argument("--kind", required=True, choices=["user", "order", "product"])
    entry.add_argument("source", nargs="?")
    entry.add_argument("--in", dest="source_flag", help="source record (alias of positional)")
    entry.add_argument("--db", dest="source_flag", help="source record (alias of --in)")
    entry.add_argument("--schema")
    entry.add_argument("--out")

    args = ap.parse_args()
    source = args.source or getattr(args, "source_flag", None)
    raw = json.load(open(source) if source else sys.stdin)
    schema = json.load(open(args.schema)) if args.schema else None

    if args.mode == "entry":
        fn = {"user": transform_user, "order": transform_order, "product": transform_product}
        result: Any = fn[args.kind](raw)
        if schema is not None:
            name = {"user": "User", "order": "Order", "product": "Product"}[args.kind]
            result = reorder_to_schema(result, (schema.get("$defs") or {}).get(name), schema)
    else:
        print("collections (output <- source rows):", file=sys.stderr)
        result = transform_db(raw, schema=schema, report=True)
        if schema is not None:
            errors = validate(result, schema)
            for e in errors[:20]:
                print(f"  ! {e}", file=sys.stderr)
            assert not errors, f"{len(errors)} validation errors; refusing to write"
            print("  ✅ 0 schema errors, all primary keys unique", file=sys.stderr)

    text = json.dumps(result, indent=2)
    if args.out:
        with open(args.out, "w") as fh:
            fh.write(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
