#!/usr/bin/env python3
"""Transform the real tau2 `airline` DB into the sim-state shape of `schema.json`.

Template for airline draws generated after the element-collection fix (harness
branch feat/composed-identity @ 42fcf99: v0.2.0 + usage accounting + no_skill fix + composed
identity), generated from the unchanged 2026-09-08 airline spec. SIX collections:

    users, reservations, flights, airports, payments, payment_methods

The source carries three (`users`, `reservations`, `flights`).

  * `flights` — ONE ROW PER FLIGHT-DATE, keyed `flight_key = flight_number|date`
    (`x-key-fields` / `x-key-separator` on the $def). The source nests a `dates`
    map per flight (300 flights x 30 dates = 9000 rows). This is the store the
    earlier v0.2.0 draws could not express (one record per flight number, status
    pinned to `available`, prices from a hash formula); the composed key is what
    makes it representable.
      - `status`, `available_seats`, `prices` come from the date entry. Only
        `available` dates carry seats/prices; for the rest (landed, cancelled,
        flying, delayed, on time) both are `{}` — the schema requires the keys,
        and an empty map is the truthful "none to sell".
      - DROPPED, by design: `actual_*` / `estimated_*` departure/arrival times on
        non-available dates. The schema has no field for them and no tool exposes
        them (`get_flight_status` returns the status string only; searches return
        available dates only), so no simulator could be scored on them.
  * `airports` — not in the source DB. Taken VERBATIM from the real env's
    `list_all_airports` (vendor/tau2-bench/src/tau2/domains/airline/tools.py:409),
    which is the real world's only statement of them. Note LGA is "LaGuardia"
    there, not "New York". No tool writes airports.
  * `payment_methods` — the union of every `users[].payment_methods` entry,
    keyed `id` (the same duplication retail has; both copies are scored).
  * `payments` — {payment_id, amount}: a store the generator coined from
    `payment_history` items. In the source a payment_id IS a payment-method id
    and recurs across reservations, so there is no real "payments" table to copy.
    Seeded as one row per payment method (amount = its stored value as an int,
    0 for cards) and DECLARED DERIVED in eval_volatile.json — excluded from the
    scored diff and db_hash, as the pre-regen airline overlay did.
  * `users`, `reservations` — the source records. A reservation's optional
    `status` (only ever "cancelled") is omitted when absent, never stated null.

Usage
-----
    python transform.py full --schema schema.json --out db.json
    python transform.py entry --kind flight --schema schema.json < one_flight.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable

# Verbatim from the real env's list_all_airports (tools.py:409), in its order.
AIRPORTS = [
    ("SFO", "San Francisco"), ("JFK", "New York"), ("LAX", "Los Angeles"),
    ("ORD", "Chicago"), ("DFW", "Dallas"), ("DEN", "Denver"), ("SEA", "Seattle"),
    ("ATL", "Atlanta"), ("MIA", "Miami"), ("BOS", "Boston"), ("PHX", "Phoenix"),
    ("IAH", "Houston"), ("LAS", "Las Vegas"), ("MCO", "Orlando"), ("EWR", "Newark"),
    ("CLT", "Charlotte"), ("MSP", "Minneapolis"), ("DTW", "Detroit"),
    ("PHL", "Philadelphia"), ("LGA", "LaGuardia"),
]

# Fallbacks only; the schema's own x-key-fields / x-key-separator win when given.
_KEY_FIELDS = ("flight_number", "date")
_KEY_SEPARATOR = "|"


def _records(coll: Any) -> Iterable[dict]:
    """Yield records whether the collection is an id-keyed map or a list."""
    if isinstance(coll, dict):
        return list(coll.values())
    if isinstance(coll, list):
        return list(coll)
    return []


def _flight_key_recipe(schema: dict | None) -> tuple[tuple[str, ...], str]:
    """The composed-key recipe, read off the Flight $def.

    The eval calls ``transform_db(state)`` with no schema, so fall back to this
    overlay's own schema.json — otherwise the seed (built with --schema) and the
    real side would compose keys in different orders when a draw's order differs
    from the default.
    """
    if schema is None:
        own = Path(__file__).with_name("schema.json")
        schema = json.loads(own.read_text()) if own.exists() else {}
    flight = (schema.get("$defs") or {}).get("Flight") or {}
    parts = flight.get("x-key-fields") or _KEY_FIELDS
    return tuple(parts), flight.get("x-key-separator", _KEY_SEPARATOR)


# --- per-record transforms (pure; the full-db path is literally these applied) ---


def transform_user(rec: dict) -> dict:
    return {
        "user_id": rec["user_id"],
        "name": rec["name"],
        "address": rec["address"],
        "email": rec["email"],
        "dob": rec["dob"],
        "payment_methods": rec.get("payment_methods") or {},
        "saved_passengers": rec.get("saved_passengers") or [],
        "membership": rec["membership"],
        "reservations": rec.get("reservations") or [],
    }


def transform_reservation(rec: dict) -> dict:
    out = {k: v for k, v in rec.items() if k != "status"}
    if rec.get("status") is not None:
        out["status"] = rec["status"]
    return out


def explode_flight(
    rec: dict,
    key_fields: tuple[str, ...] = _KEY_FIELDS,
    sep: str = _KEY_SEPARATOR,
) -> list[dict]:
    """One source flight (nested `dates` map) -> one Flight row per date."""
    rows: list[dict] = []
    for date, entry in sorted((rec.get("dates") or {}).items()):
        row = {
            "flight_number": rec["flight_number"],
            "date": date,
            "origin": rec["origin"],
            "destination": rec["destination"],
            "status": entry["status"],
            "scheduled_departure_time_est": rec["scheduled_departure_time_est"],
            "scheduled_arrival_time_est": rec["scheduled_arrival_time_est"],
            "available_seats": entry.get("available_seats") or {},
            "prices": entry.get("prices") or {},
        }
        row = {"flight_key": sep.join(str(row[k]) for k in key_fields), **row}
        rows.append(row)
    return rows


def collect_payment_methods(users: Any) -> list[dict]:
    """Union of every `users[].payment_methods` entry -> top-level store keyed `id`."""
    seen: dict[str, dict] = {}
    for user in _records(users):
        for pid, pm in (user.get("payment_methods") or {}).items():
            key = pm.get("id", pid)
            seen.setdefault(key, {"id": key, **{k: v for k, v in pm.items() if k != "id"}})
    return list(seen.values())


def collect_payments(users: Any) -> list[dict]:
    """The generator's `payments` store: one {payment_id, amount} per payment method.

    A projection (see the module docstring); declared derived, so never scored.
    """
    return [
        {"payment_id": pm["id"], "amount": int(pm.get("amount") or 0)}
        for pm in collect_payment_methods(users)
    ]


# --- schema-driven key ordering (same as the retail overlay) --------------------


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
    """Order keys by the schema's declared property order, recursively."""
    if schema is None:
        return value
    schema = _resolve(schema, root)
    if isinstance(value, dict):
        props = schema.get("properties")
        if isinstance(props, dict):
            ordered = {k: reorder_to_schema(value[k], props.get(k), root) for k in props if k in value}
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
    key_fields, sep = _flight_key_recipe(schema)
    out = {
        "users": [transform_user(r) for r in _records(src.get("users"))],
        "reservations": [transform_reservation(r) for r in _records(src.get("reservations"))],
        "flights": [row for f in _records(src.get("flights")) for row in explode_flight(f, key_fields, sep)],
        "airports": [{"iata": i, "city": c} for i, c in AIRPORTS],
        "payments": collect_payments(src.get("users")),
        "payment_methods": collect_payment_methods(src.get("users")),
    }
    # Emit only the collections this draw's schema declares: draws differ (e.g. a
    # `payments` projection exists only in generations before the element-collection
    # fix), and the eval calls transform_db(state) without a schema, so fall back to
    # this overlay's own schema.json.
    declared = schema
    if declared is None:
        own = Path(__file__).with_name("schema.json")
        declared = json.loads(own.read_text()) if own.exists() else None
    if declared is not None:
        props = declared.get("properties") or {}
        out = {k: v for k, v in out.items() if k in props}
    if schema is not None:
        props = schema.get("properties") or {}
        out = {k: reorder_to_schema(v, props.get(k), schema) for k, v in out.items()}
    if report:
        for coll, rows in out.items():
            src_n = len(src.get(coll) or {}) if coll in src else "-"
            print(f"  {coll:16} {len(rows):5}  <- source {src_n}", file=sys.stderr)
    return out


# --- validation gate ------------------------------------------------------------


def validate(out: dict, schema: dict) -> list[str]:
    """Schema errors + pk uniqueness + composed keys equal to their parts."""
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
        vals = [r.get(pk) for r in rows]
        if len(set(map(str, vals))) != len(vals):
            errors.append(f"{coll}: primary key '{pk}' not unique ({len(vals) - len(set(map(str, vals)))} duplicates)")
        parts = item.get("x-key-fields")
        if parts:
            sep = item.get("x-key-separator", _KEY_SEPARATOR)
            bad = [r[pk] for r in rows if r.get(pk) != sep.join(str(r.get(p)) for p in parts)]
            if bad:
                errors.append(f"{coll}: {len(bad)} composed key(s) differ from {sep.join(parts)}, e.g. {bad[:2]}")
    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="mode", required=True)
    full = sub.add_parser("full", help="transform a whole source db.json")
    full.add_argument("source", nargs="?", help="source db.json (default: stdin)")
    full.add_argument("--in", dest="source_flag", help="source db.json (alias of positional)")
    full.add_argument("--db", dest="source_flag", help="source db.json (alias of --in)")
    full.add_argument("--schema")
    full.add_argument("--out")
    entry = sub.add_parser("entry", help="transform one source record")
    entry.add_argument("--kind", required=True, choices=["user", "reservation", "flight"])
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
        key_fields, sep = _flight_key_recipe(schema)
        fn = {
            "user": transform_user,
            "reservation": transform_reservation,
            "flight": lambda r: explode_flight(r, key_fields, sep),
        }
        result: Any = fn[args.kind](raw)
    else:
        print("collections (output <- source rows):", file=sys.stderr)
        result = transform_db(raw, schema=schema, report=True)
        if schema is not None:
            errors = validate(result, schema)
            for e in errors[:20]:
                print(f"  ! {e}", file=sys.stderr)
            assert not errors, f"{len(errors)} validation errors; refusing to write"
            print("  ✅ 0 schema errors, all primary keys unique, composed keys consistent", file=sys.stderr)

    text = json.dumps(result, indent=2)
    if args.out:
        with open(args.out, "w") as fh:
            fh.write(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
