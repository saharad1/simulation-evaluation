#!/usr/bin/env python3
"""Map the real tau2 `telecom` DB (``TelecomDB``) to and from the sim-state shape of `schema.json`.

Two directions, one file:

``transform_db(src)``  real ``TelecomDB`` JSON -> sim seed (``db.json``; ``PUT /simulation/database``)
``reverse_db(sim, base=...)``  sim state -> a full ``TelecomDB`` JSON dict, so tau2-bench's own
    ``sync_tools`` and grading run on the simulated platform (the telecom mirror, spec §4.1-4.2).

Schema-driven, not hand-pinned: a sim store maps to the ``TelecomDB`` table of the same name, and
a field is *modeled* when the store's element schema declares it under the table's field name.
Everything else follows from that:

* ``transform_db`` emits, per modeled store, each record's modeled fields. A ``None`` value is
  omitted unless the schema allows ``null`` (generations from 261022 on stamp the spec's nullable
  fields; earlier ones admitted none), so an absent optional field stays absent. Tables with no store (and unmodeled fields) are not sent.
* ``reverse_db`` starts from ``base`` (the task's real S0) and, for every modeled store, rebuilds
  the table from the sim's records: modeled fields take the sim's value, unmodeled fields keep
  ``base``'s value. Records the sim lacks are removed. A field missing from a sim record that
  matches a ``base`` record maps to ``None`` only when the model's default is ``None`` (the exact
  inverse of the omission above); any other missing modeled field — ``transform_db`` never omits
  it, so its absence means the sim corrupted the record — is ``KeyError`` naming table, key and
  field. A record the sim adds is built from its modeled fields plus the model's defaults; a
  required field with no default is ``KeyError``. Tables the sim does not model are ``base``'s.
  The result is validated as ``TelecomDB`` (pydantic ``ValidationError`` on a bad enum/type), so
  every failure to map is an exception the replay scores as ``sim_state_invalid``.

The round trip ``reverse_db(transform_db(db), base=db) == db`` holds on every field; the overlay's
``test_transform.py`` checks it on the real DB and every smoke task's S0.

Usage
-----
    python transform.py full --db db.toml --schema schema.json --out db.json
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import tomllib
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent

#: Primary key of each ``TelecomDB`` table (tau2-bench ``telecom/data_model.py``).
TABLE_PK = {
    "plans": "plan_id",
    "customers": "customer_id",
    "lines": "line_id",
    "bills": "bill_id",
    "devices": "device_id",
}


def _default_schema() -> dict:
    return json.loads((HERE / "schema.json").read_text())


def _resolve(node: Any, root: dict) -> dict:
    seen = 0
    while isinstance(node, dict) and "$ref" in node and seen < 10:
        target: Any = root
        for part in node["$ref"][2:].split("/"):
            target = target.get(part, {}) if isinstance(target, dict) else {}
        node = target
        seen += 1
    return node if isinstance(node, dict) else {}


def _element(schema: dict, store: str) -> dict:
    """The resolved element schema of a store (``{"type": "array", "items": ...}``)."""
    return _resolve(_resolve((schema.get("properties") or {}).get(store), schema).get("items"), schema)


def _allows_null(prop: Any, root: dict) -> bool:
    prop = _resolve(prop, root)
    t = prop.get("type")
    if t == "null" or (isinstance(t, list) and "null" in t):
        return True
    return any(_allows_null(p, root) for p in prop.get("anyOf", []) + prop.get("oneOf", []))


def store_map(schema: dict) -> dict[str, dict[str, Any]]:
    """``{table: {field: property schema}}`` for every TelecomDB table the schema models."""
    out: dict[str, dict[str, Any]] = {}
    for store in schema.get("properties") or {}:
        if store not in TABLE_PK:
            raise ValueError(f"sim store {store!r} has no TelecomDB table to map to")
        props = _element(schema, store).get("properties") or {}
        out[store] = dict(props)
    return out


# --- real -> sim -----------------------------------------------------------------------------


def transform_record(rec: dict, props: dict[str, Any], root: dict) -> dict:
    """Keep the modeled fields, in schema order; omit ``None`` where the schema forbids null."""
    return {
        f: rec[f]
        for f, prop in props.items()
        if f in rec and (rec[f] is not None or _allows_null(prop, root))
    }


def transform_db(src: dict, *, schema: dict | None = None, report: bool = False) -> dict:
    schema = schema if schema is not None else _default_schema()
    out = {
        store: [transform_record(r, props, schema) for r in src[store]]
        for store, props in store_map(schema).items()
    }
    if report:
        for store, rows in out.items():
            print(f"  {store:10} {len(rows):4}  <- source {len(src[store])}", file=sys.stderr)
        for table in TABLE_PK:
            if table not in out:
                print(f"  {table:10}    -  (not modeled; {len(src.get(table) or [])} rows)", file=sys.stderr)
    return out


# --- sim -> real -----------------------------------------------------------------------------


def _record_model(table: str):
    from tau2.domains.telecom.data_model import TelecomDB

    return TelecomDB.model_fields[table].annotation.__args__[0]


def _absent(table: str, sim_rec: dict, name: str):
    """The value of a field the sim record does not carry: the model's default, else KeyError."""
    from pydantic_core import PydanticUndefined

    field = _record_model(table).model_fields[name]
    if field.default is PydanticUndefined and field.default_factory is None:
        raise KeyError(
            f"sim {table} record {sim_rec.get(TABLE_PK[table])!r} lacks {name!r}, which is "
            f"required and has no default"
        )
    return field.get_default(call_default_factory=True)


def _absent_matched(table: str, sim_rec: dict, name: str):
    """A modeled field missing from a sim record that matches a base record: ``None`` iff the
    model's default is ``None`` (inverse of transform_db's omit-nulls), else KeyError."""
    from pydantic_core import PydanticUndefined

    field = _record_model(table).model_fields[name]
    if field.default is None and field.default_factory is None:
        return None
    if field.default is PydanticUndefined and field.default_factory is None:
        why = "required"
    else:
        why = f"never omitted by transform_db (default {field.get_default(call_default_factory=True)!r})"
    raise KeyError(
        f"sim {table} record {sim_rec.get(TABLE_PK[table])!r} dropped modeled field {name!r} ({why})"
    )


def _merge(table: str, sim_rec: dict, base_rec: dict | None, modeled: set[str]) -> dict:
    """One TelecomDB record: modeled fields from the sim, the rest from ``base_rec`` — or, for a
    record the sim added, from the model's defaults. Missing fields: see the module docstring."""
    rec: dict = {}
    for name in _record_model(table).model_fields:
        if name in modeled and name in sim_rec:
            rec[name] = copy.deepcopy(sim_rec[name])
        elif base_rec is None:  # sim-added: model default, or KeyError if required
            rec[name] = _absent(table, sim_rec, name)
        elif name in modeled:
            rec[name] = _absent_matched(table, sim_rec, name)
        else:
            rec[name] = copy.deepcopy(base_rec[name])
    return rec


def reverse_db(sim_state: dict, *, base: dict, schema: dict | None = None) -> dict:
    """Sim state -> full ``TelecomDB`` JSON dict (see module docstring). Raises on unmappable state."""
    from tau2.domains.telecom.data_model import TelecomDB

    schema = schema if schema is not None else _default_schema()
    model_fields = {t: set(_record_model(t).model_fields) for t in TABLE_PK}
    unknown = set(sim_state) - set(store_map(schema))
    if unknown:
        raise ValueError(f"sim state has stores the schema does not declare: {sorted(unknown)}")

    out = copy.deepcopy(base)
    for table, props in store_map(schema).items():
        pk = TABLE_PK[table]
        modeled = set(props) & model_fields[table]
        rows = sim_state[table]  # KeyError: a modeled store missing from the sim state
        if not isinstance(rows, list):
            raise ValueError(f"sim store {table!r} is not a list")
        by_pk: dict[Any, dict] = {}
        for r in rows:
            if not isinstance(r, dict):
                raise ValueError(f"sim store {table!r} has a non-object record: {r!r}")
            if pk not in r:
                raise ValueError(f"sim store {table!r} has a record without primary key {pk!r}")
            key = r[pk]
            try:
                hash(key)
            except TypeError:
                raise ValueError(f"sim store {table!r} has an unhashable primary key {key!r}") from None
            if key in by_pk:
                raise ValueError(f"sim store {table!r} repeats primary key {key!r}")
            by_pk[key] = r

        rebuilt: list[dict] = []
        for b in base[table]:
            s = by_pk.pop(b[pk], None)
            if s is not None:  # else: removed by the sim
                rebuilt.append(_merge(table, s, b, modeled))
        for s in by_pk.values():  # added by the sim, in sim order
            rebuilt.append(_merge(table, s, None, modeled))
        out[table] = rebuilt

    return TelecomDB.model_validate(out).model_dump(mode="json")


# --- validation gate -------------------------------------------------------------------------


def validate(out: dict, schema: dict) -> list[str]:
    """Schema errors + primary-key uniqueness."""
    import jsonschema

    errors = [
        f"{'.'.join(str(p) for p in e.absolute_path) or '<root>'}: {e.message}"
        for e in jsonschema.Draft202012Validator(schema).iter_errors(out)
    ]
    for store, rows in out.items():
        pk = _element(schema, store).get("x-primary-key")
        vals = [r.get(pk) for r in rows] if pk else []
        if len(set(vals)) != len(vals):
            errors.append(f"{store}: primary key {pk!r} not unique")
    return errors


def _load_source(path: str | None) -> dict:
    """The real DB: ``db.toml`` (validated + dumped as TelecomDB JSON) or an already-dumped JSON."""
    if path and path.endswith(".toml"):
        from tau2.domains.telecom.data_model import TelecomDB

        with open(path, "rb") as fh:
            return TelecomDB.model_validate(tomllib.load(fh)).model_dump(mode="json")
    return json.load(open(path) if path else sys.stdin)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    full = sub.add_parser("full", help="transform a whole source DB")
    full.add_argument("source", nargs="?", help="source db.toml / db.json (default: stdin)")
    full.add_argument("--in", dest="source_flag")
    full.add_argument("--db", dest="source_flag")
    full.add_argument("--schema")
    full.add_argument("--out")
    args = ap.parse_args()

    raw = _load_source(args.source or args.source_flag)
    schema = json.load(open(args.schema)) if args.schema else _default_schema()
    print("collections (output <- source rows):", file=sys.stderr)
    result = transform_db(raw, schema=schema, report=True)
    errors = validate(result, schema)
    for e in errors[:20]:
        print(f"  ! {e}", file=sys.stderr)
    assert not errors, f"{len(errors)} validation errors; refusing to write"
    print("  ✅ 0 schema errors, all primary keys unique", file=sys.stderr)

    text = json.dumps(result, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
