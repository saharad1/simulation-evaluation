#!/usr/bin/env python3
"""Gate 1 for a telecom generation: which ``TelecomDB`` fields does the sim actually model?

    uv run --extra explore python scripts/telecom/check_generation.py tau2-telecom_<stamp>

Name-agnostic: a field counts as *modeled* when it survives the overlay's round trip through
the sim shape, whatever the schema calls it. For each table/field we scramble the value in
``base`` (rotate it across the table's records; a field constant over all records is flipped /
shifted instead) and run ``reverse_db(transform_db(db), base=scrambled)``. A modeled field comes
back from the sim seed and so restores ``db``'s value; an unmodeled one keeps the scrambled base
value. A primary key counts as modeled when its table is (records are matched by it).

Prints the coverage table (every table/field) and exits 1 if any spec §4.2 minimum field is not
modeled. ``modeled_fields(skill)`` is the importable form (used by the telecom replay).
"""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

from simulation_evaluation.tau2_kit.eval.state_transform import skill_dir

#: Spec §4.2 / task-4 brief: what tau2's sync and agent-side assertions need from the sim.
MINIMUM: dict[str, set[str]] = {
    "lines": {"status", "roaming_enabled", "plan_id", "data_used_gb", "data_refueling_gb"},
    "plans": {"data_limit_gb"},
    "bills": {"status", "total_due"},
    "customers": {"line_ids", "bill_ids", "phone_number"},
}

TABLE_PK = {
    "plans": "plan_id",
    "customers": "customer_id",
    "lines": "line_id",
    "bills": "bill_id",
    "devices": "device_id",
}


def real_db() -> dict:
    from tau2.domains.telecom.data_model import TelecomDB
    from tau2.domains.telecom.utils import TELECOM_DB_PATH

    return TelecomDB.load(TELECOM_DB_PATH).model_dump(mode="json")


def _load_overlay(folder: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"_telecom_overlay_{folder.name}", folder / "transform.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fallback(value):
    """A different value of the same type, for a field constant across all records."""
    if isinstance(value, bool):
        return not value
    if isinstance(value, (int, float)):
        return value + 1.5
    if isinstance(value, str):
        return value + "-scrambled"
    raise ValueError(f"cannot scramble constant value {value!r}")


def scramble(db: dict, table: str, field: str) -> tuple[dict, list[int]]:
    """``db`` with ``table[*].field`` changed; returns it and the indices that changed."""
    rows = db[table]
    vals = [r[field] for r in rows]
    out = copy.deepcopy(db)
    if len({json.dumps(v, sort_keys=True) for v in vals}) > 1:
        new = vals[1:] + vals[:1]
    else:
        new = [_fallback(v) for v in vals]
    changed = []
    for i, v in enumerate(new):
        out[table][i][field] = v
        if v != vals[i]:
            changed.append(i)
    return out, changed


def modeled_fields_at(folder: Path, db: dict | None = None) -> dict[str, set[str]]:
    """``{table: modeled field names}`` for the overlay in ``folder`` (every table listed)."""
    overlay = _load_overlay(folder)
    schema = json.loads((folder / "schema.json").read_text())
    db = db if db is not None else real_db()
    seed = overlay.transform_db(db, schema=schema)
    out: dict[str, set[str]] = {t: set() for t in TABLE_PK}
    for table, pk in TABLE_PK.items():
        for field in db[table][0]:
            if field == pk:
                continue
            scrambled, changed = scramble(db, table, field)
            try:
                back = overlay.reverse_db(seed, base=scrambled, schema=schema)
            except Exception:  # noqa: BLE001 - an unmappable scramble is "not restored"
                continue
            if all(back[table][i][field] == db[table][i][field] for i in changed):
                out[table].add(field)
        if out[table]:
            out[table].add(pk)
    return out


def modeled_fields(skill: str) -> dict[str, set[str]]:
    """``{TelecomDB table: field names the sim models}`` for an overlay skill name."""
    folder = skill_dir(skill)
    if folder is None:
        raise FileNotFoundError(f"no eval overlay for {skill!r}")
    return modeled_fields_at(folder)


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    arg = argv[0]
    folder = Path(arg) if Path(arg).is_dir() else skill_dir(arg)
    if folder is None:
        print(f"no eval overlay for {arg!r}", file=sys.stderr)
        return 2
    db = real_db()
    modeled = modeled_fields_at(folder, db)

    missing: list[str] = []
    print(f"{'table':10} {'field':32} {'modeled':8} minimum")
    for table in TABLE_PK:
        for field in db[table][0]:
            is_min = field in MINIMUM.get(table, set())
            ok = field in modeled[table]
            if is_min and not ok:
                missing.append(f"{table}.{field}")
            print(f"{table:10} {field:32} {'yes' if ok else 'NO':8} {'*' if is_min else ''}")
    total = sum(len(db[t][0]) for t in TABLE_PK)
    have = sum(len(v) for v in modeled.values())
    print(f"\n{have}/{total} TelecomDB fields modeled; "
          f"tables modeled: {sorted(t for t, v in modeled.items() if v)}")
    if missing:
        print(f"GATE 1 FAIL — minimum fields not modeled: {', '.join(missing)}")
        return 1
    print("GATE 1 PASS — every minimum field is modeled")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
