#!/usr/bin/env python3
"""Round-trip and coverage checks for the telecom overlay (spec §4.2).

    uv run --extra explore --with pytest python -m pytest eval-skills/tau2-telecom_261022-073958/test_transform.py -q

``reverse_db(transform_db(db), base=db) == db`` on the real DB and on every smoke task's S0, the
§4.2 minimum fields restored from the sim (not from ``base``), the seed valid under the pinned
``schema.json``, and each way the sim state can be unmappable raising instead of being papered over.
"""

import copy
import json
import pathlib
import sys

import jsonschema
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent))

from transform import reverse_db, transform_db  # noqa: E402

SCHEMA = json.loads((pathlib.Path(__file__).parent / "schema.json").read_text())


@pytest.fixture(scope="module")
def db() -> dict:
    from tau2.domains.telecom.data_model import TelecomDB
    from tau2.domains.telecom.utils import TELECOM_DB_PATH

    return TelecomDB.load(TELECOM_DB_PATH).model_dump(mode="json")


def _by(rows: list[dict], key: str, value: str) -> dict:
    return next(r for r in rows if r[key] == value)


def test_roundtrip_real_db(db):
    assert reverse_db(transform_db(db, schema=SCHEMA), base=db) == db


@pytest.mark.slow
def test_roundtrip_smoke_s0():
    from simulation_evaluation.tau2_kit.telecom.replay import build_env
    from simulation_evaluation.tau2_kit.telecom.tasks import smoke_tasks

    for t in smoke_tasks():
        s0 = build_env(t).tools.db.model_dump(mode="json")
        assert reverse_db(transform_db(s0, schema=SCHEMA), base=s0) == s0, t.id


def test_default_schema_is_the_pinned_one(db):
    # state_transform.transform_real_state calls transform_db(state) with no schema
    assert transform_db(db) == transform_db(db, schema=SCHEMA)
    assert reverse_db(transform_db(db), base=db) == db


def _scrambled(db: dict) -> dict:
    s = copy.deepcopy(db)
    for line in s["lines"]:
        line["status"] = "Closed" if line["status"] != "Closed" else "Active"
        line["roaming_enabled"] = not line["roaming_enabled"]
        line["plan_id"] = "P1001" if line["plan_id"] != "P1001" else "P1002"
        line["data_used_gb"] += 7.5
        line["data_refueling_gb"] += 2.5
    for plan in s["plans"]:
        plan["data_limit_gb"] += 11.0
    for bill in s["bills"]:
        bill["status"] = "Disputed" if bill["status"] != "Disputed" else "Paid"
        bill["total_due"] += 13.0
    for c in s["customers"]:
        c["line_ids"] = list(reversed(c["line_ids"])) + ["L9999"]
        c["bill_ids"] = c["bill_ids"] + ["B9999"]
        c["phone_number"] = "555-000-0000"
    return s


def test_minimum_fields_modeled(db):
    scrambled = _scrambled(db)
    back = reverse_db(transform_db(db, schema=SCHEMA), base=scrambled)
    fields = {
        "lines": ("line_id", ["status", "roaming_enabled", "plan_id", "data_used_gb", "data_refueling_gb"]),
        "plans": ("plan_id", ["data_limit_gb"]),
        "bills": ("bill_id", ["status", "total_due"]),
        "customers": ("customer_id", ["line_ids", "bill_ids", "phone_number"]),
    }
    for table, (pk, names) in fields.items():
        for rec in db[table]:
            got = _by(back[table], pk, rec[pk])
            for f in names:
                assert got[f] == rec[f], (table, rec[pk], f)


def test_seed_validates(db):
    jsonschema.Draft202012Validator(SCHEMA).validate(transform_db(db, schema=SCHEMA))


def _nullable_fields() -> set[tuple[str, str]]:
    """(store, field) pairs whose schema property admits null (this generation stamps the spec's
    nullable fields; the earlier one admitted none)."""
    refs = {store: p["items"]["$ref"].rsplit("/", 1)[-1] for store, p in SCHEMA["properties"].items()}
    return {
        (store, f)
        for store, d in refs.items()
        for f, prop in SCHEMA["$defs"][d]["properties"].items()
        if "null" in json.dumps(prop)
    }


def test_none_kept_only_where_schema_admits_null(db):
    seed = transform_db(db, schema=SCHEMA)
    nullable = _nullable_fields()
    assert ("lines", "suspension_start_date") in nullable
    for store, rows in seed.items():
        for r in rows:
            for f, v in r.items():
                assert v is not None or (store, f) in nullable, (store, f)
    # A nullable field's None is sent as null, so the sim can hold "not suspended".
    assert db["lines"][0]["suspension_start_date"] is None
    assert _by(seed["lines"], "line_id", db["lines"][0]["line_id"])["suspension_start_date"] is None


def test_sim_writes_come_through(db):
    seed = transform_db(db, schema=SCHEMA)
    _by(seed["lines"], "line_id", "L1001").update(status="Suspended", suspension_start_date="2025-02-01")
    back = reverse_db(seed, base=db)
    line = _by(back["lines"], "line_id", "L1001")
    assert line["status"] == "Suspended" and line["suspension_start_date"] == "2025-02-01"


def test_sim_cleared_optional_field_becomes_none(db):
    seed = transform_db(db, schema=SCHEMA)
    del _by(seed["lines"], "line_id", "L1001")["contract_end_date"]
    assert _by(reverse_db(seed, base=db)["lines"], "line_id", "L1001")["contract_end_date"] is None


def test_record_removed_by_sim_is_removed(db):
    seed = transform_db(db, schema=SCHEMA)
    seed["lines"] = [r for r in seed["lines"] if r["line_id"] != "L1002"]
    back = reverse_db(seed, base=db)
    assert [r["line_id"] for r in back["lines"]] == [r["line_id"] for r in db["lines"] if r["line_id"] != "L1002"]


def test_record_added_by_sim_is_mapped(db):
    seed = transform_db(db, schema=SCHEMA)
    seed["lines"].append({"line_id": "L9001", "phone_number": "555-999-0001", "plan_id": "P1001",
                          "status": "Active"})
    back = reverse_db(seed, base=db)
    new = back["lines"][-1]
    assert new["line_id"] == "L9001" and new["status"] == "Active"
    assert new["data_used_gb"] == 0.0 and new["roaming_enabled"] is False  # model defaults


def test_added_record_missing_required_field_raises(db):
    seed = transform_db(db, schema=SCHEMA)
    seed["plans"].append({"plan_id": "P9001", "name": "X"})  # no data_limit_gb / prices
    with pytest.raises(Exception) as e:
        reverse_db(seed, base=db)
    assert isinstance(e.value, (KeyError, ValueError))  # pydantic ValidationError is a ValueError


def test_bad_enum_raises(db):
    from pydantic import ValidationError

    seed = transform_db(db, schema=SCHEMA)
    seed["lines"][0]["status"] = "Frozen"
    with pytest.raises(ValidationError):
        reverse_db(seed, base=db)


def test_dropped_required_field_raises(db):
    seed = transform_db(db, schema=SCHEMA)
    del seed["lines"][0]["plan_id"]  # required, no default: never filled from base
    with pytest.raises(KeyError):
        reverse_db(seed, base=db)


@pytest.mark.parametrize("table,pk,key,field", [
    ("lines", "line_id", "L1001", "status"),
    ("lines", "line_id", "L1001", "roaming_enabled"),
    ("lines", "line_id", "L1001", "data_used_gb"),
    ("lines", "line_id", "L1001", "data_refueling_gb"),
    ("bills", "bill_id", "B1001", "status"),
    ("customers", "customer_id", "C1001", "line_ids"),
    ("customers", "customer_id", "C1001", "bill_ids"),
])
def test_matched_record_dropping_non_none_default_field_raises(db, table, pk, key, field):
    """transform_db never omits these (never None), so absence is sim corruption, not a default."""
    seed = transform_db(db, schema=SCHEMA)
    del _by(seed[table], pk, key)[field]
    with pytest.raises(KeyError) as e:
        reverse_db(seed, base=db)
    msg = str(e.value)
    assert table in msg and key in msg and field in msg


def test_matched_record_dropping_none_default_field_is_none(db):
    seed = transform_db(db, schema=SCHEMA)
    rec = next(r for r in db["lines"] if r["suspension_start_date"] is not None)
    del _by(seed["lines"], "line_id", rec["line_id"])["suspension_start_date"]
    back = _by(reverse_db(seed, base=db)["lines"], "line_id", rec["line_id"])
    assert back["suspension_start_date"] is None


def test_missing_store_raises(db):
    seed = transform_db(db, schema=SCHEMA)
    del seed["plans"]
    with pytest.raises(KeyError):
        reverse_db(seed, base=db)


def test_unknown_store_raises(db):
    seed = transform_db(db, schema=SCHEMA)
    seed["payments"] = []
    with pytest.raises(ValueError):
        reverse_db(seed, base=db)


def test_duplicate_primary_key_raises(db):
    seed = transform_db(db, schema=SCHEMA)
    seed["bills"].append(dict(seed["bills"][0]))
    with pytest.raises(ValueError):
        reverse_db(seed, base=db)


@pytest.mark.parametrize("bad", [None, "L1002"])
def test_non_dict_record_raises_value_error(db, bad):
    seed = transform_db(db, schema=SCHEMA)
    seed["lines"].append(bad)
    with pytest.raises(ValueError):
        reverse_db(seed, base=db)


def test_record_missing_primary_key_raises_value_error(db):
    seed = transform_db(db, schema=SCHEMA)
    rec = dict(seed["lines"][0])
    del rec["line_id"]
    seed["lines"][0] = rec
    with pytest.raises(ValueError):
        reverse_db(seed, base=db)


def test_unhashable_primary_key_raises_value_error(db):
    seed = transform_db(db, schema=SCHEMA)
    seed["lines"][0] = {**seed["lines"][0], "line_id": ["L1"]}
    with pytest.raises(ValueError):
        reverse_db(seed, base=db)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
