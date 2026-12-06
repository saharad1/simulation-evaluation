#!/usr/bin/env python3
"""Checks for the branches real source data does not exercise.

    python test_transform.py     # or: pytest test_transform.py

The full-db path is already gated by `transform.py`'s own schema validation on every
`just regen-db`. What that cannot cover is the 2026-09-06 schema's omit-nulls rule:
no source order is pre-cancelled, so the passthrough half of the optional-field
branch never runs against real data. If that branch inverts, `regen-db` still passes
and the seed silently loses a stated field.
"""

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))

from transform import (  # noqa: E402
    collect_payment_methods,
    collect_trackings,
    flatten_items,
    transform_order,
    validate,
)

SCHEMA = json.loads((pathlib.Path(__file__).parent / "schema.json").read_text())

BARE_ORDER = {
    "order_id": "#W1",
    "user_id": "u1",
    "address": {"city": "Springfield"},
    "items": [],
    "status": "pending",
    "fulfillments": [],
    "payment_history": [],
}


def test_optional_fields_omitted_not_nulled():
    """`null` is invalid under the new schema, so an absent field must stay absent."""
    out = transform_order(dict(BARE_ORDER))
    for f in ("cancel_reason", "return_items", "exchange_price_difference"):
        assert f not in out, f"{f} was emitted; schema forbids null and it has no value"
    assert None not in out.values()


def test_optional_fields_passed_through_when_present():
    """A pre-cancelled source order must keep its value — omission is for absence only."""
    out = transform_order({**BARE_ORDER, "cancel_reason": "ordered by mistake",
                           "return_items": ["i1"]})
    assert out["cancel_reason"] == "ordered by mistake"
    assert out["return_items"] == ["i1"]


def test_explicit_null_is_dropped():
    """A source null must not survive into the seed as null."""
    out = transform_order({**BARE_ORDER, "cancel_reason": None})
    assert "cancel_reason" not in out


def test_payment_methods_are_identity_only():
    """additionalProperties:false forbids source/brand/last_four/balance — see note 1."""
    rows = collect_payment_methods([
        {"payment_methods": {"gift_card_1": {"id": "gift_card_1", "source": "gift_card",
                                             "balance": 50.0}}}
    ])
    assert rows == [{"payment_method_id": "gift_card_1"}]


def test_payment_methods_deduped_across_users():
    rows = collect_payment_methods([
        {"payment_methods": {"pp_1": {"id": "pp_1", "source": "paypal"}}},
        {"payment_methods": {"pp_1": {"id": "pp_1", "source": "paypal"}}},
    ])
    assert len(rows) == 1


def test_items_take_product_id_and_name_from_parent():
    """The variant leaf carries neither; both are new in the 2026-09-06 schema."""
    rows = flatten_items([
        {"product_id": "p1", "name": "T-Shirt",
         "variants": {"i1": {"item_id": "i1", "available": True, "price": 1.0,
                             "options": {"color": "blue"}}}}
    ])
    assert rows[0]["product_id"] == "p1" and rows[0]["name"] == "T-Shirt"


def test_items_omit_absent_parent_fields():
    """A product without a name yields a row without one, not a fabricated value."""
    rows = flatten_items([
        {"variants": {"i1": {"item_id": "i1", "available": False, "price": 2.0}}}
    ])
    assert "name" not in rows[0] and "product_id" not in rows[0]


def test_trackings_flatten_fulfillments():
    rows = collect_trackings([
        {"fulfillments": [{"tracking_id": ["t1"], "item_ids": ["i1", "i2"]}]},
        {"fulfillments": []},
    ])
    assert rows == [{"tracking_id": ["t1"], "item_ids": ["i1", "i2"]}]


def test_validate_survives_array_primary_key():
    """Tracking's pk is a list (note 2) — the uniqueness guard must compare, not raise."""
    dupe = {"tracking_id": ["t1"], "item_ids": []}
    errors = validate(
        {"users": [], "orders": [], "products": [], "items": [],
         "payment_methods": [], "trackings": [dupe, dict(dupe)]},
        SCHEMA,
    )
    assert any("not unique" in e for e in errors), errors


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"  ok  {fn.__name__}")
    print(f"✅ {len(fns)} checks passed")
