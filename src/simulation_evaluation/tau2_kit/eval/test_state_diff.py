"""
Unit tests for state_diff — pure, no tau2 / MCP / harness needed.

Run:  python -m simulation_evaluation.tau2_kit.eval.test_state_diff
"""

from __future__ import annotations

import math

from .state_diff import (
    _canon, _equal, _forced_content, _leaf_counts, _leaf_map, _leaf_total, _list_key, _quantize_floats,
    _score_key, _similarity, build_findings,
    classify_residuals, db_hash, diff_states, directional_diff, match_and_remap, verdict,
)

PK = {"users": "user_id", "reservations": "reservation_id", "orders": "order_id"}


def test_identical_is_perfect():
    w = {"users": [{"user_id": "u1", "name": "Mia", "tier": "gold"}]}
    d = diff_states(w, {"users": [{"user_id": "u1", "name": "Mia", "tier": "gold"}]}, PK)
    assert d["overall"]["entity"]["f1"] == 1.0
    assert d["overall"]["field_accuracy"] == 1.0
    assert d["per_store"]["users"]["missing"] == []
    assert d["per_store"]["users"]["spurious"] == []


def test_changed_field_drops_accuracy():
    real = {"users": [{"user_id": "u1", "name": "Mia", "tier": "gold"}]}
    sim = {"users": [{"user_id": "u1", "name": "Mia", "tier": "silver"}]}
    d = diff_states(real, sim, PK)
    assert d["overall"]["entity"]["f1"] == 1.0            # entity still matches
    # 1 of 2 CONTENT cells differs (the pk user_id is identity, not a content cell — excluded).
    assert abs(d["overall"]["field_accuracy"] - 1 / 2) < 1e-9
    assert d["per_store"]["users"]["mismatches"] == [
        {"pk": "u1", "field": "tier", "cat": "wrong", "real": "gold", "sim": "silver"}
    ]


def test_field_recall_penalizes_dropped_entity():
    # THE selection-bias case: the sim drops a whole entity. Conditional field_accuracy is blind
    # to it (1.0 — the surviving record is perfect), but the UNCONDITIONAL field_recall must fall,
    # because the dropped entity's cells are real content the sim failed to reproduce.
    real = {"users": [{"user_id": "u1", "name": "Mia", "tier": "gold"},
                      {"user_id": "u2", "name": "Bob", "tier": "silver"}]}
    sim = {"users": [{"user_id": "u1", "name": "Mia", "tier": "gold"}]}  # u2 dropped
    o = diff_states(real, sim, PK)["overall"]
    assert o["field_accuracy"] == 1.0          # conditional: the matched record is perfect
    assert o["field_recall"] == 0.5            # 2 correct of 4 real cells (u2's 2 cells lost)
    assert o["field_precision"] == 1.0         # every sim cell is correct
    assert abs(o["field_f1"] - 2 / 3) < 1e-9


def test_field_precision_penalizes_fabricated_entity():
    # Mirror image: the sim invents an entity. Recall is perfect (nothing real was missed) but
    # precision falls — the fabricated cells are unsupported content.
    real = {"users": [{"user_id": "u1", "name": "Mia", "tier": "gold"}]}
    sim = {"users": [{"user_id": "u1", "name": "Mia", "tier": "gold"},
                     {"user_id": "u9", "name": "X", "tier": "bronze"}]}  # fabricated
    o = diff_states(real, sim, PK)["overall"]
    assert o["field_recall"] == 1.0
    assert o["field_precision"] == 0.5         # 2 correct of 4 sim cells
    assert o["field_accuracy"] == 1.0          # conditional: blind to the fabrication too


def test_one_sided_field_on_matched_lowers_recall_and_precision():
    # A field present on only one side of a MATCHED pair is never correct: a real-only field
    # lowers recall (missing content); a sim-only field lowers precision (fabricated content).
    real = {"users": [{"user_id": "u1", "name": "Mia", "tier": "gold", "only_real": 1}]}
    sim = {"users": [{"user_id": "u1", "name": "Mia", "tier": "gold", "only_sim": 2}]}
    o = diff_states(real, sim, PK)["overall"]
    assert abs(o["field_recall"] - 2 / 3) < 1e-9      # 2 correct of 3 real cells
    assert abs(o["field_precision"] - 2 / 3) < 1e-9   # 2 correct of 3 sim cells
    assert o["mismatched_fields"] == 2                # only_real + only_sim, both bad


def test_field_macro_differs_from_micro():
    # macro = mean of per-(store,field) accuracy; micro = pooled over cells. They diverge when
    # fields have unequal prevalence. Here field `a` (3 entities, mostly wrong) vs `b` (1 entity,
    # wrong): micro is dominated by `a`'s prevalence, macro weights the two fields equally.
    real = {"users": [{"user_id": "u1", "a": 1}, {"user_id": "u2", "a": 1},
                      {"user_id": "u3", "a": 1, "b": 1}]}
    sim = {"users": [{"user_id": "u1", "a": 9}, {"user_id": "u2", "a": 9},
                     {"user_id": "u3", "a": 1, "b": 9}]}
    o = diff_states(real, sim, PK)["overall"]
    assert abs(o["field_accuracy"] - 0.25) < 1e-9        # micro: 1 correct (u3.a) of 4 cells
    assert abs(o["field_accuracy_macro"] - 1 / 6) < 1e-9  # macro: mean(a=1/3, b=0)
    bf = diff_states(real, sim, PK)["per_store"]["users"]["field"]["by_field"]
    assert bf["a"] == {"correct": 1, "wrong": 2, "missing": 0, "extra": 0,
                       "compared": 3, "bad": 2, "accuracy": 1 / 3, "kind": "scalar"}
    assert bf["b"] == {"correct": 0, "wrong": 1, "missing": 0, "extra": 0,
                       "compared": 1, "bad": 1, "accuracy": 0.0, "kind": "scalar"}


def test_bad_by_kind_tags_nested_vs_scalar():
    # Every bad cell is tagged scalar / list / dict — the signal for whether whole-field
    # comparison is under-resolving nested content (→ leaf-level would help) or not.
    real = {"users": [{"user_id": "u1", "name": "Mia", "tags": ["x"], "meta": {"k": 1}}]}
    sim = {"users": [{"user_id": "u1", "name": "Bob", "tags": ["y"], "meta": {"k": 2}}]}
    o = diff_states(real, sim, PK)["overall"]
    assert o["bad_by_kind"] == {"scalar": 1, "list": 1, "dict": 1}


def test_missing_and_spurious_entities():
    real = {"reservations": [{"reservation_id": "r1"}, {"reservation_id": "r2"}]}
    sim = {"reservations": [{"reservation_id": "r1"}, {"reservation_id": "r9"}]}
    d = diff_states(real, sim, PK)
    st = d["per_store"]["reservations"]
    assert st["missing"] == ["r2"] and st["spurious"] == ["r9"]
    assert st["entity"]["precision"] == 0.5 and st["entity"]["recall"] == 0.5


def test_dict_keyed_store_matches_list():
    as_list = {"users": [{"user_id": "u1", "name": "Mia"}]}
    as_dict = {"users": {"u1": {"user_id": "u1", "name": "Mia"}}}
    d = diff_states(as_list, as_dict, PK)
    assert d["overall"]["entity"]["f1"] == 1.0 and d["overall"]["field_accuracy"] == 1.0


def test_list_field_order_insensitive():
    real = {"users": [{"user_id": "u1", "payment_ids": ["a", "b"]}]}
    sim = {"users": [{"user_id": "u1", "payment_ids": ["b", "a"]}]}
    assert diff_states(real, sim, PK)["overall"]["field_accuracy"] == 1.0


def test_list_of_dicts_key_order_insensitive():
    # The sim emits reservation flights with a different key order than the real env.
    # Same content → must NOT be flagged as a mismatch (regression: repr-based sort was
    # key-order-sensitive and produced false divergence on reservation.flights).
    real = {"reservations": [{"reservation_id": "r1", "flights": [
        {"flight_number": "HAT1", "origin": "JFK", "destination": "LAX", "price": 100},
        {"flight_number": "HAT2", "origin": "LAX", "destination": "JFK", "price": 120},
    ]}]}
    sim = {"reservations": [{"reservation_id": "r1", "flights": [
        {"origin": "LAX", "destination": "JFK", "flight_number": "HAT2", "price": 120},
        {"origin": "JFK", "destination": "LAX", "flight_number": "HAT1", "price": 100},
    ]}]}
    d = diff_states(real, sim, PK)
    assert d["overall"]["field_accuracy"] == 1.0
    assert d["per_store"]["reservations"]["mismatches"] == []


def test_nested_list_inside_dict_order_insensitive():
    # Retail: a fulfillment's item_ids / tracking_id are sets — element order is benign.
    # Regression: top-level-only canonicalization flagged a reorder of these inner lists
    # as a field mismatch. Deep canonicalization must treat them as equal.
    real = {"orders": [{"order_id": "#1", "fulfillments": [
        {"tracking_id": ["t1"], "item_ids": ["i1", "i2", "i3"]}]}]}
    sim = {"orders": [{"order_id": "#1", "fulfillments": [
        {"tracking_id": ["t1"], "item_ids": ["i3", "i1", "i2"]}]}]}
    d = diff_states(real, sim, PK)
    assert d["overall"]["field_accuracy"] == 1.0
    assert d["per_store"]["orders"]["mismatches"] == []


def test_db_hash_order_insensitive_matches_diff():
    # The canonical hash must agree with the diff: identical-up-to-list-order → SAME hash
    # (this is the retail "task 2" false-negative the order-sensitive hash produced).
    real = {"orders": [{"order_id": "#1", "return_items": ["a", "b", "c"]}],
            "users": [{"user_id": "u1", "orders": ["#1", "#2"]}]}
    sim = {"orders": [{"order_id": "#1", "return_items": ["c", "a", "b"]}],
           "users": [{"user_id": "u1", "orders": ["#2", "#1"]}]}
    assert db_hash(real) == db_hash(sim)                       # order-insensitive
    ov = diff_states(real, sim, PK)["overall"]
    assert ov["mismatched_fields"] == 0 and ov["missing"] == 0 and ov["spurious"] == 0


def test_db_hash_catches_real_content_difference():
    # A genuine content difference (extra payment line) must still break the hash AND the
    # diff — the canonical form fixes ordering, it does not hide real divergence.
    real = {"orders": [{"order_id": "#1", "payment_history": [{"amount": 50}]}]}
    sim = {"orders": [{"order_id": "#1", "payment_history": [{"amount": 50}, {"amount": -5}]}]}
    assert db_hash(real) != db_hash(sim)
    assert diff_states(real, sim, PK)["overall"]["mismatched_fields"] == 1


def test_db_hash_match_iff_diff_clean():
    # The invariant the whole eval relies on: hash match  <=>  diff finds no divergence.
    base = {"orders": [{"order_id": "#1", "status": "delivered", "items": ["i1"]}]}
    same = {"orders": [{"order_id": "#1", "status": "delivered", "items": ["i1"]}]}
    diff = {"orders": [{"order_id": "#1", "status": "cancelled", "items": ["i1"]}]}
    for other, expect_match in ((same, True), (diff, False)):
        ov = diff_states(base, other, PK)["overall"]
        clean = ov["mismatched_fields"] == 0 and ov["missing"] == 0 and ov["spurious"] == 0
        assert (db_hash(base) == db_hash(other)) == clean == expect_match


def test_created_entity_different_id_reconciled():
    # The same created reservation gets a different pk on each side (real: HATHAT assigned by
    # tau2's internal rule, sim: R7X9Q2 invented by the world model), and the owner references
    # it. match_and_remap must pair them by content and rewrite the sim id EVERYWHERE (store
    # key, pk field, and the user.reservations reference) so the diff sees one matched entity
    # — not missing+spurious plus a false field mismatch on the user.
    real = {
        "reservations": {"HATHAT": {"reservation_id": "HATHAT", "destination": "ATL"}},
        "users": {"u1": {"user_id": "u1", "reservations": ["OLD1", "HATHAT"]}},
    }
    sim = {
        "reservations": {"R7X9Q2": {"reservation_id": "R7X9Q2", "destination": "ATL"}},
        "users": {"u1": {"user_id": "u1", "reservations": ["OLD1", "R7X9Q2"]}},
    }
    sim_canon, id_map = match_and_remap(real, sim, PK)
    assert id_map == {"R7X9Q2": "HATHAT"}
    d = diff_states(real, sim_canon, PK)
    assert d["overall"]["missing"] == 0 and d["overall"]["spurious"] == 0
    assert d["overall"]["mismatched_fields"] == 0        # the user.reservations ref lines up too
    assert d["overall"]["field_accuracy"] == 1.0
    assert db_hash(real) == db_hash(sim_canon)           # id-reconciled worlds are identical


def test_genuine_new_entity_not_reconciled():
    # A sim reservation whose CONTENT differs from the real one must NOT be matched away —
    # remap only equates content-identical entities, so a real divergence still surfaces.
    real = {"reservations": {"HATHAT": {"reservation_id": "HATHAT", "destination": "ATL"}}}
    sim = {"reservations": {"R7X9Q2": {"reservation_id": "R7X9Q2", "destination": "LAS"}}}
    sim_canon, id_map = match_and_remap(real, sim, PK)
    assert id_map == {}
    d = diff_states(real, sim_canon, PK)
    assert d["per_store"]["reservations"]["missing"] == ["HATHAT"]
    assert d["per_store"]["reservations"]["spurious"] == ["R7X9Q2"]


def test_created_entity_divergent_pk_and_volatile_reconciled():
    # The realistic airline case: the SAME created reservation diverges on BOTH its pk
    # (HATHAT vs res_001) AND a volatile server-assigned field (created_at: scenario clock
    # vs wall-clock). Dropping only the pk is not enough — the content match must also drop
    # the volatile field, else the pair never matches. With ignore set, they reconcile and
    # the created_at difference is excluded from scoring.
    ig = {"reservations": {"created_at"}}
    real = {"reservations": {"HATHAT": {
        "reservation_id": "HATHAT", "destination": "ATL", "created_at": "2024-05-15T15:00:00"}}}
    sim = {"reservations": {"res_001": {
        "reservation_id": "res_001", "destination": "ATL", "created_at": "2026-06-25T00:00:00"}}}
    sim_canon, id_map = match_and_remap(real, sim, PK, ig)
    assert id_map == {"res_001": "HATHAT"}
    d = diff_states(real, sim_canon, PK, ig)
    assert d["overall"]["missing"] == 0 and d["overall"]["spurious"] == 0
    assert d["overall"]["mismatched_fields"] == 0        # created_at excluded, not a mismatch


def test_volatile_field_not_reconciled_without_ignore():
    # Same pair, but WITHOUT declaring created_at volatile: the content match must fail
    # (they genuinely differ on created_at), so the fix stays conservative — no false match.
    real = {"reservations": {"HATHAT": {"reservation_id": "HATHAT", "created_at": "2024-05-15T15:00:00"}}}
    sim = {"reservations": {"res_001": {"reservation_id": "res_001", "created_at": "2026-06-25T00:00:00"}}}
    _, id_map = match_and_remap(real, sim, PK)  # no ignore
    assert id_map == {}


def test_volatile_field_excluded_from_field_accuracy():
    # An ALREADY-matched entity that differs only in a volatile field scores a perfect
    # field accuracy when that field is ignored (it is dropped from the denominator).
    ig = {"users": {"last_seen"}}
    real = {"users": [{"user_id": "u1", "name": "Mia", "last_seen": "2024-01-01"}]}
    sim = {"users": [{"user_id": "u1", "name": "Mia", "last_seen": "2026-06-25"}]}
    d = diff_states(real, sim, PK, ig)
    assert d["overall"]["field_accuracy"] == 1.0
    assert d["per_store"]["users"]["mismatches"] == []


def test_remap_noop_when_ids_already_agree():
    # When both sides already share the pk (existing entity modified, or ids coincide), there
    # is nothing to reconcile: id_map is empty and the sim state is returned unchanged.
    real = {"reservations": {"r1": {"reservation_id": "r1", "destination": "ATL"}}}
    sim = {"reservations": {"r1": {"reservation_id": "r1", "destination": "LAS"}}}
    sim_canon, id_map = match_and_remap(real, sim, PK)
    assert id_map == {} and sim_canon == sim


def test_verdict_two_way():
    # faithful = no residual; diverged = any residual. The hash is NOT a third verdict: a clean
    # diff reads faithful either way, and the hash bit is reported separately (it is what the
    # `tasks_faithful_not_hashed` provenance counter and identity_check read).
    clean = diff_states({"users": [{"user_id": "u1", "n": 1}]}, {"users": [{"user_id": "u1", "n": 1}]}, PK)
    assert verdict(clean, db_hash_match=True) == "faithful"
    assert verdict(clean, db_hash_match=False) == "faithful"
    dirty = diff_states({"users": [{"user_id": "u1", "n": 1}]}, {"users": [{"user_id": "u1", "n": 2}]}, PK)
    assert verdict(dirty, db_hash_match=False) == "diverged"
    # The two can never contradict: a hash match with a residual is a scorer bug, not a verdict.
    # Plain try/except, not pytest.raises — this module runs under its own `_run` with no pytest.
    # The result is recorded in a flag rather than raised inside the handler, so `_run` reports a
    # FAIL (it catches AssertionError) instead of the exception escaping and killing the whole run.
    caught = False
    try:
        verdict(dirty, db_hash_match=True)
    except AssertionError:
        caught = True
    assert caught, "verdict accepted a hash match alongside a residual"


def test_classify_residuals_by_failure_mode():
    # real is the oracle for which stores the actions legitimately wrote. A spurious entity in
    # a store real wrote = extra-write; in a store real never wrote = fabricated (write-on-read).
    pk = {"reservations": "reservation_id", "flights": "flight_key"}
    real = {"reservations": [{"reservation_id": "HATHAT"}, {"reservation_id": "DROP1"}],
            "flights": [{"flight_key": "F1"}]}
    sim = {"reservations": [{"reservation_id": "HATHAT"}, {"reservation_id": "res_x"}],
           "flights": [{"flight_key": "F1"}, {"flight_key": "F9"}]}
    d = diff_states(real, sim, pk)
    classes = classify_residuals(d, real_wrote_stores={"reservations"})  # real never wrote flights
    assert classes["extra_write"] == 1     # res_x: spurious in a store real wrote
    assert classes["fabricated"] == 1      # F9: spurious in flights, real never wrote there
    assert classes["dropped"] == 1         # DROP1: real-only reservation the sim missed
    assert classes["per_store"]["flights"]["fabricated"] == ["F9"]
    assert classes["per_store"]["reservations"]["extra_write"] == ["res_x"]


def test_ignored_field_instances_counted():
    # A volatile field excluded from scoring is counted (provenance) and not a mismatch.
    ig = {"users": {"last_seen"}}
    real = {"users": [{"user_id": "u1", "name": "Mia", "last_seen": "2024-01-01"}]}
    sim = {"users": [{"user_id": "u1", "name": "Mia", "last_seen": "2026-06-25"}]}
    d = diff_states(real, sim, PK, ig)
    assert d["overall"]["ignored_field_instances"] == 1
    assert d["overall"]["field_accuracy"] == 1.0
    assert d["overall"]["mismatched_fields"] == 0


def test_fuzzy_match_created_entity_with_one_bad_field():
    # The airline task-8 case: the SAME created reservation gets a different id on each side
    # AND diverges on one real field (flights[].price). Similarity matching must still pair them
    # (most fields agree) so the price surfaces as ONE bad_field on a matched entity — NOT a
    # hidden missing+spurious pair — and the user.reservations reference lines up after remap.
    real = {
        "reservations": {"HATHAT": {"reservation_id": "HATHAT", "user_id": "u1",
                                    "destination": "PHL", "cabin": "economy", "price": 174}},
        "users": {"u1": {"user_id": "u1", "reservations": ["OLD1", "HATHAT"]}},
    }
    sim = {
        "reservations": {"R2001X": {"reservation_id": "R2001X", "user_id": "u1",
                                    "destination": "PHL", "cabin": "economy", "price": 348}},
        "users": {"u1": {"user_id": "u1", "reservations": ["OLD1", "R2001X"]}},
    }
    sim_canon, id_map = match_and_remap(real, sim, PK)          # 4/5 fields agree → 0.8 ≥ 0.5
    assert id_map == {"R2001X": "HATHAT"}
    d = diff_states(real, sim_canon, PK)
    st = d["per_store"]["reservations"]
    assert st["missing"] == [] and st["spurious"] == []        # paired, not drop+extra
    assert st["mismatches"] == [{"pk": "HATHAT", "field": "price", "cat": "wrong", "real": 174, "sim": 348}]
    assert d["per_store"]["users"]["mismatches"] == []         # reservations reference lines up


def test_fuzzy_below_threshold_stays_unmatched():
    # Too little in common (only 1 of 3 fields agrees → 0.33 < 0.5): a genuinely different
    # entity must NOT be matched away (that would MASK a real divergence).
    real = {"reservations": {"HATHAT": {"reservation_id": "HATHAT", "origin": "JFK",
                                        "destination": "LAX", "cabin": "business"}}}
    sim = {"reservations": {"R2": {"reservation_id": "R2", "origin": "SFO",
                                   "destination": "BOS", "cabin": "business"}}}
    _, id_map = match_and_remap(real, sim, PK)
    assert id_map == {}


def test_explicit_null_equals_absent_field():
    # REGRESSION: absent and null are the SAME state (the field has no value) — which one a side
    # emits is a serialization choice, not content. tau2 retail orders carry cancel_reason /
    # return_* / exchange_* as explicit nulls, while a sim's transform.py omits them when unset.
    # Scoring that gap charged 7000 "missing" cells at S0 on a CORRECTLY seeded sim, before any
    # gold action ran — and dragged seed field_recall to 0.55, i.e. the scorer manufactured the
    # divergence rather than measuring one.
    real = {"orders": [{"order_id": "#W1", "status": "pending", "cancel_reason": None,
                        "return_items": None, "exchange_items": None,
                        "exchange_price_difference": None}]}
    sim = {"orders": [{"order_id": "#W1", "status": "pending"}]}
    o = diff_states(real, sim, PK)["overall"]
    assert o["real_cells"] == 1 and o["sim_cells"] == 1   # only `status` is a cell
    assert o["field_missing"] == 0                        # was 4
    assert o["field_recall"] == 1.0                       # was 0.2
    assert o["mismatched_fields"] == 0
    # db_hash must AGREE with the diff (its documented contract: hashes match iff the diff is
    # clean). Scoring null≡absent while hashing bytes broke that — every content metric read 1.0
    # and hash_match still said False, which made 7 byte-identical retail tasks read as
    # non-hash-matching and left the seed gate stuck red on a correctly-seeded sim.
    assert db_hash(real) == db_hash(sim)
    # ...but raw value equality stays STRICT: response_diff's `exact` BIT is _equal BEFORE
    # normalization, so it must still tell "identical bytes" from "equal after null-dropping".
    assert not _equal({"a": None}, {})


def test_missing_value_still_scored_when_other_side_has_one():
    # The guard on the fix above: null/absent equivalence must NOT swallow a real difference. A
    # field the real side gave a VALUE and the sim left unset is genuinely missing content.
    real = {"orders": [{"order_id": "#W1", "status": "cancelled", "cancel_reason": "no longer needed"}]}
    sim = {"orders": [{"order_id": "#W1", "status": "cancelled"}]}          # omitted
    sim_null = {"orders": [{"order_id": "#W1", "status": "cancelled", "cancel_reason": None}]}
    for s in (sim, sim_null):                                              # both read the same
        o = diff_states(real, s, PK)["overall"]
        assert o["real_cells"] == 2                                        # status + cancel_reason
        assert o["field_missing"] == 1                                     # the sim has no value
        assert abs(o["field_recall"] - 0.5) < 1e-9
    # And the reverse direction: a value the SIM invented where real had none is EXTRA, not correct.
    o = diff_states(sim, real, PK)["overall"]
    assert o["field_extra"] == 1
    assert abs(o["field_precision"] - 0.5) < 1e-9


def test_shared_absence_is_not_evidence_of_identity():
    # REGRESSION: two UNRELATED records must not be matched on shared ABSENCE of optional fields.
    # tau2 retail orders carry cancel_reason / return_* / exchange_*, unset on most orders. Those
    # fields read `None == None` on both sides and used to count as agreement, so a toy `ord_001`
    # scored 0.69 against a real `#W1006327` it shares nothing with — clearing the 0.5 threshold.
    # The pair then reported as one MATCHED entity + a pile of bad_field, hiding what it really is
    # (dropped + fabricated) and letting entity R/P look healthy on a run with zero real overlap.
    real = {"orders": {"#W100": {"order_id": "#W100", "user_id": "james_johnson", "status": "pending",
                                 "items": [{"name": "Action Camera"}], "cancel_reason": None,
                                 "return_items": None, "exchange_items": None,
                                 "exchange_new_items": None, "exchange_price_difference": None}}}
    sim = {"orders": {"ord_001": {"order_id": "ord_001", "user_id": "user_001", "status": "delivered",
                                  "items": [{"name": "Blue Tee"}], "cancel_reason": None,
                                  "return_items": None, "exchange_items": None,
                                  "exchange_new_items": None, "exchange_price_difference": None}}}
    # Only the 4 PRESENT-on-a-side fields count, and none agree ⇒ 0.0, far below threshold.
    assert _similarity(sim["orders"]["ord_001"], real["orders"]["#W100"], "order_id") == 0.0
    _, id_map = match_and_remap(real, sim, PK)
    assert id_map == {}                       # unrelated → NOT reconciled
    d = diff_states(real, sim, PK)
    assert d["per_store"]["orders"]["missing"] == ["#W100"]     # correctly reads as dropped
    assert d["per_store"]["orders"]["spurious"] == ["ord_001"]  # ...+ fabricated, not "matched"
    assert d["overall"]["entity"]["recall"] == 0.0              # was 1.0 via the false pair


def test_shared_absence_does_not_block_a_genuine_match():
    # The other direction: absence must not be counted as DISAGREEMENT either. The same created
    # reservation with a divergent env-assigned id, diverging on one field, must still reconcile —
    # the optional fields unset on BOTH sides simply drop out of the denominator.
    real = {"reservations": {"HATHAT": {"reservation_id": "HATHAT", "user_id": "u1", "cabin": "economy",
                                        "flights": [{"f": "HAT1", "price": 100}], "insurance": "yes",
                                        "cancel_reason": None, "note": None}}}
    sim = {"reservations": {"R7X9Q2": {"reservation_id": "R7X9Q2", "user_id": "u1", "cabin": "economy",
                                       "flights": [{"f": "HAT1", "price": 900}], "insurance": "yes",
                                       "cancel_reason": None, "note": None}}}
    # 4 present fields, 3 agree ⇒ 0.75 ≥ 0.5. (Counting the 2 shared-absent fields would inflate
    # this to 0.83 — the point is it clears on real agreement, not on padding.)
    assert abs(_similarity(sim["reservations"]["R7X9Q2"],
                           real["reservations"]["HATHAT"], "reservation_id") - 0.75) < 1e-9
    _, id_map = match_and_remap(real, sim, PK)
    assert id_map == {"R7X9Q2": "HATHAT"}


def test_one_sided_presence_lowers_similarity():
    # A field PRESENT on one side and absent on the other is a real difference: it stays in the
    # denominator and counts as disagreement (it must not be silently dropped along with the
    # both-absent fields, which would let one-sided content inflate a match).
    a = {"id": "s1", "x": 1, "y": 2}
    b = {"id": "r1", "x": 1}
    assert abs(_similarity(a, b, "id") - 0.5) < 1e-9   # x agrees, y one-sided ⇒ 1/2


def test_fuzzy_assignment_picks_best_candidate():
    # One real entity, two sim candidates: the higher-similarity one wins (greedy best-first).
    real = {"reservations": {"HATHAT": {"reservation_id": "HATHAT", "a": 1, "b": 2, "c": 3}}}
    sim = {"reservations": {
        "S_close": {"reservation_id": "S_close", "a": 1, "b": 2, "c": 9},   # 2/3 agree
        "S_far": {"reservation_id": "S_far", "a": 8, "b": 8, "c": 3},       # 1/3 agree
    }}
    _, id_map = match_and_remap(real, sim, PK)
    assert id_map == {"S_close": "HATHAT"}   # S_far left unmatched (→ spurious)


def test_fuzzy_threshold_is_tunable():
    # A stricter threshold refuses a borderline match that the default would accept.
    real = {"reservations": {"HATHAT": {"reservation_id": "HATHAT", "a": 1, "b": 2, "c": 3, "d": 9}}}
    sim = {"reservations": {"R2": {"reservation_id": "R2", "a": 1, "b": 2, "c": 3, "d": 4}}}  # 3/4 = 0.75
    assert match_and_remap(real, sim, PK)[1] == {"R2": "HATHAT"}                 # default 0.5 → match
    assert match_and_remap(real, sim, PK, threshold=0.9)[1] == {}                # 0.75 < 0.9 → no match


def test_directional_diff_renames_only_direction_lists():
    # missing -> only_in_real, spurious -> only_in_sim, in per_store AND overall; scores kept.
    real = {"reservations": [{"reservation_id": "r1"}, {"reservation_id": "r2"}]}
    sim = {"reservations": [{"reservation_id": "r1"}, {"reservation_id": "r9"}]}
    d = diff_states(real, sim, PK)
    dd = directional_diff(d)
    st = dd["per_store"]["reservations"]
    assert st["only_in_real"] == ["r2"] and st["only_in_sim"] == ["r9"]
    assert "missing" not in st and "spurious" not in st
    assert dd["overall"]["only_in_real"] == 1 and dd["overall"]["only_in_sim"] == 1
    assert "missing" not in dd["overall"] and "spurious" not in dd["overall"]
    assert st["entity"]["precision"] == 0.5  # untouched scores pass through
    # the source diff is not mutated
    assert d["per_store"]["reservations"]["missing"] == ["r2"]


def test_build_findings_unifies_directions_and_failures():
    # One booking diverged (dropped HATHAT + extra_write res_x), a fabricated flight, and a
    # bad field — every residual should surface once, direction- and failure-labeled.
    pk = {"reservations": "reservation_id", "flights": "flight_key"}
    real = {"reservations": [{"reservation_id": "HATHAT"}, {"reservation_id": "u1_res", "seat": "12A"}],
            "flights": [{"flight_key": "F1"}]}
    sim = {"reservations": [{"reservation_id": "res_x"}, {"reservation_id": "u1_res", "seat": "9C"}],
           "flights": [{"flight_key": "F1"}, {"flight_key": "F9"}]}
    d = diff_states(real, sim, pk)
    classes = classify_residuals(d, real_wrote_stores={"reservations"})  # real never wrote flights
    out = build_findings(d, classes)
    by = {(f["store"], f["id"]): f for f in out["findings"]}
    assert by[("reservations", "HATHAT")]["direction"] == "only_in_real"
    assert by[("reservations", "HATHAT")]["failure"] == "dropped"
    assert by[("reservations", "res_x")] == {
        "store": "reservations", "id": "res_x", "direction": "only_in_sim", "failure": "extra_write"}
    assert by[("flights", "F9")]["failure"] == "fabricated"  # store real never wrote
    fm = by[("reservations", "u1_res")]
    assert fm["direction"] == "field_mismatch" and fm["field"] == "seat"
    assert fm["real"] == "12A" and fm["sim"] == "9C"
    assert out["summary"] == {"dropped": 1, "extra_write": 1, "fabricated": 1, "bad_field": 1}


def test_touched_fields_exclude_untouched():
    # Same seed S0 on both sides. real changes tier (gold→silver); sim changes tier the SAME way AND
    # also changes note. `name` is untouched on both sides (== seed), so it must NOT be scored.
    s0 = {"users": [{"user_id": "u1", "name": "Mia", "tier": "gold", "note": "x"}]}
    real_n = {"users": [{"user_id": "u1", "name": "Mia", "tier": "silver", "note": "x"}]}
    sim_n = {"users": [{"user_id": "u1", "name": "Mia", "tier": "silver", "note": "y"}]}

    # Control (no S0): all three fields compared; only note differs → 2/3.
    ctl = diff_states(real_n, sim_n, PK)
    assert ctl["overall"]["fields"] == 3
    assert abs(ctl["overall"]["field_accuracy"] - 2 / 3) < 1e-9

    # Touched-only: name (untouched, equal seed) is excluded; tier (touched, agrees) + note
    # (sim-touched, differs) remain → 1 correct of 2.
    d = diff_states(real_n, sim_n, PK, real0=s0, sim0=s0)
    assert d["overall"]["fields"] == 2
    assert abs(d["overall"]["field_accuracy"] - 1 / 2) < 1e-9
    assert d["overall"]["mismatched_fields"] == 1
    by = d["per_store"]["users"]["field"]["by_field"]
    assert "name" not in by                 # untouched → never scored
    assert by["tier"]["correct"] == 1       # touched on real, sim matched it
    assert by["note"]["wrong"] == 1         # touched on sim, real didn't → divergence


def test_one_sided_touched_agreement_cannot_inflate_rates():
    # REGRESSION: rates must never exceed 1.0. `correct` is counted over the touched UNION (it drives
    # the 4-way split), but recall divides by |real-touched| and precision by |sim-touched|. A cell
    # only ONE side touched can still AGREE — when the two seeds differ and that side moved its value
    # onto the value the other side already had. Crediting such a cell to both rates made the
    # numerator exceed a one-sided denominator (observed: field_recall 2.33 on tau2-retail).
    #
    # Divergent seeds. real touches ONLY tier (gold→silver). sim's seed already has tier=silver
    # (untouched there) and sim touches ONLY note, moving bad→x, which is what real has all along.
    # ⇒ real-touched = {tier}, sim-touched = {note}; both agree in the final state.
    r0 = {"users": [{"user_id": "u1", "tier": "gold", "note": "x"}]}
    s0 = {"users": [{"user_id": "u1", "tier": "silver", "note": "bad"}]}
    final = {"users": [{"user_id": "u1", "tier": "silver", "note": "x"}]}
    o = diff_states(final, final, PK, real0=r0, sim0=s0)["overall"]

    assert o["real_cells"] == 1 and o["sim_cells"] == 1   # one touched cell per side, disjoint
    assert o["correct_cells"] == 2                        # both agree → union numerator is 2
    # The two rate numerators are each scoped to their OWN denominator, so neither rate can exceed 1.
    assert o["correct_cells_real"] == 1                   # only `tier` is in real-touched
    assert o["correct_cells_sim"] == 1                    # only `note` is in sim-touched
    assert o["field_recall"] == 1.0                       # was 2.0 before the fix
    assert o["field_precision"] == 1.0
    assert o["field_f1"] <= 1.0

    # And the invariant holds generally, including when the sides genuinely diverge.
    sim_wrong = {"users": [{"user_id": "u1", "tier": "bronze", "note": "x"}]}
    o2 = diff_states(final, sim_wrong, PK, real0=r0, sim0=s0)["overall"]
    assert o2["field_recall"] <= 1.0 and o2["field_precision"] <= 1.0
    assert o2["field_recall"] == 0.0                      # real's only touched cell (tier) not matched


# --------------------------------------------------------------------------
# Leaf-grained field fidelity — the cell metric one level finer.
# --------------------------------------------------------------------------
def test_leaf_counts_partial_credit_within_list():
    # A flights list wrong ONLY on price: 2 flights × 5 fields = 10 leaves, 2 differ. The whole-field
    # metric would score this one field wrong; keyed alignment pairs each flight by flight_number and
    # descends INSIDE the pair, so the 8 unchanged leaves are credited. This SUB-element credit is
    # what keyed alignment buys over content alignment (worth 0.157 leaf F1 on airline).
    real = [{"flight_number": "HAT1", "origin": "JFK", "destination": "LAX", "date": "d", "price": 100},
            {"flight_number": "HAT2", "origin": "LAX", "destination": "JFK", "date": "d", "price": 120}]
    sim = [{"flight_number": "HAT1", "origin": "JFK", "destination": "LAX", "date": "d", "price": 900},
           {"flight_number": "HAT2", "origin": "LAX", "destination": "JFK", "date": "d", "price": 999}]
    correct, rt, st = _leaf_counts(real, sim)  # aligned by flight_number (id-like, unique, pairs)
    assert (rt, st) == (10, 10)
    assert correct == 8


def test_generated_nested_id_falls_back_to_content():
    # GATE 3, the reason the guard exists. ``seat_id`` is id-like AND unique on each side, so the
    # first two gates pass — but it names a DIFFERENT record on each side (env-generated per run), so
    # keying by it pairs NOTHING and the two near-identical seats scored 0/6: an alignment artifact,
    # not a divergence. Zero cross-side overlap is the signal; the metric drops to content alignment,
    # where the untouched second seat pairs wholly.
    real = [{"seat_id": "S_REAL_1", "row": 12, "cabin": "eco"}, {"seat_id": "S_REAL_2", "row": 14, "cabin": "biz"}]
    sim = [{"seat_id": "S_SIM_8", "row": 12, "cabin": "eco"}, {"seat_id": "S_SIM_9", "row": 14, "cabin": "biz"}]
    assert _score_key(real, sim) is None          # gate 3 rejected it
    assert _list_key(real, sim) == "seat_id"      # ...while DISPLAY still labels by it
    correct, rt, st = _leaf_counts(real, sim)
    # Both elements differ (the id IS content), so content alignment pairs neither — but the score is
    # now an honest element mismatch rather than a keyed-alignment artifact, and never worse.
    assert (rt, st) == (6, 6) and correct == 0


def test_shared_nested_id_keeps_keyed_alignment():
    # The guard must NOT fire on a genuinely shared id — that would silently cost the sub-element
    # credit measured above on every airline flights list.
    real = [{"flight_number": "HAT1", "row": 12}]
    sim = [{"flight_number": "HAT1", "row": 99}]
    assert _score_key(real, sim) == "flight_number"
    correct, rt, st = _leaf_counts(real, sim)
    assert (rt, st) == (2, 2) and correct == 1    # flight_number pairs, row differs


def test_partial_id_overlap_does_not_trigger_fallback():
    # Documented limit: the guard tests for ZERO overlap, so a list mixing shared and generated ids
    # keeps keyed alignment. Costs nothing — an element whose id differs also differs in CONTENT, so
    # both rules score it one-sided; pinned so the coarseness is a known property, not a surprise.
    real = [{"seat_id": "S1", "row": 12}, {"seat_id": "S_REAL_9", "row": 14}]
    sim = [{"seat_id": "S1", "row": 12}, {"seat_id": "S_SIM_7", "row": 14}]
    assert _score_key(real, sim) == "seat_id"     # one shared value ⇒ not zero ⇒ no fallback
    assert _leaf_counts(real, sim)[0] == 2        # S1 pairs (2 leaves); the generated pair does not


def test_leaf_map_keeps_duplicate_elements_distinct():
    # A charge/refund pair can be byte-identical (airline payment_history). Under content alignment
    # their paths are content-derived and would COLLIDE, collapsing two elements into one leaf and
    # silently undercounting the list; the occurrence suffix keeps them distinct.
    dup = _leaf_map([{"amount": 100}, {"amount": 100}], "", True)
    assert len(dup) == 2


def test_leaf_map_content_paths_are_order_insensitive():
    # What lets the content rule serve the TOUCHED metric: a path depends only on the element's
    # content, so the same element gets the same path in every state (seed / real / sim) without
    # _leaf_map ever seeing the peer list. Element ORDER must not change any path.
    a = _leaf_map([{"x": 1, "y": 2}, {"x": 3, "y": 4}], "", True)
    b = _leaf_map([{"x": 3, "y": 4}, {"x": 1, "y": 2}], "", True)
    assert a == b and len(a) == 4


def test_forced_content_propagates_to_every_state():
    # The state metric's half of gate 3. _leaf_map is one-sided, so _leaf_scores decides ONCE from
    # the two final states and applies it to all four — a per-state choice would produce paths that
    # don't line up, breaking the touched comparison outright.
    real_n = {"seats": [{"seat_id": "S_REAL_1", "row": 12}]}
    sim_n = {"seats": [{"seat_id": "S_SIM_9", "row": 12}]}
    assert _forced_content(real_n, sim_n) is True
    assert _forced_content({"seats": [{"seat_id": "S1", "row": 12}]},
                           {"seats": [{"seat_id": "S1", "row": 99}]}) is False


def test_leaf_counts_length_mismatch_multiset():
    # payment_history: payment_id REPEATS (charge + refund), so no stable key → multiset diff. The
    # matching {gc1,100} element scores correct; the real-only {gc1,-40} is unrecalled (not dropped credit).
    real = [{"payment_id": "gc1", "amount": 100}, {"payment_id": "gc1", "amount": -40}]
    sim = [{"payment_id": "gc1", "amount": 100}]
    correct, rt, st = _leaf_counts(real, sim)
    assert correct == 2 and rt == 4 and st == 2


def test_leaf_counts_nested_dict_partial():
    real = {"a": {"x": 1, "y": 2}, "b": 3}
    sim = {"a": {"x": 1, "y": 9}, "b": 3}
    correct, rt, st = _leaf_counts(real, sim)  # only a.y differs
    assert (rt, st) == (3, 3) and correct == 2


def test_leaf_total_counts_scalar_leaves():
    assert _leaf_total("x") == 1
    assert _leaf_total({"a": 1, "b": {"c": 2, "d": 3}}) == 3
    assert _leaf_total([{"x": 1, "y": 2}, {"x": 3}]) == 3
    assert _leaf_total([]) == 0 and _leaf_total({}) == 0


def test_leaf_recall_gives_partial_credit_over_field_recall():
    # A reservation CREATED this task (empty S0 → all fields touched); flights differ only on price.
    # Whole-field: flights is ONE bad field → recall 1/2. Leaf: flight_number pairs the element and
    # the metric descends inside, so only the price leaf is wrong → 4/5.
    s0 = {"reservations": []}
    real = {"reservations": [{"reservation_id": "r1", "cabin": "economy",
             "flights": [{"flight_number": "HAT1", "origin": "JFK", "destination": "LAX", "price": 100}]}]}
    sim = {"reservations": [{"reservation_id": "r1", "cabin": "economy",
             "flights": [{"flight_number": "HAT1", "origin": "JFK", "destination": "LAX", "price": 900}]}]}
    o = diff_states(real, sim, PK, real0=s0, sim0=s0)["overall"]
    assert abs(o["field_recall"] - 1 / 2) < 1e-9            # whole-field: flights wrong
    assert o["leaf_real"] == 5 and o["leaf_correct"] == 4   # 4 flight leaves + cabin; only price wrong
    assert abs(o["leaf_recall"] - 4 / 5) < 1e-9


def test_leaf_recall_falls_back_to_content_on_generated_nested_id():
    # The state half of gate 3, end to end through diff_states. The sim reproduces the seat exactly
    # but mints its own `seat_id`, so keying by it pairs nothing. Without the guard this scored 0
    # leaves correct — a pure alignment artifact on an otherwise faithful write.
    s0 = {"reservations": []}
    real = {"reservations": [{"reservation_id": "r1", "cabin": "eco",
             "seats": [{"seat_id": "S_REAL_1", "row": 12}, {"seat_id": "S_REAL_2", "row": 14}]}]}
    sim = {"reservations": [{"reservation_id": "r1", "cabin": "eco",
             "seats": [{"seat_id": "S_SIM_8", "row": 12}, {"seat_id": "S_SIM_9", "row": 14}]}]}
    o = diff_states(real, sim, PK, real0=s0, sim0=s0)["overall"]
    assert o["leaf_correct"] == 1        # `cabin`; the seats differ on the id, which IS content
    assert o["leaf_real"] == 5           # cabin + 2 seats × 2 leaves


def test_leaf_recall_penalizes_dropped_entity():
    # The sim drops a whole created reservation → all its leaves are unrecalled, like field_recall.
    s0 = {"reservations": []}
    real = {"reservations": [{"reservation_id": "r1", "cabin": "eco",
             "flights": [{"flight_number": "HAT1", "price": 100}]}]}
    sim = {"reservations": []}
    o = diff_states(real, sim, PK, real0=s0, sim0=s0)["overall"]
    assert o["leaf_correct"] == 0
    assert o["leaf_real"] == 3 and o["leaf_recall"] == 0.0  # flights(fn+price) + cabin


def test_leaf_metric_equals_field_metric_for_scalars():
    # All-scalar fields → a field IS a leaf, so the leaf metric must equal the cell metric exactly.
    real = {"users": [{"user_id": "u1", "name": "Mia", "tier": "gold"}]}
    sim = {"users": [{"user_id": "u1", "name": "Mia", "tier": "silver"}]}
    o = diff_states(real, sim, PK)["overall"]
    assert o["leaf_recall"] == o["field_recall"]
    assert o["leaf_precision"] == o["field_precision"]
    assert o["leaf_correct"] == o["correct_cells"]


def test_float_noise_is_not_a_divergence():
    # The real case: tau2 retail's modify_pending_order_items appends abs(53.48 - 53.43) unrounded,
    # so the real env wrote 0.04999999999999716 where the sim wrote 0.05 for the same transaction.
    # (tau2-retail 2026-08-06-103213, tasks 3 and 4, order #W4776164.)
    noisy = 53.48 - 53.43
    assert noisy != 0.05                                  # the bug is real, not hypothetical
    real = {"orders": [{"order_id": "#W1", "payment_history": [{"amount": noisy}]}]}
    sim = {"orders": [{"order_id": "#W1", "payment_history": [{"amount": 0.05}]}]}
    assert _equal(real, sim)
    assert db_hash(real) == db_hash(sim)                  # hash must agree with the diff
    d = diff_states(real, sim, PK)
    o = d["overall"]
    assert o["field_accuracy"] == 1.0 and o["leaf_recall"] == 1.0
    # Forgiven but auditable: counted as provenance and kept with both sides verbatim, so a report
    # can show the pair instead of silently absorbing it into the match count.
    assert o["float_noise_cells"] == 1
    nc = d["per_store"]["orders"]["noise_cells"]
    assert len(nc) == 1 and nc[0]["field"] == "payment_history"
    assert nc[0]["real"][0]["amount"] == noisy and nc[0]["sim"][0]["amount"] == 0.05
    assert not d["per_store"]["orders"]["mismatches"]      # noise is NOT a mismatch


def test_float_noise_flag_does_not_fire_on_benign_reorder():
    # Order-insensitivity long predates the quantizer, so a reordered list must not be relabelled
    # float noise — otherwise the count stops meaning "a value was rounded".
    real = {"orders": [{"order_id": "#W1", "items": ["b", "a"], "total": 1.5}]}
    sim = {"orders": [{"order_id": "#W1", "items": ["a", "b"], "total": 1.5}]}
    d = diff_states(real, sim, PK)
    assert d["overall"]["field_accuracy"] == 1.0          # still forgiven
    assert d["overall"]["float_noise_cells"] == 0         # but not as noise


def test_real_numeric_divergence_still_scores_wrong():
    # The forgiveness is a noise floor, not a rounding policy: a genuine difference far above the
    # 1e-6 grid — here a whole cent, and a hundredth of a cent — must still read as a mismatch.
    for bad in (0.06, 0.0501):
        real = {"orders": [{"order_id": "#W1", "total": 0.05}]}
        sim = {"orders": [{"order_id": "#W1", "total": bad}]}
        assert not _equal(real, sim), bad
        assert diff_states(real, sim, PK)["overall"]["field_accuracy"] == 0.0, bad


def test_sub_grid_values_are_not_collapsed_to_zero():
    # The one direction where quantizing could HIDE a true difference: a value below the grid must
    # not round to 0.0, or a spurious micro-payment would compare equal to no payment at all.
    assert not _equal({"a": 1e-7}, {"a": 0.0})
    assert not _equal({"a": 1e-7}, {"a": 2e-7})
    assert _equal({"a": 1e-7}, {"a": 1e-7})          # still equal to itself


def test_quantize_leaves_non_floats_alone():
    assert _quantize_floats({"a": 1, "b": True, "c": "0.05", "d": None}) == \
        {"a": 1, "b": True, "c": "0.05", "d": None}
    assert isinstance(_quantize_floats(1), int)            # an int must not become a float
    assert _quantize_floats(float("inf")) == float("inf")  # non-finite passes through
    assert math.isnan(_quantize_floats(float("nan")))
    assert _canon(_quantize_floats(-0.0)) == _canon(_quantize_floats(0.0))   # -0.0 and 0.0 are one value


def test_integral_float_equals_int():
    # The airline case: one side writes ``0`` / ``136`` where the other writes ``0.0`` / ``136.0`` for
    # the same amount (tau2-airline 2026-10-08-writes, tasks 14, 24, 25). A JSON type choice, not a
    # divergence -- response_diff already treats them as equal, and the state diff must agree.
    for i, f in ((0, 0.0), (136, 136.0), (-2580, -2580.0)):
        real = {"orders": [{"order_id": "#W1", "amount": i}]}
        sim = {"orders": [{"order_id": "#W1", "amount": f}]}
        assert _equal(real, sim), (i, f)
        assert db_hash(real) == db_hash(sim), (i, f)          # hash agrees with the diff
        d = diff_states(real, sim, PK)
        assert d["overall"]["field_accuracy"] == 1.0, (i, f)
        assert d["overall"]["float_noise_cells"] == 1, (i, f)  # forgiven, but counted
    # Not a licence to equate different numbers, or numbers with booleans.
    assert not _equal({"a": 136}, {"a": 136.5})
    assert not _equal({"a": 1}, {"a": True}) and not _equal({"a": 1.0}, {"a": True})
    assert not _equal({"a": 0}, {"a": False}) and not _equal({"a": 0.0}, {"a": None})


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


def test_provenance_partitions_the_cell_denominator():
    """The three classes must sum to the pooled denominators — that is what makes `novel`
    comparable to the pooled figure it explains."""
    seed = {"orders": [{"order_id": "o1", "status": "pending", "reason": None, "note": "keep"}]}
    real = {"orders": [{"order_id": "o1", "status": "cancelled", "reason": "changed mind", "note": "keep"}]}
    sim = {"orders": [{"order_id": "o1", "status": "cancelled", "reason": "changed mind", "note": "keep"}]}
    d = diff_states(real, sim, PK, real0=seed, sim0=seed,
                    arg_values={"changed mind"})
    p = d["overall"]["provenance"]
    o = d["overall"]
    assert sum(p[c]["real_cells"] for c in ("seed_copy", "arg_copy", "novel")) == o["real_cells"]
    assert sum(p[c]["sim_cells"] for c in ("seed_copy", "arg_copy", "novel")) == o["sim_cells"]
    # `reason` was handed over in the request → arg_copy; `status` was not → novel.
    assert p["arg_copy"]["real_cells"] == 1, p
    assert p["novel"]["real_cells"] == 1, p


def test_provenance_novel_isolates_produced_values():
    """A sim that echoes arguments but cannot produce values scores well on arg_copy and badly
    on novel — the split the pooled number averages away."""
    seed = {"orders": [{"order_id": "o1", "status": "pending", "reason": None}]}
    real = {"orders": [{"order_id": "o1", "status": "cancelled", "reason": "changed mind"}]}
    sim = {"orders": [{"order_id": "o1", "status": "pending", "reason": "changed mind"}]}
    d = diff_states(real, sim, PK, real0=seed, sim0=seed, arg_values={"changed mind"})
    p = d["overall"]["provenance"]
    assert p["arg_copy"]["recall"] == 1.0, p       # echoed the argument correctly
    assert p["novel"]["recall"] == 0.0, p          # never produced "cancelled"
    assert 0.0 < d["overall"]["field_recall"] < 1.0  # pooled blends the two


def test_provenance_without_arg_values_still_partitions():
    """arg_values is optional: omitting it costs resolution (nothing lands in arg_copy) but must
    never break the partition or change a pooled figure."""
    seed = {"orders": [{"order_id": "o1", "status": "pending"}]}
    real = {"orders": [{"order_id": "o1", "status": "cancelled"}]}
    sim = {"orders": [{"order_id": "o1", "status": "cancelled"}]}
    d = diff_states(real, sim, PK, real0=seed, sim0=seed)
    p = d["overall"]["provenance"]
    assert p["arg_copy"]["real_cells"] == 0
    assert p["novel"]["real_cells"] == 1
    assert d["overall"]["field_recall"] == 1.0


if __name__ == "__main__":
    import sys

    sys.exit(_run())
