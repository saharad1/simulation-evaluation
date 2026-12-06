"""
Unit tests for response_diff — pure, no tau2 / MCP / harness needed.

Cases mirror real divergences captured in a fidelity run (see plan 16):
envelope unwrap, byte-exact vs merely-faithful, task-1 missing `status`, task-14 price
divergence, calculate float-vs-string, list/scalar responses, error/shape
mismatch, and id reconciliation via the state diff's id_map.

Run:  python -m simulation_evaluation.tau2_kit.eval.test_response_diff
"""

from __future__ import annotations

import json

from .response_diff import (
    _rates, diff_call, diff_responses, normalize_response, pool, summarize_responses,
)

VOL = frozenset({"created_at"})


def test_normalize_unwraps_sim_envelope():
    v, kind, err = normalize_response('{"returns": {"a": 1}}')
    assert v == {"a": 1} and kind == "dict" and err is False


def test_normalize_bare_real_and_scalars():
    assert normalize_response('{"a": 1}')[0] == {"a": 1}          # real is bare
    assert normalize_response("Transfer successful") == ("Transfer successful", "scalar", False)
    assert normalize_response("2.0")[0] == 2.0                     # numeric string parses to float
    assert normalize_response('{"error": "not found"}')[2] is True


def test_exact_ignores_envelope_and_formatting():
    real = '{\n  "user_id": "u1",\n  "tier": "gold"\n}'            # real: pretty, bare
    sim = '{"returns": {"tier": "gold", "user_id": "u1"}}'         # sim: compact, wrapped, reordered
    c = diff_call(real, sim)
    assert c["verdict"] == "faithful" and c["exact"] is True and c["n_wrong"] == 0


def test_missing_field_diverges():
    # real carries a NON-null field the sim omits → a genuine dropped field (contrast the
    # null≡absent case in test_null_field_equals_absent, which is benign).
    real = json.dumps({"reservation_id": "Q69X3R", "insurance": "yes"})
    sim = json.dumps({"returns": {"reservation_id": "Q69X3R"}})
    c = diff_call(real, sim)
    assert c["verdict"] == "diverged" and c["n_missing"] == 1
    miss = [cell for cell in c["cells"] if cell["cat"] == "missing"]
    assert miss[0]["field"] == "insurance"


def test_value_divergence_on_nested_list():
    # task-14 shape: same reservation, sim quotes different flight prices → the whole
    # `flights` list is ONE cell and reads as wrong (consistent with state field scoring).
    real = json.dumps({"reservation_id": "R1", "flights": [{"flight_number": "HAT023", "price": 364}]})
    sim = json.dumps({"returns": {"reservation_id": "R1", "flights": [{"flight_number": "HAT023", "price": 805}]}})
    c = diff_call(real, sim)
    assert c["verdict"] == "diverged" and c["n_wrong"] == 1
    bad = [cell for cell in c["cells"] if cell["cat"] == "wrong"][0]
    assert bad["field"] == "flights" and bad["kind"] == "list"


def test_calculate_float_vs_string_is_equivalent_not_diverged():
    # real calculate → float 1200.0; sim → stringified "1200". The agent reads the same number,
    # so this is a representation gap (like null≡absent), not a content divergence: equivalent,
    # tagged `numeric_type` so it stays countable. `exact` stays strict — the bytes DO differ.
    c = diff_call("1200.0", '{"returns": "1200"}')
    assert c["verdict"] == "faithful" and c["tag"] == "numeric_type" and c["exact"] is False
    # A non-dict response is scored as ONE whole-value cell so it lands in a denominator —
    # without it, scalar/list responses are invisible to the grade (see the dedicated test below).
    assert c["n_fields"] == 1 and c["n_correct"] == 1 and c["n_wrong"] == 0
    assert c["cells"][0]["field"] == "(whole response)"
    # The cell keeps both sides VERBATIM: coercion is for comparison, never for display.
    assert c["cells"][0]["real"] == 1200.0 and c["cells"][0]["sim"] == "1200"


def test_numeric_coercion_is_exact_not_approximate():
    # Only JSON type and trailing-zero formatting are forgiven. A rounding error cannot hide:
    # comparison runs on the digits via Decimal, so a different number is still a divergence.
    assert diff_call("1234.56", '{"returns": "1235"}')["verdict"] == "diverged"
    assert diff_call("1234.56", '{"returns": "1234.560"}')["verdict"] == "faithful"
    assert diff_call('{"total": 12.50}', '{"returns": {"total": "12.5"}}')["verdict"] == "faithful"
    assert diff_call('{"total": 12.50}', '{"returns": {"total": "12.6"}}')["verdict"] == "diverged"


def test_numeric_coercion_leaves_identifiers_alone():
    # A padded zip / a separator-formatted amount is an IDENTIFIER or a formatted string, not a
    # number: the padding carries meaning, so these stay strings and still diverge. Booleans too.
    assert diff_call('{"zip": "02139"}', '{"returns": {"zip": 2139}}')["verdict"] == "diverged"
    assert diff_call('{"amt": 1200}', '{"returns": {"amt": "1,200"}}')["verdict"] == "diverged"
    assert diff_call('{"amt": 1000}', '{"returns": {"amt": "1e3"}}')["verdict"] == "diverged"
    assert diff_call('{"ok": true}', '{"returns": {"ok": 1}}')["verdict"] == "diverged"


def test_numeric_coercion_agrees_across_both_grains():
    # The field grain and the leaf grain must forgive the same gap, or the two columns of the
    # report would contradict each other on the same call.
    real = json.dumps({"flights": [{"flight_number": "HAT023", "price": 364.0}]})
    sim = json.dumps({"returns": {"flights": [{"flight_number": "HAT023", "price": "364"}]}})
    c = diff_call(real, sim)
    assert c["verdict"] == "faithful" and c["tag"] == "numeric_type"
    assert c["score"]["f1"] == 1.0 and c["leaf"]["f1"] == 1.0


def test_null_field_equals_absent():
    # task-1 pattern: real reservation carries status: null (active); sim omits the key. Same
    # meaning → equivalent, no missing field.
    real = json.dumps({"reservation_id": "R1", "status": None, "insurance": "no"})
    sim = json.dumps({"returns": {"reservation_id": "R1", "insurance": "no"}})
    c = diff_call(real, sim)
    assert c["verdict"] == "faithful" and c["n_missing"] == 0 and c["n_wrong"] == 0


def test_asymmetric_null_still_diverges():
    # real has a real value, sim reports null → sim dropped it (null≡absent → missing). And the
    # reverse: real null, sim a value → sim invented it (extra). Both must still surface.
    dropped = diff_call(json.dumps({"id": "R1", "seat": "12A"}),
                        json.dumps({"returns": {"id": "R1", "seat": None}}))
    assert dropped["verdict"] == "diverged" and dropped["n_missing"] == 1
    added = diff_call(json.dumps({"id": "R1", "seat": None}),
                      json.dumps({"returns": {"id": "R1", "seat": "9C"}}))
    assert added["verdict"] == "diverged" and added["n_extra"] == 1


def test_volatile_field_is_equivalent_not_diverged():
    real = json.dumps({"reservation_id": "R1", "created_at": "2024-05-14T09:52:38", "insurance": "no"})
    sim = json.dumps({"returns": {"reservation_id": "R1", "created_at": "2026-07-28T10:00:00", "insurance": "no"}})
    c = diff_call(real, sim, ignore_fields=VOL)
    assert c["verdict"] == "faithful" and c["exact"] is False  # only the ignored volatile field differs


def test_id_reconciliation_makes_equivalent():
    # book_reservation: real id HATHAT, sim id K1NW8O. Without id_map → diverged; with the
    # state diff's id_map the reconciled response is equivalent.
    real = json.dumps({"reservation_id": "HATHAT", "cabin": "business"})
    sim = json.dumps({"returns": {"reservation_id": "K1NW8O", "cabin": "business"}})
    assert diff_call(real, sim)["verdict"] == "diverged"
    c = diff_call(real, sim, id_map={"K1NW8O": "HATHAT"})
    assert c["verdict"] == "faithful" and c["exact"] is False


def test_shape_and_error_mismatch_tagged():
    assert diff_call('[]', '{"returns": {}}')["tag"] == "shape_mismatch"
    err = diff_call('"Error: reservation not found"', '{"returns": {"reservation_id": "R1"}}')
    assert err["verdict"] == "diverged" and err["tag"] == "error_mismatch"


def test_list_response_exact():
    c = diff_call('[{"flight_number": "HAT1"}]', '{"returns": [{"flight_number": "HAT1"}]}')
    assert c["verdict"] == "faithful" and c["exact"] is True


def test_diff_responses_aligns_and_rolls_up():
    real = [{"tool": "get_user_details", "response": '{"user_id": "u1", "tier": "gold"}'},
            {"tool": "book_reservation", "response": '{"reservation_id": "HATHAT", "cabin": "business"}'}]
    sim = [{"tool": "get_user_details", "response": '{"returns": {"user_id": "u1", "tier": "gold"}}'},
           {"tool": "book_reservation", "response": '{"returns": {"reservation_id": "K1NW8O", "cabin": "economy"}}'}]
    out = diff_responses(real, sim, id_map={"K1NW8O": "HATHAT"})
    assert out["n_calls"] == 2 and out["exact"] == 1 and out["diverged"] == 1
    assert out["verdict"] == "diverged"
    # the divergence is the cabin field on the (id-reconciled) booking
    booking = out["calls"][1]
    assert booking["n_wrong"] == 1


def test_diff_responses_length_mismatch_is_diverged():
    out = diff_responses([{"tool": "a", "response": "1"}], [], )
    assert out["calls"][0]["tag"] == "missing_call" and out["diverged"] == 1


def test_summarize_excludes_infra_errors_and_builds_per_tool():
    rows = [
        {"responses": diff_responses(
            [{"tool": "get_user_details", "response": '{"tier": "gold"}'}],
            [{"tool": "get_user_details", "response": '{"returns": {"tier": "silver"}}'}])},
        {"response_error": "sim: connection error",
         "responses": diff_responses([{"tool": "x", "response": "1"}], [{"tool": "x", "response": '{"returns": 2}'}])},
    ]
    s = summarize_responses(rows)
    assert s["n_tasks"] == 1                         # infra-errored task excluded
    assert s["total_calls"] == 1 and s["calls_diverged"] == 1
    assert s["per_tool"]["get_user_details"]["field"]["tier"]["wrong"] == 1
    # Per-tool now carries a GRADE (the cross-cut), and the run carries the headline grade.
    assert s["per_tool"]["get_user_details"]["score"]["wrong"] == 1
    assert s["score"]["correct"] == 0 and s["score"]["wrong"] == 1


def test_rates_split_recall_and_precision_on_asymmetry():
    """The asymmetry that motivates reporting BOTH rates, not just F1.

    Mirrors airline-george (164 missing vs 4 extra): the sim DROPS fields far more than it
    invents them, so precision stays high while recall falls. F1 alone erases that.
    """
    drops = _rates(correct=8, wrong=0, missing=4, extra=0)     # sim omitted 4 fields
    assert drops["real_cells"] == 12 and drops["sim_cells"] == 8
    assert abs(drops["recall"] - 8 / 12) < 1e-12
    assert drops["precision"] == 1.0                            # everything it DID say was right
    invents = _rates(correct=8, wrong=0, missing=0, extra=4)    # sim fabricated 4 fields
    assert invents["recall"] == 1.0 and abs(invents["precision"] - 8 / 12) < 1e-12
    # Same F1, opposite failure modes — which is exactly why the composition is shown too.
    assert abs(drops["f1"] - invents["f1"]) < 1e-12


def test_rates_vacuous_denominators_are_nan_not_flattering():
    """A 0/0 rate must read n/a, never 1.0 — otherwise a sim that returns nothing scores perfect."""
    empty = _rates(0, 0, 0, 0)
    assert empty["recall"] != empty["recall"] and empty["precision"] != empty["precision"]
    silent = _rates(correct=0, wrong=0, missing=5, extra=0)      # sim emitted nothing at all
    assert silent["recall"] == 0.0
    assert silent["precision"] != silent["precision"]            # nan: no sim cells to be right about
    assert silent["f1"] == 0.0


def test_defects_group_co_failing_fields_but_not_separate_code_paths():
    """Defects count ROOT CAUSES, not occurrences — and must conserve every failing cell.

    retail 2026-08-06: 281 failing cells reduce to 16 defects, because the sim populating four
    ``exchange_*`` fields on all 39 ``modify_pending_order_items`` calls is ONE bug, not four.
    But ``payment_history`` failing under two different tools stays TWO defects — two code paths.
    """
    # tool A: two fields that always fail together (one cause) — 2 calls x 2 fields = 4 cells
    real = [{"tool": "A", "response": '{"x": 1, "y": 1, "ok": 1}'},
            {"tool": "A", "response": '{"x": 1, "y": 1, "ok": 1}'},
            {"tool": "B", "response": '{"x": 1}'}]                    # tool B fails on x too
    sim = [{"tool": "A", "response": '{"returns": {"x": 2, "y": 2, "ok": 1}}'},
           {"tool": "A", "response": '{"returns": {"x": 2, "y": 2, "ok": 1}}'},
           {"tool": "B", "response": '{"returns": {"x": 2}}'}]
    s = summarize_responses([{"responses": diff_responses(real, sim)}])
    d = s["defects"]
    # A.x+A.y merge (same calls, same cat); B.x is its own defect (different tool)
    assert len(d) == 2, [(x["tool"], x["fields"]) for x in d]
    assert d[0]["tool"] == "A" and d[0]["fields"] == ["x", "y"] and d[0]["calls"] == 2
    assert d[0]["cells"] == 4                                          # 2 calls x 2 fields
    assert d[1]["tool"] == "B" and d[1]["fields"] == ["x"]
    # CONSERVATION: defect cells must equal the grade's non-correct cells, exactly
    sc = s["score"]
    assert sum(x["cells"] for x in d) == sc["wrong"] + sc["missing"] + sc["extra"]
    # sorted worst-first, and each defect points at real calls
    assert [x["cells"] for x in d] == sorted((x["cells"] for x in d), reverse=True)
    assert d[0]["examples"] and all(len(e) == 2 for e in d[0]["examples"])

    # Fields failing on DIFFERENT calls of the same tool do NOT merge (overlap is not identity).
    real2 = [{"tool": "A", "response": '{"x": 1, "y": 1}'},
             {"tool": "A", "response": '{"x": 1, "y": 1}'}]
    sim2 = [{"tool": "A", "response": '{"returns": {"x": 9, "y": 1}}'},   # only x fails
            {"tool": "A", "response": '{"returns": {"x": 1, "y": 9}}'}]   # only y fails
    d2 = summarize_responses([{"responses": diff_responses(real2, sim2)}])["defects"]
    assert len(d2) == 2, [(x["fields"], x["examples"]) for x in d2]

    # A clean run has no defects at all.
    clean = summarize_responses([{"responses": diff_responses(real, real)}])
    assert clean["defects"] == []


def test_macro_f1_survives_a_task_with_no_tool_calls():
    """A task with no gold tool calls must not poison the macro means.

    Its rates are all 0/0 → nan. Recall and precision already dropped such tasks via their
    denominator filters, but the f1 mean was taken over the unfiltered list, so ONE call-less task
    made macro_f1 nan for the whole run while every per-task f1 was a real number
    (retail 2026-08-06: 2 of 114 tasks, both grains nan).
    """
    real = [{"tool": "get", "response": '{"a": 1}'}]
    sim = [{"tool": "get", "response": '{"returns": {"a": 1}}'}]
    good = diff_responses(real, sim)
    empty = diff_responses([], [])                       # a task with zero gold calls
    assert empty["n_calls"] == 0
    assert empty["score"]["f1"] != empty["score"]["f1"]  # nan, correctly — nothing to grade

    s = summarize_responses([{"responses": good}, {"responses": empty}])
    for k in ("macro_f1", "macro_leaf_f1", "macro_recall", "macro_precision",
              "macro_leaf_recall", "macro_leaf_precision"):
        assert s[k] == s[k], f"{k} is nan — a call-less task leaked into the mean"
    # and the surviving task's own grade is what the mean reports (n=1 after filtering)
    assert abs(s["macro_f1"] - good["score"]["f1"]) < 1e-12
    # a run of ONLY call-less tasks still reports nan: there is genuinely nothing to average
    only_empty = summarize_responses([{"responses": diff_responses([], [])}])
    assert only_empty["macro_f1"] != only_empty["macro_f1"]


def test_faithful_is_the_complement_of_diverged_at_every_level():
    """``faithful`` and ``diverged`` are the only verdicts, and they partition the calls exactly.

    Byte-exactness is a BIT beside the verdict, never a third bucket, because that boundary is JSON
    SPELLING (null ≡ absent, numeric type, reconciled ids) and moves with the serializer, not with
    fidelity. The invariant: faithful + diverged == calls, at task, tool and run.
    """
    real = [{"tool": "get", "response": '{"a": 1, "b": 2}'},           # faithful + byte-exact
            {"tool": "calc", "response": '2.0'},                       # faithful only (numeric_type)
            {"tool": "get", "response": '{"a": 1}'}]                   # diverged
    sim = [{"tool": "get", "response": '{"returns": {"a": 1, "b": 2}}'},
           {"tool": "calc", "response": '{"returns": "2.0"}'},
           {"tool": "get", "response": '{"returns": {"a": 9}}'}]
    task = diff_responses(real, sim)
    assert (task["faithful"], task["diverged"]) == (2, 1)
    assert task["faithful"] + task["diverged"] == task["n_calls"]
    # Only two verdicts exist — nothing else may appear, or the partition above is a coincidence.
    assert {c["verdict"] for c in task["calls"]} <= {"faithful", "diverged"}
    # The strict bit is a SUBSET of faithful, and `equivalent` is now purely its derived remainder.
    assert task["exact"] == 1 and task["equivalent"] == task["faithful"] - task["exact"]

    run = summarize_responses([{"responses": task}])
    assert run["calls_faithful"] == 2
    assert run["calls_faithful"] + run["calls_diverged"] == run["total_calls"]
    assert run["tasks_faithful"] == 0 and run["tasks_diverged"] == 1   # one call diverged
    # per-tool too: `get` was called twice (one faithful, one diverged), `calc` once (faithful)
    assert run["per_tool"]["get"]["faithful"] == 1 and run["per_tool"]["get"]["diverged"] == 1
    assert run["per_tool"]["calc"]["faithful"] == 1
    for pt in run["per_tool"].values():
        assert pt["faithful"] + pt["diverged"] == pt["calls"]
        assert pt["exact"] <= pt["faithful"]        # a subset at every level, never a bucket
    # The bit survives for identity_check / response_audit, which need byte-exactness specifically.
    assert run["calls_exact"] == 1 and run["calls_equivalent"] == 1


def test_a_present_cell_charges_its_side_at_both_grains():
    """A cell PRESENT on a side must charge that side's denominator at BOTH grains.

    `_leaf_total([]) == 0`, so leaf grain used to charge an empty container nothing: a `[{...}]` vs
    `[]` divergence left the empty side's denominator at 0 → precision `nan` → excluded from the
    aggregate. The most total failure a simulator has (returning nothing) could not move the very
    rate meant to catch it — airline 2026-08-04 read leaf precision .936 with OR without its 18
    empty calls. Field grain always charged both sides for a `wrong` cell; this pins leaf grain to
    the same rule, in BOTH directions.
    """
    for lbl, real, sim in (("sim silent", '[{"flight_number": "HAT1", "price": 100}]', '{"returns": []}'),
                           ("real silent", '[]', '{"returns": [{"flight_number": "HAT1", "price": 100}]}')):
        c = diff_call(real, sim)
        assert c["verdict"] == "diverged", lbl
        # The divergence is chargeable at both grains — no nan on either side, in either direction.
        for grain in ("score", "leaf"):
            assert c[grain]["recall"] == 0.0, (lbl, grain)
            assert c[grain]["precision"] == 0.0, (lbl, grain)
    # The floor moves DENOMINATORS only — it can never flatter a rate. The one exception is a cell
    # both sides agree is empty: floored numerator AND denominators, so agreement still reads 1.0
    # rather than being punished into 0/1.
    for agreed in ('[]', '{}'):
        c = diff_call(agreed, json.dumps({"returns": json.loads(agreed)}))
        assert c["verdict"] == "faithful", agreed
        for grain in ("score", "leaf"):
            r, p = c[grain]["recall"], c[grain]["precision"]
            # `{}` vs `{}` yields no cells at all (nothing to compare) → nan, which is correct and
            # is NOT what the floor is for. `[]` vs `[]` is one whole-response cell → a real 1.0.
            assert r != r or r == 1.0, (agreed, grain)
            assert p != p or p == 1.0, (agreed, grain)
    # Unchanged: a one-sided cell still charges ONE side only. Flooring the absent side would invent
    # a side that never existed, turning a clean drop/invention into a mutual disagreement.
    dropped = diff_call('{"a": 1, "b": 2}', '{"returns": {"a": 1}}')
    assert dropped["leaf"]["real_leaves"] > dropped["leaf"]["sim_leaves"]
    added = diff_call('{"a": 1}', '{"returns": {"a": 1, "b": 2}}')
    assert added["leaf"]["sim_leaves"] > added["leaf"]["real_leaves"]


def test_empty_flags_the_failure_the_rates_cannot_show():
    """The sim returning NOTHING must be counted, not merely rated.

    airline 2026-08-04: search_direct_flight returned ``[]`` on 18 of 19 calls. `empty` is the count
    that makes that visible; it is always a subset of `diverged`, so the verdict counts still sum to
    the call count. It remains a flag even now that the leaf floor charges such a call (see
    ``test_a_present_cell_charges_its_side_at_both_grains``): a count of total failures is not
    recoverable from a rate.
    """
    silent = diff_call('[{"flight_number": "HAT1"}]', '{"returns": []}')
    assert silent["empty"] is True and silent["verdict"] == "diverged"
    # Not tripped by a merely WRONG return, nor by a real env that itself returned nothing.
    assert diff_call('[{"a": 1}]', '{"returns": [{"a": 2}]}')["empty"] is False
    assert diff_call('[]', '{"returns": []}')["empty"] is False         # nothing on either side

    real = [{"tool": "search", "response": '[{"flight_number": "HAT1"}]'},
            {"tool": "get", "response": '{"a": 1}'}]
    sim = [{"tool": "search", "response": '{"returns": []}'},
           {"tool": "get", "response": '{"returns": {"a": 1}}'}]
    task = diff_responses(real, sim)
    assert task["empty"] == 1
    assert task["empty"] <= task["diverged"]                            # subset, never a 3rd verdict
    assert task["faithful"] + task["diverged"] == task["n_calls"]
    run = summarize_responses([{"responses": task}])
    assert run["calls_empty"] == 1
    assert run["per_tool"]["search"]["empty"] == 1 and run["per_tool"]["get"]["empty"] == 0


def test_non_dict_responses_are_not_invisible_to_the_grade():
    """Closes the hole where scalar / top-level-list responses produced no cells.

    On retail, find_user_id_by_name_zip was 10 of 75 calls (5 diverged) contributing NOTHING to
    any field number. Each non-dict response is now exactly one whole-value cell.
    """
    same_scalar = diff_call('"u1"', '{"returns": "u1"}')
    assert same_scalar["n_fields"] == 1 and same_scalar["n_correct"] == 1
    diff_scalar = diff_call('"u1"', '{"returns": "u2"}')
    assert diff_scalar["n_fields"] == 1 and diff_scalar["n_wrong"] == 1
    same_list = diff_call('[{"flight_number": "HAT1"}]', '{"returns": [{"flight_number": "HAT1"}]}')
    assert same_list["n_fields"] == 1 and same_list["n_correct"] == 1
    diff_list = diff_call('[{"flight_number": "HAT1"}]', '{"returns": [{"flight_number": "HAT2"}]}')
    assert diff_list["n_fields"] == 1 and diff_list["n_wrong"] == 1
    # A non-dict cell is never missing/extra: both sides always produced a value.
    for c in (same_scalar, diff_scalar, same_list, diff_list):
        assert c["n_missing"] == 0 and c["n_extra"] == 0


def test_pool_is_cell_weighted_not_rate_averaged():
    """Pooling sums cells; it must NOT average per-item rates.

    A 1-cell perfect response beside a 10-cell mostly-wrong one: the rate average (0.5-ish)
    would flatter the sim; the pooled grade reflects the actual mass of what the agent saw.
    """
    small = _rates(correct=1, wrong=0, missing=0, extra=0)       # rate 1.0, one cell
    big = _rates(correct=1, wrong=9, missing=0, extra=0)         # rate 0.1, ten cells
    pooled = pool([small, big])
    assert pooled["correct"] == 2 and pooled["real_cells"] == 11
    assert abs(pooled["recall"] - 2 / 11) < 1e-12               # NOT (1.0 + 0.1) / 2 = 0.55
    assert pooled["recall"] < (small["recall"] + big["recall"]) / 2


def test_leaf_grain_gives_partial_credit_where_field_grain_does_not():
    """The point of the leaf grain: a nested field wrong in ONE place isn't wholly wrong.

    `flights` differs only in HAT005's price. At FIELD grain that is 1 cell, wrong → recall 0 for
    the field. At LEAF grain 5 of 6 scalar leaves still match: `flight_number` pairs each element
    across the two sides and the metric descends INSIDE the pair, so only `price` is charged.
    """
    real = json.dumps({"flights": [{"flight_number": "HAT005", "origin": "LAS", "price": 346},
                                   {"flight_number": "HAT178", "origin": "ATL", "price": 338}]})
    sim = json.dumps({"returns": {"flights": [{"flight_number": "HAT005", "origin": "LAS", "price": 491},
                                              {"flight_number": "HAT178", "origin": "ATL", "price": 338}]}})
    c = diff_call(real, sim)
    assert c["score"]["correct"] == 0 and c["score"]["real_cells"] == 1   # field: all-or-nothing
    assert c["score"]["recall"] == 0.0
    lf = c["leaf"]
    assert lf["real_leaves"] == 6 and lf["sim_leaves"] == 6               # 2 flights × 3 scalars
    assert lf["correct"] == 5                                             # only HAT005.price differs
    assert abs(lf["recall"] - 5 / 6) < 1e-12 and abs(lf["precision"] - 5 / 6) < 1e-12


def test_leaf_grain_can_be_lower_than_field_grain():
    """Leaf is NOT always the kinder number — a few big mostly-wrong fields drag it below field.

    Observed for real on retail (field F1 0.812 vs leaf 0.464): one small correct scalar field
    balances one large fabricated dict at field grain, but not at leaf grain.
    """
    real = json.dumps({"ok": 1, "big": {f"k{i}": i for i in range(20)}})
    sim = json.dumps({"returns": {"ok": 1, "big": {f"k{i}": 999 for i in range(20)}}})
    c = diff_call(real, sim)
    assert abs(c["score"]["recall"] - 0.5) < 1e-12          # field: 1 of 2 cells correct
    assert abs(c["leaf"]["recall"] - 1 / 21) < 1e-12        # leaf: 1 of 21 leaves correct
    assert c["leaf"]["f1"] < c["score"]["f1"]


def test_leaf_grain_counts_one_sided_fields_on_their_own_side():
    """A missing field's leaves count only in real's total; an extra field's only in the sim's."""
    dropped = diff_call(json.dumps({"a": 1, "gone": {"x": 1, "y": 2}}),
                        json.dumps({"returns": {"a": 1}}))
    assert dropped["leaf"]["real_leaves"] == 3 and dropped["leaf"]["sim_leaves"] == 1
    assert dropped["leaf"]["correct"] == 1
    invented = diff_call(json.dumps({"a": 1}),
                         json.dumps({"returns": {"a": 1, "new": {"x": 1, "y": 2}}}))
    assert invented["leaf"]["real_leaves"] == 1 and invented["leaf"]["sim_leaves"] == 3
    assert invented["leaf"]["precision"] == 1 / 3


def test_leaf_grain_pools_and_reports_at_every_level():
    """Leaf grade exists per call, per task, per run and per tool, and pools consistently."""
    real = [{"tool": "a", "response": '{"f": {"x": 1, "y": 2}}'},
            {"tool": "b", "response": '{"g": {"x": 1, "y": 2}}'}]
    sim = [{"tool": "a", "response": '{"returns": {"f": {"x": 1, "y": 9}}}'},
           {"tool": "b", "response": '{"returns": {"g": {"x": 1, "y": 2}}}'}]
    task = diff_responses(real, sim)
    for k in ("correct", "real_leaves", "sim_leaves"):
        assert task["leaf"][k] == sum(c["leaf"][k] for c in task["calls"])
    run = summarize_responses([{"responses": task}])
    for k in ("correct", "real_leaves", "sim_leaves"):
        assert run["leaf"][k] == task["leaf"][k]
        assert sum(v["leaf"][k] for v in run["per_tool"].values()) == run["leaf"][k]
    assert run["leaf"]["real_leaves"] == 4 and run["leaf"]["correct"] == 3


def test_levels_cannot_disagree_call_task_run():
    """A task's cells == the sum of its calls'; the run's == the sum over tasks."""
    real = [{"tool": "get_user_details", "response": '{"user_id": "u1", "tier": "gold"}'},
            {"tool": "book_reservation", "response": '{"reservation_id": "R1", "cabin": "business"}'}]
    sim = [{"tool": "get_user_details", "response": '{"returns": {"user_id": "u1", "tier": "silver"}}'},
           {"tool": "book_reservation", "response": '{"returns": {"reservation_id": "R1"}}'}]
    task = diff_responses(real, sim)
    for k in ("correct", "wrong", "missing", "extra"):
        assert task["score"][k] == sum(c["score"][k] for c in task["calls"])
    run = summarize_responses([{"responses": task}, {"responses": task}])
    for k in ("correct", "wrong", "missing", "extra"):
        assert run["score"][k] == 2 * task["score"][k]
    # ...and the per-tool cross-cut partitions the same cells (every call has a tool here).
    for k in ("correct", "wrong", "missing", "extra"):
        assert sum(v["score"][k] for v in run["per_tool"].values()) == run["score"][k]


def test_grade_invariants_over_a_mixed_run():
    """Plan-16-style invariant sweep: rates bounded, correct ≤ each denominator, split sums."""
    real = [{"tool": "a", "response": '{"x": 1, "y": 2, "z": 3}'},
            {"tool": "b", "response": '[1, 2]'},
            {"tool": "c", "response": '{"p": 1}'}]
    sim = [{"tool": "a", "response": '{"returns": {"x": 1, "y": 9, "w": 4}}'},   # wrong+missing+extra
           {"tool": "b", "response": '{"returns": [1, 3]}'},                      # whole-value wrong
           {"tool": "c", "response": '{"returns": {"p": 1}}'}]                    # clean
    task = diff_responses(real, sim)
    run = summarize_responses([{"responses": task}])
    for sc in [task["score"], run["score"]] + [c["score"] for c in task["calls"]] \
            + [v["score"] for v in run["per_tool"].values()]:
        for k in ("recall", "precision", "f1"):
            v = sc[k]
            assert v != v or 0.0 <= v <= 1.0, f"{k}={v} out of [0,1]"
        assert sc["correct"] <= sc["real_cells"] and sc["correct"] <= sc["sim_cells"]
        if sc["real_cells"]:
            assert abs(sc["recall"] - sc["correct"] / sc["real_cells"]) < 1e-12
        if sc["sim_cells"]:
            assert abs(sc["precision"] - sc["correct"] / sc["sim_cells"]) < 1e-12
    for c in task["calls"]:
        assert c["n_fields"] == c["n_correct"] + c["n_wrong"] + c["n_missing"] + c["n_extra"]
    # An `exact` call is perfect by construction.
    clean = task["calls"][2]
    assert clean["verdict"] == "faithful" and clean["exact"] and clean["score"]["recall"] == 1.0 \
        and clean["score"]["precision"] == 1.0


def test_leaf_display_agrees_with_the_scored_category():
    """The report's nested-difference view must never contradict the grade.

    Leaf display reuses the STATE report's ``_changes`` / ``_delta`` (shared with the state leaf
    metric via ``state_diff._list_key``) rather than a second equality implementation. Guard the
    contract anyway: a cell scored ``wrong`` must yield ≥ 1 differing leaf, a ``correct`` cell 0.
    """
    from .fidelity import _changes  # local import: keeps this module importable on its own

    real = json.dumps({"reservation_id": "R1",
                       "flights": [{"flight_number": "HAT136", "price": 105},
                                   {"flight_number": "HAT200", "price": 248}],
                       "insurance": "yes"})
    sim = json.dumps({"returns": {"reservation_id": "R1",
                                  "flights": [{"flight_number": "HAT136", "price": 146},
                                              {"flight_number": "HAT200", "price": 248}]}})
    c = diff_call(real, sim)
    by_cat = {cell["field"]: cell for cell in c["cells"]}
    for cell in c["cells"]:
        leaves = _changes(cell)
        if cell["cat"] == "correct":
            assert not leaves, f"{cell['field']} scored correct but display shows {leaves}"
        else:
            assert leaves, f"{cell['field']} scored {cell['cat']} but display shows no difference"
    # And the leaf path is key-aligned + specific, not an opaque whole-list dump.
    paths = [p for p, _, _ in _changes(by_cat["flights"])]
    assert paths == ["[HAT136].price"], paths


def test_leaf_display_ignores_a_benign_reorder():
    """A merely REORDERED list is equal under _canonical, so it is `correct` and shows no leaves.

    This is the specific trap of a naive index-wise walk: it would report every element as
    changed on a list the scorer considers identical.
    """
    from .fidelity import _changes

    real = json.dumps({"id": "R1", "payment_ids": ["p1", "p2"]})
    sim = json.dumps({"returns": {"id": "R1", "payment_ids": ["p2", "p1"]}})
    c = diff_call(real, sim)
    assert c["verdict"] == "faithful" and c["exact"] is True and c["n_wrong"] == 0
    assert not _changes(c["cells"][0]) and not _changes(c["cells"][1])


def test_excluded_fields_are_reported_not_silently_dropped():
    """A field the payload carried but scoring excluded must be NAMED, so the report can show it.

    Otherwise the field table looks like the whole tool output when it is a filtered view: airline's
    update_reservation_flights returns 14 keys but only 12 are scored (created_at is volatile,
    status is null on both sides), and a reader cannot tell the other two ever existed.
    """
    real = json.dumps({"reservation_id": "R1", "status": None,
                       "created_at": "2024-05-14T09:52:38", "cabin": "business"})
    sim = json.dumps({"returns": {"reservation_id": "R1", "status": None,
                                  "created_at": "2026-08-04T10:00:00", "cabin": "business"}})
    c = diff_call(real, sim, ignore_fields=VOL)
    assert {g["field"]: g["why"] for g in c["ignored"]} == {"created_at": "volatile", "status": "null"}
    # ...and reporting them changes NO score: only the two real fields are cells.
    assert c["n_fields"] == 2 and c["n_correct"] == 2 and c["verdict"] == "faithful"


def _tree(real, sim):
    """Plain-text lines of the report's whole-value field view, for assertions."""
    import html as _h
    import re

    from .fidelity import _tree_lines

    out = _tree_lines(real, sim)
    return [_h.unescape(" ".join(re.sub("<[^>]+>", " ", ln).split()))
            for ln in re.findall(r'<div class="ln"[^>]*>(.*?)</div>', out)]


def test_whole_value_view_shows_every_key_not_just_the_diff():
    """A diverging field must render its WHOLE value, not only the differing leaves.

    Mirrors airline task 7 · #2: only `price` moved, but the reader needs both flights and all
    their keys to judge that — "what changed" without "out of what" is not a comparison.
    """
    real = {"flights": [{"flight_number": "HAT005", "origin": "LAS", "price": 346},
                        {"flight_number": "HAT178", "origin": "ATL", "price": 338}]}
    sim = {"flights": [{"flight_number": "HAT005", "origin": "LAS", "price": 491},
                       {"flight_number": "HAT178", "origin": "ATL", "price": 315}]}
    lines = _tree(real, sim)
    joined = " | ".join(lines)
    # every key of both elements is present, keyed by flight number (not by index)
    for expect in ("[HAT005]:", "[HAT178]:", "flight_number: HAT005", "origin: LAS",
                   "flight_number: HAT178", "origin: ATL"):
        assert expect in joined, f"missing {expect!r} in {joined}"
    # ...and the divergences read real → sim
    assert "price: 346 → 491" in joined and "price: 338 → 315" in joined


def test_whole_value_view_multiset_marks_only_surplus_copies():
    """A repeated element dropped once must be marked once — not every copy.

    Regression: the first implementation flagged an element as removed whenever real's count
    exceeded the sim's, so 2-vs-1 marked BOTH copies and overstated the divergence.
    """
    lines = _tree({"h": [{"a": 1}, {"a": 1}]}, {"h": [{"a": 1}]})
    assert sum("−" in ln for ln in lines) == 1, lines
    # Both copies stay listed so the reader sees 2 went in and 1 came out: one marked dropped,
    # one expanded as a matching element. "[·]" heads each element (no index — a multiset has no
    # real[i] ↔ sim[i] correspondence to assert).
    assert lines == ["h:", '[·]: − {"a": 1}', "[·]:", "a: 1"], lines


def test_whole_value_view_payment_history_shape():
    """The real airline case: 2 real entries replaced by 1 different sim entry → 2 `−`, 1 `+`."""
    real = {"payment_history": [{"payment_id": "cc_1", "amount": 296},
                                {"payment_id": "cc_1", "amount": 1072}]}
    sim = {"payment_history": [{"payment_id": "cc_1", "amount": 841}]}
    lines = _tree(real, sim)
    assert sum("−" in ln for ln in lines) == 2, lines
    assert sum("+" in ln for ln in lines) == 1, lines
    joined = " | ".join(lines)
    for amt in ("296", "1072", "841"):
        assert amt in joined, f"{amt} not shown in {joined}"


def test_whole_value_view_expands_matching_nested_values_too():
    """An EQUAL nested value is expanded, not summarised as "[2 items]".

    Being able to check what agreed is half of comparing two outputs; a summary row also made the
    field table look like a filtered view of the payload rather than the whole of it.
    """
    lines = _tree({"p": [{"x": 1}, {"y": 2}], "d": 1}, {"p": [{"x": 1}, {"y": 2}], "d": 2})
    assert not any("2 items" in ln for ln in lines), lines
    joined = " | ".join(lines)
    assert "x: 1" in joined and "y: 2" in joined, joined   # matching elements shown in full
    assert "d: 1 → 2" in joined, joined                    # the divergence still stands out


def test_whole_value_view_marks_a_field_only_one_side_returned():
    only_real = _tree({"a": 1, "gone": {"k": "v"}}, {"a": 1})
    assert any("−" in ln and "gone" in ln for ln in only_real), only_real
    only_sim = _tree({"a": 1}, {"a": 1, "new": {"k": "v"}})
    assert any("+" in ln and "new" in ln for ln in only_sim), only_sim


def test_whole_value_view_empty_container_is_one_line():
    """An empty equal container has nothing to expand — it prints as {} / [] on one line."""
    lines = _tree({"tags": [], "meta": {}, "d": 1}, {"tags": [], "meta": {}, "d": 2})
    assert "tags: []" in lines and "meta: {}" in lines, lines


def test_macro_precision_excludes_vacuous_tasks():
    """A task whose sim returned no fields must not contribute a flattering 1.0 to macro precision."""
    real_t = [{"tool": "a", "response": '{"x": 1, "y": 2}'}]
    vacuous = [{"tool": "a", "response": '{"returns": {}}'}]          # sim emitted nothing
    partial = [{"tool": "a", "response": '{"returns": {"x": 1, "y": 9}}'}]  # 1 right, 1 wrong
    s = summarize_responses([{"responses": diff_responses(real_t, vacuous)},
                             {"responses": diff_responses(real_t, partial)}])
    assert s["n_vacuous_precision"] == 1
    assert abs(s["macro_precision"] - 0.5) < 1e-12   # ONLY the partial task's 1/2 counts
    # The pooled (rendered) grade still accounts for the vacuous task's missing cells.
    assert s["score"]["missing"] == 2 and s["score"]["correct"] == 1


def test_macro_leaf_is_the_mean_of_per_task_leaf_rates():
    """Leaf macro means the per-task leaf RATES; it must not be a copy of the pooled leaf grade.

    Task A: 1 of 2 leaves right (rate 0.5). Task B: 4 of 4 (rate 1.0). Macro = 0.75 on all three
    rates; pooled (micro) = 5/6 — a different number, so a micro-into-macro copy-paste fails here.
    """
    a = diff_responses([{"tool": "a", "response": '{"f": {"x": 1, "y": 2}}'}],
                       [{"tool": "a", "response": '{"returns": {"f": {"x": 1, "y": 9}}}'}])
    b = diff_responses([{"tool": "b", "response": '{"g": {"x": 1, "y": 2, "z": 3, "w": 4}}'}],
                       [{"tool": "b", "response": '{"returns": {"g": {"x": 1, "y": 2, "z": 3, "w": 4}}}'}])
    assert (a["leaf"]["recall"], b["leaf"]["recall"]) == (0.5, 1.0)          # the hand-computed rates
    s = summarize_responses([{"responses": a}, {"responses": b}])
    for k in ("recall", "precision", "f1"):
        assert abs(s[f"macro_leaf_{k}"] - 0.75) < 1e-12, k
        assert abs(s["leaf"][k] - 5 / 6) < 1e-12, k                          # pooled, cell-weighted
        assert abs(s[f"macro_leaf_{k}"] - s["leaf"][k]) > 1e-3, k             # macro ≠ micro


def test_macro_leaf_precision_excludes_vacuous_tasks():
    """A task whose sim returned NOTHING has no leaves to be right about — nan, not a flattering 1.0.

    It is excluded from macro leaf precision and counted in n_vacuous_leaf_precision, while still
    counting toward macro leaf recall (real DID return leaves; the sim reproduced none of them).
    """
    real_t = [{"tool": "a", "response": '{"f": {"x": 1, "y": 2}}'}]
    vacuous = diff_responses(real_t, [{"tool": "a", "response": '{"returns": {}}'}])
    partial = diff_responses(real_t, [{"tool": "a", "response": '{"returns": {"f": {"x": 1, "y": 9}}}'}])
    assert vacuous["leaf"]["real_leaves"] == 2 and vacuous["leaf"]["sim_leaves"] == 0
    assert vacuous["leaf"]["recall"] == 0.0
    assert vacuous["leaf"]["precision"] != vacuous["leaf"]["precision"]       # nan
    s = summarize_responses([{"responses": vacuous}, {"responses": partial}])
    assert s["n_vacuous_leaf_precision"] == 1
    assert abs(s["macro_leaf_precision"] - 0.5) < 1e-12    # ONLY the partial task's 1/2 counts
    assert abs(s["macro_leaf_recall"] - 0.25) < 1e-12      # (0.0 + 0.5) / 2 — the vacuous task counts


def test_field_macro_keys_survive_the_leaf_addition():
    """Guard against a rename: the UNPREFIXED macro_* keys stay FIELD grain, same names, same values.

    The leaf keys are additive (`macro_leaf_*`); the field ones predate them and are consumed as-is
    by the aggregate tool-output table, so renaming them would silently blank three cells.
    """
    a = diff_responses([{"tool": "a", "response": '{"x": 1, "y": 2}'}],
                       [{"tool": "a", "response": '{"returns": {"x": 1, "y": 9}}'}])   # field rate 0.5
    b = diff_responses([{"tool": "b", "response": '{"p": 1}'}],
                       [{"tool": "b", "response": '{"returns": {"p": 1}}'}])           # field rate 1.0
    s = summarize_responses([{"responses": a}, {"responses": b}])
    for k in ("recall", "precision", "f1"):
        assert abs(s[f"macro_{k}"] - 0.75) < 1e-12, k      # field grain, exactly as before
    assert s["n_vacuous_precision"] == 0
    # ...and the two grains are independently keyed (no aliasing of one onto the other).
    assert set(s) >= {"macro_recall", "macro_precision", "macro_f1", "n_vacuous_precision",
                      "macro_leaf_recall", "macro_leaf_precision", "macro_leaf_f1",
                      "n_vacuous_leaf_precision"}


def test_float_noise_in_response_is_not_a_divergence():
    # tau2 retail's modify_pending_order_items RETURNS the mutated order, so the same unrounded
    # abs(53.48 - 53.43) that lands in state also lands in the tool response. Both grains must
    # forgive it, and `exact` must hold — an unrepresentable decimal is envelope-level noise.
    noisy = 53.48 - 53.43
    real = {"order_id": "#W1", "payment_history": [{"amount": noisy}]}
    sim = {"order_id": "#W1", "payment_history": [{"amount": 0.05}]}
    d = diff_call(real, sim)
    assert d["verdict"] == "faithful" and d["exact"] is True
    assert d["n_wrong"] == 0 and d["leaf"]["recall"] == 1.0
    # Forgiven but NOT invisible: tagged, and the cell flagged so the report draws both raw values
    # instead of the real side twice (an untagged `exact` would claim the payloads were identical).
    assert d["tag"] == "float_noise"
    ph = next(c for c in d["cells"] if c["field"] == "payment_history")
    assert ph["cat"] == "correct" and ph["noise"] is True
    assert ph["real"][0]["amount"] == noisy and ph["sim"][0]["amount"] == 0.05  # both sides verbatim
    # ...and equally when a side serialized the noisy float to text before we saw it.
    assert diff_call({"total": str(noisy)}, {"total": "0.05"})["n_wrong"] == 0


def test_response_numeric_divergence_still_scores_wrong():
    # A difference above the 1e-6 noise floor stays a divergence, in either representation.
    for bad in (0.06, 0.0501, "0.06"):
        d = diff_call({"total": 0.05}, {"total": bad})
        assert d["verdict"] == "diverged" and d["n_wrong"] == 1, bad


def test_numeric_type_coercion_still_works():
    # The pre-existing contract: bare number ≡ quoted number, tagged so it stays countable. Must NOT
    # be relabelled float_noise — no rounding was involved, so the weaker caveat is the honest one.
    d = diff_call({"result": 1200.0}, {"result": "1200"})
    assert d["verdict"] == "faithful" and d["tag"] == "numeric_type"
    assert not any(c.get("noise") for c in d["cells"])
    assert diff_call({"zip": "02139"}, {"zip": "2139"})["n_wrong"] == 1  # ids keep their padding


def test_response_sub_grid_values_are_not_collapsed_to_zero():
    # Same guard as the state path: rounding below the grid would make any tiny value compare equal
    # to zero, hiding a real micro-value-vs-nothing divergence instead of forgiving noise.
    assert diff_call({"a": 1e-7}, {"a": 0.0})["n_wrong"] == 1
    assert diff_call({"a": 1e-7}, {"a": 2e-7})["n_wrong"] == 1


def test_noise_inside_a_diverging_field_is_still_flagged():
    # A forgiven leaf can sit beside a genuine divergence. The field scores wrong (correctly), but
    # rounding still moved the LEAF rates, so the cell must carry the flag — the call-level tag slot
    # is taken by the divergence, which is the honest headline.
    noisy = 53.48 - 53.43
    d = diff_call({"ph": [{"amount": noisy}, {"x": 1}]}, {"ph": [{"amount": 0.05}, {"x": 2}]})
    cell = next(c for c in d["cells"] if c["field"] == "ph")
    assert d["verdict"] == "diverged" and cell["cat"] == "wrong"
    assert cell["noise"] is True
    assert d["leaf"]["recall"] == 0.5          # amount forgiven, x genuinely wrong


def test_noise_flag_is_measured_not_inferred():
    # The flag means "rounding turned some leaf from unequal to equal", NOT merely "a long decimal is
    # present". 0.049999… vs 99.0 rounds but forgives nothing, so it must not be flagged — otherwise
    # the marker stops being evidence that anything was actually forgiven.
    noisy = 53.48 - 53.43
    d = diff_call({"a": noisy}, {"a": 99.0})
    assert d["verdict"] == "diverged"
    assert not any(c.get("noise") for c in d["cells"])


def test_untouched_pairs_carry_no_noise_flag():
    # The flag must be specific: a plain match and a genuine divergence both stay unflagged, so a
    # `noise` marker in a report always means the quantizer actually fired.
    for real, sim in (({"a": 0.05}, {"a": 0.05}),          # equal anyway
                      ({"a": [2, 1]}, {"a": [2, 1]}),      # no floats at all
                      ({"a": 0.05}, {"a": 0.06})):         # a real divergence
        assert not any(c.get("noise") for c in diff_call(real, sim)["cells"]), (real, sim)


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


if __name__ == "__main__":
    import sys

    sys.exit(_run())
