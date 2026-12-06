"""
response_diff — does the simulator return the same TOOL OUTPUTS as the real env?

The companion to ``state_diff``. State fidelity asks whether the two worlds *end*
in the same place; response fidelity asks what the agent *observes along the way* —
the value each gold tool call returns, which is what drives its next decision. Two
worlds can end identical while the sim fed the agent a wrong price or dropped a field.

Pure and dependency-free (plain response payloads in, a plain dict out; see
``test_response_diff.py``). Both sides replay the SAME gold action sequence, so
responses align 1:1 by index — call *i* (real) vs call *i* (sim); no cross-call
matching is needed (unlike entities in state_diff).

Semantic normalization (the chosen policy), so only GENUINE content differences read
as ``diverged``:
  * unwrap the sim's ``{"returns": …}`` envelope (real returns the payload bare);
  * reconcile server-generated ids by reusing the STATE diff's ``id_map`` (``{sim_id:
    real_id}``) — a booked reservation is ``HATHAT`` in real, ``K1NW8O`` in the sim;
  * ignore the same volatile fields (e.g. ``created_at``) the state diff ignores;
  * treat a ``null``-valued field as equal to an ABSENT one (a reservation's ``status`` is
    ``null`` when active in real but omitted by the sim — same meaning, see ``_drop_nulls``);
  * treat the SAME NUMBER written differently as equal — ``1200.0`` (real, bare) vs ``"1200"``
    (sim, quoted). Via ``Decimal``, so JSON type and trailing-zero formatting are forgiven
    (see ``_canon_nums``);
  * treat IEEE 754 representation noise as equal — the real env writes ``0.04999999999999716``
    where the sim writes ``0.05`` for the identical transaction, because tau2's own retail tools
    round inconsistently (``modify_pending_order_items`` does not, ``exchange_delivered_order_items``
    does). Rounded at a NOISE floor six orders below anything these payloads compute, so a genuine
    sub-cent divergence still reads as one, and values below that floor are left alone rather than
    collapsed into zero (see ``state_diff._quantize_floats``). Every affected call is tagged
    ``float_noise`` and every affected cell flagged ``noise``, so the forgiveness is visible and
    countable rather than silent.

Per-call verdict — TWO-way, matching ``state_diff.verdict``:
  * ``faithful`` — equal under the full normalization above (envelope unwrapped, ids reconciled,
                   volatile ignored, null ≡ absent, numeric type coerced, float noise rounded).
  * ``diverged`` — a real residual remains (wrong value, missing/extra field, a shape or error
                   mismatch).

``exact`` is NOT a verdict, it is a stricter BIT carried beside one (``call["exact"]``): equal
modulo the envelope alone, no coercion. It used to be a verdict, with ``equivalent`` for
faithful-but-not-exact; both were dropped because that boundary is JSON SPELLING, not fidelity —
every driver of it is a normalization above that we deliberately declared is not a divergence, so it
moves with the serializer. Evidence: the SAME 103 airline calls scored 34 exact / 4 equiv under one
serializer and 6 / 33-38 under another, with the faithful total barely moving. The bit is kept for
the question it DOES answer — is our serializer drifting from tau2's — which ``identity_check``
(sim-vs-sim must be byte-exact) and ``response_audit`` rely on.

``empty`` is a FLAG, not a verdict: the sim returned nothing while real returned something. Always
a subset of ``diverged`` (so verdict counts still sum to the call count), surfaced separately
because it is the one failure the rates cannot express — ``sim_leaves`` 0 makes precision a
0-denominator, so it is reported ``nan`` and excluded from the aggregates, and a tool that always
returns ``[]`` looks like missing evidence instead of a total failure.

GRADE — one metric, computed identically at four levels from the same pooled cells:
``recall = correct ÷ (correct+wrong+missing)`` (of what real told the agent, how much the
sim reproduced), ``precision = correct ÷ (correct+wrong+extra)`` (of what the sim told the
agent, how much was right), ``f1`` their harmonic mean. Levels: per CALL (``diff_call``),
per TASK (``diff_responses``, pooling its calls), per RUN (``summarize_responses``), and
per TOOL as a cross-cut. Pooling CELLS (not averaging rates) means a larger response
weights more — the same size-weighting at every level, so the levels cannot disagree.
"""

from __future__ import annotations

import json
import math
import re
from decimal import Decimal, InvalidOperation
from typing import Any, Optional

from .state_diff import (
    _equal, _FLOAT_PLACES, _kind, _LEAF_MISS, _leaf_counts, _leaf_total, _remap_ids,
)

# NOTE on nested differences: this module scores a whole nested list/dict as ONE cell and does
# NOT implement a leaf walk. The report renders "where inside this value do the two sides differ"
# with ``fidelity._delta``, the same key-aligned leaf view the STATE report uses (shared with the
# state leaf metric via ``state_diff._list_key``), so display and scoring cannot drift apart.

#: A string tool return is treated as an error only when it opens with "error" — tau2
#: surfaces tool errors as ``"Error: ..."`` strings. Deliberately strict so a benign
#: success string ("Transfer successful") is never mistaken for an error.
def _looks_error_str(s: str) -> bool:
    return s.strip().lower().startswith("error")


def normalize_response(raw: Any) -> tuple[Any, str, bool]:
    """Normalize one raw tool return into ``(value, kind, is_error)``.

    Steps: (1) if ``raw`` is a string, parse it as JSON — on failure keep the raw string
    (a scalar); (2) if the parsed value is a dict whose ONLY key is ``returns``, unwrap it
    (the sim's envelope; the real env returns the payload bare); (3) classify.

    ``kind`` ∈ ``{"dict", "list", "scalar"}``. ``is_error`` is True for a dict carrying an
    ``error``/``details`` key or a string opening with "error" — so an error-vs-success
    disagreement can be flagged distinctly from a content divergence.
    """
    v = raw
    if isinstance(raw, str):
        try:
            v = json.loads(raw)
        except Exception:  # noqa: BLE001 — a non-JSON tool return is a plain-string payload
            return raw, "scalar", _looks_error_str(raw)
    if isinstance(v, dict) and set(v.keys()) == {"returns"}:
        v = v["returns"]  # unwrap the sim envelope → same shape as the real bare payload
    if isinstance(v, dict):
        return v, "dict", ("error" in v or "details" in v)
    if isinstance(v, list):
        return v, "list", False
    return v, "scalar", (isinstance(v, str) and _looks_error_str(v))


def _strip(obj: Any, ignore: frozenset[str]) -> Any:
    """Recursively drop every dict key in ``ignore`` (volatile field names) — so a
    server-assigned value like ``created_at`` neither counts nor blocks equivalence,
    wherever it appears in the payload."""
    if isinstance(obj, dict):
        return {k: _strip(v, ignore) for k, v in obj.items() if k not in ignore}
    if isinstance(obj, list):
        return [_strip(e, ignore) for e in obj]
    return obj


def _drop_nulls(obj: Any) -> Any:
    """Recursively drop dict keys whose value is ``null`` — so a field that is ``null`` on one
    side and ABSENT on the other compares equal (same meaning, different representation).

    tau2 reservations carry ``status: null`` while active; the sim omits the key entirely.
    Both mean "not cancelled", so treating them as identical stops that pure representation gap
    from reading as a divergence. Applied symmetrically to real and sim: an ASYMMETRIC null (one
    side null, the other a real value) still surfaces — the side with null loses the field, so it
    reads as missing/extra, which is the correct signal (the sim invented, or dropped, a value)."""
    if isinstance(obj, dict):
        return {k: _drop_nulls(v) for k, v in obj.items() if v is not None}
    if isinstance(obj, list):
        return [_drop_nulls(e) for e in obj]
    return obj


#: A string is treated as a number only in this canonical decimal form: optional sign, no leading
#: zeros, no thousands separators, no exponent, no surrounding space. So ``"1200"`` and ``"12.50"``
#: coerce, while an identifier that merely looks numeric does NOT — ``"02139"`` (a zip), ``"1,200"``,
#: ``"1e3"``, ``" 12"``, ``"+5"`` all stay strings. Padding and separators carry meaning in ids.
_NUMERAL = re.compile(r"^-?(?:0|[1-9]\d*)(?:\.\d+)?$")


def _canon_nums(obj: Any, quantize: bool = True) -> Any:
    """Recursively rewrite every number — and every canonical-numeral STRING — to one canonical
    decimal text form, so that a value differing only in JSON TYPE or in trailing-zero formatting
    compares equal: ``1200.0`` (real) ≡ ``"1200"`` (sim), ``12.50`` ≡ ``"12.5"``.

    tau2's ``calculate`` tool returns a bare number in the real env and a quoted one in the sim.
    The agent reads the same number either way, so this is a representation gap of the same class as
    ``null ≡ absent`` (see ``_drop_nulls``), not a content divergence — it lands the call in
    ``equivalent``, tagged ``numeric_type`` so it stays visible and countable.

    The coercion is via ``Decimal`` on the digits (never binary float), then rounded to
    ``_FLOAT_PLACES`` (see ``state_diff``) so IEEE 754 noise — the real env's
    ``0.04999999999999716`` against the sim's ``0.05`` for the same transaction — is not graded as a
    divergence. Rounding is a NOISE floor six orders below anything these payloads compute, so
    ``1234.56`` vs ``"1235"`` is still a divergence, and so is a genuine hundredth-of-a-cent error.
    Booleans are excluded (``True`` is not ``1``) and non-finite floats are left alone.

    Quantizing here as well as in ``state_diff._canonical`` is not redundant: this converts numbers
    to TEXT, which that quantizer can no longer reach. It also covers the numeral-string case, where
    a side serialized the noisy float before we ever saw it.

    Used only for COMPARISON — never for display; cells keep the two sides verbatim.

    NOTE the type coercion here is still outside ``exact``: ``1200.0`` vs ``"1200"`` lands in
    ``equivalent``. Float-noise ROUNDING is not — it happens inside ``state_diff._canonical``, so it
    reaches ``exact`` too, deliberately (an unrepresentable decimal is envelope-level noise, not a
    content difference). That widens ``exact`` from "identical bytes modulo the envelope" to
    "...modulo the envelope and float rounding", which is why such a call carries the
    ``float_noise`` tag — the caveat is on the record rather than assumed away.
    """
    if isinstance(obj, dict):
        return {k: _canon_nums(v, quantize) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_canon_nums(e, quantize) for e in obj]
    if isinstance(obj, bool) or obj is None:
        return obj                                    # True is not 1; None is not 0
    if isinstance(obj, (int, float)):
        if isinstance(obj, float) and not math.isfinite(obj):
            return obj                                # nan / ±inf have no decimal form
        return _dec_text(Decimal(str(obj)), quantize)
    if isinstance(obj, str) and _NUMERAL.match(obj):
        return _dec_text(Decimal(obj), quantize)
    return obj


def _dec_text(d: Decimal, quantize: bool = True) -> str:
    """One canonical decimal text form for ``d``, rounded to ``_FLOAT_PLACES`` places.

    Rounds only when ``d`` carries more places than that, so exact values (ints, prices) are
    untouched and cannot hit ``quantize``'s precision ceiling. A value too large to quantize is
    returned as-is rather than raising — it is far outside the noise regime this exists for.

    Sub-grid magnitudes are left alone, matching ``state_diff._quantize_floats``: rounding them would
    make every distinct tiny number compare equal to zero, turning a genuine micro-value-vs-nothing
    divergence into a silent match.
    """
    if quantize and d and abs(d) < Decimal(1).scaleb(-_FLOAT_PLACES):
        return format(d.normalize(), "f")
    if quantize and -d.as_tuple().exponent > _FLOAT_PLACES:
        try:
            d = d.quantize(Decimal(1).scaleb(-_FLOAT_PLACES))
        except InvalidOperation:
            pass
    return format(d.normalize(), "f")


def _float_noise_within(a: Any, b: Any) -> bool:
    """True when quantization forgave ANY value inside ``a``/``b``.

    Response-specific rather than reusing ``state_diff._float_noise``: here the rounding happens in
    ``_canon_nums``' Decimal TEXT form, which the state quantizer cannot see, and it must not fire on
    the pre-existing ``numeric_type`` case (``1200.0`` vs ``"1200"`` — equal by type coercion, no
    rounding involved).

    Scoped to any forgiven LEAF, not just "did rounding make the two whole values equal": a forgiven
    leaf can sit inside a field that diverges for an unrelated reason, and that still needs the flag
    because rounding moved the leaf rates.

    Measured, not inferred: it compares the LEAF agreement counts with and without quantization, so
    it fires only if rounding actually turned some leaf from unequal to equal. A weaker "does either
    side change under rounding" test would fire on any long decimal — including ``0.049999…`` vs
    ``99.0``, where rounding forgave nothing at all.
    """
    with_q, _, _ = _leaf_counts(_canon_nums(a), _canon_nums(b))
    without_q, _, _ = _leaf_counts(_canon_nums(a, quantize=False), _canon_nums(b, quantize=False))
    return with_q > without_q


def _num_equal(a: Any, b: Any) -> bool:
    """``_equal`` with numeric-type coercion (see ``_canon_nums``) — the equality every RESPONSE
    grade uses. State fidelity keeps the strict ``_equal``: the phenomenon is tool-returns-only."""
    return _equal(_canon_nums(a), _canon_nums(b))


def _field_cells(real: dict, sim: dict, ignore: frozenset[str]) -> list[dict[str, Any]]:
    """Top-level field breakdown of two dict responses (id-reconciled ``sim`` expected).

    One cell per field over the union of keys minus ``ignore``; a whole nested list/dict
    is ONE cell (consistent with state_diff field scoring). Category is disjoint:
    ``correct`` (both, equal) · ``wrong`` (both, differ) · ``missing`` (real-only) ·
    ``extra`` (sim-only). The response's id fields are content the agent sees, so they are
    NOT excluded — id_map reconciliation already aligns them.

    Null-valued fields are dropped from BOTH sides first (see ``_drop_nulls``), so a field that
    is ``null`` in real and absent in the sim is not counted as a divergence."""
    real, sim = _drop_nulls(real), _drop_nulls(sim)
    cells: list[dict[str, Any]] = []
    for f in sorted((set(real) | set(sim)) - ignore):
        in_r, in_s = f in real, f in sim
        noise = False
        if in_r and in_s:
            cat = "correct" if _num_equal(real[f], sim[f]) else "wrong"
            # Whether quantization forgave anything in this field. Flagged (never a score change) so
            # the report can label it: a `correct` cell otherwise draws the real value alone and the
            # sim's rounded value never appears at all.
            #
            # Also set on a `wrong` cell, where a forgiven leaf sits beside a genuine divergence — the
            # field scores wrong, but rounding still moved its LEAF rates, and that must not be
            # silent just because the field-level verdict was going to be wrong regardless.
            noise = _float_noise_within(real[f], sim[f])
        else:
            cat = "missing" if in_r else "extra"
        cells.append({"field": f, "cat": cat,
                      "kind": _kind(real.get(f) if in_r else sim.get(f)),
                      "real": real.get(f), "sim": sim.get(f),
                      **({"noise": True} if noise else {})})
    return cells


def _rate_triple(correct: int, real: int, sim: int, unit: str = "cells") -> dict[str, Any]:
    """Recall / precision / F1 from a ``(correct, real, sim)`` triple — the shared rate core.

    Recall is "of what real returned, how much the sim reproduced" (correct ÷ real); precision is
    "of what the sim returned, how much was right" (correct ÷ sim). Either denominator can be 0 for
    a genuinely empty response — reported as ``nan`` (rendered ``n/a``) rather than a flattering
    1.0, matching ``_summarize``'s treatment of vacuous 0/0 in the state metric. ``unit`` names the
    denominators (``cells`` at field grain, ``leaves`` at leaf grain).
    """
    recall = (correct / real) if real else float("nan")
    precision = (correct / sim) if sim else float("nan")
    if real and sim:
        f1 = (2 * recall * precision / (recall + precision)) if (recall + precision) else 0.0
    else:
        f1 = float("nan") if not (real or sim) else 0.0
    return {"correct": correct, f"real_{unit}": real, f"sim_{unit}": sim,
            "recall": recall, "precision": precision, "f1": f1}


def _rates(correct: int, wrong: int, missing: int, extra: int) -> dict[str, Any]:
    """FIELD-grain grade: one top-level field is one cell, a whole nested list/dict included."""
    out = _rate_triple(correct, correct + wrong + missing, correct + wrong + extra)
    out.update({"wrong": wrong, "missing": missing, "extra": extra})
    return out


def _rates_of(cells: list[dict[str, Any]]) -> dict[str, Any]:
    """``_rates`` over a list of cells, tallying the four disjoint categories."""
    t = {"correct": 0, "wrong": 0, "missing": 0, "extra": 0}
    for c in cells:
        t[c["cat"]] += 1
    return _rates(**t)


def _leaf_rates_of(cells: list[dict[str, Any]]) -> dict[str, Any]:
    """LEAF-grain grade: every field expanded to its scalar leaves, then the same rates.

    The field grain scores a whole nested value as ONE cell, so a ``flights`` list that differs only
    in ``price`` counts entirely wrong. The leaf grain resolves that: it aligns the two values one
    level finer and gives the matching leaves credit. Both grains are reported side by side — field
    answers "how many response fields were right", leaf answers "how much of the content was right".

    Delegates to ``state_diff._leaf_counts``, the SAME function behind the state report's leaf
    metric, so the two reports cannot disagree about leaf alignment (dicts by key, lists by an
    id-like key via ``_list_key`` else as a multiset, one-sided subtrees counting only on their own
    side). A ``missing``/``extra`` cell passes ``_LEAF_MISS`` for the absent side.

    A cell present on a side charges that side at least ONE leaf (see below): without the floor an
    empty container escapes its own denominator, and the two grains disagree about whether a
    divergence is chargeable at all.
    """
    c = r = s = 0
    for cell in cells:
        real = _LEAF_MISS if cell["cat"] == "extra" else cell.get("real")
        sim = _LEAF_MISS if cell["cat"] == "missing" else cell.get("sim")
        # Numerals canonicalized on the way in (``_canon_nums``) so the leaf grain forgives the same
        # type gap the field grain does — the cell keeps the two sides verbatim for display.
        cc, rr, ss = _leaf_counts(_canon_nums(real), _canon_nums(sim))
        # FLOOR: a cell PRESENT on a side must charge that side, even when its value holds no scalar
        # leaves. `_leaf_total([]) == _leaf_total({}) == 0`, so a `[{...}]` vs `[]` divergence charged
        # the empty side nothing: its denominator stayed 0 → precision `nan` → excluded, i.e. the most
        # total failure a simulator has (returning nothing) could not move the very rate meant to catch
        # it. airline 2026-08-04: 18 of 19 `search_direct_flight` calls returned `[]`, and leaf
        # precision read .936 with or without them. Field grain already charges BOTH sides for a
        # `wrong` cell; this is leaf grain agreeing with it, so the grains can differ only in how
        # FINELY a divergence is counted, never in WHETHER it counts.
        #
        # Keyed on the cell's category, not on emptiness, so a genuinely one-sided cell keeps its
        # one-sided semantics — charging a `missing` cell to the sim (or an `extra` cell to real) would
        # invent a side that was never there.
        #
        # A `correct` cell floors its NUMERATOR too, and must: two sides that agree on an empty
        # container (real `[]`, sim `[]`) also count 0 leaves, so flooring only the denominators would
        # score a perfectly faithful empty response 0/1 — punishing agreement, the exact opposite of
        # this fix's purpose. Floored together, it reads 1/1.
        if cell["cat"] == "correct":
            cc = max(cc, 1)
        if cell["cat"] != "extra":
            rr = max(rr, 1)
        if cell["cat"] != "missing":
            ss = max(ss, 1)
        c, r, s = c + cc, r + rr, s + ss
    return _rate_triple(c, r, s, unit="leaves")


def pool(scores: list[dict[str, Any]]) -> dict[str, Any]:
    """Pool several FIELD-grain scores into one by summing raw cell counts, then dividing once.

    This is how task/run/tool grades are built from call grades: sum the numerators and
    denominators, never average the rates. Averaging would weight a 1-field response the same
    as a 14-field one and could produce a task grade its own calls never justify.
    """
    return _rates(*(sum(s.get(k, 0) or 0 for s in scores)
                    for k in ("correct", "wrong", "missing", "extra")))


def pool_leaf(scores: list[dict[str, Any]]) -> dict[str, Any]:
    """Pool several LEAF-grain scores — same rule as ``pool``, over leaf totals."""
    return _rate_triple(*(sum(s.get(k, 0) or 0 for s in scores)
                          for k in ("correct", "real_leaves", "sim_leaves")), unit="leaves")


def defects_from(fail_sites: dict[tuple[str, str, str], set[tuple[str, int]]]) -> list[dict[str, Any]]:
    """Group failing cells into DEFECTS — one likely root cause each, not one per occurrence.

    The grade answers "how unfaithful"; this answers "how many things to fix", which is the question
    a generator fix is scoped by. Both matter and they are wildly different numbers: retail
    2026-08-06 has 281 failing cells that reduce to 16 defects, airline 2026-08-04 has 93 → 8.

    Grouping rule: same tool + same category + the SAME SET OF FAILING CALLS = one defect. Fields
    that fail together on exactly the same calls are one bug seen from several angles — the sim
    populating ``exchange_items`` / ``exchange_new_items`` / ``exchange_payment_method_id`` /
    ``exchange_price_difference`` on all 39 ``modify_pending_order_items`` calls is ONE defect (it
    writes exchange fields on a modify), not four. Fields whose call sets merely overlap stay
    separate, so ``payment_history`` breaking under two different tools reads as two defects — which
    is right, they are two code paths.

    Deliberately mechanical: no field-name heuristics, no domain knowledge, no clustering threshold.
    Identical call sets is the one signal that is evidence rather than guesswork; anything smarter
    would need a per-domain table and would be wrong in ways nobody could audit.
    """
    grouped: dict[tuple[str, str, frozenset], list[str]] = {}
    for (tool, field, cat), calls in fail_sites.items():
        grouped.setdefault((tool, cat, frozenset(calls)), []).append(field)
    out = [{"tool": tool, "cat": cat, "fields": sorted(fields),
            "calls": len(calls), "cells": len(calls) * len(fields),
            # A couple of examples so the defect can be found in the drill-down without a search.
            "examples": sorted(calls)[:3]}
           for (tool, cat, calls), fields in grouped.items()]
    # Worst first: most cells, then most calls, then name — a stable order for a report.
    out.sort(key=lambda d: (-d["cells"], -d["calls"], d["tool"], d["cat"]))
    return out


def diff_call(
    real_raw: Any,
    sim_raw: Any,
    ignore_fields: frozenset[str] = frozenset(),
    id_map: Optional[dict[str, str]] = None,
) -> dict[str, Any]:
    """Compare one call's real vs sim tool return. Returns a verdict + (for dict responses)
    a per-field cell breakdown. See the module docstring for the verdict definitions."""
    id_map = id_map or {}
    rv, rk, rerr = normalize_response(real_raw)
    sv, sk, serr = normalize_response(sim_raw)

    exact = _equal(rv, sv)                       # identical modulo the envelope only — strict, no coercion
    sv_rec = _remap_ids(sv, id_map) if id_map else sv  # reconcile generated ids on the sim side
    # Equivalence under the full normalization (ids reconciled, volatile ignored, null ≡ absent,
    # numeric type coerced). Computed once: it decides the verdict AND the whole-value cell's
    # category below. `_strict` is the same test WITHOUT numeric coercion, kept only to tell whether
    # the number formatting is what carried the call into `equivalent` (tagged `numeric_type`).
    rn = _drop_nulls(_strip(rv, ignore_fields))
    sn = _drop_nulls(_strip(sv_rec, ignore_fields))
    strict = _equal(rn, sn)
    equiv = strict or _num_equal(rn, sn)

    ignored: list[dict[str, str]] = []
    if rk == "dict" and sk == "dict":
        cells = _field_cells(rv, sv_rec, ignore_fields)
        # Fields the response CARRIED but scoring deliberately excluded: volatile names, and
        # fields that are null (or absent) on both sides. Recorded by name so the report can show
        # them as explicitly ignored instead of silently omitting them — otherwise a reader cannot
        # tell whether the field table is the whole tool output or a filtered view of it.
        # Names only, never scored: `cells` and every grade above are untouched by this.
        shown = {c["field"] for c in cells}
        ignored = [{"field": f, "why": "volatile" if f in ignore_fields else "null"}
                   for f in sorted((set(rv) | set(sv_rec)) - shown)]
    else:
        # NON-DICT response (scalar, top-level list, or a shape change): score it as ONE
        # whole-value cell so that EVERY call lands in a denominator. Without this, scalar and
        # list responses produce no cells and are invisible to the grade — retail's
        # find_user_id_by_name_zip was 10 of 75 calls (5 of them diverged) contributing nothing.
        # Both sides always have a value here, so the cell is correct-or-wrong, never
        # missing/extra, and it uses the same `equiv` the verdict does (self-consistent).
        cells = [{"field": "(whole response)", "cat": "correct" if equiv else "wrong",
                  "kind": _kind(rv), "real": rv, "sim": sv_rec,
                  # Same predicate as the dict-cell path: flagged whenever rounding forgave a leaf,
                  # including inside a response that diverges for an unrelated reason.
                  **({"noise": True} if _float_noise_within(rv, sv_rec) else {})}]

    # Whether the call is equal ONLY because floats were quantized. Reported as a TAG rather than a
    # downgraded verdict: it is noise, so `exact` is the honest verdict, but an untagged `exact` would
    # claim the two payloads were identical when one held 0.04999999999999716 and the other 0.05.
    noisy = any(c.get("noise") for c in cells)

    if exact:
        verdict, tag = "faithful", "float_noise" if noisy else None
    elif rerr != serr:
        verdict, tag = "diverged", "error_mismatch"       # one side errored, the other didn't (checked
        #                                                   first: more informative than a bare shape gap)
    elif rk != sk:
        verdict, tag = "diverged", "shape_mismatch"      # dict vs list vs scalar
    elif equiv:
        # Faithful, but not byte-exact: differs only in ids / volatile / null≡absent — or purely in
        # how a number was written. The TAG is what carries that distinction now that the verdict
        # doesn't (see the module docstring on why `equivalent` is not a verdict).
        # `float_noise` outranks `numeric_type`: both concern number spelling, but only the former
        # means a value was ROUNDED to compare equal, which is the stronger caveat on the verdict.
        verdict = "faithful"
        tag = "float_noise" if noisy else (None if strict else "numeric_type")
    else:
        verdict, tag = "diverged", None

    score = _rates_of(cells)
    leaf = _leaf_rates_of(cells)
    # EMPTY — the sim returned nothing (no leaves at all: `[]`, `{}`, `""`, null) while real did.
    # Kept as a flag even though the leaf floor now charges such a call: a rate can say the sim was
    # wrong, but only a COUNT says it was silent, and "returned nothing on 18 of 19 calls" is the
    # sentence a generator fix starts from. (airline 2026-08-04: search_direct_flight.) A strict
    # subset of `diverged`, never a separate verdict — so verdict counts still sum to the call count.
    #
    # Measured from the PAYLOADS, not from `leaf`: the floor lifts a silent side's denominator to 1
    # precisely so it lands in the aggregate, which would make `not leaf["sim_leaves"]` permanently
    # False and silently retire the flag (it read `calls_empty: 0` on a run with 18 of them).
    empty = bool(_leaf_total(rv)) and not _leaf_total(sv_rec)
    out: dict[str, Any] = {
        "verdict": verdict, "tag": tag, "empty": empty,
        "real_kind": rk, "sim_kind": sk, "exact": exact,
        "n_fields": len(cells),
        "n_correct": score["correct"], "n_wrong": score["wrong"],
        "n_missing": score["missing"], "n_extra": score["extra"],
        "score": score,   # CALL grade, FIELD grain — what task/run/tool grades pool from
        "leaf": leaf,     # CALL grade, LEAF grain — the same, one level finer
        "cells": cells,
        "ignored": ignored,  # display only: fields present in the payload but excluded from scoring
    }
    # Keep the normalized whole values on a non-dict divergence too, so a report can show the
    # bare pair (e.g. calculate 2.0 vs "2.0") without re-reading the raw capture.
    if verdict == "diverged" and len(cells) == 1 and cells[0]["field"] == "(whole response)":
        out["real"], out["sim"] = rv, sv
    return out


def diff_responses(
    real_responses: list[dict[str, Any]],
    sim_responses: list[dict[str, Any]],
    ignore_fields: frozenset[str] = frozenset(),
    id_map: Optional[dict[str, str]] = None,
) -> dict[str, Any]:
    """Compare a task's aligned response lists. ``*_responses`` are ``[{tool, args,
    response}, ...]`` as dumped by the replay; index *i* on each side is the same gold call.

    Task verdict: ``diverged`` if any call diverged, else ``faithful``. A length/tool mismatch
    (a partial replay) marks that call diverged.
    """
    calls: list[dict[str, Any]] = []
    n = max(len(real_responses), len(sim_responses))
    for i in range(n):
        rr = real_responses[i] if i < len(real_responses) else None
        sr = sim_responses[i] if i < len(sim_responses) else None
        if rr is None or sr is None:  # one side ran fewer calls → partial replay
            # No comparable pair, so no cells and no grade: an absent call must not be scored as
            # a perfect or a failed one. It is counted as diverged in the verdict tally only.
            calls.append({"tool": (rr or sr or {}).get("tool"), "verdict": "diverged",
                          "tag": "missing_call", "cells": [], "score": None, "leaf": None,
                          "index": i})
            continue
        c = diff_call(rr.get("response"), sr.get("response"), ignore_fields, id_map)
        c["tool"] = rr.get("tool") or sr.get("tool")
        # A task calls the same tool more than once (airline task 7 = get_reservation_details ×2,
        # cancel_reservation ×2), so a call is identified by (index, tool), never by tool alone.
        c["index"] = i
        c["args"] = rr.get("args")
        if rr.get("tool") != sr.get("tool"):  # replays desynced — the calls aren't comparable
            c["verdict"], c["tag"] = "diverged", "tool_mismatch"
        calls.append(c)

    # `exact` counts the strict BIT (byte-equal modulo the envelope), not a verdict — it is a subset
    # of `faithful`, kept for serializer drift (`identity_check`, `response_audit`). See the module
    # docstring for why it is not a third verdict.
    faithful = sum(c["verdict"] == "faithful" for c in calls)
    exact = sum(bool(c.get("exact")) for c in calls)
    diverged = sum(c["verdict"] == "diverged" for c in calls)
    verdict = "diverged" if diverged else "faithful"
    return {"n_calls": len(calls),
            "faithful": faithful,
            # Subset of `faithful`. `equivalent` (faithful but not byte-exact) is derived, kept as a
            # key so existing report readers and stored results.json stay comparable.
            "exact": exact, "equivalent": faithful - exact,
            "diverged": diverged, "verdict": verdict,
            # Calls where the sim returned nothing — a subset of `diverged` (see `diff_call`).
            "empty": sum(bool(c.get("empty")) for c in calls),
            # TASK grade — its calls' cells pooled (never their rates averaged), both grains.
            "score": pool([c["score"] for c in calls if c.get("score")]),
            "leaf": pool_leaf([c["leaf"] for c in calls if c.get("leaf")]),
            "calls": calls}


def summarize_responses(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-task response diffs (``row["responses"]``) across a run.

    Tasks with a transport/provider ``response_error`` are excluded (they didn't truly run
    — infra, not infidelity), matching the state aggregate.

    Produces the RUN grade (``score``, every call's cells pooled), the per-TOOL cross-cut
    (``per_tool[t]["score"]``, pooled by tool name across tasks — "is this tool systematically
    unfaithful", a generator-diagnosis question), verdict tallies, and a MACRO per-task mean at
    both grains (rendered beside the pooled grade in ``results.html``'s aggregate tool-output grid).

    No drill-down list: it used to be the report's only window onto actual values and was capped
    at ``_MAX_MISMATCHES * 4`` then rendered ``[:60]``, silently dropping most divergences (37 of
    97 on ``tau2-airline/2026-08-04-115958``). The report now shows every call's cells grouped
    under its task, so a separate flattened, truncated, task-less copy is strictly worse.
    """
    scored_rows = [r for r in rows if r.get("responses") and not r.get("response_error")]
    scored = [r["responses"] for r in scored_rows]
    per_tool: dict[str, dict[str, Any]] = {}
    call_scores: list[dict[str, Any]] = []
    call_leaves: list[dict[str, Any]] = []
    calls_faithful = calls_exact = calls_diverged = calls_empty = total_calls = 0
    # Which calls each (tool, field, category) failed on — the raw material for `defects` below.
    # Collected here rather than re-walking the rows, and keyed by (task, index) because a task can
    # call the same tool more than once.
    fail_sites: dict[tuple[str, str, str], set[tuple[str, int]]] = {}

    for row, resp in zip(scored_rows, scored):
        tid = str(row.get("task_id"))
        for c in resp["calls"]:
            total_calls += 1
            v = c["verdict"]
            calls_faithful += v == "faithful"
            calls_exact += bool(c.get("exact"))   # strict bit, subset of faithful — not a verdict
            calls_diverged += v == "diverged"
            calls_empty += bool(c.get("empty"))
            pt = per_tool.setdefault(c.get("tool") or "?",
                                     {"calls": 0, "faithful": 0, "exact": 0, "diverged": 0,
                                      "empty": 0, "cell_scores": [], "leaf_scores": [], "field": {}})
            pt["calls"] += 1
            pt[v] += 1
            pt["exact"] += bool(c.get("exact"))
            pt["empty"] += bool(c.get("empty"))
            if c.get("score"):
                call_scores.append(c["score"])
                pt["cell_scores"].append(c["score"])
            if c.get("leaf"):
                call_leaves.append(c["leaf"])
                pt["leaf_scores"].append(c["leaf"])
            for cell in c.get("cells", []):
                bf = pt["field"].setdefault(
                    cell["field"], {"compared": 0, "correct": 0, "wrong": 0, "missing": 0,
                                    "extra": 0, "kind": cell["kind"]})
                bf["compared"] += 1
                bf[cell["cat"]] += 1
                if cell["cat"] != "correct":
                    fail_sites.setdefault(
                        (c.get("tool") or "?", cell["field"], cell["cat"]), set()
                    ).add((tid, c.get("index", 0)))

    for pt in per_tool.values():  # TOOL grade at both grains, then drop the working lists
        pt["score"] = pool(pt.pop("cell_scores"))
        pt["leaf"] = pool_leaf(pt.pop("leaf_scores"))
        pt["equivalent"] = pt["faithful"] - pt["exact"]  # derived: faithful but not byte-exact

    # MACRO (per-task mean) — a second aggregation philosophy, rendered beside the pooled grade in
    # the "Aggregate tool-output metrics" table of ``results.html`` (the field/leaf × micro/macro
    # grid, twin of the state one). Precision excludes VACUOUS tasks (a task whose sim returned
    # nothing would otherwise score a flattering 1.0); recall has no vacuous case on a task that
    # produced cells, so only precision is filtered. Same filter at both grains.
    # NAMING asymmetry, kept deliberately: the unprefixed ``macro_*`` keys are FIELD grain (they
    # predate the leaf grain and are consumed as-is), ``macro_leaf_*`` is the newer leaf grain.
    # A task with NO gold tool calls scores 0/0 → nan on every rate, including f1. Recall and
    # precision already drop those via their denominator filters, but the f1 mean was taken over the
    # unfiltered list, so a single call-less task turned macro_f1 into nan (retail 2026-08-06: 2 of
    # 114 tasks, both macro f1 values nan while every per-task f1 was a real number). Filter f1 the
    # same way: a task that produced no comparable cell has no grade to average.
    task_scores = [r["score"] for r in scored if r.get("score")]
    rec_tasks = [s for s in task_scores if s["real_cells"]]
    prec_tasks = [s for s in task_scores if s["sim_cells"]]
    f1_tasks = [s for s in task_scores if s["real_cells"] or s["sim_cells"]]
    task_leaves = [r["leaf"] for r in scored if r.get("leaf")]
    rec_leaf_tasks = [s for s in task_leaves if s["real_leaves"]]
    prec_leaf_tasks = [s for s in task_leaves if s["sim_leaves"]]
    f1_leaf_tasks = [s for s in task_leaves if s["real_leaves"] or s["sim_leaves"]]
    mean = lambda ss, k: (sum(s[k] for s in ss) / len(ss)) if ss else float("nan")  # noqa: E731
    return {
        "n_tasks": len(scored),
        "tasks_faithful": sum(r["verdict"] == "faithful" for r in scored),
        "tasks_diverged": sum(r["verdict"] == "diverged" for r in scored),
        "total_calls": total_calls,
        # Strict bit and its complement within faithful — serializer-drift diagnostics, not verdicts.
        "calls_exact": calls_exact,
        "calls_equivalent": calls_faithful - calls_exact,
        # FAITHFUL is the reported split with diverged; see `diff_responses`.
        "calls_faithful": calls_faithful,
        "calls_diverged": calls_diverged,
        # Subset of calls_diverged: the sim returned nothing at all (see `diff_call`).
        "calls_empty": calls_empty,
        # RUN grade — the headline. Pooled over every scored call in the run, both grains.
        "score": pool(call_scores),
        "leaf": pool_leaf(call_leaves),
        "macro_recall": mean(rec_tasks, "recall"),
        "macro_precision": mean(prec_tasks, "precision"),
        "macro_f1": mean(f1_tasks, "f1"),
        "n_vacuous_precision": len(task_scores) - len(prec_tasks),
        "macro_leaf_recall": mean(rec_leaf_tasks, "recall"),
        "macro_leaf_precision": mean(prec_leaf_tasks, "precision"),
        "macro_leaf_f1": mean(f1_leaf_tasks, "f1"),
        "n_vacuous_leaf_precision": len(task_leaves) - len(prec_leaf_tasks),
        # DEFECTS — the same failures counted as root causes instead of occurrences (see `defects_from`).
        "defects": defects_from(fail_sites),
        "per_tool": per_tool,
    }
