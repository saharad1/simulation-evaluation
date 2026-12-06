"""
state_diff — how close is the simulator's final world state to the real one?

Pure and dependency-free: plain dicts in, a plain dict out. That's why it's the one
piece worth keeping separate and unit-testing (see test_state_diff.py).

A "world state" here is just ``{store_name: entities}`` where entities is a list (or
a dict keyed by id). We compare per store, keyed by each store's primary key:

  entity-level : matched / missing / spurious entities  → precision, recall, F1
  field-level  : per-cell (entity, field) equality (pk + volatile excluded)
                 → field recall/precision/F1 over ALL cells (the unconditional headline;
                   a dropped entity costs all its cells) + a conditional field_accuracy over
                   matched entities only + a per-field-name breakdown + a capped mismatch list
  leaf-level   : the same field metric one level finer — a whole list/dict is expanded to its
                 scalar leaves and aligned (``_leaf_counts``), so a field wrong on one sub-value
                 (e.g. ``flights[].price``) scores its other leaves correct → ``leaf_recall`` /
                 ``leaf_precision`` / ``leaf_f1`` beside the whole-field numbers

``pk_map`` says which field is the primary key per store (e.g. users -> user_id).

Equality is ``_canonical``: dict-key-order- and list-order-insensitive, and float-noise-tolerant
(``_quantize_floats`` — tau2's own tools round money inconsistently, so the two envs write
``0.04999999999999716`` and ``0.05`` for the same transaction). Forgiven cells score CORRECT but are
counted in ``float_noise_cells`` and listed per store in ``noise_cells`` with both sides verbatim, so
the forgiveness is auditable instead of invisible inside the match count.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from typing import Any, Optional

_MAX_MISMATCHES = 50  # keep diagnostics readable, not exhaustive

#: Default minimum field-agreement for ``match_and_remap`` to treat a real/sim entity pair as
#: the SAME created record (different env-assigned id). Conservative: > half the comparable
#: fields must agree, so a genuinely different entity is never matched away (which would MASK a
#: real divergence). Exact content (the old behavior) scores 1.0 and always clears this.
_MATCH_THRESHOLD = 0.5

#: Plain-language legend embedded at the top of a written diff so a reader never has to
#: guess which side an id lives on. Every residual is read REAL→SIM (REAL is the oracle).
REFERENCE_FRAME = (
    "REAL = real tau2 environment (ground truth); SIM = the simulator under test. "
    "Findings are read REAL->SIM: "
    "only_in_real = REAL had this entity and SIM failed to reproduce it (dropped); "
    "only_in_sim = SIM invented an entity REAL never had "
    "(extra_write if REAL also wrote that store, else fabricated = write-on-read); "
    "field_mismatch = entity present on BOTH sides but a field differs (real vs sim shown). "
    "Summary counts are the true totals; the field_mismatch findings list is capped at "
    f"{_MAX_MISMATCHES}, so it can undercount bad_field."
)


def _canon(x: Any) -> str:
    """Key-order-insensitive serialization of a value (dict keys sorted recursively).

    ``json.dumps(..., sort_keys=True)`` normalizes dict key order, so two records with
    identical content but different key order canonicalize equal. It does NOT reorder
    list elements — use ``_canonical`` first for order-insensitive list comparison.
    """
    return json.dumps(x, sort_keys=True, default=str)


#: Decimal places every float is rounded to before comparison. Both environments compute money the
#: same way but not always in the same ORDER, and tau2's own tools are inconsistent about rounding
#: (retail ``modify_pending_order_items`` appends ``abs(new - old)`` unrounded, while
#: ``exchange_delivered_order_items`` does ``round(diff, 2)``) — so the real env writes
#: ``0.04999999999999716`` where the sim writes ``0.05`` for the identical transaction. That is IEEE
#: 754 representation noise, not infidelity, and grading it as a field mismatch inflates every
#: divergence count on money-bearing stores.
#:
#: 6 places, not 2: it is a NOISE floor, not a money quantum. Values here run to ~1e4, so double
#: precision puts accumulated error near 1e-12 — six orders below this grid — while a genuine
#: divergence as small as a hundredth of a cent still scores wrong. Rounding at 2 would forgive real
#: sub-cent errors, which is a fidelity claim we have no basis to make.
_FLOAT_PLACES = 6


def _quantize_floats(x: Any) -> Any:
    """Recursively round every float to ``_FLOAT_PLACES``, so binary representation noise cannot
    read as a content divergence. Ints, bools, strings and non-finite floats are left alone (an
    int must not become a float, and nan/inf have no rounding).

    Note ``-0.0`` is normalized to ``0.0``: ``round`` preserves the sign bit, and a refund computed
    as ``0.0 - 0.0`` on one side serializes as ``-0.0`` where the other writes ``0.0``.

    Values whose magnitude is BELOW the grid are left alone. Rounding them would collapse distinct
    small numbers into ``0.0`` — ``1e-7`` vs ``0.0`` is a genuine divergence (a spurious micro-payment
    against none at all), and forgiving it is a real error, not noise. tau2's own money never goes
    there (0 of 68292 non-zero floats across the captured corpus are under 1e-4), so this costs
    nothing and closes the one direction where quantizing could hide a true difference.

    ponytail: fixed grid, so two values 5e-7 apart can still straddle a boundary and compare
    unequal. Harmless at six orders of margin from the actual noise; switch to a relative
    tolerance (``math.isclose``) only if a real case ever lands on a boundary.
    """
    if isinstance(x, dict):
        return {k: _quantize_floats(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_quantize_floats(e) for e in x]
    if isinstance(x, bool) or not isinstance(x, float):
        return x
    if not math.isfinite(x) or (x and abs(x) < 10.0 ** -_FLOAT_PLACES):
        return x
    r = round(x, _FLOAT_PLACES) + 0.0               # + 0.0 folds -0.0 to 0.0
    # An integral float compares as the int it equals: one side writes ``136`` where the other
    # writes ``136.0`` (or ``0`` vs ``0.0``) for the same amount, which is a JSON type choice, not a
    # divergence. ``response_diff._canon_nums`` already treats them as equal; without this the state
    # diff disagreed with it. Done here, under quantization, so ``_float_noise`` still flags the
    # pair and it is counted as a concession rather than silently forgiven.
    return int(r) if r.is_integer() else r


def _canonical(x: Any, quantize: bool = True) -> Any:
    """Order-insensitive canonical form: every list is recursively sorted and dict keys
    are normalized (via ``_canon`` at serialization). This is THE equivalence the whole
    module uses — two world states are "equal" iff their ``_canonical`` forms match.

    Lists are treated as multisets at EVERY depth (a reservation's flights, an order's
    ``return_items``/``payment_history``, a fulfillment's ``item_ids`` — none of which
    carry meaning in their element order for state fidelity). Sorting recursively means a
    benign reordering by the sim never reads as a divergence, while any content
    difference still does. ``_equal`` and ``db_hash`` share this so the granular diff and
    the all-or-nothing hash can never disagree.

    Deliberately does NOT drop null-valued keys: ``_equal`` is also the STRICT test behind
    ``response_diff``'s ``exact`` verdict, which must distinguish "identical bytes modulo the
    envelope" from "equivalent after normalization" (null ≡ absent is part of that normalization).
    Null-insensitivity belongs to the two places that score CONTENT — ``_cells`` (field
    denominators) and ``db_hash`` via ``_drop_nulls`` — not to raw value equality.

    Floats are quantized (``_quantize_floats``) so IEEE 754 noise is not a divergence. This sits
    here rather than at each call site so ``_equal``, ``db_hash``, ``_similarity``, the leaf
    alignment and the mismatch drill-down all forgive it identically — including
    ``response_diff.exact``, which is "identical modulo the envelope" and should not be broken by an
    unrepresentable decimal. Only COMPARISON is affected: findings and cells keep both sides
    verbatim, so a report still shows the raw ``0.04999999999999716``.

    ``quantize=False`` skips only the float rounding, keeping the order-insensitivity — that is how
    ``_float_noise`` tells "equal because we rounded" apart from "equal anyway".
    """
    if isinstance(x, dict):
        return {k: _canonical(v, quantize) for k, v in x.items()}
    if isinstance(x, list):
        return sorted((_canonical(e, quantize) for e in x), key=_canon)
    return _quantize_floats(x) if quantize else x


def _drop_nulls(x: Any) -> Any:
    """Recursively remove dict keys whose value is ``None``, so absent and explicit-null are one
    state — the equivalence ``_cells`` already applies to field scoring.

    Used by ``db_hash`` so the all-or-nothing hash agrees with the granular diff. Without it, a
    state where one side serializes unset optional fields as ``null`` (tau2 retail's
    ``cancel_reason`` / ``return_*`` / ``exchange_*``) and the other omits them scores every content
    metric 1.0 while ``hash_match`` reads False — exactly the disagreement ``db_hash``'s contract
    says cannot happen (and it made 7 byte-identical retail tasks read as non-hash-matching).
    """
    if isinstance(x, dict):
        return {k: _drop_nulls(v) for k, v in x.items() if v is not None}
    if isinstance(x, list):
        return [_drop_nulls(e) for e in x]
    return x


def db_hash(state: Any) -> str:
    """SHA-256 fingerprint of a world state under the module's canonical equivalence
    (``_canonical``): key-order-insensitive AND list-element-order-insensitive.

    By construction this agrees with ``diff_states``: ``db_hash(a) == db_hash(b)`` iff the
    diff finds no missing/spurious entities and no field mismatches. So it is a sound
    single all-or-nothing fidelity bit beside the granular diff. (It intentionally does
    NOT mirror tau2's order-SENSITIVE ``DB.get_hash`` — a benign list reorder by the sim
    must not read as infidelity; nothing here depends on byte-for-byte tau2 parity.)

    ``_drop_nulls`` first, so absent ≡ explicit-null here exactly as in ``_cells``. That is what
    keeps the "agrees with diff_states" contract above true when one side serializes unset optional
    fields as ``null`` and the other omits them.
    """
    return hashlib.sha256(_canon(_canonical(_drop_nulls(state))).encode()).hexdigest()


def _index(entities: Any, pk: str) -> dict[str, Any]:
    """Normalize a store (list of dicts, or dict-by-id) to ``{pk_value: entity}``."""
    if isinstance(entities, dict):
        return {str(k): v for k, v in entities.items()}
    if isinstance(entities, list):
        return {str(e[pk]): e for e in entities if isinstance(e, dict) and pk in e}
    return {}


def _equal(a: Any, b: Any) -> bool:
    """Field equality under the module's canonical equivalence (``_canonical``).

    Order-insensitive for lists at EVERY depth and key-order-insensitive for dicts, so
    neither element order (e.g. payment_ids, an order's return_items, a fulfillment's
    item_ids) nor key order causes a false mismatch — while any genuine content
    difference still does. Shares ``_canonical`` with ``db_hash`` so the diff and the
    hash agree by construction.
    """
    return _canon(_canonical(a)) == _canon(_canonical(b))


def _float_noise(a: Any, b: Any) -> bool:
    """True when ``a`` and ``b`` are equal ONLY because floats were quantized — i.e. the pair is
    forgiven IEEE 754 noise rather than genuinely identical.

    This is what keeps the forgiveness auditable. A forgiven cell scores ``correct``, so without a
    flag it renders as a match drawn from the real side alone and the sim's value never appears at
    all — the report would give a reader no way to tell the quantizer ever fired. Callers use it to
    mark the cell (``noise``) and count it, exactly as ``numeric_type`` is handled for responses.

    Specific to FLOATS: the comparison is ``_canonical`` with and without quantization, so a benign
    list/key reorder (forgiven here since long before the quantizer) is not mislabelled as noise. A
    plain ``_canon(a) != _canon(b)`` would flag every reordered list.
    """
    return _equal(a, b) and _canon(_canonical(a, quantize=False)) != _canon(_canonical(b, quantize=False))


def _similarity(a: Any, b: Any, pk: str, ignore: frozenset[str] = frozenset()) -> float:
    """Field-agreement between two entities of the same store, in [0, 1]: the fraction of
    comparable fields (the union of both sides' keys, minus the pk and any ``ignore`` volatile
    fields) whose values are equal under the module's order-insensitive ``_canonical``.

    1.0 means identical content modulo pk + ignored fields (the old exact-bucket match); lower
    values mean the SAME kind of record diverged on some fields. A whole list/dict counts as one
    field (consistent with field scoring). Two entities with no comparable fields score 1.0
    (nothing distinguishes them). Non-dict entities compare by equality (1.0 / 0.0).

    Only fields whose value is PRESENT (non-None) on at least one side count. Shared ABSENCE is not
    evidence of identity: on a store with many optional fields (tau2 retail orders carry
    cancel_reason / return_* / exchange_* — unset on most orders) ``a.get(f) == b.get(f) == None``
    scored as agreement, so two records agreeing on NOTHING reached 0.69 and cleared the 0.5
    threshold. That married unrelated entities (toy ``ord_001`` → real ``#W1006327``), which then
    reported as one matched entity plus a pile of bad_field instead of dropped + fabricated.
    Presence on one side with absence on the other still counts, and still counts as DISAGREEMENT —
    that is a real difference, so it must lower the score, not vanish from the denominator."""
    if not (isinstance(a, dict) and isinstance(b, dict)):
        return 1.0 if _equal(a, b) else 0.0
    fields = {f for f in (set(a) | set(b)) - {pk} - ignore
              if a.get(f) is not None or b.get(f) is not None}
    if not fields:
        return 1.0
    equal = sum(1 for f in fields if _equal(a.get(f), b.get(f)))
    return equal / len(fields)


def _remap_ids(obj: Any, id_map: dict[str, str]) -> Any:
    """Deep copy of ``obj`` with every string EQUAL to a key of ``id_map`` replaced by its
    value — as a dict key, a scalar field value, or a list element. Whole-string match
    only (primary keys here are unique opaque tokens, never substrings/field names), so a
    reference to a remapped entity (a dict-keyed store index, an entity's own pk field, or
    a foreign-key list like ``user.reservations``) is rewritten wherever it appears."""
    if isinstance(obj, dict):
        return {id_map.get(k, k): _remap_ids(v, id_map) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_remap_ids(e, id_map) for e in obj]
    if isinstance(obj, str):
        return id_map.get(obj, obj)
    return obj


def match_and_remap(
    real: dict[str, Any],
    sim: dict[str, Any],
    pk_map: Optional[dict[str, str]] = None,
    ignore: Optional[dict[str, set[str]]] = None,
    threshold: float = _MATCH_THRESHOLD,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Reconcile entities that are the SAME record but carry a different primary key on
    each side, returning ``(sim_canonicalized, id_map)``.

    Created entities get their id from an env-internal rule the sim's world model can't
    reproduce — tau2 airline hands out ``HATHAT``/``HATHAU``/``HATHAV``; the sim invents
    e.g. ``R7X9Q2`` — so the same logical reservation is ``HATHAT`` (real) vs ``R7X9Q2``
    (sim). Matching purely by pk then reads that as one missing + one spurious entity AND
    a false field mismatch on everything that REFERENCES the id (e.g. ``user.reservations``).

    Pairs the pk-unmatched entities per store by SIMILARITY (``_similarity``: the fraction of
    fields that agree, after dropping the pk and any ``ignore`` volatile fields). Within a store
    it takes the highest-similarity real/sim pairs first (a greedy 1:1 assignment, deterministic
    tie-break by id), keeping a pair only when its similarity ≥ ``threshold``. So the same
    booking that diverged only on ``flights[].price`` still matches (→ that field then scores as
    ONE ``bad_field`` on a matched entity, and its value is visible, instead of a hidden
    missing+spurious pair), while a genuinely different entity — too few fields in common — stays
    unmatched and correctly reads as dropped / fabricated / extra_write. Builds ``{sim_id:
    real_id}`` and returns a copy of ``sim`` with those ids rewritten EVERYWHERE (store index
    key, the pk field, and any reference). ``real`` is the reference side, never modified.

    ``ignore`` maps store → server-assigned fields the sim can't reproduce (e.g. ``created_at``);
    they are excluded from the similarity so they neither block nor inflate a match. ``threshold``
    is the matcher's guard: raise it toward 1.0 to demand near-identical content before equating
    ids (fewer false pairs, the conservative direction), lower it to tolerate more divergence.

    Comparison-only: nothing persisted changes, and a real divergence still shows — matching only
    equates ids and never edits fields, so every field difference on a matched pair is still scored.

    Limitations: greedy (not globally optimal) — adequate because the per-store unmatched sets are
    tiny; and a single pass, so two NEW entities that reference each OTHER may not both resolve
    (no current tau2 domain creates cross-referencing entities).
    """
    pk_map = pk_map or {}
    ignore = ignore or {}
    id_map: dict[str, str] = {}
    for store in set(real) | set(sim):
        pk = pk_map.get(store, "id")
        ig = frozenset(ignore.get(store, ()))
        r_idx, s_idx = _index(real.get(store), pk), _index(sim.get(store), pk)
        r_only, s_only = set(r_idx) - set(s_idx), set(s_idx) - set(r_idx)
        if not (r_only and s_only):
            continue  # nothing to reconcile unless BOTH sides have unmatched entities
        # Score every cross pair at/above threshold, then assign greedily best-first. Sort key
        # (-similarity, sim_id, real_id) makes ties deterministic (the module bans randomness).
        cand = sorted(
            ((s_id, r_id, _similarity(s_idx[s_id], r_idx[r_id], pk, ig))
             for s_id in s_only for r_id in r_only),
            key=lambda t: (-t[2], t[0], t[1]),
        )
        used_s: set[str] = set()
        used_r: set[str] = set()
        for s_id, r_id, sim_score in cand:
            if sim_score < threshold or s_id in used_s or r_id in used_r:
                continue
            id_map[s_id] = r_id
            used_s.add(s_id)
            used_r.add(r_id)
    return (_remap_ids(sim, id_map) if id_map else sim), id_map


def _f1(p: float, r: float) -> float:
    """Harmonic mean of precision and recall (0 when both are 0)."""
    return (2 * p * r / (p + r)) if (p + r) else 0.0


def _kind(v: Any) -> str:
    """Coarse type tag for a field value: ``dict`` / ``list`` / ``scalar``.

    Reported per bad cell so we can see whether diverging content is concentrated in NESTED
    structures (which whole-field comparison under-resolves — a 5-flight list is one cell) or in
    SCALARS (which it captures exactly). That distribution is the signal for whether leaf-level
    field comparison would add anything; until it says "nested", whole-field is sufficient."""
    if isinstance(v, dict):
        return "dict"
    if isinstance(v, list):
        return "list"
    return "scalar"


#: Provenance classes for a touched cell — a PARTITION of the existing field denominator, not a
#: new metric. Every scored cell lands in exactly one, so the three sum back to the pooled counts
#: and nothing is double-counted or dropped. The pooled figures are unchanged by this.
#:
#: The point: a cell whose value the caller HANDED to the simulator does not discriminate between
#: conditions — routing an argument into a same-named field needs no contract and no schema, so
#: every condition earns that credit and it compresses the visible range. On tau2-retail 42% of
#: touched cells are copies, which is why a 30-line rule with no LLM scores field F1 ~0.77 and why
#: the four-rung contract ladder spans only ~0.05. Splitting them shows where conditions differ:
#: `no_schema` scored 0.74 on copies and 0.44 on NOVEL, a gap the pooled 0.67 hides.
#:
#: Classified from REAL + seed + request args ONLY — never from sim. That is load-bearing: a
#: sim-dependent partition would move the denominator per condition and the conditions would stop
#: being comparable. Structural (set arithmetic over flattened scalars), so no field names, no
#: stopwords, no per-domain rules — it runs unchanged on any spec.
#:
#: Known imprecision, left deliberately: a value the OPERATION NAME implies — tau2's
#: `exchange_delivered_order_items` ⇒ `status: "exchange requested"` — is in neither the seed nor
#: the args, so it lands in NOVEL despite being far easier than computing a refund amount. status is
#: 27% of retail's touched cells, so NOVEL is a generous bound on "hard". Separating those needs
#: per-operation constant modelling, which is domain knowledge; a generous, defensible NOVEL beats a
#: tuned one.
PROVENANCE_CLASSES = ("seed_copy", "arg_copy", "novel")


def _value_parts(v: Any) -> set[str]:
    """``v`` flattened to a set of stringified scalar parts, for provenance set arithmetic.

    Whole lists are also emitted as one canonical JSON part so that a reordered-but-equal list is
    not read as introducing new content. Stringified because the only question asked of these is
    membership: "did this exact value part appear in the seed / in the args?"
    """
    out: set[str] = set()

    def walk(x: Any) -> None:
        if isinstance(x, dict):
            for sub in x.values():
                walk(sub)
        elif isinstance(x, list):
            out.add(json.dumps(_canonical(x), sort_keys=True, default=str))
            for sub in x:
                walk(sub)
        else:
            out.add(str(x))

    walk(v)
    return out


def _provenance(new_value: Any, seed_parts: set[str], arg_parts: set[str]) -> str:
    """Which provenance class a touched cell belongs to.

    ``seed_parts`` is the whole S0 entity flattened; ``arg_parts`` every request-argument value in
    the task's trajectory, likewise flattened. Both are computed once per entity / per task.

      seed_copy — introduced no parts absent from its own seed record (moved or duplicated)
      arg_copy  — every introduced part was handed over in a request argument
      novel     — at least one introduced part came from neither
    """
    introduced = _value_parts(new_value) - seed_parts
    if not introduced:
        return "seed_copy"
    return "arg_copy" if introduced <= arg_parts else "novel"


def _cells(entity: Any, pk: str, ignore: frozenset[str]) -> set[str]:
    """The comparable field NAMES of an entity — one *cell* each — EXCLUDING the primary key
    (identity, scored at the entity level, not content) and the volatile ``ignore`` fields. A
    non-dict entity has no cells. This is the atomic unit of all field-fidelity denominators.

    A field explicitly set to ``None`` is NOT a cell: absent and null are the same state (the
    field has no value), and which one a side emits is a serialization choice, not content. tau2
    retail orders carry ``cancel_reason`` / ``return_*`` / ``exchange_*`` as explicit nulls while a
    sim's ``transform.py`` simply omits them when unset — scoring that gap charged 7000 "missing"
    cells at S0, before any gold action ran, on a correctly-seeded sim. A field that goes null→value
    or value→null is still a genuine touch and still scored: it is a cell on the side that HAS the
    value, so it lands in that side's denominator (and in the union) exactly as before.
    """
    if not isinstance(entity, dict):
        return set()
    return {k for k in set(entity) - {pk} - ignore if entity[k] is not None}


def _touched_fields(before: Any, after: Any, pk: str, ignore: frozenset[str]) -> set[str]:
    """The comparable fields this task TOUCHED on one side: those whose value differs between the
    start state ``before`` (S0) and the final ``after`` (Sn) — added, removed, or changed — with pk
    and volatile ``ignore`` fields excluded. Equality is the module's order-insensitive ``_equal``,
    so a benign reformat is not a touch. A ``before`` that is not a dict means the entity was CREATED
    this task (no S0 row), so every field of ``after`` counts as touched."""
    a = after if isinstance(after, dict) else {}
    if not isinstance(before, dict):
        return _cells(a, pk, ignore)
    keys = (set(before) | set(a)) - {pk} - ignore
    # ``.get`` maps an absent field to None, which is exactly how an explicit null reads — so
    # absent-vs-null is not a touch, matching ``_cells``' definition of a cell. A field that
    # actually gained or lost a value still differs here and is still counted.
    return {f for f in keys if not _equal(before.get(f), a.get(f))}


# ---------------------------------------------------------------------------
# Leaf-grained field comparison — the same whole-field equality, one level finer.
#
# A whole list/dict is ONE field to the cell metric, so a ``flights`` list that differs only in
# ``price`` reads as a total miss. These helpers resolve a field to its SCALAR leaves and align the
# two sides so most of that list scores correct. Alignment is shared with the report drill-down (via
# ``_list_key``) so the metric and the ``path: real → sim`` view can never disagree.
# ---------------------------------------------------------------------------
_LEAF_MISS = object()  # sentinel: a leaf/subtree present on only one side (counts in that side only)

#: Align nested lists by ELEMENT CONTENT (a multiset) rather than by a guessed id-like key.
#:
#: This is the paper's rule, and it is the default: a list is an UNORDERED COLLECTION, so an element
#: is identified by what it contains — not by its position (meaningless, ``_canonical`` sorts lists)
#: and not by a field whose NAME looks like an identifier. One rule at every depth, in both the state
#: and the response metric, which is the whole point: it is one sentence to justify.
#:
#: What it gives up: sub-element partial credit. An element that differs in ONE field pairs with
#: nothing, so all of its leaves score wrong instead of all-but-one. Element-level credit is
#: retained (the other 4 flights of a 5-flight booking still pair), so what is actually lost is
#: credit *inside the element that genuinely diverged* — which is defensible to charge in full.
#:
#: What it removes: id-like NAME detection, the within-side uniqueness gate, the sorted-index
#: fallback, and — the reason this matters — the unreconciled-nested-id hole. Keyed alignment pairs
#: by a raw id value with no cross-side reconciliation, so a nested id the environment GENERATES
#: (different on each side for the same logical record) pairs nothing and scores 0 where the
#: content rule scores partial credit. Keyed alignment was not merely more complex, it was WRONG in
#: that case, and detecting it needs a two-sided view ``_leaf_map`` structurally cannot have (its
#: paths must stay stable across seed/real/sim for the touched metric).
#:
#: MEASURED, and this is why content-only is NOT the default: dropping keyed alignment costs
#: -0.157 leaf F1 on tau2-airline (0.6406 -> 0.4833), because that domain's nested lists (flights,
#: payment_history) carry SEED-DERIVED ids that pair perfectly. Sub-element credit turned out to be
#: most of the leaf grain's value there, not incidental precision. Retail moved +0.003, telecom 0.
#: So the shipped rule is keyed-with-content-fallback (``_score_key``): keep the finer measurement
#: where the id genuinely works, degrade to content where it does not.
#:
#: Set ``FIDELITY_SIMPLE_LISTS=1`` to force content-only alignment (the measurement above), or
#: ``FIDELITY_KEYED_LISTS=1`` to force the legacy unguarded keyed rule. Both exist only so the three
#: rules can be scored against the same captured runs; neither is the reported configuration.
SIMPLE_LISTS = os.environ.get("FIDELITY_SIMPLE_LISTS", "") in ("1", "true", "yes")

#: Skip the zero-overlap guard below, restoring the ORIGINAL unguarded keyed rule. Only for the
#: sensitivity measurement — the guard is strictly an improvement, never a trade.
UNGUARDED_KEYS = os.environ.get("FIDELITY_KEYED_LISTS", "") in ("1", "true", "yes")


def _score_key(r: list, s: list) -> Optional[str]:
    """The alignment key for SCORING a nested list: an id-like field when it demonstrably identifies
    the SAME elements on both sides, else None (→ the caller's content/multiset branch).

    Three gates, and the third is the one that matters. ``_list_key`` supplies the first two — an
    id-like NAME, and within-side UNIQUENESS — but both pass for an id the environment GENERATES per
    run (airline mints ``reservation_id``; a seat map could mint ``seat_id``), which is unique and
    id-shaped on each side while naming a DIFFERENT record on each side. Aligning by it then pairs
    nothing and scores 0 on two near-identical elements: not coarse, WRONG.

    The third gate tests the id by its RESULT rather than by its spelling: if pairing by it yields
    ZERO shared values while both sides are non-empty, a shared id would have paired something, so
    this one is not shared — discard it and let content alignment handle the list. No threshold, no
    curated list of "generated" field names; just a fact about the two lists in hand.

    Partial overlap deliberately does NOT trigger the fallback, and costs nothing: an element whose
    id differs also differs in CONTENT (the id is part of it), so both rules score that element
    one-sided. The guard fires exactly in the cases where it changes the outcome.

    Separate from ``_list_key`` so the report can keep labelling nested paths by a readable id
    (``flights[HAT136].price``) while the metric aligns by content — display and scoring differ here
    on purpose, and only in the LABEL."""
    if SIMPLE_LISTS:
        return None
    kf = _list_key(r, s)
    if kf is None or UNGUARDED_KEYS or not (r and s):
        return kf
    # Gate 3: does this key actually pair anything ACROSS the two sides?
    if not ({x.get(kf) for x in r} & {x.get(kf) for x in s}):
        return None  # env-generated id → fall back to content alignment
    return kf


def _content_key(x: Any) -> str:
    """Short stable token identifying a list element by its CONTENT (canonical, so key/element order
    and float noise do not change it). Same content ⇒ same token on both sides and in every state,
    which is what makes content-alignment work for the touched metric: a leaf path stays stable
    across seed / real-final / sim-final without ever consulting the other side."""
    return hashlib.sha256(_canon(_canonical(x)).encode()).hexdigest()[:12]


def _list_key(r: list, s: list) -> Optional[str]:
    """Pick an id-like field to align a list of dicts by, so the SAME logical element is compared on
    both sides (position is unreliable — ``_canonical`` sorts lists). Only a field present on every
    element and UNIQUE on each side qualifies: a value field (e.g. ``amount``) is not an identity, so
    keying by it misaligns the instant it changes — such lists fall through to a multiset comparison.
    Returns None if no id-like key qualifies (e.g. airline ``payment_history``, whose ``payment_id``
    repeats on a charge/refund pair).

    Unaffected by ``SIMPLE_LISTS``: that flag governs SCORING (``_leaf_counts`` / ``_leaf_map``, via
    ``_score_key`` below), while this function is also what the report's drill-down uses to LABEL a
    nested difference — ``flights[HAT136].price`` reads; ``flights[a3f9...]`` does not. Presentation
    keeps the id-like label even though the metric no longer aligns by it."""
    items = r + s
    if not items or not all(isinstance(x, dict) for x in items):
        return None
    common = set.intersection(*(set(x) for x in items))
    idish = [k for k in common if re.search(r"(^id$|_id$|_number$|_no$|number$|^key$|_key$)", str(k), re.I)]

    def _uniq_scalar(lst: list, k: str) -> bool:
        vals = [x.get(k) for x in lst]
        return all(isinstance(v, (str, int, bool)) for v in vals) and len(set(vals)) == len(vals)

    for k in sorted(idish):
        if _uniq_scalar(r, k) and _uniq_scalar(s, k):
            return k
    return None


def _bag(lst: list) -> dict[str, list]:
    """Group elements by canonical form → ``{canon: [elements]}`` — a multiset for order-insensitive
    list comparison (matches ``_canonical``'s list handling and the drill-down's unkeyed fallback)."""
    b: dict[str, list] = {}
    for e in lst:
        b.setdefault(_canon(_canonical(e)), []).append(e)
    return b


def _leaf_total(v: Any) -> int:
    """Number of SCALAR leaves in a value: a scalar is 1; a dict/list is the sum over its members (an
    empty dict/list has none). The leaf-grained SIZE of a field — what the leaf metric counts where
    the cell metric would count the whole field as 1."""
    if isinstance(v, dict):
        return sum(_leaf_total(x) for x in v.values())
    if isinstance(v, list):
        return sum(_leaf_total(x) for x in v)
    return 1


def _leaf_counts(r: Any, s: Any) -> tuple[int, int, int]:
    """Compare two field values at the LEAF grain. Returns ``(correct, real_leaves, sim_leaves)``: the
    scalar leaves of each side, aligned, and how many are present-and-equal on both. Whole-field
    equality (``_equal``) resolved one level finer, so a ``flights`` list differing only in ``price``
    scores most of its leaves correct instead of the entire field wrong.

    Alignment: dicts by key; lists of dicts by an id-like key when one exists (``_list_key`` — same
    element lined up on both sides) else as a multiset (equal elements match; unmatched elements are
    one-sided leaves — no partial credit WITHIN an unaligned element); scalars directly. A subtree on
    only one side counts wholly in that side's total and never as correct."""
    if r is _LEAF_MISS:
        return 0, 0, _leaf_total(s)
    if s is _LEAF_MISS:
        return 0, _leaf_total(r), 0
    if _equal(r, s):
        n = _leaf_total(r)                 # == _leaf_total(s): equal under _canonical
        return n, n, n
    if isinstance(r, dict) and isinstance(s, dict):
        c = rt = st = 0
        for k in set(r) | set(s):
            cc, rr, ss = _leaf_counts(r.get(k, _LEAF_MISS), s.get(k, _LEAF_MISS))
            c, rt, st = c + cc, rt + rr, st + ss
        return c, rt, st
    if isinstance(r, list) and isinstance(s, list):
        kf = _score_key(r, s)
        if kf is not None:
            r_by, s_by = {x[kf]: x for x in r}, {x[kf]: x for x in s}
            c = rt = st = 0
            for kv in set(r_by) | set(s_by):
                cc, rr, ss = _leaf_counts(r_by.get(kv, _LEAF_MISS), s_by.get(kv, _LEAF_MISS))
                c, rt, st = c + cc, rt + rr, st + ss
            return c, rt, st
        rb, sb = _bag(r), _bag(s)          # no stable key → multiset: equal elements match, rest one-sided
        c = rt = st = 0
        for key in set(rb) | set(sb):
            nr, ns = len(rb.get(key, [])), len(sb.get(key, []))
            n = _leaf_total((rb.get(key) or sb.get(key))[0])
            c, rt, st = c + min(nr, ns) * n, rt + nr * n, st + ns * n
        return c, rt, st
    return 0, _leaf_total(r), _leaf_total(s)  # differing scalars / type mismatch: nothing aligns


def _leaf_map(v: Any, path: str = "", content_only: bool = False) -> dict[str, Any]:
    """Flatten a value to ``{leaf_path: scalar}``. Paths are STABLE across states (same value → same
    paths) so a leaf can be compared across seed / real / sim: dict keys by name; lists of dicts by an
    id-like key (``_list_key``) else canonical-sorted index; scalars at the current path. A ``_LEAF_MISS``
    (field absent that side) flattens to nothing.

    Leaf VALUES are quantized (``_quantize_floats``) and the unkeyed sort is by the quantized
    canonical form, because callers compare these values with bare ``==``/``!=`` — this is the second
    comparison path in the module and it does not route through ``_equal``. Without it a float-noise
    pair scored ``field_accuracy`` 1.0 (via ``_equal``) but ``leaf_recall`` 0.0, and the two grains of
    the same metric must not disagree. The unkeyed sort matters for the same reason: it decides which
    element gets which index, so an unquantized key can line the two sides up differently."""
    if v is _LEAF_MISS:
        return {}
    if isinstance(v, dict):
        out: dict[str, Any] = {}
        for k in v:
            out.update(_leaf_map(v[k], f"{path}.{k}", content_only))
        return out
    if isinstance(v, list):
        out = {}
        kf = None if content_only else _score_key(v, v)
        if kf is not None:
            for x in v:
                out.update(_leaf_map(x, f"{path}[{x.get(kf)}]", content_only))
        elif SIMPLE_LISTS or content_only:
            # CONTENT alignment (the paper's rule): an element's path is derived from what it
            # CONTAINS, so the same element lands on the same path on both sides and in every state
            # — without this function ever seeing the peer list, which is what keeps the touched
            # metric's paths stable. An element that differs gets a different path on each side, so
            # its leaves count one-sided and never correct: exactly ``_leaf_counts``' multiset
            # semantics, now shared by both leaf paths.
            #
            # Repeated identical elements (airline payment_history carries a charge/refund pair that
            # can be byte-identical) would collide on one path and silently collapse into a single
            # leaf, undercounting the list; the occurrence suffix keeps them distinct while staying
            # content-derived and order-independent.
            seen: dict[str, int] = {}
            for x in sorted(v, key=lambda e: _canon(_canonical(e))):
                ck = _content_key(x)
                n = seen.get(ck, 0)
                seen[ck] = n + 1
                out.update(_leaf_map(x, f"{path}[{ck}#{n}]", content_only))
        else:
            for i, x in enumerate(sorted(v, key=lambda e: _canon(_canonical(e)))):
                out.update(_leaf_map(x, f"{path}[{i}]", content_only))
        return out
    return {path: _quantize_floats(v)}


def _forced_content(rn: Any, sn: Any) -> bool:
    """Does this field contain a nested list whose id-like key fails gate 3 (pairs NOTHING across the
    two sides)? If so the whole field is flattened by CONTENT on every state instead of by that id.

    This is how the state metric gets ``_score_key``'s two-sided guard: ``_leaf_map`` is deliberately
    one-sided (its paths must be derivable from a single state to stay comparable across seed / real /
    sim), so it cannot run the check itself. ``_leaf_scores`` runs it here on the two FINAL states and
    passes the answer down.

    Field-wide rather than per-list: a per-list switch would need the peer list at each nesting
    position, which is the one-sided constraint again. Coarser, and safe — it only ever moves a field
    from keyed to content alignment, i.e. to the rule that does not depend on a shared id at all."""
    if SIMPLE_LISTS or UNGUARDED_KEYS:
        return False
    if isinstance(rn, list) and isinstance(sn, list):
        if rn and sn and _list_key(rn, sn) is not None and _score_key(rn, sn) is None:
            return True
        # Recurse into elements too: the failing key may sit on a list NESTED inside these elements.
        # Pairwise by canonical order — this only asks "is such a list in here anywhere", so it does
        # not need correct element alignment (which is the very thing being decided).
        return any(_forced_content(a, b) for a, b in
                   zip(sorted(rn, key=lambda e: _canon(_canonical(e))),
                       sorted(sn, key=lambda e: _canon(_canonical(e)))))
    if isinstance(rn, dict) and isinstance(sn, dict):
        return any(_forced_content(rn.get(k), sn.get(k)) for k in set(rn) & set(sn))
    return False


def _leaf_scores(r0: Any, s0: Any, rn: Any, sn: Any) -> tuple[int, int, int]:
    """Leaf-grained twin of the touched-field metric for ONE field on a matched entity, defined the
    SAME way as the whole-field metric one grain finer. Returns ``(touched_real, touched_sim, correct)``:

      touched_real = leaves whose value REAL changed from its seed (``r0`` → ``rn``)  [recall denom]
      touched_sim  = leaves whose value SIM changed from its seed  (``s0`` → ``sn``)  [precision denom]
      correct      = leaves changed on BOTH sides to the SAME value (equal + touched)  [single numerator]

    correct is single-valued exactly as at the field grain: a correct leaf reached a non-seed value on
    both sides, so it is in both touched sets. With no seed (``r0``/``s0`` = _LEAF_MISS, the non-touched
    call path) every leaf reads as touched, so this reduces to matching-leaves / all-leaves."""
    # Gate 3 (see ``_score_key``) needs a TWO-SIDED view, which ``_leaf_map`` cannot have — its paths
    # must be derivable from one state alone or they stop being comparable across seed/real/sim. So the
    # decision is made HERE, where both final sides are in hand, and then applied UNIFORMLY to all four
    # states: either every state keys this list by its id, or every state keys it by content. A
    # per-state choice would produce paths that don't line up, which is the one thing that would break
    # the touched metric.
    content_only = _forced_content(rn, sn)
    r0m, s0m, rnm, snm = (_leaf_map(r0, "", content_only), _leaf_map(s0, "", content_only),
                          _leaf_map(rn, "", content_only), _leaf_map(sn, "", content_only))
    real_t = {p for p in set(r0m) | set(rnm) if r0m.get(p, _LEAF_MISS) != rnm.get(p, _LEAF_MISS)}
    sim_t = {p for p in set(s0m) | set(snm) if s0m.get(p, _LEAF_MISS) != snm.get(p, _LEAF_MISS)}
    # A touched leaf is CORRECT when both sides reached the SAME final value — INCLUDING both
    # agreeing it is now ABSENT (a leaf a write removed, e.g. an old flight leg replaced by a new
    # one, or a payment path superseded). The earlier ``p in rnm and p in snm`` guard scored every
    # removed leaf wrong even when both sides removed it identically, so a PERFECT sim scored
    # leaf_f1 < 1.0 on any task that dropped/replaced list elements (see identity_check). Comparing
    # ``.get(p, _LEAF_MISS)`` on both sides credits mutual removal (sentinel == itself) and still
    # rejects one-sided removal (value vs sentinel), matching this function's own definition above.
    correct = sum(1 for p in (real_t & sim_t)
                  if rnm.get(p, _LEAF_MISS) == snm.get(p, _LEAF_MISS))
    return len(real_t), len(sim_t), correct


def _leaf_touched_one(seed_v: Any, final_v: Any) -> int:
    """Leaves that changed from ``seed_v`` to ``final_v`` on one side — the leaf-grained touched count
    for an unmatched (dropped / extra) entity's field. No seed ⇒ every leaf of ``final_v`` counts."""
    # One-sided by definition (an unmatched entity has no peer), so gate 3 cannot apply and the
    # default keyed flattening stands. Both sides of this comparison are the SAME side's states, so
    # their paths agree regardless of which rule is used — the count is unaffected either way.
    sm, fm = _leaf_map(seed_v), _leaf_map(final_v)
    return sum(1 for p in set(sm) | set(fm) if sm.get(p, _LEAF_MISS) != fm.get(p, _LEAF_MISS))


def _pr_f1(matched: int, n_real: int, n_sim: int) -> dict[str, float]:
    # An empty side is vacuously perfect (standard IR convention), so a one-sided
    # divergence is attributed to the RIGHT metric: a pure-spurious case (real empty,
    # sim non-empty) scores precision 0 / recall 1.0 (the sim invented entities but
    # missed nothing real); a pure-missing case scores precision 1.0 / recall 0. F1 is
    # still 0 in both (a zero on either side forces it), so the headline isn't fooled.
    p = matched / n_sim if n_sim else 1.0   # no predicted entities → nothing wrong to predict
    r = matched / n_real if n_real else 1.0  # no real entities → nothing to miss
    f1 = (2 * p * r / (p + r)) if (p + r) else 0.0
    return {"precision": p, "recall": r, "f1": f1}


def diff_states(
    real: dict[str, Any],
    sim: dict[str, Any],
    pk_map: Optional[dict[str, str]] = None,
    ignore: Optional[dict[str, set[str]]] = None,
    real0: Optional[dict[str, Any]] = None,
    sim0: Optional[dict[str, Any]] = None,
    arg_values: Optional[set[str]] = None,
) -> dict[str, Any]:
    """Compare two world states. Returns per-store + overall entity AND field scores.

    ``real0`` / ``sim0`` are the START states (S0). When BOTH are given, field scoring is restricted
    to the fields this task TOUCHED — those that changed from S0 to the final state on either side
    (see ``_touched_fields``) — instead of every field of a matched entity. This is the right
    fidelity denominator: both sides start from the same seed, so an untouched field is trivially
    equal and would otherwise pad accuracy toward 1.0. Omit them (the default) to score ALL fields
    (used by the seed-check, which compares the whole seed, and by unit tests).

    Two questions, kept distinct:

      entity-level  — did the sim end with the right SET of records? → precision/recall/F1 over
                      matched / missing / spurious entities.
      field-level   — are the record CONTENTS right? Scored at the ``cell`` = ``(entity, field)``
                      grain (pk and ``ignore`` fields excluded, see ``_cells``):
        * ``field_recall``    = correct ÷ ALL real cells (matched + dropped) — the UNCONDITIONAL
                                headline: a dropped entity costs all its cells, so field fidelity
                                can't be gamed by dropping hard records.
        * ``field_precision`` = correct ÷ ALL sim cells (matched + spurious) — fabricated content
                                lowers it.
        * ``field_f1``        = harmonic mean.
        * ``field_accuracy``  = correct ÷ cells of MATCHED entities — the CONDITIONAL diagnostic
                                ("given the record exists, how right is it?"). Retained, but it is
                                selection-biased (matching is downstream of the sim) so it is NOT
                                the headline. ``field_accuracy_macro`` averages per-(store,field)
                                accuracy so a big store can't dominate.
      A correct cell = a field present on BOTH sides of a matched pair whose values are equal. A
      one-sided field on a matched pair is never correct: it lowers recall (real-only = missing
      content) or precision (sim-only = fabricated content).

    Each store also reports ``field.by_field`` (per field-name: compared/correct/bad/accuracy/kind)
    — the "which fields does the sim get wrong" breakdown — and ``bad_by_kind`` (bad cells split
    scalar/list/dict), the granularity signal.

    ``ignore`` maps store → field names to EXCLUDE (server-assigned values the sim can't reproduce,
    e.g. ``created_at``): dropped from every denominator, neither counted nor reported as a mismatch."""
    pk_map = pk_map or {}
    ignore = ignore or {}
    # Flattened request-argument values for the provenance partition. Absent (the default, and every
    # unit-test call) → every introduced part reads as unavailable, so cells land in seed_copy or
    # novel and never in arg_copy. That degrades the partition's resolution without affecting any
    # pooled figure, which is the right failure mode for an optional diagnostic.
    arg_parts: set[str] = arg_values or set()
    prov_totals: dict[str, dict[str, int]] = {
        c: {"real": 0, "sim": 0, "correct_r": 0, "correct_s": 0} for c in PROVENANCE_CLASSES
    }
    per_store: dict[str, Any] = {}
    tot_matched = tot_real = tot_sim = 0
    tot_correct = tot_real_cells = tot_sim_cells = tot_both_cells = tot_total_fields = 0
    # Same scope split the leaf counts below already use, applied at the FIELD grain: correct_r
    # (within real-touched) bounds recall, correct_s (within sim-touched) bounds precision. Pooling
    # the union `correct` against a one-sided denominator is what let field_recall exceed 1.0.
    tot_correct_r = tot_correct_s = 0
    tot_wrong = tot_missf = tot_extraf = tot_noise = 0
    # leaf-grained twin of the cell counts. correct is split by scope — correct_r (within real-touched
    # fields) bounds recall, correct_s (within sim-touched fields) bounds precision — because a leaf can
    # match while its field was touched on only ONE side, and crediting it to both would let a rate exceed 1.
    tot_leaf_correct = tot_leaf_real = tot_leaf_sim = tot_leaf_total = 0
    tot_missing = tot_spurious = tot_ignored = 0
    field_accs: list[float] = []                        # per-(store,field) accuracies → overall macro
    tot_bad_kind = {"scalar": 0, "list": 0, "dict": 0}

    touched_mode = real0 is not None and sim0 is not None
    for store in sorted(set(real) | set(sim)):
        pk = pk_map.get(store, "id")
        ig = frozenset(ignore.get(store, ()))
        r_idx, s_idx = _index(real.get(store), pk), _index(sim.get(store), pk)
        r_keys, s_keys = set(r_idx), set(s_idx)
        matched = r_keys & s_keys
        # S0 rows for this store, by pk — used to keep only TOUCHED fields (changed from S0).
        r0_idx = _index(real0.get(store), pk) if touched_mode else {}
        s0_idx = _index(sim0.get(store), pk) if touched_mode else {}

        def _score_fields(entity: dict, s0: dict) -> set[str]:  # noqa: B023 — pk/ig bound per store
            return _touched_fields(s0, entity, pk, ig) if touched_mode else _cells(entity, pk, ig)

        mismatches: list[dict[str, Any]] = []
        noise_cells: list[dict[str, Any]] = []   # correct-but-quantized, kept for provenance only
        correct = wrong = miss_f = extra_f = both_cells = real_cells = sim_cells = ignored = 0
        noise = 0
        # Grain-consistent numerators: `correct` is counted over the UNION rf|sf (it drives the
        # 4-way display split and conditional accuracy), but recall/precision divide by |rf| / |sf|.
        # A field only ONE side touched, agreeing by coincidence of seeds, is in `correct` but not in
        # that side's denominator — which made recall exceed 1.0. So keep a numerator per rate,
        # each a subset of its own denominator, exactly as _leaf_scores does with real_t & sim_t.
        correct_r = correct_s = 0
        total_fields = 0                                    # ALL comparable fields on matched entities (context)
        leaf_correct = leaf_real = leaf_sim = leaf_total = 0  # leaf twin (single correct, leaf-level touched)
        by_field: dict[str, dict[str, Any]] = {}
        bad_kind = {"scalar": 0, "list": 0, "dict": 0}
        # Provenance partition of this store's field denominators (see PROVENANCE_CLASSES).
        # Keyed class → {real, sim, correct_r, correct_s}, mirroring the pooled counters exactly so
        # the three classes sum back to them.
        prov: dict[str, dict[str, int]] = {
            c: {"real": 0, "sim": 0, "correct_r": 0, "correct_s": 0} for c in PROVENANCE_CLASSES
        }

        # Field scoring over MATCHED entities — content fidelity, conditional on the entity existing.
        # Recall is anchored on what REAL touched (the required writes), precision on what SIM touched:
        #   real_cells = |real-touched fields|  → recall  = correct ÷ real_cells
        #   sim_cells  = |sim-touched fields|   → precision = correct ÷ sim_cells
        # The four-way split (correct/wrong/missing/extra) is over their UNION, by PRESENCE in the
        # final entity (re/se). In all-fields mode (no S0) touched == all cells, so this is unchanged.
        for k in sorted(matched):
            re, se = r_idx[k], s_idx[k]
            if not (isinstance(re, dict) and isinstance(se, dict)):
                continue
            r0e, s0e = r0_idx.get(k), s0_idx.get(k)       # this entity's seed on each side (may be None)
            rf, sf = _score_fields(re, r0e), _score_fields(se, s0e)
            allf = _cells(re, pk, ig) | _cells(se, pk, ig)  # every comparable field on this matched pair
            real_cells += len(rf)                         # recall denominator (real-touched)
            sim_cells += len(sf)                          # precision denominator (sim-touched)
            total_fields += len(allf)                     # all matched fields (context)
            # Same has-a-value test as _cells/`in_r` — allf only holds valued fields, but read the
            # side that actually has the value so a null on one side doesn't zero the leaf context.
            leaf_total += sum(_leaf_total(re[f] if re.get(f) is not None else se[f])
                              for f in allf)  # leaf context
            ignored += len((set(re) | set(se)) & ig)     # provenance: volatile instances skipped
            # Provenance inputs for this entity: its own S0 record, plus the task's request args.
            # Real's seed is the reference for BOTH sides — the two start from the same world, and a
            # sim-side reference would make the partition condition-dependent.
            seed_parts = _value_parts(r0e) if isinstance(r0e, dict) else set()
            for f in sorted(rf | sf):
                both_cells += 1
                # Classify from REAL's value where real touched it, else from SIM's (a sim-only
                # write still needs a class for the precision denominator). Never affects which
                # cells are scored — only which bucket they are counted in.
                pclass = _provenance(
                    re.get(f) if f in rf else se.get(f), seed_parts, arg_parts
                )
                if f in rf:
                    prov[pclass]["real"] += 1
                if f in sf:
                    prov[pclass]["sim"] += 1
                # "Present" means HAS A VALUE, the same test ``_cells`` uses — a key holding an
                # explicit null is absent, so a null-vs-value cell classifies as missing/extra
                # (content one side lacks) rather than `wrong` (two differing values).
                in_r, in_s = re.get(f) is not None, se.get(f) is not None
                kind = _kind(re.get(f) if in_r else se.get(f))
                bf = by_field.setdefault(f, {"correct": 0, "wrong": 0, "missing": 0, "extra": 0, "kind": kind})
                if in_r and in_s and _equal(re.get(f), se.get(f)):
                    correct += 1
                    correct_r += f in rf      # recall numerator ⊆ real-touched
                    correct_s += f in sf      # precision numerator ⊆ sim-touched
                    prov[pclass]["correct_r"] += f in rf
                    prov[pclass]["correct_s"] += f in sf
                    bf["correct"] += 1
                    # Correct ONLY because floats were quantized. Scored as correct (it is noise,
                    # not infidelity) but recorded so the forgiveness is visible in the report
                    # instead of silently vanishing into the match count.
                    if _float_noise(re.get(f), se.get(f)):
                        noise += 1
                        if len(noise_cells) < _MAX_MISMATCHES:
                            noise_cells.append({"pk": k, "field": f, "cat": "noise",
                                                "real": re.get(f), "sim": se.get(f)})
                else:
                    # Four disjoint outcomes: value_wrong (both, differ) | missing (real-only) | extra (sim-only).
                    cat = "wrong" if (in_r and in_s) else ("missing" if in_r else "extra")
                    bf[cat] += 1
                    if cat == "wrong":
                        wrong += 1
                    elif cat == "missing":
                        miss_f += 1
                    else:
                        extra_f += 1
                    bad_kind[kind] += 1
                    if len(mismatches) < _MAX_MISMATCHES:
                        mismatches.append({"pk": k, "field": f, "cat": cat,
                                           "real": re.get(f), "sim": se.get(f)})
                # Leaf-grained twin of this field — the SAME touched-metric one grain finer: a leaf is
                # touched if its value changed from the seed on that side, correct if changed to the same
                # value on both. So a flights list wrong only on price scores its other leaves correct.
                lr, ls, lc = _leaf_scores(
                    r0e.get(f, _LEAF_MISS) if isinstance(r0e, dict) else _LEAF_MISS,
                    s0e.get(f, _LEAF_MISS) if isinstance(s0e, dict) else _LEAF_MISS,
                    re.get(f, _LEAF_MISS), se.get(f, _LEAF_MISS))
                leaf_real += lr
                leaf_sim += ls
                leaf_correct += lc

        # Unmatched entities: every (touched) real field is unreproduced (→ recall), every (touched)
        # sim field is unsupported (→ precision). pk excluded — the identity gap is the entity residual.
        # These land in the pooled denominators, so they must be classified too — otherwise the
        # three provenance classes would not sum back to real_cells / sim_cells.
        for k in r_keys - s_keys:
            e, e0 = r_idx[k], r0_idx.get(k)
            fs = _score_fields(e, e0)
            real_cells += len(fs)
            if isinstance(e, dict):
                sp = _value_parts(e0) if isinstance(e0, dict) else set()
                for f in fs:
                    prov[_provenance(e.get(f), sp, arg_parts)]["real"] += 1
            leaf_real += sum(_leaf_touched_one(e0.get(f, _LEAF_MISS) if isinstance(e0, dict) else _LEAF_MISS,
                                               e.get(f, _LEAF_MISS)) for f in fs) if isinstance(e, dict) else 0
        for k in s_keys - r_keys:
            e, e0 = s_idx[k], s0_idx.get(k)
            fs = _score_fields(e, e0)
            sim_cells += len(fs)
            if isinstance(e, dict):
                sp = _value_parts(e0) if isinstance(e0, dict) else set()
                for f in fs:
                    prov[_provenance(e.get(f), sp, arg_parts)]["sim"] += 1
            leaf_sim += sum(_leaf_touched_one(e0.get(f, _LEAF_MISS) if isinstance(e0, dict) else _LEAF_MISS,
                                              e.get(f, _LEAF_MISS)) for f in fs) if isinstance(e, dict) else 0

        by_field_out = {
            f: {"correct": v["correct"], "wrong": v["wrong"], "missing": v["missing"], "extra": v["extra"],
                "compared": (c := v["correct"] + v["wrong"] + v["missing"] + v["extra"]),
                "bad": c - v["correct"],
                "accuracy": v["correct"] / c if c else 1.0,
                "kind": v["kind"]}
            for f, v in by_field.items()
        }
        field_accs.extend(bf["accuracy"] for bf in by_field_out.values())
        recall = correct_r / real_cells if real_cells else 1.0
        precision = correct_s / sim_cells if sim_cells else 1.0
        for c in PROVENANCE_CLASSES:
            for k2 in ("real", "sim", "correct_r", "correct_s"):
                prov_totals[c][k2] += prov[c][k2]

        per_store[store] = {
            "entity": _pr_f1(len(matched), len(r_keys), len(s_keys)),
            "field_accuracy": correct / both_cells if both_cells else 1.0,  # conditional (matched only)
            "field": {
                "recall": recall, "precision": precision, "f1": _f1(precision, recall),
                "conditional_accuracy": correct / both_cells if both_cells else 1.0,
                "correct": correct, "wrong": wrong, "missing": miss_f, "extra": extra_f,
                # Rate numerators, each ⊆ its own denominator (see correct_r/correct_s above).
                "correct_real": correct_r, "correct_sim": correct_s,
                "real_cells": real_cells,
                "sim_cells": sim_cells, "both_cells": both_cells, "total_fields": total_fields,
                "by_field": by_field_out, "bad_by_kind": bad_kind,
                # Cells counted CORRECT only because floats were quantized (see _float_noise). Not a
                # failure and not part of any rate — provenance, so a reader can see the forgiveness
                # fired rather than inferring it from a silent match.
                "noise": noise,
            },
            # Leaf-grained twin of ``field`` — same recall/precision, one level finer (nested values
            # expanded to scalar leaves and aligned, so a field wrong on one sub-value scores partial).
            "leaf": {
                "recall": leaf_correct / leaf_real if leaf_real else 1.0,
                "precision": leaf_correct / leaf_sim if leaf_sim else 1.0,
                "correct": leaf_correct, "real_leaves": leaf_real,
                "sim_leaves": leaf_sim, "total_leaves": leaf_total,
            },
            "missing": sorted(r_keys - s_keys),   # in real, sim dropped it
            "spurious": sorted(s_keys - r_keys),  # sim invented it
            "mismatches": mismatches,
            "noise_cells": noise_cells,           # forgiven float pairs, both sides verbatim
        }
        tot_matched += len(matched)
        tot_real += len(r_keys)
        tot_sim += len(s_keys)
        tot_correct += correct
        tot_correct_r += correct_r
        tot_correct_s += correct_s
        tot_wrong += wrong
        tot_noise += noise
        tot_missf += miss_f
        tot_extraf += extra_f
        tot_real_cells += real_cells
        tot_sim_cells += sim_cells
        tot_both_cells += both_cells
        tot_total_fields += total_fields
        tot_leaf_correct += leaf_correct
        tot_leaf_real += leaf_real
        tot_leaf_sim += leaf_sim
        tot_leaf_total += leaf_total
        tot_ignored += ignored
        tot_missing += len(r_keys - s_keys)
        tot_spurious += len(s_keys - r_keys)
        for kk in tot_bad_kind:
            tot_bad_kind[kk] += bad_kind[kk]

    field_recall = tot_correct_r / tot_real_cells if tot_real_cells else 1.0
    field_precision = tot_correct_s / tot_sim_cells if tot_sim_cells else 1.0
    leaf_recall = tot_leaf_correct / tot_leaf_real if tot_leaf_real else 1.0
    leaf_precision = tot_leaf_correct / tot_leaf_sim if tot_leaf_sim else 1.0
    # The partition must be exactly that: every scored cell in one class, none invented. A drift here
    # means a denominator was incremented without being classified, which would make the `novel`
    # subset quietly non-comparable to the pooled figure it is meant to explain.
    assert sum(prov_totals[c]["real"] for c in PROVENANCE_CLASSES) == tot_real_cells, (
        "provenance real_cells do not sum to the pooled denominator"
    )
    assert sum(prov_totals[c]["sim"] for c in PROVENANCE_CLASSES) == tot_sim_cells, (
        "provenance sim_cells do not sum to the pooled denominator"
    )
    return {
        "per_store": per_store,
        "overall": {
            "entity": _pr_f1(tot_matched, tot_real, tot_sim),
            "matched": tot_matched,          # entities present on BOTH sides (basis for the conditional score)
            # Entity-metric denominators, so entity recall/precision can be POOLED across tasks the
            # same way the field/leaf micro numbers are (matched ÷ Σreal, matched ÷ Σsim).
            "entity_real": tot_real,         # recall denom: entities in real's touched scope
            "entity_sim": tot_sim,           # precision denom: entities in sim's touched scope
            "fields": tot_both_cells,        # cells over matched entities (conditional denominator)
            "field_accuracy": tot_correct / tot_both_cells if tot_both_cells else 1.0,  # micro, conditional
            # UNCONDITIONAL field fidelity — over ALL cells incl. dropped/fabricated entities.
            "field_recall": field_recall,
            "field_precision": field_precision,
            "field_f1": _f1(field_precision, field_recall),
            "field_accuracy_macro": (sum(field_accs) / len(field_accs)) if field_accs else 1.0,
            # Leaf-grained field fidelity — the cell metric one level finer: a whole list/dict is
            # expanded to its scalar leaves and aligned, so a field wrong on one sub-value (e.g.
            # flights[].price) scores its other leaves correct instead of the entire field wrong.
            # Provenance partition of the SAME cell denominators (see PROVENANCE_CLASSES). A
            # diagnostic, not a headline: the pooled figures above are untouched, and these three
            # classes sum back to them (asserted below). `novel` is the discriminating subset —
            # cells whose value the simulator had to PRODUCE rather than copy from the request or
            # from elsewhere in the record.
            "provenance": {
                c: {
                    "real_cells": prov_totals[c]["real"],
                    "sim_cells": prov_totals[c]["sim"],
                    "correct_real": prov_totals[c]["correct_r"],
                    "correct_sim": prov_totals[c]["correct_s"],
                    "recall": (prov_totals[c]["correct_r"] / prov_totals[c]["real"]
                               if prov_totals[c]["real"] else 1.0),
                    "precision": (prov_totals[c]["correct_s"] / prov_totals[c]["sim"]
                                  if prov_totals[c]["sim"] else 1.0),
                    "f1": _f1(
                        prov_totals[c]["correct_s"] / prov_totals[c]["sim"] if prov_totals[c]["sim"] else 1.0,
                        prov_totals[c]["correct_r"] / prov_totals[c]["real"] if prov_totals[c]["real"] else 1.0,
                    ),
                }
                for c in PROVENANCE_CLASSES
            },
            "leaf_recall": leaf_recall,
            "leaf_precision": leaf_precision,
            "leaf_f1": _f1(leaf_precision, leaf_recall),
            "leaf_correct": tot_leaf_correct,       # leaves changed to the same value on both sides (single numerator)
            "leaf_real": tot_leaf_real,      # recall denom: leaves of real-touched fields
            "leaf_sim": tot_leaf_sim,        # precision denom: leaves of sim-touched fields
            "leaf_total": tot_leaf_total,    # all leaves on matched entities (context)
            "correct_cells": tot_correct,
            # Rate numerators for MICRO pooling across tasks — must pair with real_cells / sim_cells
            # respectively (pooling correct_cells against either denominator overcounts).
            "correct_cells_real": tot_correct_r,
            "correct_cells_sim": tot_correct_s,
            # Four-cell split over MATCHED entities (correct + these three = matched cells):
            "field_wrong": tot_wrong,        # present both sides, values differ
            "field_missing": tot_missf,      # field in real, absent in sim
            "field_extra": tot_extraf,       # field in sim, absent in real
            "real_cells": tot_real_cells,    # recall denominator (real-touched fields)
            "sim_cells": tot_sim_cells,      # precision denominator (sim-touched fields)
            "total_fields": tot_total_fields,  # ALL comparable fields on matched entities (context)
            "bad_by_kind": tot_bad_kind,     # bad cells split scalar/list/dict (granularity signal)
            # Divergence counts (denominator-free). `mismatched_fields` is the TRUE
            # total (both_cells - correct); the per-store `mismatches` list is capped at
            # _MAX_MISMATCHES for display, so its length can undercount this.
            "missing": tot_missing,
            "spurious": tot_spurious,
            "mismatched_fields": tot_both_cells - tot_correct,
            # Volatile field-instances skipped over matched entities (provenance, not a signal).
            "ignored_field_instances": tot_ignored,
            # Cells scored CORRECT only because floats were quantized (⊆ correct_cells, never a
            # failure). Provenance, like ignored_field_instances: it makes the noise forgiveness
            # auditable from a report instead of invisible inside the match count.
            "float_noise_cells": tot_noise,
        },
    }


def verdict(diff: dict[str, Any], db_hash_match: bool) -> str:
    """One-word faithfulness verdict for a task:

      * ``faithful`` — no residual remains (``db_hash_match`` implies this).
      * ``diverged`` — any residual (missing / spurious / mismatched field) remains.

    `db_hash_match` is NOT a third verdict. It is a strictly stronger CROSS-CHECK, reported
    beside the verdict as its own bit (`db_hash_match` in the diff), because it sees what the
    residual diff structurally cannot: untouched entities and unreconciled ids. That is why
    `identity_check` asserts on it rather than on the verdict.

    It used to be the verdict `exact`, with `equivalent` for "residual 0 but hash differs". Both
    were dropped as verdicts: the exact/equivalent boundary is JSON SPELLING, not fidelity —
    every driver of `equivalent` is a normalization we deliberately declared (reconciled ids,
    volatile fields), so it moves with the serializer while faithfulness does not. The
    informative quantity is the GAP: faithful-but-not-hash-matching counts our own concessions,
    which belongs with the provenance counters, not with the fidelity grades.

    It is still passed in (not read off the diff) so verdict and hash can never contradict:
    a hash match with a non-zero residual is a scorer bug, and asserting it here is where it
    surfaces.
    """
    o = diff["overall"]
    residual = o["missing"] + o["spurious"] + o["mismatched_fields"]
    assert not (db_hash_match and residual), "hash match with residual — scorer bug"
    return "diverged" if residual else "faithful"


def classify_residuals(diff: dict[str, Any], real_wrote_stores: set[str]) -> dict[str, Any]:
    """Classify each residual entity by FAILURE MODE, using the real replay as the oracle for
    which stores the gold actions legitimately wrote (``real_wrote_stores`` = stores real
    changed between S0 and Sn). Pure: depends only on the diff + that set.

      * ``fabricated``  — a spurious entity in a store real NEVER wrote → the sim invented it
                          (write-on-read; e.g. airline task 9's flights).
      * ``extra_write`` — a spurious entity in a store real DID write → a wrong/extra write.
      * ``dropped``     — a missing entity (real wrote it, the sim didn't).
      * ``bad_field``   — value mismatches on matched entities (= overall mismatched_fields).

    Returns aggregate counts plus per-store entity-id lists for drill-down.
    """
    per_store: dict[str, dict[str, list[str]]] = {}
    fabricated = extra_write = dropped = 0
    for store, st in diff["per_store"].items():
        real_wrote = store in real_wrote_stores
        fab = [pk for pk in st["spurious"]] if not real_wrote else []
        ext = [pk for pk in st["spurious"]] if real_wrote else []
        drp = list(st["missing"])
        if fab or ext or drp:
            per_store[store] = {"fabricated": fab, "extra_write": ext, "dropped": drp}
        fabricated += len(fab)
        extra_write += len(ext)
        dropped += len(drp)
    return {
        "fabricated": fabricated,
        "extra_write": extra_write,
        "dropped": dropped,
        "bad_field": diff["overall"]["mismatched_fields"],
        "per_store": per_store,
    }


def directional_diff(diff: dict[str, Any]) -> dict[str, Any]:
    """A copy of a ``diff_states`` result with the entity-id lists renamed so the SERIALIZED
    diff speaks a single, direction-explicit vocabulary: ``missing`` -> ``only_in_real``
    (REAL had it, SIM dropped it) and ``spurious`` -> ``only_in_sim`` (SIM invented it), in
    both ``per_store`` and ``overall``. Everything else (scores, ``mismatches``, counts) is
    passed through unchanged. Used only when writing the diff; the in-memory ``diff_states``
    contract (``missing`` / ``spurious``) is left intact for the run summary and continuity."""
    _rename = {"missing": "only_in_real", "spurious": "only_in_sim"}
    per_store = {
        store: {(_rename.get(k, k)): v for k, v in st.items()}
        for store, st in diff["per_store"].items()
    }
    overall = {(_rename.get(k, k)): v for k, v in diff["overall"].items()}
    return {"per_store": per_store, "overall": overall}


def build_findings(diff: dict[str, Any], classes: dict[str, Any]) -> dict[str, Any]:
    """Fold the two overlapping views a diff produces — the entity IR lists
    (``missing`` / ``spurious`` / ``mismatches``) and the failure-mode classification
    (``dropped`` / ``extra_write`` / ``fabricated`` / ``bad_field``) — into ONE flat,
    direction-labeled list where each divergence appears exactly once, plus a count summary.

    Each finding carries both ``direction`` (only_in_real / only_in_sim / field_mismatch —
    which side, per ``REFERENCE_FRAME``) and ``failure`` (the failure mode). Field mismatches
    additionally carry ``field`` and the ``real`` / ``sim`` values. The ordering is stable:
    per store (sorted), then dropped, extra/fabricated, then field mismatches.

    ``summary`` reports the TRUE totals from ``overall`` (uncapped), so it may exceed the
    number of listed ``field_mismatch`` findings (that list inherits the diff's 50-item cap).
    """
    cps = classes.get("per_store", {})
    findings: list[dict[str, Any]] = []
    for store in sorted(diff["per_store"]):
        st = diff["per_store"][store]
        fab = set(cps.get(store, {}).get("fabricated", ()))
        for pk in st["missing"]:
            findings.append({"store": store, "id": pk,
                             "direction": "only_in_real", "failure": "dropped"})
        for pk in st["spurious"]:
            findings.append({"store": store, "id": pk, "direction": "only_in_sim",
                             "failure": "fabricated" if pk in fab else "extra_write"})
        for m in st["mismatches"]:
            findings.append({"store": store, "id": m["pk"], "direction": "field_mismatch",
                             "failure": "bad_field", "field": m["field"],
                             "real": m["real"], "sim": m["sim"]})
    # One vocabulary: the four disjoint failure-mode counts (true / uncapped totals). Direction
    # (only_in_real / only_in_sim / field_mismatch) lives per-row on each finding and in the diff
    # block, so it is not repeated here as a redundant count.
    summary = {
        "dropped": classes["dropped"],          # only_in_real
        "extra_write": classes["extra_write"],  # only_in_sim, store real wrote
        "fabricated": classes["fabricated"],    # only_in_sim, store real never wrote
        "bad_field": classes["bad_field"],      # field_mismatch
    }
    return {"findings": findings, "summary": summary}
