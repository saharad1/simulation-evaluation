#!/usr/bin/env python3
"""Classify fidelity-eval divergences by MECHANISM — what the sim did wrong to
state — rather than by which field it did it to.

    python3 scripts/fidelity/taxonomy.py <run_dir> [--seed] [--json] [--examples N]
    python3 scripts/fidelity/taxonomy.py --self-check

Field names are domain vocabulary, so a field-keyed taxonomy dies at the domain
boundary: airline ``users.payment_methods``, airline ``users[].reservations`` and
telecom ``bills.line_items`` are three names for one bug (a side-effect the sim
never propagated). Mechanisms transfer; field names do not. Field names are still
reported, as evidence under each mechanism.

Two axes per divergence:

  mechanism  — M1..M8 below, or UNCLASSIFIED
  provenance — sim-bug | harness-artifact

``harness-artifact`` exists because old runs predate scorer fixes. Float noise
(real ``-16.63`` vs sim ``-16.630000000000024``) was graded as a mismatch before
``state_diff._quantize_floats`` landed; those cells are not sim infidelity and
must be counted-and-excluded rather than silently re-litigated on every reread.
Provenance is decided by the CURRENT scorer, imported from state_diff, so this
script and the scorer can never disagree about what counts as noise.

THERE IS NO CATCH-ALL BIN. Every rule is a specific predicate; anything matching
none lands in UNCLASSIFIED. A catch-all would launder unknown failure modes as
explained ones — the first version of this script binned 555 telecom
``bills.total_due`` divergences as "derived rule not applied" purely because they
were scalars, and so reported total coverage of a domain it modelled nothing of.
A nonzero UNCLASSIFIED count is the script working.

Sources, because two kinds of defect:
  tasks/*/final/diff.json     state divergences (what the sim wrote wrong)
  tasks/*/sim/responses.json  read divergences (an empty search never reaches
                              the DB, so no state diff can see it)
  tasks/*/sim/step-00.json    seed, for the "sim never touched this" test (--seed;
                              off by default, it is ~5 MB per task)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

MECHANISMS = {
    "M0-unchanged-from-seed": "sim left the field at its seed value; real changed it",
    "M0a-append-omitted": "sim kept the seed value verbatim; real APPENDED to it",
    "M1-collection-not-populated": "sim wrote an empty collection where real wrote entries",
    "M2-slot-overreach": "sim filled a field real left unset (null/absent)",
    "M3-slot-omitted": "sim left a field unset that real filled",
    "M4-collection-collapsed": "multi-entry collection reduced to a single net entry",
    "M4x-collection-oversplit": "sim wrote MORE entries than real (extra/split transactions)",
    "M5-member-missing": "collection missing specific members real has",
    "M5x-member-retained": "collection kept members real removed (consumed/spent)",
    "M5e-element-dropped": "fewer non-keyed elements than real (e.g. a passenger lost)",
    "M5k-keys-unenriched": "elements keep only the request's keys; real's enrichment absent",
    "M6-join-collapsed": "per-element values flattened to one repeated value",
    "M6r-real-join-collapsed": "REAL flattened per-element values; sim wrote them correctly",
    "M6s-state-differs": "non-numeric state/status value differs",
    "M7-value-differs": "identical shape and keys, numeric values differ",
    "M7s-scalar-differs": "bare numeric scalar differs (no structural claim)",
    "M8-content-invented": "right shape, freely-generated content (wording/enum/date off)",
    "M8-entity-dropped": "REAL wrote this entity, SIM did not",
    "M8-entity-invented": "SIM wrote an entity REAL never had",
    "M9-read-empty": "read tool returned [] (never reaches state)",
    "UNCLASSIFIED": "no predicate matched — inspect, then add a predicate",
}

#: Mechanisms whose divergence is NUMERIC, so an equal-delta match against another
#: field on the same entity means the second field merely re-reports the first
#: (see ``mark_consequences``). A structural mechanism (a dropped element, an
#: unenriched key) is a claim in its own right and is never demoted.
_NUMERIC_MECHANISMS = frozenset(
    {"M4-collection-collapsed", "M7-value-differs", "M7s-scalar-differs"}
)

#: Who to send to fix it. Only ``sim-bug`` is the simulator's fault; the other two
#: score against the sim without being its doing, so they are reported and then
#: excluded from the headline count.
PROVENANCE = {
    "sim-bug": "the simulator wrote it wrong",
    "harness-artifact": "scored as a mismatch by an older scorer; forgiven now",
    "real-side-defect": "the REAL env produced the odd value; sim was right",
    "scoring-policy": "same value, different numeric type; whether it counts is a scorer decision",
    "seed-unreachable": "the row real read does not exist in the sim's seed; no answer was possible",
    "consequence": "arithmetic restatement of another divergence on the same entity",
    "invalid-seed": "run started from a different DB than real; divergences are meaningless",
}


def seed_verdict(run_dir: Path) -> tuple[bool, str]:
    """(seed_ok, reason) from seed_check.json.

    A run whose sim did not start from real's DB cannot be diagnosed: every field
    then differs for a reason that has nothing to do with simulator behaviour.
    tau2-retail 2026-08-06-093612 is the case that forced this check — its sim was
    loaded with placeholder data (``item_tee_blue_m``), 1550 entities appear only
    in real, and the mechanisms it produced were pure fiction. Classifying that
    run at all is worse than refusing to.

    Older runs predate the ``seed_ok`` key, so fall back to the hash and the
    entity-overlap counts.
    """
    path = run_dir / "seed_check.json"
    if not path.exists():
        return True, "no seed_check.json — seed unverified, proceeding"
    try:
        check = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError) as exc:
        return True, f"unreadable seed_check.json ({exc}) — proceeding"

    if check.get("seed_ok") is True:
        return True, "seed_ok"

    only_real, only_sim = check.get("only_in_real") or 0, check.get("only_in_sim") or 0
    if only_real or only_sim:
        return False, f"{only_real} entities only in real, {only_sim} only in sim"
    if check.get("bad_field"):
        return False, f"{check['bad_field']} seed fields already differ before any action"

    # hash_match False with zero entity and zero field differences means the two
    # DBs agree everywhere the scorer looks; the hash also covers stores it does
    # not score. That is a scope difference, not a bad seed — rejecting on it
    # threw out 13 of 14 runs here, all of them diagnosable.
    if check.get("hash_match") is False:
        return True, "hash differs but scored stores agree (unscored stores or key order)"
    return True, "hash_match"

_MISSING = object()  # distinguishes "key absent" from "key present and null"


def _load_state_diff():
    """Load state_diff.py by path.

    Importing the package pulls tau2_kit/__init__, which needs the project's full
    runtime deps; this script must run against any archived artifact directory
    with nothing but stdlib. Loading the one module by path keeps the provenance
    rule sourced from the real scorer without that dependency.
    """
    path = Path(__file__).resolve().parents[2] / "src/simulation_evaluation/tau2_kit/eval/state_diff.py"
    spec = importlib.util.spec_from_file_location("_state_diff", path)
    if spec is None or spec.loader is None:  # pragma: no cover
        return None
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as exc:  # pragma: no cover
        print(f"warning: cannot load state_diff ({exc}); provenance disabled", file=sys.stderr)
        return None
    return module


_SD = _load_state_diff()


# ---------------------------------------------------------------- shape helpers


def _leaves(x: Any, path: str = "") -> dict[str, Any]:
    """Flatten to {path: scalar}. Lists index positionally, so a reorder reads as
    a difference here — callers only use this after establishing equal length."""
    if isinstance(x, dict):
        out: dict[str, Any] = {}
        for k, v in x.items():
            out.update(_leaves(v, f"{path}.{k}"))
        return out
    if isinstance(x, list):
        out = {}
        for i, v in enumerate(x):
            out.update(_leaves(v, f"{path}[{i}]"))
        return out
    return {path: x}


def _numeric(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _empty(x: Any) -> bool:
    return x in ([], {}, "") and x is not None


def _unset(x: Any) -> bool:
    return x is None or x is _MISSING


def _dict_elems(x: Any) -> bool:
    return isinstance(x, list) and bool(x) and all(isinstance(e, dict) for e in x)


def _has_numeric_field(rows: list[dict]) -> bool:
    return any(_numeric(v) for row in rows for v in row.values())


def _variants(rows: list[dict], key: str) -> int:
    # json, not the value itself: retail order items nest an unhashable
    # ``options`` dict, and a set() of raw values raises TypeError on it.
    return len({json.dumps(r.get(key), sort_keys=True, default=str) for r in rows})


def _collapsed_keys(many: list[dict], few: list[dict]) -> list[str]:
    """Keys where ``many`` varies across elements but ``few`` has strictly fewer
    distinct values — i.e. ``few`` lost per-element detail that ``many`` kept.

    Variance reduction, not total collapse: retail order #W9911714 has real
    repeating one item's attributes onto three of four lines while the fourth
    keeps its own, so a ``== 1`` test would miss it. Any strict drop in distinct
    values is the same defect at a different blast radius.

    Domain-independent: it asks only about variance, never what the keys mean.
    Directional, so callers test both ways — either side can be the collapsed one.
    """
    if len(many) < 2 or len(many) != len(few):
        return []
    keys = set(many[0]) & set(few[0])
    return sorted(
        k for k in keys if _variants(many, k) > 1 and _variants(few, k) < _variants(many, k)
    )


def _member_delta(real: Any, sim: Any) -> list[Any]:
    """Members present in real and absent from sim, for hashable-keyed collections."""
    if isinstance(real, dict) and isinstance(sim, dict):
        return sorted(set(real) - set(sim))
    if isinstance(real, list) and isinstance(sim, list):
        try:
            return sorted(set(real) - set(sim))  # scalar members only
        except TypeError:
            return []
    return []


# ------------------------------------------------------------------ the rules


def classify(real: Any, sim: Any, seed: Any = _MISSING, failure: str | None = None) -> tuple[str, str]:
    """Return (mechanism, provenance) for one divergence.

    Predicates run most-specific-first and the first match wins; ordering is
    load-bearing and noted where it matters.
    """
    if failure == "dropped":
        return "M8-entity-dropped", "sim-bug"
    if failure in ("fabricated", "extra_write"):
        return "M8-entity-invented", "sim-bug"

    # Both sides null: real serialized the key as null and the sim omitted it, so
    # the two agree on the only thing that is observable. ``state_diff._canonical``
    # deliberately keeps null-valued keys (``response_diff.exact`` needs the strict
    # test) and delegates null-insensitivity to ``_cells`` / ``db_hash._drop_nulls``
    # — but the FINDINGS path gets neither, so ``real: null, sim: null`` reaches a
    # report as a defect. Ten such rows exist in the captured corpus. Fixing it in
    # the scorer only helps future runs; this makes every archived run readable too.
    if real is None and sim is None:
        return "UNCLASSIFIED", "harness-artifact"

    # Provenance before any mechanism: a pair the current scorer forgives is not
    # a sim bug at all, and would otherwise be misread as M7 (values differ).
    if _SD is not None and not _unset(real) and not _unset(sim):
        try:
            if _SD._equal(real, sim):
                return "UNCLASSIFIED", "harness-artifact"
        except Exception:
            pass

    # Int-vs-float of the SAME value (real 1464.0, sim 1464). Unlike float noise,
    # the current scorer still grades this a mismatch — _equal(1464.0, 1464) is
    # False — so it is not a stale-artifact call but a live policy question: does
    # a JSON round-trip that drops ".0" count as infidelity? Surfaced under its
    # own provenance rather than answered here, since answering it belongs in
    # state_diff, not in a report script.
    # Detected on TYPE, not value: ``1464.0 == 1464`` is True in Python, so a
    # value comparison sees nothing here. The scorer compares canonical JSON
    # ("1464.0" vs "1464"), which is why it flags a pair Python calls equal.
    if not _unset(real) and not _unset(sim):
        real_leaves_t, sim_leaves_t = _leaves(real), _leaves(sim)
        if real_leaves_t.keys() == sim_leaves_t.keys():
            typed = [
                k
                for k in real_leaves_t
                if _numeric(real_leaves_t[k])
                and _numeric(sim_leaves_t[k])
                and type(real_leaves_t[k]) is not type(sim_leaves_t[k])
                and float(real_leaves_t[k]) == float(sim_leaves_t[k])
            ]
            others = [
                k
                for k in real_leaves_t
                if k not in typed and real_leaves_t[k] != sim_leaves_t[k]
            ]
            if typed and not others:
                return "UNCLASSIFIED", "scoring-policy"

    # Strongest available claim, so it precedes the shape rules: the sim did not
    # write this field at all. Needs --seed; skipped silently otherwise.
    if seed is not _MISSING:
        try:
            same_as_seed = _SD._equal(sim, seed) if _SD else sim == seed
            differs_from_seed = not (_SD._equal(real, seed) if _SD else real == seed)
        except Exception:
            same_as_seed = differs_from_seed = False
        if same_as_seed and differs_from_seed:
            # M0 says "did not write this field at all", which is wrong when the
            # field was correct and real APPENDED to it: airline
            # ``payment_history`` starts as the original charge and real adds the
            # refund row, so the sim's value is both unchanged-from-seed and a
            # correct prefix. Calling that "never written" hides the actual defect
            # (the append) behind a stronger claim than the evidence supports.
            if (isinstance(real, list) and isinstance(sim, list)
                    and len(real) > len(sim)
                    and (_SD._equal(real[: len(sim)], sim) if _SD else real[: len(sim)] == sim)):
                return "M0a-append-omitted", "sim-bug"
            return "M0-unchanged-from-seed", "sim-bug"

    if _unset(real) and not _unset(sim) and not _empty(sim):
        return "M2-slot-overreach", "sim-bug"
    if _unset(sim) and not _unset(real) and not _empty(real):
        return "M3-slot-omitted", "sim-bug"

    if _empty(sim) and not _empty(real) and not _unset(real):
        return "M1-collection-not-populated", "sim-bug"

    if _dict_elems(real) and _dict_elems(sim):
        # Before every shape rule: when sim's elements carry only a subset of
        # real's keys, the sim echoed the tool ARGUMENTS instead of the record the
        # real env builds. Airline ``flights`` is the case — sim writes just
        # {flight_number, date}, exactly what the caller passed, while real adds
        # origin/destination/price from the flight table. Nothing about prices or
        # lengths matters until the record is enriched at all.
        real_keys = set().union(*(set(e) for e in real))
        sim_keys = set().union(*(set(e) for e in sim))
        if sim_keys and sim_keys < real_keys:
            return "M5k-keys-unenriched", "sim-bug"
        if _collapsed_keys(real, sim):
            # Before M4: a collapsed join usually also shortens or reprices the
            # list, and the join is the more specific claim.
            return "M6-join-collapsed", "sim-bug"
        if _collapsed_keys(sim, real):
            # The same test inverted, and it does fire: retail order #W3295833
            # has REAL stamping the Skateboard's price and options onto the
            # Luggage Set line, while the sim wrote both correctly. The scorer
            # treats real as ground truth, so this scores against the sim — it is
            # not a sim bug, and calling it one would send someone to fix
            # correct code.
            return "M6r-real-join-collapsed", "real-side-defect"
        if len(sim) < len(real) and _has_numeric_field(real):
            return "M4-collection-collapsed", "sim-bug"
        if len(sim) > len(real) and _has_numeric_field(real):
            # Mirror of M4 and a distinct bug: the sim split one transaction into
            # several, or appended a zero-amount row real never wrote. Same
            # ledger-arithmetic origin, opposite direction, so it needs its own
            # bin rather than being lumped in with the collapse.
            return "M4x-collection-oversplit", "sim-bug"

    if _member_delta(real, sim):
        return "M5-member-missing", "sim-bug"
    # Mirror of M5, and distinct as a bug: real DELETED a member (a spent
    # certificate, a consumed voucher) and the sim retained it. Tested after M5
    # so a both-directions delta reads as the omission, the more common cause.
    if _member_delta(sim, real):
        return "M5x-member-retained", "sim-bug"
    # Shorter list of dict elements with no scalar key to diff on, so _member_delta
    # cannot see it: a passenger, an item, a line silently lost. Kept distinct from
    # M4 because there is no numeric field being netted — nothing was collapsed,
    # something was simply not written.
    if isinstance(real, list) and isinstance(sim, list) and len(sim) < len(real):
        return "M5e-element-dropped", "sim-bug"

    # Deliberately narrow, so it cannot become a catch-all: identical leaf paths,
    # and every difference numeric.
    real_leaves, sim_leaves = _leaves(real), _leaves(sim)
    if real_leaves.keys() == sim_leaves.keys():
        diffs = [k for k in real_leaves if real_leaves[k] != sim_leaves[k]]
        if diffs and all(_numeric(real_leaves[k]) and _numeric(sim_leaves[k]) for k in diffs):
            # A bare scalar pair has one leaf and no container, so "same shape"
            # is vacuous — it says only "two numbers differ", which explains
            # nothing. Kept separate from M7 so a structural finding is never
            # confused with an unexplained number; telecom's total_due lands
            # here rather than borrowing airline's mispricing diagnosis.
            structural = isinstance(real, (list, dict)) and isinstance(sim, (list, dict))
            return ("M7-value-differs" if structural else "M7s-scalar-differs"), "sim-bug"
        # Same leaf paths, but the divergence is not confined to numbers: the sim
        # matched the schema and then wrote its own content — its own wording, its
        # own enum spelling, its own date. Telecom line_items is the clear case
        # ("Data refueling: 2.0 GB at $2.0/GB"/Charge vs "Data refuel - 2.0 GB for
        # line L1002"/Refuel). Distinct from M7 because no arithmetic fix helps;
        # the sim needs the real record format, not a corrected number.
        # Containers only: a bare string pair carries no record to have invented,
        # and belongs to M6s (a state value) instead.
        if diffs and isinstance(real, (list, dict)) and any(isinstance(real_leaves[k], str) for k in diffs):
            return "M8-content-invented", "sim-bug"

    # Bare non-numeric scalars: a lifecycle/state value the sim advanced to the
    # wrong point ("delivered" vs "exchange requested"). Narrow on purpose —
    # both sides bare, non-numeric — so it stays a statement about state
    # machines rather than a bin for every leftover string.
    if not isinstance(real, (list, dict)) and not isinstance(sim, (list, dict)):
        if not _numeric(real) and not _numeric(sim):
            return "M6s-state-differs", "sim-bug"

    return "UNCLASSIFIED", "sim-bug"


# ------------------------------------------------- reachability (was it possible?)


def _pk_map_from_schema(run_dir: Path) -> dict[str, str]:
    """{collection: primary-key field} from the skill's ``schema.json``.

    Read from the run's own ``config.used.json`` skill name, looked up under
    ``eval-skills/<skill>/``. Returns {} when the schema is not beside this
    checkout — reachability then reports nothing rather than guessing, which is
    the same contract ``--seed`` follows for step-00.
    """
    try:
        skill = json.loads((run_dir / "config.used.json").read_text()).get("skill")
    except (json.JSONDecodeError, OSError, AttributeError):
        return {}
    if not skill:
        return {}
    path = Path(__file__).resolve().parents[2] / "eval-skills" / skill / "schema.json"
    try:
        schema = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return {}
    out: dict[str, str] = {}
    for collection, spec in (schema.get("properties") or {}).items():
        ref = ((spec.get("items") or {}).get("$ref") or "").rsplit("/", 1)[-1]
        pk = ((schema.get("$defs") or {}).get(ref) or {}).get("x-primary-key")
        if pk:
            out[collection] = pk
    return out


def _seed_rows(task: Path, pk_map: dict[str, str]) -> dict[str, dict[str, dict[str, str]]]:
    """{store: {pk_value: {string field: value}}} from the sim's step-00 snapshot.

    STRING fields only. Numerics are the thing under dispute — a price the sim got
    wrong must not make its own row look unreachable — while ids, codes and dates
    are what identify a row, and are exactly what a lookup filters on.
    """
    path = task / "sim" / "step-00.json"
    if not path.exists():
        return {}
    try:
        state = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return {}
    out: dict[str, dict[str, dict[str, str]]] = {}
    for store, pk in pk_map.items():
        rows = state.get(store)
        rows = list(rows.values()) if isinstance(rows, dict) else rows
        if not isinstance(rows, list):
            continue
        out[store] = {
            row[pk]: {k: v for k, v in row.items() if isinstance(v, str)}
            for row in rows
            if isinstance(row, dict) and isinstance(row.get(pk), str)
        }
    return out


def _unreachable(value: Any, seed_rows: dict[str, dict[str, dict[str, str]]],
                 pk_map: dict[str, str]) -> str | None:
    """Why the REAL value could not have been produced from the sim's seed, or None.

    An element is resolved to a seed row by PRIMARY-KEY VALUE, then its remaining
    string fields are compared against that row. Two ways to be unreachable: the
    keyed row is absent entirely, or it exists but disagrees on a string field the
    element also carries — the airline case, where real books ``HAT023`` on
    ``2024-05-28`` while the sim's seed holds that flight only on ``2024-05-16``
    (the schema keys Flight by ``flight_number`` alone, so the transform collapsed
    30 dates to one and the other 29 are simply not in the world the sim was given).

    Resolving by pk VALUE rather than by "does any row match all fields" is what
    keeps this honest: the loose version fired on 631 telecom ``bills.line_items``
    and every retail ``payment_history`` — newly-created records that were never
    seed lookups at all — and would have laundered real sim bugs as unanswerable.
    """
    if not pk_map or not seed_rows:
        return None
    elements = value if isinstance(value, list) else [value]
    for element in elements:
        if not isinstance(element, dict):
            continue
        for store, pk in pk_map.items():
            key = element.get(pk)
            if not isinstance(key, str) or store not in seed_rows:
                continue
            row = seed_rows[store].get(key)
            if row is None:
                return f"{store}/{key} is not in the sim's seed"
            for field, seeded in row.items():
                if isinstance(element.get(field), str) and element[field] != seeded:
                    return (f"{store}/{key} exists but with {field}={seeded!r}, "
                            f"not {element[field]!r}")
    return None


def _unsatisfiable(args: Any, seed_rows: dict[str, dict[str, dict[str, str]]]) -> str | None:
    """Why an empty read was the only possible answer, or None.

    A search's string arguments are filters. If NO seed row in ANY store satisfies
    all of them, ``[]`` is the correct response to a question about a world that
    does not contain the row — not a lookup the simulator fumbled. This is the
    airline ``search_direct_flight`` case: 19 of 19 empty results in the reference
    run ask for a flight-date the seed does not hold.

    Filters must be matched against WHOLE rows (all args on one row), never
    field-by-field across different rows: origin=ORD and date=2024-05-26 both exist
    in the seed, just never together, and that conjunction is the whole question.

    Unlike ``_unreachable`` this cannot resolve by primary key — a search argument
    set carries no pk — so it scans. Conservative by construction: any row
    satisfying every filter means the sim COULD have answered, and nothing is
    forgiven.
    """
    if not isinstance(args, dict) or not seed_rows:
        return None
    filters = {k: v for k, v in args.items() if isinstance(v, str)}
    if not filters:
        return None
    for rows in seed_rows.values():
        for row in rows.values():
            shared = {k: v for k, v in filters.items() if k in row}
            if len(shared) == len(filters) and all(row[k] == v for k, v in shared.items()):
                return None
    shown = ", ".join(f"{k}={v!r}" for k, v in sorted(filters.items()))
    return f"no seed row satisfies {shown}"


# ------------------------------------------------------------------ collection


def _seed_lookup(task: Path) -> dict[tuple[str, str, str], Any]:
    """{(store, entity_id, field): seed_value} from the sim's step-00 snapshot."""
    path = task / "sim" / "step-00.json"
    if not path.exists():
        return {}
    try:
        state = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return {}
    out: dict[tuple[str, str, str], Any] = {}
    for store, entities in state.items():
        rows = entities.values() if isinstance(entities, dict) else entities
        if not isinstance(rows, (list, type({}.values()))):
            continue
        for row in rows:
            if not isinstance(row, dict):
                continue
            # Entity id key is domain-specific; take the first *_id that ends in
            # _id, else any 'id'. Misses just mean no seed comparison for that row.
            pk = next(
                (row[k] for k in row if k in ("id",) or (k.endswith("_id") and store[:3] in k)),
                row.get("id"),
            )
            if pk is None:
                continue
            for field, value in row.items():
                out[(store, str(pk), field)] = value
    return out


def _fmt(value: Any, width: int = 110) -> str:
    if value is _MISSING:
        return "<absent>"
    text = json.dumps(value, default=str)
    return text if len(text) <= width else text[: width - 1] + "…"


def _sum_numbers(x: Any) -> float:
    """Every number anywhere inside ``x``, added up. Bools excluded (True is not 1)."""
    if isinstance(x, bool):
        return 0.0
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, dict):
        return sum(_sum_numbers(v) for v in x.values())
    if isinstance(x, list):
        return sum(_sum_numbers(e) for e in x)
    return 0.0


def mark_consequences(hits: list[dict]) -> int:
    """Re-tag numeric divergences that merely restate another one on the same entity.

    When two fields of one entity are off by the SAME amount, the second carries no
    information the first did not: telecom's ``bills.total_due`` moves by exactly
    what ``line_items`` moved by (631 pairs across the corpus — the very case this
    module's docstring cites as what forced the no-catch-all rule), and an airline
    ``payment_history`` total moves by exactly the sum of its repriced ``flights``.
    Reporting both as independent defects counts one root cause twice and sends a
    reader to fix a field that is doing its arithmetic correctly.

    Deliberately conservative in three ways. Equality of DELTAS, not of values, so
    two fields that merely happen to be wrong are untouched. Only mechanisms in
    ``_NUMERIC_MECHANISMS`` are demoted, so a structural claim (a lost element, an
    unenriched key) keeps its own diagnosis even when its numbers happen to line up.
    And the ROOT is kept at ``sim-bug``: the first field by report order survives,
    so every group retains one actionable finding and the count can never reach zero
    while a real divergence exists.

    Returns the number of hits re-tagged. Mutates ``hits`` in place.
    """
    # A root may itself be seed-unreachable: when an unbuildable price moves a total
    # by exactly its own delta, the total is no more the simulator's doing than the
    # price was. Only sim-bug hits are ever DEMOTED, so an already-excluded finding
    # cannot be double-counted.
    roots = {"sim-bug", "seed-unreachable"}
    groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for hit in hits:
        if hit["provenance"] in roots and hit["unit"] == "field" and hit.get("store"):
            groups[(hit["task"], hit["store"], hit["where"].split(".")[0])].append(hit)

    tagged = 0
    for group in groups.values():
        if len(group) < 2:
            continue
        deltas = [
            (hit, _sum_numbers(hit.get("_sim_raw")) - _sum_numbers(hit.get("_real_raw")))
            for hit in group
        ]
        for i, (hit, delta) in enumerate(deltas):
            if (delta == 0.0 or hit["mechanism"] not in _NUMERIC_MECHANISMS
                    or hit["provenance"] != "sim-bug"):
                continue
            root = next(
                (other for other, other_delta in deltas[:i]
                 if other_delta != 0.0 and abs(other_delta - delta) < 1e-6),
                None,
            )
            if root is not None:
                hit["provenance"] = "consequence"
                hit["consequence_of"] = root["field"]
                tagged += 1
    return tagged


def collect(run_dir: Path, use_seed: bool = False) -> list[dict]:
    hits: list[dict] = []
    stale_format: set[str] = set()
    # Reachability needs the sim's seed AND the skill's pk_map. Both are cheap to
    # miss (archived run, schema not beside this checkout) and the rule then simply
    # reports nothing, exactly as --seed does when step-00 is absent.
    pk_map = _pk_map_from_schema(run_dir)
    task_dirs = sorted(
        (p for p in (run_dir / "tasks").iterdir() if p.is_dir()),
        key=lambda p: (len(p.name), p.name),
    )
    # One seed snapshot for the whole run: every task starts from the same DB (that
    # is what seed_check.json asserts), and these files run ~5 MB each.
    seed_rows: dict[str, dict[str, dict[str, str]]] = {}
    for task in task_dirs:
        if pk_map:
            seed_rows = _seed_rows(task, pk_map)
            if seed_rows:
                break
    for task in task_dirs:
        diff_path = task / "final" / "diff.json"
        if diff_path.exists():
            diff = json.loads(diff_path.read_text())
            if "findings" not in diff:
                # Pre-directional_diff format (no findings list). Nothing to
                # classify — these runs store only per-store metrics, and inventing
                # findings from them would be guesswork.
                stale_format.add(task.name)
                continue
            seeds = _seed_lookup(task) if use_seed else {}
            for finding in diff["findings"]:
                store = finding.get("store")
                entity, field = str(finding.get("id")), finding.get("field")
                real = finding.get("real", _MISSING)
                sim = finding.get("sim", _MISSING)
                seed = seeds.get((store, entity, field), _MISSING) if use_seed else _MISSING
                mech, prov = classify(real, sim, seed, finding.get("failure"))
                # Reachability outranks the mechanism's provenance: a value the sim
                # had no way to produce is not a simulator defect, whatever shape
                # the divergence took. Only downgrades sim-bug — a float-noise or
                # real-side call already says something the seed cannot override.
                why = _unreachable(real, seed_rows, pk_map) if prov == "sim-bug" else None
                hits.append(
                    {
                        "task": task.name,
                        "mechanism": mech,
                        "provenance": "seed-unreachable" if why else prov,
                        "unit": "field",
                        "store": store,
                        "field": field,
                        "where": f"{store}/{entity}" + (f".{field}" if field else ""),
                        "real": _fmt(real),
                        "sim": _fmt(sim),
                        **({"unreachable": why} if why else {}),
                        # Raw values too: the plain renderer diffs individual leaves
                        # ("price: 105 -> 146") and cannot do that from a truncated
                        # display string.
                        "_real_raw": None if real is _MISSING else real,
                        "_sim_raw": None if sim is _MISSING else sim,
                        "_real_set": real is not _MISSING,
                        "_sim_set": sim is not _MISSING,
                    }
                )
            listed, counted = len(diff["findings"]), sum(diff["summary"].values())
            if listed < counted:
                print(
                    f"warning: {task.name} findings truncated ({listed} listed, {counted} counted) "
                    "— mechanism counts undercount this task",
                    file=sys.stderr,
                )

        responses_path = task / "sim" / "responses.json"
        if responses_path.exists():
            try:
                calls = json.loads(responses_path.read_text())
            except (json.JSONDecodeError, OSError):
                calls = []
            for i, call in enumerate(calls):
                tool = call.get("tool", "")
                try:
                    returns = json.loads(call["response"]).get("returns", _MISSING)
                except (json.JSONDecodeError, TypeError, KeyError, AttributeError):
                    continue
                if returns == []:
                    why = _unsatisfiable(call.get("args"), seed_rows)
                    hits.append(
                        {
                            "task": task.name,
                            "mechanism": "M9-read-empty",
                            "provenance": "seed-unreachable" if why else "sim-bug",
                            "unit": "call",
                            "store": None,
                            "field": tool,
                            "where": f"call[{i}] {tool}",
                            "real": _fmt(call.get("args")),
                            "sim": "[]",
                            **({"unreachable": why} if why else {}),
                        }
                    )
    if stale_format:
        # Loud, because silence here would read as "no differences found" when the
        # truth is "this run predates the diff format and was never inspected".
        print(
            f"warning: {len(stale_format)} task(s) use a pre-findings diff.json and were SKIPPED "
            "— re-run the eval's rescore to regenerate them",
            file=sys.stderr,
        )
    # Last, and over the whole run: a consequence is defined relative to the other
    # findings on its entity, so it cannot be decided while they are still arriving.
    mark_consequences(hits)
    return hits


# ---------------------------------------------------------------------- report


#: Plain-English rendering of each mechanism, in the imperative "what the sim did"
#: voice. The M-codes are for grouping and trend tracking; nobody should have to
#: learn them to read the report.
PLAIN = {
    "M0-unchanged-from-seed": "did not write this field at all (still the starting value)",
    "M0a-append-omitted": "kept the starting value but never added the new entry",
    "M1-collection-not-populated": "left the list empty",
    "M2-slot-overreach": "filled in a field that should have stayed empty",
    "M3-slot-omitted": "left a field empty that should have been filled",
    "M4-collection-collapsed": "wrote one combined entry instead of several separate ones",
    "M4x-collection-oversplit": "wrote extra entries",
    "M5-member-missing": "did not add the new item to this list",
    "M5x-member-retained": "kept an item that should have been removed",
    "M5e-element-dropped": "wrote fewer entries than it should have",
    "M5k-keys-unenriched": "saved only what the caller passed, without looking up the rest",
    "M6-join-collapsed": "copied one entry's details onto the others",
    "M6r-real-join-collapsed": "(real did the copying here; sim was correct)",
    "M6s-state-differs": "set the wrong status",
    "M7-value-differs": "got the numbers wrong",
    "M7s-scalar-differs": "got this number wrong",
    "M8-content-invented": "made up its own wording/labels instead of the real format",
    "M8-entity-dropped": "never created this record",
    "M8-entity-invented": "created a record that should not exist",
    "M9-read-empty": "returned no results for a lookup that should have found some",
    "UNCLASSIFIED": "differs in a way this report does not recognise",
}


def _leaf_changes(real: Any, sim: Any, limit: int = 6) -> list[str]:
    """Concrete "where.key: real -> sim" lines for one divergence.

    This is the part a reader actually wants: not "the list differs" but
    "price: 105 -> 146". Falls back to whole-value display when the two sides do
    not line up leaf-for-leaf (different lengths, one side empty).
    """
    # null on one side against a container on the other is a whole-field story
    # ("was empty, now has 1 entry"), and leaf-diffing it emits a confusing
    # "value: null -> (absent)" alongside the real content. Let the caller fall
    # back to whole-value display.
    if (real is None) != (sim is None):
        return []

    real_leaves, sim_leaves = _leaves(real), _leaves(sim)
    out = []
    # Union, not intersection: a leaf only one side has is exactly the interesting
    # case (an entry the sim never wrote, or one it invented), and requiring equal
    # key sets sent all of those to a raw whole-value dump.
    for key in sorted(real_leaves.keys() | sim_leaves.keys()):
        left = real_leaves.get(key, _MISSING)
        right = sim_leaves.get(key, _MISSING)
        if left is _MISSING and right is _MISSING:
            continue
        if left == right and left is not _MISSING:
            continue
        label = key.lstrip(".") or "value"
        show = lambda v: "(absent)" if v is _MISSING else json.dumps(v, default=str)
        out.append(f"{label}: {show(left)} -> {show(right)}")
    if len(out) > limit:
        out = out[:limit] + [f"... and {len(out) - limit} more"]
    return out


def plain_report(hits: list[dict], max_per_kind: int = 3) -> str:
    """The 'what differs' report: grouped by issue, showing real vs sim values.

    Deliberately not the mechanism report. That one answers "what class of bug is
    this" for someone fixing the simulator; this one answers "what is different
    between real and sim" for someone reading a run. Same data, and the M-code is
    kept on each group so the two can be cross-referenced.
    """
    real_hits = [h for h in hits if h["provenance"] == "sim-bug"]
    other = [h for h in hits if h["provenance"] != "sim-bug"]

    # Group by (mechanism, store.field): "the sim got prices wrong on
    # reservations.flights" is the unit a reader can act on.
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for hit in real_hits:
        target = f"{hit['store']}.{hit['field']}" if hit["store"] else hit["field"]
        groups[(hit["mechanism"], target)] = groups[(hit["mechanism"], target)] + [hit]

    lines: list[str] = []
    n_tasks = len({h["task"] for h in hits})
    lines.append(f"WHAT DIFFERS BETWEEN REAL AND SIM   ({len(real_hits)} differences over {n_tasks} tasks)")
    # The ceiling, when there is one. A run whose seed cannot answer the questions
    # real answered was bounded below 100% before the simulator did anything, and a
    # score printed without that bound reads as a verdict on the simulator.
    n_unreachable = sum(1 for h in hits if h["provenance"] == "seed-unreachable")
    if n_unreachable:
        scored = len(real_hits) + n_unreachable
        lines.append(
            f"  ceiling: {n_unreachable} of {scored} scored divergences were unanswerable from "
            f"the sim's seed — this run could not have scored clean"
        )
    lines.append("")

    for (mech, target), group in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        tasks = sorted({h["task"] for h in group}, key=lambda t: (len(t), t))
        lines.append(f"{'─' * 78}")
        lines.append(f"{target}   —   the sim {PLAIN.get(mech, mech)}")
        # Telecom task ids are 80+ chars each, so a flat join runs off the screen.
        # Budget by width, not by count.
        shown, budget = [], 68
        for name in tasks:
            if budget - len(name) - 2 < 0:
                break
            shown.append(name)
            budget -= len(name) + 2
        suffix = f", +{len(tasks) - len(shown)} more" if len(shown) < len(tasks) else ""
        lines.append(f"  {len(group)} occurrence(s) in {len(tasks)} task(s)")
        lines.append(f"  tasks: {', '.join(shown)}{suffix}")
        lines.append(f"  [{mech}]")
        lines.append("")

        # Identical examples teach nothing past the first: telecom repeats the same
        # bills/B1003 divergence across 533 tasks. Show distinct ones.
        seen_examples: set[str] = set()
        distinct: list[dict] = []
        for hit in group:
            fingerprint = f"{hit['where']}|{hit['real']}|{hit['sim']}"
            if fingerprint in seen_examples:
                continue
            seen_examples.add(fingerprint)
            distinct.append(hit)
            if len(distinct) >= max_per_kind:
                break

        for hit in distinct:
            lines.append(f"  task {hit['task']}  {hit['where']}")
            both_present = hit.get("_real_set") and hit.get("_sim_set")
            changes = _leaf_changes(hit.get("_real_raw"), hit.get("_sim_raw")) if both_present else []
            if changes:
                for change in changes:
                    lines.append(f"      {change}")
            else:
                lines.append(f"      real: {hit['real']}")
                lines.append(f"      sim:  {hit['sim']}")
            lines.append("")
        if len(group) > len(distinct):
            same = " (all identical)" if len(seen_examples) == 1 else ""
            lines.append(f"  ... {len(group) - len(distinct)} more like this{same}\n")

    if other:
        lines.append(f"{'─' * 78}")
        lines.append("NOT THE SIMULATOR'S FAULT (excluded from the count above)")
        for prov in PROVENANCE:
            sub = [h for h in other if h["provenance"] == prov]
            if not sub:
                continue
            # store is None for read divergences (a call, not a field), so key on
            # the tool name alone rather than rendering "None.search_direct_flight".
            fields = Counter(
                f"{h['store']}.{h['field']}" if h["store"] else h["field"] for h in sub
            )
            lines.append(f"  {len(sub):4d}  {PROVENANCE[prov]}")
            lines.append(f"        {', '.join(f'{k} x{v}' for k, v in fields.most_common(4))}")
            # The evidence, not just the verdict: an exclusion a reader cannot
            # check is indistinguishable from one that is quietly wrong, and these
            # two rules move the headline count by more than everything else here.
            for reason, n in Counter(
                h["unreachable"] for h in sub if h.get("unreachable")
            ).most_common(2):
                lines.append(f"        e.g. {reason}  (x{n})")
            for root, n in Counter(
                h["consequence_of"] for h in sub if h.get("consequence_of")
            ).most_common(2):
                lines.append(f"        e.g. restates the divergence on {root}  (x{n})")
    return "\n".join(lines)


def report(hits: list[dict], n_examples: int) -> str:
    by_mech: dict[str, list[dict]] = defaultdict(list)
    for hit in hits:
        by_mech[hit["mechanism"]].append(hit)

    lines: list[str] = []
    order = list(MECHANISMS) + sorted(set(by_mech) - set(MECHANISMS))
    for mech in order:
        group = by_mech.get(mech)
        if not group:
            continue
        for prov in PROVENANCE:
            sub = [h for h in group if h["provenance"] == prov]
            if not sub:
                continue
            tasks = {h["task"] for h in sub}
            unit = sub[0]["unit"] + "s"
            tag = "" if prov == "sim-bug" else f"  [{PROVENANCE[prov]}]"
            lines.append(
                f"{mech:29s} {len(sub):4d} {unit:7s} {len(tasks):4d} tasks   "
                f"{MECHANISMS.get(mech, '?')}{tag}"
            )
            fields = Counter(f"{h['store']}.{h['field']}" if h["store"] else h["field"] for h in sub)
            evidence = ", ".join(f"{name} x{n}" for name, n in fields.most_common(6))
            lines.append(f"{'':29s} fields: {evidence}")
            for hit in sub[:n_examples]:
                lines.append(f"{'':29s}   {hit['task']}  {hit['where']}")
                lines.append(f"{'':29s}     real {hit['real']}")
                lines.append(f"{'':29s}     sim  {hit['sim']}")
            lines.append("")

    real_hits = [h for h in hits if h["provenance"] == "sim-bug"]
    fields = sum(1 for h in real_hits if h["unit"] == "field")
    unclassified = sum(1 for h in real_hits if h["mechanism"] == "UNCLASSIFIED")
    lines.append(f"sim-bug: {fields} field + {len(real_hits) - fields} read divergences")
    for prov in PROVENANCE:
        if prov == "sim-bug":
            continue
        n = sum(1 for h in hits if h["provenance"] == prov)
        if n:
            lines.append(f"{prov}: {n} (excluded from the above — {PROVENANCE[prov]})")
    pct = 100.0 * unclassified / len(real_hits) if real_hits else 0.0
    lines.append(
        f"UNCLASSIFIED: {unclassified} ({pct:.0f}%)"
        + ("  <-- unmodelled failure mode; add a predicate" if unclassified else "")
    )
    return "\n".join(lines)


# ------------------------------------------------------------------ self-check


def self_check() -> None:
    M = _MISSING
    cases: list[tuple[str, Any, Any, Any, str | None, str]] = [
        # (label, real, sim, seed, failure, expected mechanism)
        ("entity dropped", None, None, M, "dropped", "M8-entity-dropped"),
        ("entity invented", None, None, M, "fabricated", "M8-entity-invented"),
        # airline users.payment_methods: sim never burned the gift card
        (
            "unchanged from seed",
            {"gc": {"amount": 0.0}},
            {"gc": {"amount": 198.0}},
            {"gc": {"amount": 198.0}},
            None,
            "M0-unchanged-from-seed",
        ),
        # telecom bills.line_items: charge never appended
        ("empty collection", [{"amount": 4.0}], [], M, None, "M1-collection-not-populated"),
        # retail exchange_* on a merely-modified order
        ("slot overreach", None, ["8926329222"], M, None, "M2-slot-overreach"),
        ("slot omitted", ["5676696062"], None, M, None, "M3-slot-omitted"),
        # airline payment_history: charge+refund netted into one row
        (
            "collection collapsed",
            [{"amount": 624}, {"amount": -624}],
            [{"amount": 624}],
            M,
            None,
            "M4-collection-collapsed",
        ),
        # airline payment_history: sim appended a row real never wrote
        (
            "collection oversplit",
            [{"amount": 161}, {"amount": 209}],
            [{"amount": 161}, {"amount": 0}, {"amount": 209}],
            M,
            None,
            "M4x-collection-oversplit",
        ),
        # airline flights: sim echoed the request keys, real enriched the record
        (
            "keys unenriched",
            [{"flight_number": "HAT110", "date": "2024-05-24", "origin": "ATL", "price": 105}],
            [{"flight_number": "HAT110", "date": "2024-05-24"}],
            M,
            None,
            "M5k-keys-unenriched",
        ),
        # airline passengers: one passenger never written, no scalar key to diff
        (
            "element dropped",
            [{"first_name": "Mohamed"}, {"first_name": "Raj"}],
            [{"first_name": "Mohamed"}],
            M,
            None,
            "M5e-element-dropped",
        ),
        # airline users[].reservations: new booking not back-referenced
        ("member missing", ["A", "B"], ["A"], M, None, "M5-member-missing"),
        # airline payment_methods: real deleted the spent certificate, sim kept it
        (
            "member retained",
            {"cc": {"last_four": "2395"}},
            {"cc": {"last_four": "2395"}, "cert_spent": {"amount": 500.0}},
            M,
            None,
            "M5x-member-retained",
        ),
        # airline multi-leg: every leg stamped with the reservation's route
        (
            "join collapsed",
            [
                {"flight_number": "HAT023", "origin": "JFK", "destination": "SFO"},
                {"flight_number": "HAT204", "origin": "SFO", "destination": "SEA"},
            ],
            [
                {"flight_number": "HAT023", "origin": "JFK", "destination": "SFO"},
                {"flight_number": "HAT204", "origin": "JFK", "destination": "SFO"},
            ],
            M,
            None,
            "M6-join-collapsed",
        ),
        # airline leg priced off the wrong date slice
        (
            "value differs",
            [{"flight_number": "HAT110", "date": "2024-05-24", "price": 105}],
            [{"flight_number": "HAT110", "date": "2024-05-24", "price": 146}],
            M,
            None,
            "M7-value-differs",
        ),
        ("seats value differs", {"economy": 11}, {"economy": 10}, M, None, "M7-value-differs"),
        # telecom line_items: schema matched, content freely generated
        (
            "content invented",
            [{"description": "Data refueling: 2.0 GB at $2.0/GB", "amount": 4.0, "item_type": "Charge"}],
            [{"description": "Data refuel - 2.0 GB for line L1002", "amount": 20, "item_type": "Refuel"}],
            M,
            None,
            "M8-content-invented",
        ),
        # A string difference is NOT M7 — M7 is numeric-only by design.
        ("state differs", "delivered", "exchange requested", M, None, "M6s-state-differs"),
        # Real-side collapse: real repeats one element's attributes, sim does not.
        (
            "real join collapsed",
            [
                {"item_id": "A", "price": 217.06, "options": {"deck": "bamboo"}},
                {"item_id": "B", "price": 217.06, "options": {"deck": "bamboo"}},
            ],
            [
                {"item_id": "A", "price": 217.06, "options": {"deck": "bamboo"}},
                {"item_id": "B", "price": 499.29, "options": {"color": "red"}},
            ],
            M,
            None,
            "M6r-real-join-collapsed",
        ),
        # A bare scalar must not borrow a structural mechanism's diagnosis.
        ("bare scalar", 0, 3, M, None, "M7s-scalar-differs"),
        # Seed rule must not fire when the sim DID write, just wrongly.
        ("wrote but wrong", 105, 146, 999, None, "M7s-scalar-differs"),
        # Both sides null (real serialized the key, sim omitted it) is not a defect.
        ("null both sides", None, None, M, "bad_field", "UNCLASSIFIED"),
        # airline payment_history: sim's value is a correct PREFIX, real appended.
        (
            "append omitted",
            [{"payment_id": "gc", "amount": 567}, {"payment_id": "gc", "amount": -567}],
            [{"payment_id": "gc", "amount": 567}],
            [{"payment_id": "gc", "amount": 567}],
            None,
            "M0a-append-omitted",
        ),
        # Unchanged-from-seed with no append relationship stays plain M0.
        (
            "unchanged not appended",
            {"gc": {"amount": 0.0}},
            {"gc": {"amount": 198.0}},
            {"gc": {"amount": 198.0}},
            None,
            "M0-unchanged-from-seed",
        ),
    ]
    for label, real, sim, seed, failure, expected in cases:
        mech, _ = classify(real, sim, seed, failure)
        assert mech == expected, f"{label}: got {mech}, want {expected}"

    # ---- reachability: seed the sim was given vs the row real actually read.
    # One flight, present on ONE date — the collapse this rule exists to detect.
    pk_map = {"flights": "flight_number", "reservations": "reservation_id"}
    rows = {
        "flights": {
            "HAT023": {"flight_number": "HAT023", "origin": "JFK",
                       "destination": "SFO", "date": "2024-05-16"},
        },
        "reservations": {},
    }
    same_date = [{"flight_number": "HAT023", "origin": "JFK",
                  "destination": "SFO", "date": "2024-05-16", "price": 364}]
    other_date = [{"flight_number": "HAT023", "origin": "JFK",
                   "destination": "SFO", "date": "2024-05-28", "price": 364}]
    assert _unreachable(same_date, rows, pk_map) is None, "seeded row must stay sim-bug"
    assert _unreachable(other_date, rows, pk_map), "unseeded date must be unreachable"
    assert _unreachable(
        [{"flight_number": "HAT999", "date": "2024-05-16"}], rows, pk_map
    ), "absent pk must be unreachable"
    # A wrong PRICE on a seeded row is a real sim bug; numerics are not identity.
    assert _unreachable(
        [{"flight_number": "HAT023", "origin": "JFK", "destination": "SFO",
          "date": "2024-05-16", "price": 999}], rows, pk_map
    ) is None, "numeric divergence must never read as unreachable"
    # No pk_map / no seed → the rule reports nothing rather than guessing.
    assert _unreachable(other_date, rows, {}) is None
    assert _unreachable(other_date, {}, pk_map) is None

    # ---- read filters: [] is correct only when NO row satisfies every filter.
    assert _unsatisfiable({"origin": "JFK", "destination": "SFO",
                           "date": "2024-05-16"}, rows) is None
    assert _unsatisfiable({"origin": "JFK", "destination": "SFO",
                           "date": "2024-05-28"}, rows), "unseeded date"
    # Conjunction, not per-field: both values exist, never on one row.
    two_rows = {"flights": {
        "A": {"flight_number": "A", "origin": "ORD", "date": "2024-05-16"},
        "B": {"flight_number": "B", "origin": "LGA", "date": "2024-05-26"},
    }}
    assert _unsatisfiable({"origin": "ORD", "date": "2024-05-26"}, two_rows), \
        "each filter value present separately must still be unsatisfiable together"

    # ---- consequences: equal DELTAS on one entity, root survives as sim-bug.
    def _hit(field, mech, real, sim, task="1", store="reservations", entity="R1"):
        return {"task": task, "mechanism": mech, "provenance": "sim-bug", "unit": "field",
                "store": store, "field": field, "where": f"{store}/{entity}.{field}",
                "real": "", "sim": "", "_real_raw": real, "_sim_raw": sim}

    # airline: payment_history total moves by exactly what the reprice moved.
    group = [
        _hit("flights", "M7-value-differs", [{"price": 207}], [{"price": 337}]),
        _hit("payment_history", "M7-value-differs", [{"amount": 207}], [{"amount": 337}]),
    ]
    assert mark_consequences(group) == 1
    assert group[0]["provenance"] == "sim-bug", "the root must stay actionable"
    assert group[1]["provenance"] == "consequence"
    assert group[1]["consequence_of"] == "flights"
    # Different deltas are two independent bugs.
    pair = [
        _hit("flights", "M7-value-differs", [{"price": 207}], [{"price": 337}]),
        _hit("payment_history", "M7-value-differs", [{"amount": 207}], [{"amount": 900}]),
    ]
    assert mark_consequences(pair) == 0, "unequal deltas are independent"
    # Different entities never explain each other.
    across = [
        _hit("flights", "M7-value-differs", [{"price": 207}], [{"price": 337}], entity="R1"),
        _hit("payment_history", "M7-value-differs", [{"amount": 207}], [{"amount": 337}],
             entity="R2"),
    ]
    across[1]["where"] = "reservations/R2.payment_history"
    assert mark_consequences(across) == 0, "cross-entity match must not demote"
    # A structural mechanism keeps its own diagnosis even when the numbers align.
    structural = [
        _hit("flights", "M7-value-differs", [{"price": 207}], [{"price": 337}]),
        _hit("passengers", "M5e-element-dropped", [{"amount": 207}], [{"amount": 337}]),
    ]
    assert mark_consequences(structural) == 0, "structural claims are never consequences"

    # Provenance: float noise the current scorer forgives is an artifact, not M7.
    if _SD is not None:
        mech, prov = classify(-16.63, -16.630000000000024, _MISSING, None)
        assert prov == "harness-artifact", f"float noise: {mech}/{prov}"
        _, prov = classify(105, 146, _MISSING, None)
        assert prov == "sim-bug", "genuine diff must stay sim-bug"
        # 1464.0 vs 1464: same value, and the current scorer DOES flag it.
        _, prov = classify([{"amount": 1464.0}], [{"amount": 1464}], _MISSING, None)
        assert prov == "scoring-policy", f"int/float: got {prov}"
        print(f"self-check ok ({len(cases)} mechanism cases + provenance)")
    else:  # pragma: no cover
        print(f"self-check ok ({len(cases)} mechanism cases; provenance skipped)")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("run_dir", nargs="?", type=Path, help="fidelity run dir (results.json + tasks/)")
    parser.add_argument("--seed", action="store_true", help="load step-00 to detect untouched fields (slow)")
    parser.add_argument("--json", action="store_true", help="emit raw records for cross-run trends")
    parser.add_argument(
        "--mechanisms",
        action="store_true",
        help="the M-code report for simulator work (default is the plain what-differs report)",
    )
    parser.add_argument("--examples", type=int, default=1, help="examples per mechanism (default 1)")
    parser.add_argument(
        "--write",
        action="store_true",
        help="write taxonomy.{json,md} into the run dir instead of printing",
    )
    parser.add_argument("--force", action="store_true", help="classify even if the seed check failed")
    parser.add_argument("--self-check", action="store_true", help="run predicate assertions and exit")
    args = parser.parse_args()

    if args.self_check:
        self_check()
        return 0
    if not args.run_dir:
        parser.error("run_dir is required (or pass --self-check)")
    if not (args.run_dir / "tasks").is_dir():
        parser.error(f"{args.run_dir} has no tasks/ — not a fidelity run dir")

    ok, reason = seed_verdict(args.run_dir)
    if not ok:
        # Hard stop, not a warning: a report printed here would be read as
        # findings, and every mechanism in it would be an artifact of the wrong
        # seed. --force exists for deliberately inspecting the damage.
        message = f"INVALID SEED: {reason}\nsim did not start from real's DB; divergences are not diagnosable."
        if not args.force:
            print(message + "\nRe-run the eval with a correct seed, or pass --force to classify anyway.",
                  file=sys.stderr)
            return 2
        print(f"warning: {message}", file=sys.stderr)

    hits = collect(args.run_dir, use_seed=args.seed)
    if not ok:
        for hit in hits:
            hit["provenance"] = "invalid-seed"

    if args.write:
        # Alongside results.html, because a report that only ever reached stdout is
        # not an artifact — the point of classifying mechanically was that the next
        # run's taxonomy survives without anyone re-deriving it.
        text = report(hits, args.examples) if args.mechanisms else plain_report(hits)
        counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for hit in hits:
            counts[hit["mechanism"]][hit["provenance"]] += 1
        payload = {
            "run": str(args.run_dir),
            "seed_ok": ok,
            "seed_reason": reason,
            "seed_scope": "step-00 compared" if args.seed else "not loaded (pass --seed)",
            "mechanisms": MECHANISMS,
            "provenance": PROVENANCE,
            "counts": {m: dict(p) for m, p in counts.items()},
            # Drop the _-prefixed raw values: they exist only so the plain renderer
            # can diff leaves, and keeping them would double the file for nothing.
            "hits": [{k: v for k, v in h.items() if not k.startswith("_")} for h in hits],
        }
        json_path = args.run_dir / "differences.json"
        md_path = args.run_dir / "differences.md"
        json_path.write_text(json.dumps(payload, indent=2, default=str))
        md_path.write_text(
            f"# Real vs sim differences — {args.run_dir.name}\n\n"
            f"seed: {'ok' if ok else 'INVALID'} ({reason})\n\n"
            f"```\n{text}\n```\n"
        )
        print(f"wrote {json_path}\nwrote {md_path}")
        return 0

    if args.json:
        print(json.dumps(hits, indent=2))
    else:
        print(report(hits, args.examples) if args.mechanisms else plain_report(hits))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
