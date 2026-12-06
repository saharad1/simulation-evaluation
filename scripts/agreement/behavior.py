#!/usr/bin/env python3
"""Behavioral fidelity of ONE agreement cell: did the agent behave the same on the sim as on real?

    scripts/agreement/behavior.py <sim_cell_dir> [real_cell_dir]
    scripts/agreement/behavior.py --skill tau2-retail --condition full
    scripts/agreement/behavior.py --self-check

Reads both sides' ``trajectory.json`` (full transcripts, not the tool-name lists ``compare.json``
keeps), scores each task, and writes ``behavior.json`` + ``behavior.html`` into the sim cell. No
LLM, no harness, free to re-run.

WHY NOT ``compare.py``'s NUMBERS. ``exact`` sequence match counts a reordered read as a failure, and
nothing there looks at what the tools RETURNED — so the case that matters (the sim showed the agent
something different, and the agent therefore did something different) is invisible. Observed on the
2026-10-01 retail cell: task 4's sim returned 41 of 50 product types, the agent told the user
t-shirts do not exist, and the task failed; tasks 0/5/7 diverged on the write with every observation
identical — the user simulator worded a turn differently and the agent chose differently.

PER TASK, SIMPLE COMPARISONS:

  * ``same_tools``     same multiset of tool names
  * ``reads_overlap``  Jaccard of read calls (tool + arguments), order-insensitive
  * ``same_writes``    identical multiset of write calls (tool + arguments) — what changes the world
  * ``obs_agree``      of the calls BOTH sides made (same tool + arguments), how many got the same
                       result back. The only direct measure of the sim itself. Two failures count
                       as the same result however each backend words them (see ``is_error``).

Reward is NOT compared: the sim side's tau2 reward skips the DB/ENV checks, so it is inflated and
agreement on it measures that gap rather than behavior. It stays in ``behavior.json`` only.

and one verdict, ``cause``, for tasks whose calls diverged: walk both call sequences to the first
call that differs, and ask whether any observation before it differed.

  * ``sim``     yes — the sim showed something different first; the divergence is plausibly its doing
  * ``drift``   no — every observation so far agreed, so the split came from the conversation
                (user-simulator wording or the agent's own choice), not from the sim
  * ``none``    the calls never diverged

OBSERVATION NORMALIZATION (so a difference is a difference the agent could act on): the sim wraps
every result as ``{"returns": ...}``, JSON strings are parsed, floats compared to 1e-6, and lists of
scalars compared as multisets (the sim echoing exchanged item ids in another order is not something
an agent decides on).
"""

from __future__ import annotations

import argparse
import difflib
import json
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling import: report_html
from report_html import CSS, _esc, _task_sort_key  # noqa: E402

#: Tools counted as writes beyond tau2's own ``ToolType.WRITE`` set. tau2 types retail's and
#: airline's ``transfer_to_human_agents`` GENERIC, but it changes the outcome without a verb
#: prefix, so those domains have always counted it; kept so their numbers do not move. Telecom's
#: write set is exactly its WRITE tools.
EXTRA_WRITES = {"retail": {"transfer_to_human_agents"}, "airline": {"transfer_to_human_agents"}}


@lru_cache(maxsize=None)
def _write_tools_cached(domain: str) -> frozenset[str]:
    sys.path.insert(0, str(REPO / "src"))
    from simulation_evaluation.tau2_kit.eval.fidelity import _write_tool_names  # tau2 ToolType.WRITE

    return frozenset(_write_tool_names(domain)) | frozenset(EXTRA_WRITES.get(domain, ()))


def write_tools(domain: str) -> set[str]:
    """Write tools for a tau2 domain, derived from tau2's tool metadata (the source compare.py
    uses) — never a hand-kept list, so a new domain needs no edit here. A call not in the set is
    a read."""
    try:
        return set(_write_tools_cached(domain))
    except Exception as exc:  # noqa: BLE001 — unknown domain / tau2 missing: refuse, don't guess
        raise SystemExit(f"cannot derive write tools for domain {domain!r}: "
                         f"{type(exc).__name__}: {exc}")


# --- normalization ---------------------------------------------------------------------------

def norm(v: Any) -> Any:
    if isinstance(v, str):
        try:
            v = json.loads(v)
        except (ValueError, TypeError):
            return v
    if isinstance(v, dict) and set(v) == {"returns"}:
        return norm(v["returns"])
    if isinstance(v, dict):
        return {k: norm(x) for k, x in v.items()}
    if isinstance(v, list):
        items = [norm(x) for x in v]
        if all(not isinstance(x, (dict, list)) for x in items):
            return sorted(items, key=lambda x: (type(x).__name__, str(x)))
        return items
    if isinstance(v, float):
        return round(v, 6)
    return v


#: Keys an error reply may carry. A reply with any other key is data, even if one field is
#: called "error", so a record that merely has an `error` column is not mistaken for a failure.
_ERROR_KEYS = {"error", "message", "code", "details"}


def is_error(v: Any) -> bool:
    """Whether a normalized observation is a failed call rather than data.

    The two backends phrase failures differently: tau2 surfaces a raised exception as a string
    (``"ERROR calling 'find_user_id_by_email': ValueError: User not found"``), the simulator as an
    object (``{"error": "User not found"}``). What the agent acts on is that the call failed, so
    two failures are the same observation whatever their wording — scoring the wording counted
    tasks 35-37 and 54 of the 2026-10-19 retail cell as sim faults when both sides agreed the user
    was not on file. Failure against success (real accepts, sim refuses) is still a difference.
    """
    if isinstance(v, str):
        return v.startswith(("ERROR calling", "Error:", "Error calling"))
    return isinstance(v, dict) and "error" in v and set(v) <= _ERROR_KEYS


def obs_diff(a: Any, b: Any, path: str = "") -> list[tuple[str, Any, Any]]:
    """Leaf-level differences between two normalized observations."""
    if type(a) is not type(b) and not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
        return [(path or ".", a, b)]
    if isinstance(a, dict):
        out = []
        for k in sorted(set(a) | set(b), key=str):
            out += obs_diff(a.get(k, "<absent>"), b.get(k, "<absent>"), f"{path}.{k}")
        return out
    if isinstance(a, list):
        if len(a) != len(b):
            return [(f"{path}[len]", len(a), len(b))]
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            out += obs_diff(x, y, f"{path}[{i}]")
        return out
    return [] if a == b else [(path or ".", a, b)]


def canon_args(args: Any) -> Any:
    """Call arguments with the order of plain lists made irrelevant, pairing kept.

    Listing the same items in another order is the same request: on the 2026-10-19 retail cell,
    task 21 sent ``item_ids [a, b] / new_item_ids [x, y]`` on one side and ``[b, a] / [y, x]`` on
    the other and was scored a different write. But lists of equal length at one level are often
    parallel — ``item_ids[i]`` is exchanged for ``new_item_ids[i]`` — so sorting each alone would
    match ``[a, b] / [x, y]`` against ``[a, b] / [y, x]``, a different request. Same-length lists
    of scalars are therefore sorted TOGETHER, as tuples; a list with no same-length sibling is
    sorted alone. Unrelated lists that happen to share a length are still zipped, which can only
    make two calls look different, never the same.
    """
    if isinstance(args, list):
        return [canon_args(x) for x in args]
    if not isinstance(args, dict):
        return args
    out = {k: canon_args(v) for k, v in args.items()}
    scalar_lists = {k: v for k, v in out.items()
                    if isinstance(v, list) and v and all(not isinstance(x, (dict, list)) for x in v)}
    by_len: dict[int, list[str]] = {}
    for k in sorted(scalar_lists):
        by_len.setdefault(len(scalar_lists[k]), []).append(k)
    sort_key = lambda row: json.dumps(row, sort_keys=True)
    for keys in by_len.values():
        rows = sorted(zip(*(scalar_lists[k] for k in keys)), key=sort_key)
        for i, k in enumerate(keys):
            out[k] = [row[i] for row in rows]
    return out


# --- trajectory → events ---------------------------------------------------------------------

def events(task: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten a tau2 task's messages into user/agent text turns and call+observation pairs."""
    out: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []
    for m in task.get("messages") or []:
        role = m.get("role")
        if m.get("content") and role in ("user", "assistant"):
            out.append({"kind": "user" if role == "user" else "agent", "text": str(m["content"])})
        for c in m.get("tool_calls") or []:
            ev = {"kind": "call", "tool": c.get("tool") or c.get("name"),
                  "args": c.get("arguments") or {}, "obs": None}
            # Identity of the call, for every comparison. The raw arguments stay in `args` for
            # display, so the timeline shows exactly what the agent sent.
            ev["key"] = (ev["tool"], json.dumps(canon_args(ev["args"]), sort_keys=True))
            out.append(ev)
            pending.append(ev)
        if role == "tool":
            # Results arrive in call order; pair each with the oldest unanswered call.
            ev = pending.pop(0) if pending else None
            if ev is not None:
                ev["obs"] = norm(m.get("content"))
    return out


@lru_cache(maxsize=None)
def _retail_variants() -> dict[str, dict[str, Any]]:
    from tau2.domains.retail.utils import RETAIL_DB_PATH

    db = json.loads(Path(RETAIL_DB_PATH).read_text())
    return {iid: v for p in db["products"].values() for iid, v in p["variants"].items()}


def stale_variants(task: dict[str, Any], domain: str) -> list[dict[str, Any]]:
    """Items a REAL ``modify_pending_order_items`` wrote with another variant's price and options.

    tau2's retail tool (tools.py, the "Modify the order" loop) assigns ``variant.price`` /
    ``variant.options`` from the variable the price loop left behind — the LAST new item's
    variant — so in a multi-item swap every item but the last is corrupted. A real-env bug: a state
    diff on such a task is not the sim's doing. Flagged for the reader, never scored differently.
    Both sides go through ``norm`` (the observation has ``"8"`` parsed to ``8``)."""
    if domain != "retail":
        return []
    variants, out = _retail_variants(), []
    for e in events(task):
        if e["kind"] != "call" or e["tool"] != "modify_pending_order_items" \
                or not isinstance(e["obs"], dict):
            continue
        new = {str(i) for i in (e["args"].get("new_item_ids") or [])}
        for it in e["obs"].get("items") or []:
            v = variants.get(str(it.get("item_id")))
            if str(it.get("item_id")) in new and v and (
                    norm(it.get("price")) != norm(v["price"])
                    or norm(it.get("options")) != norm(v["options"])):
                out.append({"order_id": e["args"].get("order_id"), "item_id": str(it["item_id"]),
                            "name": it.get("name"), "price": it.get("price"),
                            "should_be": v["price"]})
    return out


def _jaccard(a: list, b: list) -> float:
    ca, cb = Counter(a), Counter(b)
    union = sum((ca | cb).values())
    return sum((ca & cb).values()) / union if union else 1.0


# --- scoring ---------------------------------------------------------------------------------

def score(real: dict[str, Any], sim: dict[str, Any], writes: set[str]) -> dict[str, Any]:
    er, es = events(real), events(sim)
    cr = [e for e in er if e["kind"] == "call"]
    cs = [e for e in es if e["kind"] == "call"]
    kr, ks = [e["key"] for e in cr], [e["key"] for e in cs]

    # Observation agreement on calls both sides made. First result per key: a repeated call reads
    # the same row, and the first is what the agent decided on.
    first_r: dict = {}
    first_s: dict = {}
    for e in cr:
        first_r.setdefault(e["key"], e["obs"])
    for e in cs:
        first_s.setdefault(e["key"], e["obs"])
    shared = [k for k in first_r if k in first_s]
    obs_bad = {k: ([] if is_error(first_r[k]) and is_error(first_s[k])
                   else obs_diff(first_r[k], first_s[k])) for k in shared}
    obs_bad = {k: d for k, d in obs_bad.items() if d}

    # First divergence in the CALL sequence, and whether a differing observation preceded it.
    split = next((i for i, (a, b) in enumerate(zip(kr, ks)) if a != b), None)
    if split is None and len(kr) != len(ks):
        split = min(len(kr), len(ks))
    if split is None:
        cause = "none"
    else:
        before = {k for k in kr[:split]}
        cause = "sim" if any(k in obs_bad for k in before) else "drift"

    wr = [k for k in kr if k[0] in writes]
    ws = [k for k in ks if k[0] in writes]
    # Lookups as counts a reader can check by eye: distinct read calls (tool + arguments) made on
    # BOTH sides, out of distinct read calls made on EITHER side. Same population as reads_overlap,
    # but "7 of 8 lookups were the same" needs no explanation and a Jaccard score does.
    rr = {k for k in kr if k[0] not in writes}
    rs = {k for k in ks if k[0] not in writes}
    # Write calls as counts, repeats included (a write made twice on one side and once on the
    # other is 1 matching out of 2), so `writes_same == writes_total` exactly when same_writes.
    cwr, cws = Counter(wr), Counter(ws)
    return {
        "n_calls_real": len(kr), "n_calls_sim": len(ks),
        "lookups_same": len(rr & rs), "lookups_total": len(rr | rs),
        "writes_same": sum((cwr & cws).values()), "writes_total": sum((cwr | cws).values()),
        "same_tools": Counter(k[0] for k in kr) == Counter(k[0] for k in ks),
        "reads_overlap": round(_jaccard([k for k in kr if k[0] not in writes],
                                        [k for k in ks if k[0] not in writes]), 3),
        "same_writes": Counter(wr) == Counter(ws),
        "writes_only_real": [list(k) for k in (Counter(wr) - Counter(ws)).elements()],
        "writes_only_sim": [list(k) for k in (Counter(ws) - Counter(wr)).elements()],
        "obs_shared": len(shared), "obs_same": len(shared) - len(obs_bad),
        "obs_diffs": [{"tool": k[0], "args": k[1], "n_leaves": len(d),
                       "examples": [[p, x, y] for p, x, y in d[:6]]}
                      for k, d in obs_bad.items()],
        "split_at": split, "cause": cause,
        # Kept in behavior.json for reference, never shown or summarized: the sim side's reward
        # skips the DB/ENV checks (runner._evaluate_sim_checks), so it is inflated — 92 sim
        # successes against 54 real on the 2026-10-19 retail cell — and agreement on it measures
        # that gap, not behavior.
        "reward_real": real.get("reward"), "reward_sim": sim.get("reward"),
    }


def mean_ci(values: list[float], n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap confidence interval of the mean, resampling tasks. Seeded, so a re-run of
    the same cell reports the same interval."""
    import random

    if not values:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    k = len(values)
    means = sorted(sum(rng.choices(values, k=k)) / k for _ in range(n_boot))
    return (round(means[int(0.025 * n_boot)], 3), round(means[int(0.975 * n_boot) - 1], 3))


def trace_scores(real: dict[str, Any], sim: dict[str, Any], writes: set[str]) -> dict[str, Any]:
    """WSS over the ordered write calls and RCS over the read calls (see trace_sim.py).
    Tool names and input parameters only; results play no part."""
    from trace_sim import rcs, wss

    cr, cs = _calls(real), _calls(sim)
    wr = [c for c in cr if c[0] in writes]
    ws = [c for c in cs if c[0] in writes]
    rr = [c for c in cr if c[0] not in writes]
    rs = [c for c in cs if c[0] not in writes]
    return {"wss": wss(wr, ws), "rcs": rcs(rr, rs),
            "n_writes": [len(wr), len(ws)], "n_reads": [len(rr), len(rs)]}


STATE_GRAINS = ("field", "leaf")
STATE_STATS = ("precision", "recall", "f1")


def state_prf(prf: dict[str, Any] | None) -> dict[str, Any] | None:
    """Per-grain precision / recall / F1 of the final state, from compare.py's ``state_prf``.

    A grain where neither side changed anything is N/A (None): diff_states reports 1.0 for
    0/0, which would read as perfect agreement on a task that changed nothing.
    """
    if not prf:
        return None
    out: dict[str, Any] = {}
    for grain in STATE_GRAINS:
        g = prf.get(grain) or {}
        if not g.get("real") and not g.get("sim"):
            out[grain] = None
            continue
        # One side changed nothing: it matched none of the other side's changes, so every rate is
        # 0 (diff_states reports 0/0 = 1.0 for the empty side). Counting 0 rather than N/A keeps
        # precision, recall and F1 averaged over the same tasks, so the means stay comparable.
        if not g.get("real") or not g.get("sim"):
            out[grain] = {"precision": 0.0, "recall": 0.0, "f1": 0.0}
        else:
            out[grain] = {k: g[k] for k in STATE_STATS}
    return out


def state_score(same: int | None, total: int | None) -> float | None:
    """Final-state score for one task: of the database fields the task changed (on either side),
    the share that ended with the same value. N/A when neither side changed any field, by the
    same convention as WSS and RCS. From compare.py, via the real side's transform."""
    if same is None or not total:
        return None
    return same / total


def _trace_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean of each score over the tasks where it is defined, a 95% bootstrap CI, and how many
    tasks were N/A (neither side made that kind of call)."""
    out: dict[str, Any] = {}
    for name in ("wss", "rcs", "fss"):
        vals = [r[name] for r in rows if r.get(name) is not None]
        out[name] = round(sum(vals) / len(vals), 3) if vals else None
        out[f"{name}_ci"] = mean_ci(vals) if vals else None
        out[f"{name}_n"] = len(vals)
        out[f"{name}_na"] = sum(1 for r in rows if name in r and r[name] is None)
        out[f"{name}_perfect"] = sum(1 for v in vals if v == 1.0)
    # State P/R/F1: the mean of each per-task value over tasks where that grain is defined.
    for grain in STATE_GRAINS:
        for stat in STATE_STATS:
            vals = [r["state_prf"][grain][stat] for r in rows
                    if (r.get("state_prf") or {}).get(grain)
                    and r["state_prf"][grain][stat] is not None]
            key = f"{grain}_{stat}"
            out[key] = round(sum(vals) / len(vals), 3) if vals else None
            out[f"{key}_ci"] = mean_ci(vals) if vals else None
            out[f"{key}_n"] = len(vals)
        out[f"{grain}_n"] = sum(1 for r in rows if (r.get("state_prf") or {}).get(grain))
    return out


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if not n:
        return {"n_tasks": 0}
    tot_shared = sum(r["obs_shared"] for r in rows)
    return {
        "n_tasks": n,
        "same_tools": sum(r["same_tools"] for r in rows),
        "same_writes": sum(r["same_writes"] for r in rows),
        "mean_reads_overlap": round(sum(r["reads_overlap"] for r in rows) / n, 3),
        "obs_same": sum(r["obs_same"] for r in rows), "obs_shared": tot_shared,
        "cause": dict(Counter(r["cause"] for r in rows)),
        # Final state is optional so a cell scored before compare.json existed still summarizes.
        "same_state": sum(1 for r in rows if r.get("same_state")),
        "state_scored": sum(1 for r in rows if r.get("same_state") is not None),
        "quadrants": dict(Counter(r["quadrant"] for r in rows if r.get("quadrant"))),
        "same_outcome": sum(1 for r in rows if r.get("same_outcome")),
        "outcome_scored": sum(1 for r in rows if r.get("same_outcome") is not None),
        **_trace_summary(rows),
        "success_real": sum(1 for r in rows
                            if r.get("same_outcome") is not None and r["success_real"]),
        "success_sim": sum(1 for r in rows
                           if r.get("same_outcome") is not None and r["success_sim"]),
    }


# --- HTML ------------------------------------------------------------------------------------

TRACE_CSS = """
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:10px;margin:14px 0}
.card{min-width:0}.card .v{font-size:30px;font-weight:700;font-variant-numeric:tabular-nums}
.card .q{font-size:13px;font-weight:600;color:#1f2328}.card .d{font-size:11.5px;color:var(--mut);margin-top:3px}
details.task summary{display:flex;flex-wrap:wrap;gap:4px 14px;align-items:baseline}
details.task summary .sc{font:12px ui-monospace,Menlo,monospace;font-variant-numeric:tabular-nums}
.seqs{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:6px}
.seqs>div{min-width:0}
.seqs ol{margin:4px 0;padding-left:24px}
.seqs li{padding:3px 6px;border-radius:4px;margin:2px 0}
.seqs li.diff{background:#fff1cc;outline:1px solid #e3b341}
.seqs .t{font:600 12px ui-monospace,Menlo,monospace}
.seqs .a{font:11px/1.45 ui-monospace,Menlo,monospace;color:#444;white-space:pre-wrap;word-break:break-word}
.tag{display:inline-block;min-width:14px;font:600 10px ui-monospace,Menlo,monospace;color:var(--mut)}
.prf{width:auto;margin:6px 0 10px}.prf td,.prf th{padding:5px 12px}
.formula{font:12px/1.6 ui-monospace,Menlo,monospace;background:var(--bg);padding:8px 10px;border-radius:4px;
         overflow-x:auto}
@media (max-width:640px){.seqs{grid-template-columns:1fr}}
"""


def _score(v: Optional[float]) -> str:
    return "N/A" if v is None else f"{v:.2f}"


def _matched(real: list[tuple[str, dict]], sim: list[tuple[str, dict]],
             writes: set[str]) -> tuple[set[int], set[int]]:
    """Positions (in each full call list) of calls that have an identical partner on the
    other side: writes under the WSS alignment, reads anywhere (order ignored, as in RCS)."""
    from trace_sim import identical_reads, write_alignment

    def split(calls):
        w = [i for i, c in enumerate(calls) if c[0] in writes]
        r = [i for i, c in enumerate(calls) if c[0] not in writes]
        return w, r

    (wr, rr), (ws, rs) = split(real), split(sim)
    aw_r, aw_s = write_alignment([real[i] for i in wr], [sim[i] for i in ws])
    ar_r, ar_s = identical_reads([real[i] for i in rr], [sim[i] for i in rs])
    keep_r = {wr[i] for i in aw_r} | {rr[i] for i in ar_r}
    keep_s = {ws[i] for i in aw_s} | {rs[i] for i in ar_s}
    return keep_r, keep_s


def _sequence(calls: list[tuple[str, dict]], writes: set[str], matched: set[int]) -> str:
    if not calls:
        return '<p class="zero">no tool calls</p>'
    items = "".join(
        f'<li class="{"" if i in matched else "diff"}"><span class="tag">'
        f'{"W" if tool in writes else "R"}</span> <span class="t">{_esc(tool)}</span>'
        f'<div class="a">{_esc(json.dumps(args or {}, sort_keys=True))}</div></li>'
        for i, (tool, args) in enumerate(calls))
    return f"<ol>{items}</ol>"


def _value_cell(v: Any) -> str:
    """A state or observation value, always shown whole (a long one scrolls in its cell), so a difference at the
    end of it (a trailing payment entry) is never hidden."""
    full = v if isinstance(v, str) else json.dumps(v, sort_keys=True)
    return f'<div class="args" style="word-break:break-word">{_esc(full)}</div>'


STALE_NOTE = """<p class="note"><b>Real-environment bug.</b> tau2's own
<code>modify_pending_order_items</code> gives every swapped item the price and options of the
<em>last</em> new item in the call (the write loop reuses a variable left over from the price
loop). In a multi-item swap the real database is therefore wrong, and it ends up differently
wrong when the agent lists the items in another order. A state difference on these tasks is
not the sim's fault. They are flagged only; every score includes them as usual.</p>"""


def _stale_block(m: dict[str, Any]) -> str:
    bad = m.get("real_env_bug") or []
    if not bad:
        return ""
    rows = "".join(f"<li><code>{_esc(b['order_id'])}</code> {_esc(b['name'])} "
                   f"<code>{_esc(b['item_id'])}</code>: real wrote ${b['price']}, "
                   f"its price is ${b['should_be']}</li>" for b in bad)
    return (f'<p style="margin:10px 0 4px"><span class="pill mid">real-env bug</span> '
            f'real tau2 corrupted these swapped items:</p><ul>{rows}</ul>')


def _state_block(m: dict[str, Any]) -> str:
    """The task's final-state comparison: how many changed fields matched, and which differ."""
    total, same = m.get("state_fields_total"), m.get("state_fields_same")
    if total is None:
        return '<p class="zero">Final state: not compared.</p>' + _stale_block(m)
    if not total:
        return '<p class="zero">Final state: neither side changed the database.</p>' + _stale_block(m)
    return _state_diffs(m, total, same) + _stale_block(m)


def _state_diffs(m: dict[str, Any], total: int, same: int) -> str:
    head = (f'<p style="margin:10px 0 4px"><b>Final state</b> &mdash; {same} of {total} changed '
            f'fields ended the same')
    diffs = m.get("state_diffs") or []
    if not diffs:
        return head + ".</p>"
    shown = "" if m.get("n_state_diffs", 0) <= len(diffs) else (
        f' (showing {len(diffs)} of {m["n_state_diffs"]})')
    kind = {"wrong": "different value", "extra": "sim only", "missing": "real only"}
    rows = "".join(
        f"<tr><td class='mono'>{_esc(d.get('store'))}</td><td class='mono'>{_esc(d.get('pk'))}</td>"
        f"<td class='mono'>{_esc(d.get('field'))}</td><td>{_esc(kind.get(d.get('cat'), d.get('cat')))}</td>"
        f"<td class='mono'>{_value_cell(d.get('real'))}</td>"
        f"<td class='mono'>{_value_cell(d.get('sim'))}</td></tr>"
        for d in diffs)
    return (head + f'; these differ{shown}:</p><div style="overflow-x:auto"><table>'
            '<tr><th>table</th><th>record</th><th>field</th><th>how</th><th>real</th><th>sim</th></tr>'
            f'{rows}</table></div>')


# --- task trace: the conversation side by side (restored from fc3d5b2's drilldown) -----------

CONV_CSS = """
.tl{width:100%;border-collapse:collapse;table-layout:fixed;margin-top:8px}
.tl td,.tl th{vertical-align:top;border:1px solid var(--bd);padding:4px 7px;font-size:11.5px;
       word-wrap:break-word}
.tl td.ix{width:34px;color:var(--mut);text-align:right}
.ev-user{color:#0b4f9c}.ev-agent{color:#57606a}
.ev-call b{font-family:ui-monospace,Menlo,monospace}
.args,.obs{font:11px/1.45 ui-monospace,Menlo,monospace;white-space:pre-wrap;color:#333;
           max-height:180px;overflow:auto;margin:2px 0 0}
.obs{background:var(--bg);padding:3px 5px;border-radius:3px}
tr.split td{border-top:3px solid var(--bad)}
td.odiff .obs{background:#fff1c2}
td.cdiff{background:#fff5f5}
td.gap{background:repeating-linear-gradient(45deg,#fafbfc,#fafbfc 6px,#f0f2f4 6px,#f0f2f4 12px)}
.txt{max-height:90px;overflow:auto;white-space:pre-wrap}
.hint{font-size:11px;color:var(--mut)}
.tlwrap{overflow-x:auto}
"""

# Display names only: behavior.json keeps "none" / "sim" / "drift".
CAUSE_PILL = {"none": '<span class="pill ok">same path</span>',
              "sim": '<span class="pill no">sim gave a wrong answer</span>',
              "drift": '<span class="pill mid">conversation went another way</span>'}

SPLIT_LEGEND = """<div class="note"><b>Why did the agent go another way?</b> Each task shows the
whole conversation, real and sim side by side, with the first point where the agent took a
different action marked by the red line, and what came just before it:<br>
<span class="pill no">sim gave a wrong answer</span> the sim answered a call differently before
that point, and the agent acted on it.<br>
<span class="pill mid">conversation went another way</span> every answer before that point was
right, but the conversation itself differed (the agent or the customer worded a turn differently).<br>
<span class="pill ok">same path</span> the agent made the same calls in the same order on both
sides.</div>"""


def _ev_cell(ev: Optional[dict[str, Any]], cls: str = "") -> str:
    if ev is None:
        return '<td class="gap"></td>'
    if ev["kind"] in ("user", "agent"):
        who = "🧑 user" if ev["kind"] == "user" else "🤖 agent"
        return (f'<td class="{cls}"><span class="ev-{ev["kind"]}"><b>{who}</b></span>'
                f'<div class="txt">{_esc(ev["text"])}</div></td>')
    obs = json.dumps(ev["obs"], indent=1, sort_keys=True) if ev["obs"] is not None else "—"
    return (f'<td class="{cls}"><span class="ev-call">🔧 <b>{_esc(ev["tool"])}</b></span>'
            f'<div class="args">{_esc(json.dumps(ev["args"], sort_keys=True))}</div>'
            f'<div class="obs">{_esc(obs)}</div></td>')


def timeline(real: dict[str, Any], sim: dict[str, Any], split: Optional[int]) -> str:
    """Real and sim events aligned side by side. Calls align on (tool, args); text turns align by
    role, so a reworded user turn sits opposite its counterpart rather than opening a gap."""
    er, es = events(real), events(sim)
    key = lambda e: ("call",) + e["key"] if e["kind"] == "call" else (e["kind"],)  # noqa: E731
    sm = difflib.SequenceMatcher(a=[key(e) for e in er], b=[key(e) for e in es], autojunk=False)
    rows: list[str] = []
    nr = ns = 0  # call ordinals, to mark the first divergent call
    marked = False

    def row(a: Optional[dict], b: Optional[dict]) -> None:
        nonlocal nr, ns, marked
        is_call = (a or b)["kind"] == "call"
        ord_here = nr if a is not None and a["kind"] == "call" else ns
        cls_tr = ""
        if is_call and split is not None and not marked and ord_here >= split:
            cls_tr, marked = ' class="split"', True
        ca = cb = ""
        if a and b and a["kind"] == "call" and b["kind"] == "call":
            if a["key"] != b["key"]:
                ca = cb = "cdiff"
            elif obs_diff(a["obs"], b["obs"]):
                ca = cb = "odiff"
        elif is_call:
            ca = cb = "cdiff"
        rows.append(f'<tr{cls_tr}><td class="ix">{len(rows) + 1}</td>{_ev_cell(a, ca)}'
                    f'{_ev_cell(b, cb)}</tr>')
        if a is not None and a["kind"] == "call":
            nr += 1
        if b is not None and b["kind"] == "call":
            ns += 1

    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            for a, b in zip(er[i1:i2], es[j1:j2]):
                row(a, b)
        else:
            left, right = er[i1:i2], es[j1:j2]
            for k in range(max(len(left), len(right))):
                row(left[k] if k < len(left) else None, right[k] if k < len(right) else None)
    return ('<div class="tlwrap"><table class="tl"><colgroup><col style="width:34px"><col><col>'
            '</colgroup><tr><th></th><th>REAL</th><th>SIM</th></tr>' + "".join(rows)
            + "</table></div>")


def _trace_block(m: dict[str, Any], real: dict[str, Any], sim: dict[str, Any]) -> str:
    notes = ""
    for d in m.get("obs_diffs") or []:
        ex = "".join(f"<tr><td class='mono'>{_esc(p)}</td><td class='mono'>{_value_cell(x)}</td>"
                     f"<td class='mono'>{_value_cell(y)}</td></tr>" for p, x, y in d["examples"])
        notes += (f'<div class="note warn">same call, <b>different result</b>: '
                  f'<code>{_esc(d["tool"])}({_esc(d["args"])})</code> — {d["n_leaves"]} '
                  f'differing value(s)<table><tr><th>path</th><th>real</th><th>sim</th></tr>'
                  f'{ex}</table></div>')
    for side, ws in (("REAL only", m.get("writes_only_real") or []),
                     ("SIM only", m.get("writes_only_sim") or [])):
        for tool, args in ws:
            notes += (f'<div class="note bad">write {side}: <code>{_esc(tool)}'
                      f'({_esc(args)})</code></div>')
    return (f'{notes}<p class="hint">Red line = first call where the two sides differ. Yellow '
            f'result = same call, different result. Pink = call made on one side only or with '
            f'other arguments.</p>{timeline(real, sim, m.get("split_at"))}')


def render(out: dict[str, Any], real_t: dict[str, Any], sim_t: dict[str, Any]) -> str:
    s = out["summary"]
    writes = write_tools(out["domain"])

    def card(name: str, title: str, question: str, what: str) -> str:
        v = s.get(name)
        ci = s.get(f"{name}_ci")
        ci_txt = f"95% CI {ci[0]:.2f}–{ci[1]:.2f} &middot; " if ci else ""
        return (f'<div class="card"><div class="k">{title}</div><div class="v">{_score(v)}</div>'
                f'<div class="q">{question}</div>'
                f'<div class="d">{ci_txt}scored on {s.get(f"{name}_n", 0)} tasks, '
                f'{s.get(f"{name}_perfect", 0)} of them 1.00 &middot; N/A on '
                f'{s.get(f"{name}_na", 0)} (neither side made a {what})</div></div>')

    cards = (card("wss", "WSS &middot; write sequence similarity",
                  "Did the sim lead the agent to make the same writes, in the same order?",
                  "write call")
             + card("rcs", "RCS &middot; read call similarity",
                    "Did the agent look up the same things, in any order?", "read call"))

    def prf_cell(grain: str, stat: str) -> str:
        v, ci = s.get(f"{grain}_{stat}"), s.get(f"{grain}_{stat}_ci")
        if v is None:
            return "<td class='num'>N/A</td>"
        return (f"<td class='num'><b>{v:.2f}</b> <span class='zero'>[{ci[0]:.2f}–{ci[1]:.2f}]"
                f"</span></td>")

    prf_table = (
        "<table class='prf'><tr><th></th><th>precision</th><th>recall</th><th>F1</th></tr>"
        + "".join(
            f"<tr><td><b>{label}</b></td>"
            + "".join(prf_cell(grain, st) for st in STATE_STATS) + "</tr>"
            for grain, label in (("field", "fields"), ("leaf", "leaves")))
        + "</table>")

    call_rows, state_rows, trace_rows = [], [], []
    for t in out["tasks"]:
        tid, m = t["task"], t["metrics"]
        nw, nr = m.get("n_writes", [0, 0]), m.get("n_reads", [0, 0])
        cr, cs = _calls(real_t[tid]), _calls(sim_t[tid])
        keep_r, keep_s = _matched(cr, cs, writes)
        call_rows.append(
            f'<details class="task" id="t{_esc(tid)}"><summary><b>task {_esc(tid)}</b>'
            f'<span class="sc">WSS {_score(m.get("wss"))}</span>'
            f'<span class="sc">RCS {_score(m.get("rcs"))}</span>'
            f'<span class="zero">writes {nw[0]} real / {nw[1]} sim &middot; reads {nr[0]} real / '
            f'{nr[1]} sim</span></summary><div class="body"><div class="seqs">'
            f'<div><div class="cat">REAL</div>{_sequence(cr, writes, keep_r)}</div>'
            f'<div><div class="cat">SIM</div>{_sequence(cs, writes, keep_s)}</div>'
            f'</div></div></details>')
        prf = m.get("state_prf") or {}

        def trio(grain: str) -> str:
            g = prf.get(grain)
            if not g:
                return f"{grain}s N/A"
            return (f"{grain}s P {_score(g['precision'])} &middot; R {_score(g['recall'])} "
                    f"&middot; F1 {_score(g['f1'])}")

        split = m.get("split_at")
        trace_rows.append(
            f'<details class="task" id="c{_esc(tid)}"><summary><b>task {_esc(tid)}</b> '
            f'{CAUSE_PILL.get(m.get("cause"), "")}<span class="zero">'
            f'{"no split" if split is None else f"first split at call {split + 1}"}</span>'
            f'</summary><div class="body">{_trace_block(m, real_t[tid], sim_t[tid])}</div></details>')
        bug_pill = ' <span class="pill mid">real-env bug</span>' if m.get("real_env_bug") else ""
        state_rows.append(
            f'<details class="task" id="s{_esc(tid)}"><summary><b>task {_esc(tid)}</b>{bug_pill}'
            f'<span class="sc">{trio("field")}</span><span class="sc">{trio("leaf")}</span>'
            f'</summary><div class="body">{_state_block(m)}</div></details>')

    return f"""<!doctype html><meta charset="utf-8">
<title>real vs sim — {_esc(out['skill'])} / {_esc(out['condition'])}</title>
<style>{CSS}{TRACE_CSS}{CONV_CSS}</style>
<h1>Real vs sim &middot; {_esc(out['skill'])} <span class="zero">/</span>
{_esc(out['condition'])}</h1>
<p class="sub">The same agent ran each task once in the <b>real</b> environment and once in the
<b>sim</b>. Two independent comparisons: the <b>tool calls</b> it made, and the <b>state</b> of the
database it left. 1.00 = identical. {s['n_tasks']} task(s).<br>
sim: <code>{_esc(out['sim_cell'])}</code><br>real: <code>{_esc(out['real_cell'])}</code></p>

<h2>Tool calls</h2>
<div class="cards">{cards}</div>
<details><summary>How the tool-call scores are computed</summary><div class="body">
<p>Tool names and inputs only, not what the tools returned.</p>
<p><b>Call similarity</b> s(a, b): 0 if the two calls use different tools; otherwise the average
parameter similarity over all parameter names on either side (a parameter on one side only counts 0).
Example: <code>update_user(id=42, status="active")</code> vs
<code>update_user(id=42, status="inactive")</code> &rarr; 1 + 0 over 2 parameters &rarr; s = 0.5.</p>
<p><b>Parameter similarity</b>: a single value (a string, number or identifier such as an
<code>order_id</code>) must match exactly. A list scores the share of items the two sides have in
common, in any order (<code>[a, b]</code> vs <code>[a]</code> &rarr; 0.5). An object such as an
address scores the share of its sub-fields that match (one of six different &rarr; 5/6). Lists
that go together, such as <code>item_ids</code> and <code>new_item_ids</code>, are compared as
pairs: reordering the pairs is free, re-pairing them is not.</p>
<p><b>WSS</b> (writes, order matters): edit distance between the two ordered lists of write calls,
where adding or removing a write costs 1 and replacing one costs 1 &minus; s.</p>
<div class="formula">WSS = 1 &minus; D(W<sub>real</sub>, W<sub>sim</sub>) / max(|W<sub>real</sub>|, |W<sub>sim</sub>|)</div>
<p><b>RCS</b> (reads, order ignored): pair each read with at most one read on the other side so the
total similarity is as high as possible (Hungarian algorithm).</p>
<div class="formula">RCS = 2 &times; &Sigma; s(matched pairs) / (|R<sub>real</sub>| + |R<sub>sim</sub>|)</div>
<p>N/A when neither side made that kind of call; 0 when only one side did. WSS and RCS are reported
separately, never combined.</p></div></details>
<p class="sub">Open a task to see both tool-call sequences, in order, with their inputs.
<span class="tag">W</span> = write, <span class="tag">R</span> = read. A call is
<span style="background:#fff1cc;outline:1px solid #e3b341;padding:0 4px">highlighted</span> when
it has no identical call on the other side (s = 1): a missing or extra call, other inputs, or a
write in a different order. Reads may be in any order, and so may the items inside a list.</p>
{''.join(call_rows)}

<h2>State comparison</h2>
<p class="sub">Did the database end up the same? Identical in <b>{s.get('same_state', 0)} of
{s.get('state_scored', 0)}</b> tasks. Mean per task, with its 95% confidence interval, over the
{s.get('field_n', 0)} tasks where at least one side changed something:</p>
{prf_table}
<details><summary>How the state comparison is computed</summary><div class="body">
<p>Both sides start from the same database: the sim's seed is tau2's database converted into the
sim's shape. When the task ends, the real database is converted the same way, and the two are
compared field by field. Only fields the task changed count.</p>
<p><b>Recall</b>: of the fields the <b>real</b> run changed, the share the sim ended with the same
value. <b>Precision</b>: of the fields the <b>sim</b> run changed, the share that match real.
<b>F1</b>: their harmonic mean. A task that changed nothing on either side is N/A. When only
one side changed anything, it matched none of the other side's changes, so precision, recall and
F1 are all 0.</p>
<p><b>Fields vs leaves</b>: a field such as an order's item list counts as one field, right only if
the whole list matches. At the leaf level it is split into its individual values, so a list with
one wrong item gets credit for the others.</p>
<p>This measures the world the agent left, independently of the tool-call scores. The two can
disagree: identical calls can still end in a different database. That usually means the sim
applied a write wrongly, but not always: the real environment has bugs of its own (below), and
calls listed in another order can apply differently.</p></div></details>
{STALE_NOTE if s.get('real_env_bug') else ''}
<p class="sub">Open a task to see which fields differ.
{f"Tasks hit by the real-env bug: <b>{', '.join(_esc(t) for t in s['real_env_bug'])}</b>."
 if s.get('real_env_bug') else ''}</p>
{''.join(state_rows)}

<h2>Task trace</h2>
<p class="sub">The whole conversation of each task, real and sim side by side: what the customer
said, what the agent replied, and each tool call with the result it got back.
Tasks: {s.get('cause', {}).get('none', 0)} took the same path,
{s.get('cause', {}).get('sim', 0)} split after the sim gave a wrong answer, and
{s.get('cause', {}).get('drift', 0)} split while every answer so far was right.</p>
{SPLIT_LEGEND}
{''.join(trace_rows)}
"""


# --- driver ----------------------------------------------------------------------------------

def _load(cell: Path) -> dict[str, dict[str, Any]]:
    """Per-task ``conversation.json`` files first — written as each task ends, so a killed and
    resumed cell has them all — falling back to the end-of-run ``trajectory.json`` for cells
    captured before per-task conversations existed."""
    sys.path.insert(0, str(REPO / "src"))
    from simulation_evaluation.tau2_kit.eval.agreement_capture import load_conversations

    convs = load_conversations(cell)
    if not convs and (cell / "trajectory.json").exists():
        convs = json.loads((cell / "trajectory.json").read_text())["tasks"]
    return {f'{t["task_id"]}' + (f'-trial{t["trial"]}' if t.get("trial") else ""): t
            for t in convs}


#: How tau2 ends a conversation normally. Anything else (AGENT_ERROR, USER_ERROR, TOO_MANY_ERRORS,
#: MAX_STEPS) may be the gateway failing rather than the agent behaving, so it is flagged, not
#: scored. Absent on cells captured before per-task conversations recorded it.
NORMAL_ENDINGS = {"TerminationReason.USER_STOP", "TerminationReason.AGENT_STOP"}


def abnormal(t: dict[str, Any]) -> Optional[str]:
    term = t.get("termination")
    return None if term is None or term in NORMAL_ENDINGS else term


def _real_of(sim_cell: Path) -> Path:
    cmp = sim_cell / "compare.json"
    if cmp.exists():
        p = Path(json.loads(cmp.read_text()).get("real_cell") or "")
        local = sim_cell.parents[1] / "real" / p.name
        if local.is_dir():
            return local
        if p.is_dir():
            return p
    local = sim_cell.parents[1] / "real" / sim_cell.name
    if local.is_dir():
        return local
    raise SystemExit(f"cannot find the real cell for {sim_cell} — pass it explicitly")


def final_states(sim_cell: Path, real_cell: Path) -> dict[str, Optional[dict[str, Any]]]:
    """Per task: did both sides end with the same database, and over how many changed fields?
    From ``compare.json``.

    Read, never recomputed: ``compare.py`` diffs the final worlds with the same
    ``diff_states`` fidelity's numbers come from, so a second implementation here could only
    disagree with it. Written first if absent. ``None`` means the state could not be compared
    (a capture or transform failed), which is shown as such rather than as a mismatch.
    """
    path = sim_cell / "compare.json"
    tasks = json.loads(path.read_text())["tasks"] if path.exists() else []
    # Re-run compare.py if absent, or written before it recorded the field counts.
    if not tasks or any("state_prf" not in (t.get("state") or {"state_prf": 0}) for t in tasks):
        import subprocess
        subprocess.run([sys.executable, str(Path(__file__).with_name("compare.py")),
                        str(sim_cell), str(real_cell)], check=True, stdout=subprocess.DEVNULL)
        tasks = json.loads(path.read_text())["tasks"]
    out: dict[str, Optional[dict[str, Any]]] = {}
    for t in tasks:
        tid, _, trial = t["task"].rpartition("-trial")
        key = tid + (f"-trial{trial}" if trial and trial != "0" else "")
        st = t.get("state") or {}
        out[key] = None if "error" in st else {
            "same": bool(st.get("identical")),
            "fields_same": st.get("n_fields_same"), "fields_total": st.get("n_fields"),
            "diffs": st.get("divergences") or [], "n_diffs": st.get("n_divergences", 0),
            "prf": st.get("state_prf"),
        }
    return out


#: The 2x2 of "did the agent change the database the same way" against "did the database end the
#: same". Each cell answers a different question, so each gets its own plain-words reading.
QUADRANTS = {
    (True, True): ("agree", "same write calls, database ended the same",
                   "The agent made the same writes and the database ended the same."),
    (True, False): ("simfault", "same write calls, database ended differently",
                    "The agent made exactly the same writes, but the database ended differently "
                    "— usually the sim applying a write wrongly, but a real-env bug "
                    "(see real_env_bug) can do it too."),
    (False, True): ("route", "different write calls, database ended the same",
                    "The writes differed (an extra or different write that changed nothing) "
                    "but the database still ended the same."),
    (False, False): ("diverge", "different write calls, database ended differently",
                     "The agent wrote something different and the database ended differently."),
}


def _calls(task: dict[str, Any]) -> list[tuple[str, dict]]:
    """The run's tool calls in order, with the arguments exactly as the agent sent them."""
    return [(e["tool"], e["args"]) for e in events(task) if e["kind"] == "call"]


def run(sim_cell: Path, real_cell: Path) -> dict[str, Any]:
    from outcome import cell_success, resolve_domain, task_success  # siblings; tau2 loads lazily

    cfg = json.loads((sim_cell / "config.used.json").read_text())
    domain = resolve_domain(cfg)
    task_split = cfg.get("task_split")
    writes = write_tools(domain)
    real_t, sim_t = _load(real_cell), _load(sim_cell)
    paired = sorted(set(real_t) & set(sim_t), key=_task_sort_key)
    unpaired = sorted(set(real_t) ^ set(sim_t), key=_task_sort_key)
    # A task that ended in an error on either side is excluded rather than scored: its
    # transcript is cut short by whatever failed, so it would read as a behavioural divergence.
    errored = {t: {"real": abnormal(real_t[t]), "sim": abnormal(sim_t[t])} for t in paired
               if abnormal(real_t[t]) or abnormal(sim_t[t])}
    paired = [t for t in paired if t not in errored]
    tasks = [{"task": t, "metrics": score(real_t[t], sim_t[t], writes)} for t in paired]
    states = final_states(sim_cell, real_cell)
    tel_real, tel_sim = (cell_success(real_cell), cell_success(sim_cell)) if domain == "telecom" else ({}, {})
    for t in tasks:
        m = t["metrics"]
        st = states.get(t["task"])
        m["same_state"] = None if st is None else st["same"]
        m["state_fields_same"] = None if st is None else st["fields_same"]
        m["state_fields_total"] = None if st is None else st["fields_total"]
        m["fss"] = None if st is None else state_score(st["fields_same"], st["fields_total"])
        m["state_diffs"] = [] if st is None else st["diffs"]
        m["n_state_diffs"] = 0 if st is None else st["n_diffs"]
        m["state_prf"] = None if st is None else state_prf(st["prf"])
        m["quadrant"] = (None if m["same_state"] is None
                         else QUADRANTS[(m["same_writes"], m["same_state"])][0])
        # Task success, scored identically on both sides (see outcome.py).
        base_id = t["task"].rsplit("-trial", 1)[0]
        if domain == "telecom":
            # The run's own tau2 grade on each side (None = unscored); DB-hash replays cannot see
            # the phone. See outcome.py.
            m["success_real"] = tel_real.get(t["task"])
            m["success_sim"] = tel_sim.get(t["task"])
        else:
            m["success_real"] = task_success(domain, base_id, _calls(real_t[t["task"]]), task_split)
            m["success_sim"] = task_success(domain, base_id, _calls(sim_t[t["task"]]), task_split)
        m["same_outcome"] = (None if None in (m["success_real"], m["success_sim"])
                             else m["success_real"] == m["success_sim"])
        m.update(trace_scores(real_t[t["task"]], sim_t[t["task"]], writes))
        m["real_env_bug"] = stale_variants(real_t[t["task"]], domain)
    out = {"skill": cfg.get("skill"), "condition": cfg.get("condition"), "domain": domain,
           "sim_cell": str(sim_cell), "real_cell": str(real_cell), "unpaired": unpaired,
           "errored": errored,
           # Telecom only: tasks with no tau2 grade on a side, left out of the outcome numbers.
           "unscored_outcome": [t["task"] for t in tasks if domain == "telecom"
                                and t["metrics"]["same_outcome"] is None],
           "summary": summarize([t["metrics"] for t in tasks]), "tasks": tasks}
    out["summary"]["real_env_bug"] = [t["task"] for t in tasks if t["metrics"]["real_env_bug"]]
    (sim_cell / "behavior.json").write_text(json.dumps(out, indent=1))
    (sim_cell / "behavior.html").write_text(render(out, real_t, sim_t))
    return out


def _newest(skill: str, condition: str) -> Path:
    root = REPO / "artifacts" / "taubench"
    cells = [p for p in root.glob(f"{skill}*/evals/agreement/{condition}/*")
             if (p / "trajectory.json").exists()]
    if not cells:
        raise SystemExit(f"no {condition} agreement cell for {skill}")
    return max(cells, key=lambda p: p.name)


def _self_check() -> None:
    def call(tool, args, obs):
        return [{"role": "assistant", "tool_calls": [{"tool": tool, "arguments": args}]},
                {"role": "tool", "tool": tool, "content": obs}]
    w = {"do_write"}
    real = {"reward": 1.0, "messages": call("look", {"q": 1}, {"a": [1, 2, 3]})
            + call("do_write", {"x": 1}, "ok")}
    # Wrapper + reordered scalar list = same observation; same write → no split.
    same = {"reward": 1.0, "messages": call("look", {"q": 1}, {"returns": {"a": [3, 2, 1]}})
            + call("do_write", {"x": 1}, "ok")}
    m = score(real, same, w)
    assert m["cause"] == "none" and m["same_writes"] and m["obs_same"] == 2, m
    # Different observation, then a different write → the sim caused it.
    bad = {"reward": 0.0, "messages": call("look", {"q": 1}, {"a": [1, 2]})
           + call("do_write", {"x": 2}, "ok")}
    m = score(real, bad, w)
    assert m["cause"] == "sim" and not m["same_writes"] and m["obs_same"] == 0 and m["obs_shared"] == 1, m
    # Same observations, different write → drift.
    drift = {"reward": 1.0, "messages": call("look", {"q": 1}, {"a": [1, 2, 3]})
             + call("do_write", {"x": 9}, "ok")}
    m = score(real, drift, w)
    assert m["cause"] == "drift" and m["writes_only_sim"] == [["do_write", '{"x": 9}']], m
    # Sim stopped early with identical observations → drift, not a crash.
    short = {"reward": 0.0, "messages": call("look", {"q": 1}, {"a": [1, 2, 3]})}
    m = score(real, short, w)
    assert m["cause"] == "drift" and m["split_at"] == 1, m
    # Both sides fail the same call, worded differently → the same observation.
    tau2_err = "ERROR calling 'look': ValueError: User not found"
    r_err = {"reward": 0.0, "messages": call("look", {"q": 1}, tau2_err)}
    s_err = {"reward": 0.0, "messages": call("look", {"q": 1}, {"error": "User not found"})}
    m = score(r_err, s_err, w)
    assert m["obs_same"] == 1 and m["obs_diffs"] == [], m
    # Failure against success is still a difference (real accepts, sim refuses).
    s_ok = {"reward": 0.0, "messages": call("look", {"q": 1}, {"returns": "u1"})}
    m = score(r_err, s_ok, w)
    assert m["obs_same"] == 0, m
    # A record that merely has an `error` field is data, not a failure.
    assert not is_error({"error": None, "user_id": "u1"})
    lo, hi = mean_ci([0.0, 1.0] * 50)
    assert lo < 0.5 < hi and mean_ci([0.7] * 10) == (0.7, 0.7)
    # WSS / RCS on a task: writes compared in order, reads as a set.
    rt = {"messages": call("look", {"q": 1}, "a") + call("look", {"q": 2}, "b")
          + call("do_write", {"x": 1}, "ok")}
    st = {"messages": call("look", {"q": 2}, "b") + call("look", {"q": 1}, "a")
          + call("do_write", {"x": 1}, "ok")}
    ts = trace_scores(rt, st, w)
    assert ts == {"wss": 1.0, "rcs": 1.0, "n_writes": [1, 1], "n_reads": [2, 2]}, ts
    no_write = {"messages": call("look", {"q": 1}, "a")}
    ts = trace_scores(no_write, no_write, w)
    assert ts["wss"] is None and ts["rcs"] == 1.0, ts
    assert trace_scores(rt, no_write, w)["wss"] == 0.0
    # State precision / recall / F1 per grain; N/A when neither side changed anything.
    prf = {"field": {"recall": 0.5, "precision": 1.0, "f1": 2 / 3, "real": 4, "sim": 2,
                     "correct_real": 2, "correct_sim": 2},
           "leaf": {"recall": 1.0, "precision": 1.0, "f1": 1.0, "real": 0, "sim": 0,
                    "correct_real": 0, "correct_sim": 0}}
    got = state_prf(prf)
    assert got["field"] == {"recall": 0.5, "precision": 1.0, "f1": 2 / 3}, got
    assert got["leaf"] is None, got  # diff_states reports 1.0 for 0/0; that is N/A, not perfect
    # Sim changed nothing while real did (task 4): it matched none of real's changes, so precision
    # counts 0 (not diff_states' 0/0 = 1.0), recall 0, F1 0 — and the mirror case likewise.
    only_real = {"field": {"recall": 0.0, "precision": 1.0, "f1": 0.0, "real": 6, "sim": 0,
                           "correct_real": 0, "correct_sim": 0}}
    got = state_prf(only_real)["field"]
    assert got == {"recall": 0.0, "precision": 0.0, "f1": 0.0}, got
    only_sim = {"field": {"recall": 1.0, "precision": 0.0, "f1": 0.0, "real": 0, "sim": 3,
                          "correct_real": 0, "correct_sim": 0}}
    assert state_prf(only_sim)["field"] == {"recall": 0.0, "precision": 0.0, "f1": 0.0}
    # Final-state score: changed fields that ended the same; N/A when neither side changed any.
    assert state_score(2, 5) == 0.4 and state_score(5, 5) == 1.0
    assert state_score(0, 0) is None and state_score(None, None) is None
    # Parallel lists reordered together are the same write; re-paired ones are not.
    key = lambda a: json.dumps(canon_args(a), sort_keys=True)
    base = {"order_id": "o", "item_ids": ["a", "b"], "new_item_ids": ["x", "y"]}
    assert key(base) == key({"order_id": "o", "item_ids": ["b", "a"], "new_item_ids": ["y", "x"]})
    assert key(base) != key({"order_id": "o", "item_ids": ["a", "b"], "new_item_ids": ["y", "x"]})
    # A list with no same-length sibling is order-free on its own.
    assert key({"ids": [3, 1, 2], "pair": [1, 2]}) == key({"ids": [1, 2, 3], "pair": [1, 2]})
    # Different items are still different.
    assert key(base) != key({"order_id": "o", "item_ids": ["a", "c"], "new_item_ids": ["x", "y"]})
    r21 = {"reward": 0.0, "messages": call("do_write", {"i": ["a", "b"], "n": ["x", "y"]}, "ok")}
    s21 = {"reward": 0.0, "messages": call("do_write", {"i": ["b", "a"], "n": ["y", "x"]}, "ok")}
    m = score(r21, s21, w)
    assert m["same_writes"] and m["writes_same"] == 1, m
    # tau2's stale-variant write: a swapped item carrying the LAST new item's price is flagged; one
    # whose options differ only by "8" vs 8 (norm parses the observation) is not.
    vs = _retail_variants()
    (a, va), (b, vb) = [(i, v) for i, v in vs.items() if v["price"] > 0][:2]
    obs = {"items": [{"item_id": a, "name": "A", "price": vb["price"], "options": va["options"]},
                     {"item_id": b, "name": "B", "price": vb["price"], "options": vb["options"]}]}
    t = {"messages": call("modify_pending_order_items",
                          {"order_id": "#W1", "item_ids": ["x", "y"], "new_item_ids": [a, b]},
                          json.dumps(obs))}
    got = stale_variants(t, "retail")
    assert [g["item_id"] for g in got] == ([a] if va["price"] != vb["price"] else []), got
    assert stale_variants(t, "airline") == []
    print("self-check OK")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("sim_cell", nargs="?")
    ap.add_argument("real_cell", nargs="?")
    ap.add_argument("--skill")
    ap.add_argument("--condition", default="full")
    ap.add_argument("--self-check", action="store_true")
    a = ap.parse_args()
    if a.self_check:
        _self_check()
        return 0
    if not a.sim_cell and not a.skill:
        ap.error("pass --skill (or the sim cell path) — there is no default skill")
    sim = Path(a.sim_cell) if a.sim_cell else _newest(a.skill, a.condition)
    real = Path(a.real_cell) if a.real_cell else _real_of(sim)
    out = run(sim.resolve(), real.resolve())
    s = out["summary"]
    print(f"behavior: {out['skill']} / {out['condition']} — {s['n_tasks']} task(s)")
    for name, label in (("wss", "WSS (writes, ordered)"), ("rcs", "RCS (reads, any order)"),
                        ("fss", "final state (fields)")):
        ci = s.get(f"{name}_ci")
        ci_txt = f"95% CI {ci[0]:.3f}-{ci[1]:.3f}, " if ci else ""
        print(f"  {label:24} {_score(s.get(name))}  ({ci_txt}{s.get(f'{name}_n', 0)} tasks, "
              f"N/A {s.get(f'{name}_na', 0)})")
    if out["unpaired"]:
        print(f"  ⚠️  unpaired (one side only): {out['unpaired']}")
    if out.get("unscored_outcome"):
        print(f"  ⚠️  outcome unscored (no tau2 grade on a side), excluded: {out['unscored_outcome']}")
    if out["errored"]:
        print(f"  ⚠️  excluded, ended in an error — rerun these: {sorted(out['errored'], key=_task_sort_key)}")
        for t, why in out["errored"].items():
            print(f"       {t}: real={why['real'] or 'ok'}  sim={why['sim'] or 'ok'}")
    print(f"  → {sim / 'behavior.html'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
