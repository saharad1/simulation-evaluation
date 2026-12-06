#!/usr/bin/env python3
"""Render an `agreement` cell's ``compare.json`` into a browsable ``compare.html``.

    scripts/agreement/report_html.py <sim_cell_dir>
    scripts/agreement/report_html.py --skill tau2-retail --condition full
    scripts/agreement/report_html.py --self-check

The counterpart to fidelity's ``results.html``: headline tiles, a per-task table, and an expandable
drilldown per task showing the real→sim value diff for every divergent field, plus both call
sequences side by side.

Standalone — reads only ``compare.json``, so it re-renders on any past cell with no LLM, no harness,
and no re-run. Same reason fidelity's writer is standalone.

WHY THE CALL SEQUENCES ARE SHOWN BESIDE THE STATE DIFF. In `fidelity` both sides replay one fixed
gold sequence, so a divergent field has exactly one possible cause: the simulator computed it wrong.
Here the agent chooses, so a divergent field has two possible causes — the simulator computed it
wrong, or the simulator led the agent somewhere else and the field differs because a *different
action* was taken. Those need different fixes, and only the call sequences distinguish them. A state
diff alone would be ambiguous, so this report never shows one without the other.
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path
from typing import Any, Optional

REPO = Path(__file__).resolve().parents[2]

CSS = """
:root{--ok:#1a7f37;--bad:#cf222e;--warn:#9a6700;--mut:#57606a;--bd:#d0d7de;--bg:#f6f8fa}
*{box-sizing:border-box}
body{font:13px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;
     margin:0;padding:24px 28px;color:#1f2328;max-width:1500px}
h1{font-size:19px;margin:0 0 2px}h2{font-size:15px;margin:26px 0 8px;padding-bottom:5px;
   border-bottom:1px solid var(--bd)}
.sub{color:var(--mut);margin:0 0 18px;font-size:12px}
.cards{display:flex;gap:10px;flex-wrap:wrap;margin:14px 0 4px}
.card{border:1px solid var(--bd);border-radius:6px;padding:9px 13px;min-width:118px;background:#fff}
.card .k{font-size:10.5px;color:var(--mut);text-transform:uppercase;letter-spacing:.4px}
.card .v{font-size:19px;font-weight:600;margin-top:2px}
.note{background:var(--bg);border-left:3px solid var(--bd);padding:9px 12px;margin:12px 0;
      font-size:12px;color:#333}
.note.warn{border-left-color:var(--warn);background:#fff8e5}
.note.bad{border-left-color:var(--bad);background:#fff5f5}
table{border-collapse:collapse;width:100%;font-size:12px}
th,td{border:1px solid var(--bd);padding:4px 8px;text-align:left}
th{background:var(--bg);font-weight:600;font-size:11px}
td.num{text-align:right;font-variant-numeric:tabular-nums}
.good{color:var(--ok);font-weight:600}.bad{color:var(--bad);font-weight:600}
.zero{color:var(--mut)}
.pill{display:inline-block;padding:1px 7px;border-radius:9px;font-size:10.5px;font-weight:600}
.pill.ok{background:#dafbe1;color:var(--ok)}.pill.no{background:#ffebe9;color:var(--bad)}
.pill.mid{background:#fff8c5;color:var(--warn)}
details{border:1px solid var(--bd);border-radius:6px;margin:7px 0;background:#fff}
summary{padding:7px 11px;cursor:pointer;font-weight:600;font-size:12.5px}
summary:hover{background:var(--bg)}
.body{padding:2px 13px 12px}
code,.mono{font:11.5px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace}
.calls{display:flex;gap:14px;flex-wrap:wrap;margin:8px 0}
.calls > div{flex:1;min-width:280px}
ol.seq{margin:4px 0;padding-left:22px}
ol.seq li{padding:1px 0}
ol.seq li.diff{background:#fff5f5;border-radius:3px;padding-left:4px}
ol.seq li.same{color:#333}
.r{color:var(--ok)}.s{color:var(--bad)}.arw{color:var(--mut);padding:0 6px}
.cat{display:inline-block;min-width:56px;font-size:10px;color:var(--mut)}
"""


def _task_sort_key(name: str) -> tuple:
    """Sort key for a ``<task_id>-trial<N>`` label, NUMERIC where the id is numeric.

    Plain string sort puts "11" before "2", which scattered the 52-task table so a reader could not
    scan down it or find a task by number. Retail/airline ids are numeric; telecom ids are strings
    like ``[mobile_data_issue]...`` — so numeric ids sort as numbers and everything else falls back to
    the string, with trial as the secondary key so a task's trials stay adjacent.
    """
    task, _, trial = name.partition("-trial")
    numeric = task.isdigit()
    return (0 if numeric else 1, int(task) if numeric else 0, "" if numeric else task,
            int(trial) if trial.isdigit() else 0)


def _task_label(name: str, trials: int = 1) -> str:
    """Display label for a ``<task_id>-trial<N>`` key.

    The ``-trialN`` suffix is the on-disk directory key, needed to keep multi-trial captures apart.
    On a SINGLE-trial run it is noise on every row — it says "trial 0" 52 times and tells the reader
    nothing. Shown only when there is more than one trial, where it is the whole point.
    """
    if trials > 1:
        return name
    task, sep, _ = name.partition("-trial")
    return task if sep else name


def _esc(x: Any) -> str:
    return html.escape(str(x))


def _val(x: Any, limit: int = 160) -> str:
    """A field value, JSON-rendered so null/[] are unambiguous (a bare empty string would read as
    'absent' when it may be a real empty list)."""
    s = json.dumps(x, default=str)
    return _esc(s if len(s) <= limit else s[:limit] + "…")


def _pct(x: Any) -> str:
    return "n/a" if x is None else f"{float(x) * 100:.0f}%"


def _fmt(x: Any) -> str:
    if x is None:
        return "n/a"
    f = float(x)
    return "n/a" if f != f else f"{f:.3f}"


def _money(x: Any) -> str:
    """Dollars, or an em dash. A dash means NOT MEASURED — never a zero, which reads as free."""
    return f"${x:,.4f}" if isinstance(x, (int, float)) else '<span class="zero">&mdash;</span>'


def _tok(x: Any) -> str:
    if not isinstance(x, (int, float)):
        return '<span class="zero">&mdash;</span>'
    return f"{x / 1000:,.1f}k" if x >= 1000 else f"{x:,.0f}"


def _secs(x: Any) -> str:
    return f"{x:,.0f}s" if isinstance(x, (int, float)) else '<span class="zero">&mdash;</span>'


def _ratio(x: Any) -> str:
    """How many times the sim side cost the real side. Flagged past 2x — the point where
    "the simulator is cheap" stops being true for the run in front of you."""
    if not isinstance(x, (int, float)):
        return '<span class="zero">&mdash;</span>'
    cls = "bad" if x >= 2 else "good" if x <= 1 else ""
    return f'<span class="{cls}">{x:,.2f}&times;</span>'


def _cards(s: dict[str, Any]) -> str:
    trials = s.get("num_trials") or 1
    items = [
        ("tasks", s["n_tasks"]),
    ] + ([("trials/task", trials), ("runs", s.get("n_runs") or s["n_tasks"])] if trials > 1 else []) + [
        ("calls exact", _pct(s.get("calls_exact_rate"))),
        ("write set match", _pct(s.get("write_set_match_rate"))),
        ("state identical", _pct(s.get("state_identical_rate"))),
        ("mean field acc", _fmt(s.get("mean_field_accuracy"))),
        ("entity f1", _fmt(s.get("mean_entity_f1"))),
    ]
    # Cost cards only when the cell measured cost, so an older comparison renders unchanged.
    cost = s.get("cost") or {}
    if cost:
        # Same summing rule as the per-task `sim_usd`/`real_usd` columns and the ratio: every
        # *_cost_usd component, so a card can never disagree with the row beneath it.
        from simulation_evaluation.tau2_kit.eval.cost_meter import rollup_usd

        sim_tok = ((cost.get("sim") or {}).get("sim_total_tokens") or {}).get("total")
        sim_usd, real_usd = rollup_usd(cost.get("sim")), rollup_usd(cost.get("real"))
        if sim_tok is not None:
            items.append(("simulator tokens", f"{sim_tok:,}"))
        if sim_usd is not None:
            items.append(("sim side $", f"${sim_usd:,.4f}"))
        if real_usd is not None:
            items.append(("real side $", f"${real_usd:,.4f}"))
        if cost.get("mean_sim_vs_real_cost") is not None:
            items.append(("sim vs real", f"{cost['mean_sim_vs_real_cost']:,.2f}x"))
    return ('<div class="cards">'
            + "".join(f'<div class="card"><div class="k">{_esc(k)}</div>'
                      f'<div class="v">{_esc(v)}</div></div>' for k, v in items)
            + "</div>")


def _calls_block(c: dict[str, Any]) -> str:
    """Both sequences, with the first divergence marked. This is what disambiguates 'the simulator
    computed a field wrong' from 'the simulator sent the agent elsewhere'."""
    if "error" in c:
        return f'<div class="note bad">calls unavailable: {_esc(c["error"])}</div>'
    div = c.get("first_divergence")
    def seq(tools: list[str], other: list[str]) -> str:
        out = []
        for i, t in enumerate(tools):
            same = div is None or i < div
            # Only positions at/after the first divergence are marked — before it the two agree by
            # construction, so highlighting them would be noise.
            cls = "same" if same else "diff"
            out.append(f'<li class="{cls}">{_esc(t)}</li>')
        return f'<ol class="seq mono">{"".join(out)}</ol>'

    st, rt = c.get("sim_tools") or [], c.get("real_tools") or []
    head = ("identical sequence" if c.get("exact")
            else f'agreed on {c.get("prefix_match", 0)} call(s), then diverged')
    ws = c.get("write_set_match")
    ws_html = ("" if ws is None else
               f' &middot; write set: <span class="pill {"ok" if ws else "no"}">'
               f'{"same" if ws else "different"}</span>')
    extra = ""
    if c.get("writes_only_in_sim"):
        extra += f'<div class="note warn">writes the SIM made and real did not: ' \
                 f'<code>{_esc(", ".join(c["writes_only_in_sim"]))}</code></div>'
    if c.get("writes_missing_in_sim"):
        extra += f'<div class="note warn">writes REAL made and the sim did not: ' \
                 f'<code>{_esc(", ".join(c["writes_missing_in_sim"]))}</code></div>'
    return (f'<p style="margin:6px 0"><b>Calls</b> — {head}{ws_html}</p>{extra}'
            f'<div class="calls">'
            f'<div><div class="cat">REAL ({len(rt)})</div>{seq(rt, st)}</div>'
            f'<div><div class="cat">SIM ({len(st)})</div>{seq(st, rt)}</div></div>')


def _state_block(st: dict[str, Any]) -> str:
    if "error" in st:
        return f'<div class="note bad">state not comparable: {_esc(st["error"])}</div>'
    if st["identical"]:
        return ('<p style="margin:6px 0"><b>State</b> — '
                '<span class="pill ok">identical</span> final worlds</p>')
    divs = st.get("divergences") or []
    n = st.get("n_divergences", len(divs))
    rows = "".join(
        f"<tr><td class='mono'>{_esc(d['store'])}</td><td class='mono'>{_esc(d.get('pk'))}</td>"
        f"<td class='mono'>{_esc(d['field'])}</td>"
        f"<td><span class='cat'>{_esc(d.get('cat'))}</span></td>"
        f"<td class='mono r'>{_val(d.get('real'))}</td>"
        f"<td class='mono s'>{_val(d.get('sim'))}</td></tr>"
        for d in divs
    )
    trunc = ("" if n <= len(divs) else
             f'<div class="note">showing {len(divs)} of {n} — full list in compare.json</div>')
    return (f'<p style="margin:6px 0"><b>State</b> — <span class="pill no">diverged</span> '
            f'field accuracy {_fmt(st["field_accuracy"])} &middot; {n} divergent field(s)</p>'
            f'{trunc}<table><tr><th>store</th><th>key</th><th>field</th><th>cat</th>'
            f'<th>real</th><th>sim</th></tr>{rows}</table>')


def render(cmp_data: dict[str, Any]) -> str:
    s = cmp_data["summary"]
    tasks = cmp_data["tasks"]
    trials = s.get("num_trials") or 1

    notes = []
    if s.get("s0_equal") is False:
        notes.append('<div class="note bad"><b>S0 differs between sides.</b> Both runs did not start '
                     'from the same world, so every state number here measures that gap rather than '
                     'the simulator. Fix the seed before reading anything below.</div>')
    if s.get("unpaired"):
        notes.append(f'<div class="note warn">unpaired tasks (present on one side only): '
                     f'{_esc(s["unpaired"])}</div>')
    if s.get("seed_check") and not str(s["seed_check"]).startswith("OK"):
        notes.append(f'<div class="note warn">seed check: {_esc(s["seed_check"])}</div>')

    # Which fields drive the gap. On one task this is noise; across many it separates a systematic
    # contract failure from a one-off — the question the per-task table cannot answer.
    by_field: dict[str, dict[str, int]] = {}
    for t in tasks:
        for d in (t["state"].get("divergences") or []):
            key = f"{d['store']}.{d['field']}"
            by_field.setdefault(key, {})
            by_field[key][d.get("cat", "?")] = by_field[key].get(d.get("cat", "?"), 0) + 1
    field_rows = "".join(
        f"<tr><td class='mono'>{_esc(k)}</td><td class='num'>{sum(v.values())}</td>"
        f"<td class='mono'>{_esc(' '.join(f'{c}={n}' for c, n in sorted(v.items())))}</td></tr>"
        for k, v in sorted(by_field.items(), key=lambda kv: -sum(kv[1].values()))
    )

    # One decision for the header and every row: either this comparison has cost or it does not.
    # Deciding per row would emit a ragged table for a cell where only some tasks were measured.
    has_cost = any(t.get("cost") for t in tasks)
    trows = []
    for t in sorted(tasks, key=lambda x: _task_sort_key(x["task"])):
        c, st = t["calls"], t["state"]
        if "error" in c:
            calls = f'<span class="zero">{_esc(c["error"])}</span>'
        elif c.get("exact"):
            calls = f'<span class="good">exact ({c["n_sim"]})</span>'
        else:
            calls = (f'<span class="bad">{c.get("prefix_match", 0)}/'
                     f'{max(c.get("n_sim", 0), c.get("n_real", 0))}</span>')
        ws = c.get("write_set_match")
        wcell = ('<span class="zero">—</span>' if ws is None else
                 f'<span class="pill {"ok" if ws else "no"}">{"same" if ws else "DIFF"}</span>')
        if "error" in st:
            scell, acc, nd = f'<span class="zero">{_esc(st["error"][:40])}</span>', "", ""
        else:
            scell = (f'<span class="pill ok">identical</span>' if st["identical"]
                     else f'<span class="pill no">diverged</span>')
            acc = _fmt(st["field_accuracy"])
            nd = st.get("n_divergences", 0) or ""
        # Cost, per task, on the same row as the agreement verdict: a condition that agrees only
        # by spending more is a different result from one that agrees cheaply, and putting the two
        # side by side is the only way a reader sees which one they have.
        cost = t.get("cost") or {}
        sim_c, real_c = cost.get("sim") or {}, cost.get("real") or {}
        cost_cells = (
            f"<td class='num'>{_money(cost.get('sim_usd'))}</td>"
            f"<td class='num'>{_money(cost.get('real_usd'))}</td>"
            f"<td class='num'>{_ratio(cost.get('sim_vs_real_cost'))}</td>"
            f"<td class='num'>{_tok(sim_c.get('sim_total_tokens'))}</td>"
            f"<td class='num'>{_secs(sim_c.get('task_s'))}</td>"
            f"<td class='num'>{_secs(real_c.get('task_s'))}</td>"
        ) if has_cost else ""
        trows.append(f"<tr><td class='mono'>{_esc(_task_label(t['task'], trials))}</td>"
                     f"<td>{calls}</td><td>{wcell}</td>"
                     f"<td>{scell}</td><td class='num'>{acc}</td><td class='num'>{nd}</td>"
                     f"{cost_cells}</tr>")

    drill = "".join(
        f'<details><summary>{_esc(_task_label(t["task"], trials))} &mdash; '
        f'{"calls exact" if t["calls"].get("exact") else "calls diverged"}, '
        f'{"state identical" if t["state"].get("identical") else "state diverged"}</summary>'
        f'<div class="body">{_calls_block(t["calls"])}{_state_block(t["state"])}</div></details>'
        for t in sorted(tasks, key=lambda x: _task_sort_key(x["task"]))
    )

    return f"""<!doctype html><meta charset="utf-8">
<title>agreement — {_esc(s['skill'])} / {_esc(s['condition'])}</title>
<style>{CSS}</style>
<h1>Agreement — {_esc(s['skill'])} <span class="zero">/</span> {_esc(s['condition'])}</h1>
<p class="sub">Live agent (agent + user simulator, <b>no gold actions</b>) against the sim vs the real
env &middot; {_esc(s['n_tasks'])} task(s){_esc(f" x {s['num_trials']} trials = {s.get('n_runs')} runs"
   if (s.get('num_trials') or 1) > 1 else "")} &middot; seed check: {_esc(s.get('seed_check'))}<br>
sim: <code>{_esc(cmp_data.get('sim_cell'))}</code><br>
real: <code>{_esc(cmp_data.get('real_cell'))}</code></p>
{''.join(notes)}
{_cards(s)}
<div class="note">Two axes, never merged: a closed loop can diverge on <b>calls</b> yet reach the same
world (reordered reads), or match on calls and diverge on <b>state</b> (a field computed wrong).
Field accuracy is scored over <b>touched</b> fields only — both sides start from one seed, so an
untouched field is trivially equal. Not a fidelity number: the denominator here is tasks, not gold
calls, and the user simulator is a second stochastic LLM in the loop, so a divergence is attributable
to the simulator <i>plus the drift it induced</i>.</div>

{'<div class="note warn"><b>This cell has ' + str(s.get('num_trials')) + ' trials per task</b> at '
  'temperature &gt; 0, so each task appears once per trial (<code>&lt;id&gt;-trial&lt;N&gt;</code>). '
  'The trials are NOT independent samples to average — they are the same task re-run, so their '
  'spread IS the noise floor: any gap between conditions smaller than it is not an effect.</div>'
  if (s.get('num_trials') or 1) > 1 else ''}
<h2>Per task{' &times; trial' if (s.get('num_trials') or 1) > 1 else ''}</h2>
<table><tr><th>task</th><th>calls</th><th>writes</th><th>state</th><th>field acc</th>
<th>divs</th>{'<th>sim $</th><th>real $</th><th>sim/real</th><th>sim tok</th><th>sim s</th>'
             '<th>real s</th>' if has_cost else ''}</tr>{''.join(trows)}</table>
{'''<p class="sub" style="margin-top:6px"><b>sim $</b> = agent + simulator on the sim side &middot;
<b>real $</b> = agent only (the real env costs no tokens) &middot; <b>sim/real</b> = what simulating
this task cost as a multiple of running it &middot; <b>sim tok</b> = the simulator's own tokens.
A dash is <i>not measured</i>, never zero.</p>''' if has_cost else ''}

<h2>Where the states diverge</h2>
{'<table><tr><th>field</th><th>n</th><th>by category</th></tr>' + field_rows + '</table>'
 if field_rows else '<p class="zero">no state divergences</p>'}
<p class="sub" style="margin-top:6px">cat: <b>wrong</b> = both wrote, different value &middot;
<b>extra</b> = sim wrote, real did not &middot; <b>missing</b> = real wrote, sim did not</p>

<h2>Task drilldown</h2>
{drill}
"""


def _newest(skill: str, condition: str) -> Path:
    # Same resolver the writer uses (agreement_capture), so a generation-stamped tree is found.
    from simulation_evaluation.tau2_kit.eval.state_transform import artifact_subpath

    root = REPO / "artifacts" / "taubench" / artifact_subpath(skill) / "evals" / "agreement" / condition
    cells = sorted((d for d in root.iterdir() if d.is_dir()), reverse=True) if root.is_dir() else []
    if not cells:
        raise SystemExit(f"no cells under {root}")
    return cells[0]


def _self_check() -> None:
    """Render a synthetic cell covering every branch, and assert the load-bearing bits appear."""
    data = {
        "sim_cell": "/x/sim", "real_cell": "/x/real",
        "summary": {"skill": "s", "condition": "full", "n_tasks": 3, "n_runs": 3, "num_trials": 1, "n_state_scored": 3,
                    "calls_exact_rate": 1 / 3, "write_set_match_rate": 2 / 3,
                    "state_identical_rate": 1 / 3, "mean_field_accuracy": 0.5,
                    "mean_entity_f1": 1.0, "s0_equal": True, "seed_check": "OK 4 stores"},
        "tasks": [
            {"task": "a", "calls": {"exact": True, "n_sim": 2, "n_real": 2, "prefix_match": 2,
                                    "first_divergence": None, "sim_tools": ["x", "y"],
                                    "real_tools": ["x", "y"], "write_set_match": True},
             "state": {"identical": True, "field_accuracy": 1.0, "entity_f1": 1.0,
                       "n_divergences": 0, "divergences": []}},
            {"task": "b", "calls": {"exact": False, "n_sim": 1, "n_real": 2, "prefix_match": 1,
                                    "first_divergence": 1, "sim_tools": ["x"],
                                    "real_tools": ["x", "w"], "write_set_match": False,
                                    "writes_missing_in_sim": ["w"], "writes_only_in_sim": []},
             "state": {"identical": False, "field_accuracy": 0.0, "entity_f1": 1.0,
                       "n_divergences": 1,
                       "divergences": [{"store": "orders", "pk": "#1", "field": "f",
                                        "cat": "missing", "real": [1], "sim": None}]}},
            # A task whose capture failed must render as uncomparable, never as a zero.
            {"task": "c", "calls": {"error": "missing calls.json"},
             "state": {"error": "no state.json on one side"}},
        ],
    }
    out = render(data)
    assert "Agreement" in out and "orders" in out
    assert "missing" in out and "#1" in out, "a divergence must show store/key/field"
    assert "no state.json on one side" in out, "an uncomparable task must say so"
    assert out.count("<details") == 3, "one drilldown per task"
    assert "null" in out, "a null value must render as null, not blank"

    bad = json.loads(json.dumps(data))
    bad["summary"]["s0_equal"] = False
    assert "S0 differs" in render(bad), "an S0 mismatch must be shouted, not buried"

    # ── cost ──────────────────────────────────────────────────────────────────────────────
    # A comparison with no cost must render exactly as before: no columns, no cards, no dashes.
    assert "sim/real" not in out and "simulator tokens" not in out

    priced = json.loads(json.dumps(data))
    priced["summary"]["cost"] = {
        "sim": {"sim_total_tokens": {"total": 90000}, "sim_cost_usd": {"total": 0.08},
                "agent_cost_usd": {"total": 0.02}, "task_s": {"total": 40.0}},
        "real": {"agent_cost_usd": {"total": 0.02}, "task_s": {"total": 10.0}},
        "n_costed_runs": 2, "mean_sim_vs_real_cost": 5.0, "n_ratio_known": 2,
    }
    priced["tasks"][0]["cost"] = {
        "sim": {"task_s": 40.0, "sim_total_tokens": 90000, "sim_cost_usd": 0.08,
                "agent_cost_usd": 0.02},
        "real": {"task_s": 10.0, "agent_cost_usd": 0.02},
        "sim_usd": 0.10, "real_usd": 0.02, "sim_vs_real_cost": 5.0, "sim_vs_real_seconds": 4.0,
    }
    # The second task was NOT measured — it must show dashes, not zeroes, while the table stays
    # rectangular (the header is decided once for the whole cell).
    with_cost = render(priced)
    assert "sim/real" in with_cost, "cost columns must appear once any task has cost"
    assert "5.00&times;" in with_cost, "the sim-vs-real multiple is the headline"
    assert "$0.1000" in with_cost and "$0.0200" in with_cost
    assert "90.0k" in with_cost, "simulator tokens per task"
    assert "sim vs real" in with_cost, "a summary card for the multiple"
    header_cols = with_cost.count("<th>", 0, with_cost.index("</tr>", with_cost.index("<th>task</th>")))
    body_row = with_cost[with_cost.index("<tr><td class='mono'>"):]
    assert body_row[:body_row.index("</tr>")].count("<td") == header_cols, \
        "every row must have exactly as many cells as the header has columns"

    print("self-check OK: renders identical/diverged/uncomparable tasks, S0 banner, null values,"
          " cost columns (and their absence)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cell", nargs="?", help="sim cell dir containing compare.json")
    ap.add_argument("--skill")
    ap.add_argument("--condition", default="full")
    ap.add_argument("--self-check", action="store_true")
    args = ap.parse_args()

    if args.self_check:
        _self_check()
        return 0

    if args.cell:
        cell = Path(args.cell)
    elif args.skill:
        cell = _newest(args.skill, args.condition)
    else:
        ap.error("give a cell dir, or --skill <skill> [--condition <cond>]")

    cmp_path = cell / "compare.json"
    if not cmp_path.exists():
        raise SystemExit(f"no compare.json in {cell} — run scripts/agreement/compare.py first")
    out = cell / "compare.html"
    out.write_text(render(json.loads(cmp_path.read_text())))
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
