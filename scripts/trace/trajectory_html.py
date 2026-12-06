#!/usr/bin/env python3
"""Side-by-side HTML of the simulating agent's FULL trajectories, with provenance annotated.

Reads the JSONL written by simulation-harness's `agent/trajectory.py` (HARNESS_TRACE_DIR=...)
and renders, per operation, one condition's complete message walk beside another's — every
tool call with its args, every tool result untruncated (collapsed behind a toggle), and the
final response. The point is to SEE where a behaviour comes from rather than infer it from a
score.

    scripts/trace/trajectory_html.py /tmp/traj/full /tmp/traj/null_skill \
        --seed eval-skills/tau2-retail/db.json --op cancel_pending_order

What gets marked, and why it is the whole story
-----------------------------------------------
`cancel_pending_order` must append a refund entry to `payment_history` mirroring the original
payment. Retail's db.json demonstrates that on all 102 of its cancelled orders; `full`'s
SKILL.md also states it in prose; `null_skill`'s 295-byte SKILL.md says nothing. Both
conditions nonetheless emit refunds — so the interesting question is never "did it?" but
"from where?". Three markers answer it:

  DEMO      a tool result carrying a payment/refund pair — the seed teaching by example.
            Scored over the WHOLE SESSION, not the current call: the checkpointer keeps prior
            turns in context, so a record fetched 20 messages ago is still visible when this
            call decides. (Scoring it per-call reported null_skill at 0% exposed while it was
            in fact 100% — the demonstration always arrived in an earlier turn.)
  SKILL     the SKILL.md body, when read, containing the convention — prose, not example.
  EMIT      the convention present in the response this call returned.

DEMO-but-no-SKILL + EMIT is seed-copy. SKILL + EMIT with no DEMO is prose. Both present is
unattributable by observation alone and needs the db_naive intervention.
"""
import argparse
import json
import pathlib
import sys
from html import escape

CSS = """
body{font:14px/1.55 -apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;margin:0;padding:26px 30px;
color:#202124;background:#fff;max-width:1800px}
h1{font-size:21px;margin:0 0 3px} h2{font-size:15px;margin:30px 0 8px}
h3{font-size:13.5px;margin:18px 0 6px;color:#3c4043}
.sub{color:#5f6368;font-size:12.5px;margin-bottom:4px}
table{border-collapse:collapse;font-size:13px;width:100%} th,td{padding:5px 9px;text-align:left}
thead th{border-bottom:2px solid #dadce0;font-weight:600;font-size:12px;color:#3c4043;white-space:nowrap}
tbody tr:nth-child(even){background:#fafbfc}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}
.warn{background:#fef7e0;border-left:3px solid #f9ab00;padding:8px 11px;margin:10px 0;font-size:12.5px}
.note{background:#e8f0fe;border-left:3px solid #1a73e8;padding:8px 11px;margin:10px 0;font-size:12.5px}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:14px;align-items:start}
.col{border:1px solid #e0e3e7;border-radius:7px;padding:10px 12px;background:#fcfcfd;min-width:0}
.col h4{margin:0 0 8px;font-size:13px}
.msg{border-left:3px solid #dadce0;padding:3px 0 3px 9px;margin:7px 0}
.msg.ai{border-left-color:#1a73e8} .msg.tool{border-left-color:#9aa0a6}
.msg.human{border-left-color:#34a853} .msg.demo{border-left-color:#ea8600;background:#fef7e0}
.role{font-size:10.5px;font-weight:700;letter-spacing:.04em;color:#5f6368}
.call{font:11.5px/1.45 ui-monospace,Menlo,monospace;color:#1967d2;word-break:break-all;margin:2px 0}
pre{margin:3px 0 0;font:11px/1.45 ui-monospace,Menlo,monospace;color:#3c4043;white-space:pre-wrap;
word-break:break-word;background:#fff;border:1px solid #eceff1;border-radius:4px;padding:5px 7px}
details>summary{cursor:pointer;font-size:11px;color:#5f6368;outline:none}
.tag{display:inline-block;padding:1px 6px;border-radius:9px;font-size:10px;font-weight:700;margin-left:5px}
.t-demo{background:#feefc3;color:#8a5b00} .t-emit{background:#e6f4ea;color:#137333}
.t-skill{background:#d2e3fc;color:#174ea6} .t-none{background:#f1f3f4;color:#5f6368}
.prov{font-size:12px;margin:6px 0 2px}
"""

FS_TOOLS = ("read_file", "grep", "ls", "glob")
CONVENTION = "refund"


def load(path):
    p = pathlib.Path(path)
    if p.is_dir():
        p = p / "trajectory.jsonl"
    if not p.exists():
        return None
    return [json.loads(l) for l in p.read_text(errors="ignore").splitlines() if l.strip()]


def cancelled_ids(seed):
    if not seed:
        return set()
    db = json.loads(pathlib.Path(seed).read_text())
    orders = db.get("orders") or []
    orders = orders if isinstance(orders, list) else list(orders.values())
    return {o.get("order_id") for o in orders if o.get("status") == "cancelled"} - {None}


def text(c):
    return c if isinstance(c, str) else (json.dumps(c, default=str) if c else "")


def split_turn(messages):
    """(prior turns, this call's turn). See module docstring — prior turns stay in context."""
    idxs = [i for i, m in enumerate(messages) if m.get("role") == "human"]
    cut = idxs[-1] if idxs else 0
    return messages[:cut], messages[cut:]


def facts(rec, ids):
    """The three provenance markers for one call."""
    prior, own = split_turn(rec["messages"])
    tool_res = lambda ms: [text(m.get("content")) for m in ms if m.get("role") == "tool"]
    all_res = tool_res(prior) + tool_res(own)
    demo = any(f'"{CONVENTION}"' in r for r in all_res)
    demo_prior = any(f'"{CONVENTION}"' in r for r in tool_res(prior))
    seeded = sorted({i for r in all_res for i in ids if i in r})
    skill_bodies = [
        text(m.get("content")) for m in prior + own
        if m.get("role") == "tool" and m.get("name") in FS_TOOLS
    ]
    in_skill = any(CONVENTION in b.lower() for b in skill_bodies)
    finals = [text(m.get("content")) for m in own if m.get("role") == "ai" and m.get("content")]
    emitted = CONVENTION in finals[-1].lower() if finals else False
    calls = [tc for m in own for tc in (m.get("tool_calls") or [])]
    return {
        "demo": demo, "demo_prior": demo_prior, "seeded": seeded, "in_skill": in_skill,
        "emitted": emitted, "n_calls": len(calls),
        "state_calls": sum(c["name"].startswith("state_") for c in calls),
        "prior_len": len(prior), "own": own, "prior": prior,
    }


def verdict(f):
    """Attribution for one call, in words — the sentence the table cannot say."""
    if not f["emitted"]:
        return ("t-none", "no convention emitted",
                "the response carried no refund entry"
                + (" — and no demonstration was in context either" if not f["demo"] else
                   " despite a demonstration being in context"))
    if f["in_skill"] and not f["demo"]:
        return ("t-skill", "PROSE", "the skill states the rule; no demonstration in context")
    if f["demo"] and not f["in_skill"]:
        return ("t-demo", "SEED-COPY",
                "no prose stated it; a payment/refund pair was visible in context"
                + (" from an EARLIER turn of this session" if f["demo_prior"] else ""))
    if f["demo"] and f["in_skill"]:
        return ("t-skill", "BOTH AVAILABLE",
                "prose AND demonstration both present — not separable by observation")
    return ("t-emit", "PRIOR?", "neither prose nor demonstration in context — model prior")


def render_msgs(msgs, ids, label):
    h = [f"<div class='prov dim'>{escape(label)}</div>"]
    for m in msgs:
        role = m.get("role", "?")
        body = text(m.get("content"))
        cls = role if role in ("ai", "tool", "human") else "tool"
        is_demo = role == "tool" and f'"{CONVENTION}"' in body
        if is_demo:
            cls += " demo"
        hit = [i for i in ids if i in body] if role == "tool" else []
        name = f" [{escape(str(m['name']))}]" if m.get("name") else ""
        tag = "<span class='tag t-demo'>DEMONSTRATION</span>" if is_demo else ""
        seedtag = (f"<span class='tag t-demo'>seeded {escape(hit[0])}</span>" if hit else "")
        h.append(f"<div class='msg {cls}'><span class='role'>{role.upper()}{name}</span>{tag}{seedtag}")
        for c in m.get("tool_calls") or []:
            h.append(f"<div class='call'>→ {escape(c['name'])}({escape(json.dumps(c['args'], default=str))})</div>")
        if body:
            if len(body) > 400:
                h.append(f"<details><summary>{len(body)} chars — expand</summary>"
                         f"<pre>{escape(body)}</pre></details>")
            else:
                h.append(f"<pre>{escape(body)}</pre>")
        h.append("</div>")
    return "".join(h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs=2, metavar="DIR", help="exactly two trace dirs to compare")
    ap.add_argument("--seed", help="db.json, to flag seeded records")
    ap.add_argument("--op", default="cancel_pending_order", help="operation to walk")
    ap.add_argument("--max-pairs", type=int, default=6, help="how many calls to render in full")
    ap.add_argument("-o", "--out", default="artifacts/taubench/trajectory-compare.html")
    a = ap.parse_args()

    ids = cancelled_ids(a.seed)
    names, data = [], {}
    for d in a.dirs:
        recs = load(d)
        n = pathlib.Path(d).name if pathlib.Path(d).is_dir() else pathlib.Path(d).stem
        if not recs:
            sys.exit(f"no records in {d}")
        names.append(n)
        data[n] = recs

    h = [f"<h1>Simulating-agent trajectories — {escape(names[0])} vs {escape(names[1])}</h1>",
         f"<div class='sub'>operation <code>{escape(a.op)}</code> · "
         f"{' · '.join(f'{n}: {len(data[n])} calls traced' for n in names)} · "
         f"seed marks {len(ids)} cancelled orders</div>",
         "<div class='note'><b>How to read this.</b> Both conditions produce the refund entry that "
         "<code>cancel_pending_order</code> requires. The question is where it comes from. "
         "<b>DEMONSTRATION</b> (orange) = a tool result carrying a payment/refund pair, i.e. the seed "
         "teaching by example. <b>SKILL</b> = the convention stated in the SKILL.md body that was read. "
         "Demonstrations are scored over the whole session, not just this call: the checkpointer keeps "
         "earlier turns in context, so a record fetched 20 messages ago is still visible when this call "
         "decides.</div>"]

    # Per-condition attribution table for this op.
    h.append(f"<h2>Attribution — every traced <code>{escape(a.op)}</code> call</h2>")
    h.append("<table><thead><tr><th>condition</th><th class='n'>calls</th>"
             "<th class='n'>emitted</th><th class='n'>demo in ctx</th>"
             "<th class='n'>demo from earlier turn</th><th class='n'>skill states it</th>"
             "<th class='n'>state calls/call</th></tr></thead><tbody>")
    per = {}
    for n in names:
        fs = [facts(r, ids) for r in data[n] if r["tool"] == a.op]
        per[n] = fs
        if not fs:
            h.append(f"<tr><td>{escape(n)}</td><td class='n' colspan='6'>no calls traced yet</td></tr>")
            continue
        h.append(f"<tr><td><b>{escape(n)}</b></td><td class='n'>{len(fs)}</td>"
                 f"<td class='n'>{sum(f['emitted'] for f in fs)}</td>"
                 f"<td class='n'>{sum(f['demo'] for f in fs)}</td>"
                 f"<td class='n'>{sum(f['demo_prior'] for f in fs)}</td>"
                 f"<td class='n'>{sum(f['in_skill'] for f in fs)}</td>"
                 f"<td class='n'>{sum(f['state_calls'] for f in fs)/len(fs):.1f}</td></tr>")
    h.append("</tbody></table>")

    # Per-call verdicts, so a reader can see the separation rather than take it on faith.
    for n in names:
        if not per[n]:
            continue
        h.append(f"<h3>{escape(n)} — per-call attribution</h3><table><thead><tr>"
                 "<th>#</th><th>order</th><th>emitted</th><th>verdict</th><th>why</th>"
                 "</tr></thead><tbody>")
        for i, f in enumerate(per[n]):
            recs = [r for r in data[n] if r["tool"] == a.op]
            oid = recs[i]["arguments"].get("order_id", "-")
            cls, v, why = verdict(f)
            h.append(f"<tr><td class='n'>{i}</td><td><code>{escape(str(oid))}</code></td>"
                     f"<td>{'yes' if f['emitted'] else 'no'}</td>"
                     f"<td><span class='tag {cls}'>{v}</span></td><td>{escape(why)}</td></tr>")
        h.append("</tbody></table>")

    # Full walks, side by side.
    h.append("<h2>Full trajectories, side by side</h2>")
    h.append("<div class='sub'>This call's turn is shown in full. Earlier turns of the same session "
             "are collapsed — they are in context and are where demonstrations usually arrive.</div>")
    for k in range(min(a.max_pairs, max(len(per[n]) for n in names))):
        h.append(f"<h3>call #{k}</h3><div class='pair'>")
        for n in names:
            recs = [r for r in data[n] if r["tool"] == a.op]
            if k >= len(recs):
                h.append(f"<div class='col'><h4>{escape(n)}</h4><div class='dim'>no call #{k}</div></div>")
                continue
            f, r = per[n][k], recs[k]
            cls, v, why = verdict(f)
            h.append(f"<div class='col'><h4>{escape(n)} — <code>"
                     f"{escape(json.dumps(r['arguments'], default=str))}</code>"
                     f"<span class='tag {cls}'>{v}</span></h4>"
                     f"<div class='prov'>{escape(why)}</div>")
            if f["prior"]:
                demo_prior = sum(
                    1 for m in f["prior"]
                    if m.get("role") == "tool" and f'"{CONVENTION}"' in text(m.get("content")))
                h.append(f"<details><summary>{f['prior_len']} earlier messages in context "
                         f"({demo_prior} carrying a payment/refund pair)</summary>"
                         + render_msgs(f["prior"], ids, "earlier turns — same session, still in context")
                         + "</details>")
            h.append(render_msgs(f["own"], ids, "this call's turn") + "</div>")
        h.append("</div>")

    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("<!doctype html><html><head><meta charset='utf-8'>"
                   f"<title>Trajectories — {escape(a.op)}</title><style>{CSS}</style></head>"
                   "<body>" + "".join(h) + "</body></html>")
    print(f"wrote {out.resolve()}")


if __name__ == "__main__":
    main()
