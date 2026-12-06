#!/usr/bin/env python3
"""One page per RUN: every simulated API call, and what the inner simulator did to answer it.

Reads the JSONL that simulation-harness's ``agent/trajectory.py`` writes (on by default via
``scripts/harness_grid.sh``, one dir per condition) and renders a single self-contained HTML:
a run summary, then one collapsible block per task, then one row per API call showing the
simulator's tool calls in order — ``read_file``/``grep`` against SKILL.md, every ``state_*``
query with its arguments and its untruncated result, and the JSON finally returned.

    scripts/trace/page.py /tmp/harness-traj/full
    scripts/trace/page.py /tmp/harness-traj/*            # every condition in one page
    scripts/trace/page.py /tmp/harness-traj/full -o run.html --run 2026-09-03-114926

How this differs from its neighbours, so the three do not blur:

  trace_page.py       (this)  ONE RUN, EVERY CALL — the navigable "what happened" view.
                              Answers: which calls were slow, which read the skill, what did
                              the store return, where did a wrong field come from.
  trajectory_html.py          TWO CONDITIONS, ONE OPERATION — side-by-side provenance with
                              DEMO/SKILL/EMIT markers. Answers: did this convention come from
                              the seed or the prose?
  trajectory_report.py        The same provenance as terminal tables, for a quick look.

Deliberately not a server and not a dependency: one file of stdlib, output is a single HTML
that can sit in the run's results folder, open offline, and be attached to a paper or issue.
"""
import argparse
import json
import pathlib
import sys
from collections import Counter
from html import escape

CSS = """
body{font:14px/1.55 -apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;margin:0;
padding:26px 30px;color:#202124;background:#fff;max-width:1500px}
h1{font-size:21px;margin:0 0 3px} h2{font-size:15px;margin:26px 0 8px}
.sub{color:#5f6368;font-size:12.5px;margin-bottom:4px}
table{border-collapse:collapse;font-size:13px;width:100%} th,td{padding:5px 9px;text-align:left}
thead th{border-bottom:2px solid #dadce0;font-weight:600;font-size:12px;color:#3c4043;
white-space:nowrap}
tbody tr:nth-child(even){background:#fafbfc}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}
.note{background:#e8f0fe;border-left:3px solid #1a73e8;padding:8px 11px;margin:10px 0;
font-size:12.5px}
.warn{background:#fef7e0;border-left:3px solid #f9ab00;padding:8px 11px;margin:10px 0;
font-size:12.5px}
.task{border:1px solid #e0e3e7;border-radius:7px;margin:10px 0;background:#fcfcfd}
.task>summary{cursor:pointer;padding:9px 12px;font-size:13.5px;font-weight:600;outline:none}
.task>summary:hover{background:#f5f6f8}
.task .body{padding:2px 12px 12px}
.call{border-left:3px solid #dadce0;padding:2px 0 2px 10px;margin:10px 0}
.call.slow{border-left-color:#f9ab00}
.call>.hdr{font-size:13px;font-weight:600}
.meta{color:#5f6368;font-size:11.5px;font-variant-numeric:tabular-nums}
.step{margin:5px 0 5px 4px}
.tc{font:11.5px/1.45 ui-monospace,Menlo,monospace;color:#1967d2;word-break:break-all}
.tc .nm{font-weight:700}
pre{margin:3px 0 0;font:11px/1.45 ui-monospace,Menlo,monospace;color:#3c4043;
white-space:pre-wrap;word-break:break-word;background:#fff;border:1px solid #eceff1;
border-radius:4px;padding:5px 7px;max-height:340px;overflow:auto}
details>summary{cursor:pointer;font-size:11px;color:#5f6368;outline:none}
.tag{display:inline-block;padding:1px 6px;border-radius:9px;font-size:10px;font-weight:700;
margin-left:5px}
.t-skill{background:#d2e3fc;color:#174ea6} .t-write{background:#fce8e6;color:#a50e0e}
.t-read{background:#e6f4ea;color:#137333} .t-err{background:#fce8e6;color:#a50e0e}
.final{font:11px/1.45 ui-monospace,Menlo,monospace;color:#137333}
"""

# Filesystem tools = the agent reading its own skill. Kept separate from state_* because
# "did it open SKILL.md" and "what did it ask the world" are different questions.
FS_TOOLS = ("read_file", "grep", "ls", "glob")
WRITE_TOOLS = ("state_update", "state_create", "state_delete")
SLOW_MS = 20_000  # highlight threshold only — not a failure


def load(path: pathlib.Path) -> list[dict]:
    """One condition's records. Accepts the trace dir or the .jsonl itself."""
    p = path / "trajectory.jsonl" if path.is_dir() else path
    if not p.exists():
        return []
    out = []
    for line in p.read_text(errors="ignore").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                # A run killed mid-write leaves a partial last line; the rest is still good.
                print(f"  warn: skipped an unparseable line in {p}", file=sys.stderr)
    return out


def text(c) -> str:
    return c if isinstance(c, str) else (json.dumps(c, default=str) if c else "")


def this_turn(messages: list) -> list:
    """Only the messages belonging to THIS call.

    The agent thread accumulates context across calls, so a record's `messages` replays the
    whole session. Everything from the last human message on is what this call did; earlier
    turns are prior calls, already shown in their own rows.
    """
    idxs = [i for i, m in enumerate(messages) if m.get("role") == "human"]
    return messages[idxs[-1]:] if idxs else messages


def steps(rec: dict) -> list[dict]:
    """The (tool_call, result) pairs this call made, in order."""
    msgs = this_turn(rec.get("messages") or [])

    # Keyed by NAME, not tool_call_id: the dump's `tool_calls` entries carry only
    # {name, args} (see trajectory.py::_serialize), so the id on the ToolMessage has nothing
    # to join against. Within one name, results arrive in call order, so the Nth call of a
    # name takes the Nth result — which is what disambiguates the three state_get calls in a
    # single turn.
    results: dict[str, list[dict]] = {}
    for m in msgs:
        if m.get("role") == "tool":
            results.setdefault(m.get("name") or "", []).append(m)

    out, seen = [], Counter()
    for m in msgs:
        for tc in m.get("tool_calls") or []:
            name = tc.get("name") or ""
            bucket = results.get(name) or []
            idx = seen[name]
            seen[name] += 1
            res = bucket[idx] if idx < len(bucket) else None
            out.append({"name": name, "args": tc.get("args"), "result": res})
    return out


def final_response(rec: dict) -> str:
    msgs = this_turn(rec.get("messages") or [])
    for m in reversed(msgs):
        if m.get("role") == "ai" and not m.get("tool_calls"):
            return text(m.get("content"))
    return ""


def tokens(rec: dict) -> int:
    return sum(
        (m.get("usage") or {}).get("total_tokens", 0) or 0
        for m in this_turn(rec.get("messages") or [])
    )


def tag_for(name: str) -> str:
    if name in FS_TOOLS:
        return '<span class="tag t-skill">skill</span>'
    if name in WRITE_TOOLS:
        return '<span class="tag t-write">write</span>'
    if (name or "").startswith("state_"):
        return '<span class="tag t-read">read</span>'
    return ""


def render_call(rec: dict) -> str:
    st = steps(rec)
    ms = rec.get("duration_ms")
    cls = "call slow" if isinstance(ms, int) and ms >= SLOW_MS else "call"
    tk = tokens(rec)
    bits = [
        f'<div class="{cls}">',
        f'<div class="hdr">{escape(rec.get("tool", "?"))}'
        f'<span class="meta">   seq {rec.get("seq", "-")}'
        + (f" · {ms} ms" if ms is not None else "")
        + (f" · {tk:,} tok" if tk else "")
        + f' · {len(st)} tool call{"s" if len(st) != 1 else ""}</span></div>',
        f'<div class="meta">args: {escape(json.dumps(rec.get("arguments"), default=str))}</div>',
    ]
    if not st:
        bits.append(
            '<div class="meta">no tool calls — answered from the prompt alone</div>'
        )
    for i, s in enumerate(st, 1):
        res = s.get("result") or {}
        body = text(res.get("content"))
        err = "error" in body[:80].lower()
        bits.append('<div class="step">')
        bits.append(
            f'<div class="tc">{i}. <span class="nm">{escape(s["name"] or "?")}</span>'
            f"({escape(json.dumps(s.get('args'), default=str))}){tag_for(s['name'])}"
            + ('<span class="tag t-err">error</span>' if err else "")
            + "</div>"
        )
        if body:
            head = body if len(body) <= 200 else body[:200] + " …"
            bits.append(
                f"<details><summary>{escape(head)}</summary>"
                f"<pre>{escape(body)}</pre></details>"
            )
        bits.append("</div>")
    if fin := final_response(rec):
        head = fin if len(fin) <= 240 else fin[:240] + " …"
        bits.append(
            f'<details><summary class="final">→ returned: {escape(head)}</summary>'
            f"<pre>{escape(fin)}</pre></details>"
        )
    bits.append("</div>")
    return "\n".join(bits)


def summarize(recs: list[dict]) -> dict:
    tool_calls = sum(len(steps(r)) for r in recs)
    read_skill = sum(1 for r in recs if any(s["name"] in FS_TOOLS for s in steps(r)))
    wrote = sum(1 for r in recs if any(s["name"] in WRITE_TOOLS for s in steps(r)))
    durs = [r["duration_ms"] for r in recs if isinstance(r.get("duration_ms"), int)]
    return {
        "calls": len(recs),
        "tool_calls": tool_calls,
        "read_skill": read_skill,
        "wrote": wrote,
        "tokens": sum(tokens(r) for r in recs),
        "total_s": sum(durs) / 1000 if durs else None,
        "slowest": max(durs) if durs else None,
    }


def render(by_cond: dict[str, list[dict]], run_hint: str | None) -> str:
    runs = sorted({r.get("run", "") for recs in by_cond.values() for r in recs} - {""})
    title = run_hint or (runs[0] if len(runs) == 1 else "simulator traces")
    parts = [
        "<!doctype html><meta charset='utf-8'>",
        f"<title>simulator trace — {escape(title)}</title><style>{CSS}</style>",
        f"<h1>Inner simulator trace — {escape(title)}</h1>",
        '<div class="sub">One row per simulated API call: the tool calls the simulating '
        "agent made to answer it, with arguments and full results.</div>",
    ]
    if len(runs) > 1:
        parts.append(
            f'<div class="warn">These records span {len(runs)} runs '
            f"({escape(', '.join(runs))}). Pass one condition dir, or use <code>--run</code>, "
            "to keep a page to a single run.</div>"
        )
    if not runs:
        parts.append(
            '<div class="warn">No <code>run</code> field — these records predate run '
            "tagging, so they cannot be tied to a results folder.</div>"
        )

    parts.append("<h2>Summary</h2><table><thead><tr><th>condition</th>"
                 "<th class='n'>API calls</th><th class='n'>tool calls</th>"
                 "<th class='n'>read skill</th><th class='n'>wrote state</th>"
                 "<th class='n'>total s</th><th class='n'>slowest ms</th>"
                 "<th class='n'>tokens</th></tr></thead><tbody>")
    for cond, recs in by_cond.items():
        s = summarize(recs)
        secs = "" if s["total_s"] is None else f"{s['total_s']:.1f}"
        parts.append(
            f"<tr><td>{escape(cond)}</td><td class='n'>{s['calls']}</td>"
            f"<td class='n'>{s['tool_calls']}</td>"
            f"<td class='n'>{s['read_skill']}</td><td class='n'>{s['wrote']}</td>"
            f"<td class='n'>{secs}</td>"
            f"<td class='n'>{s['slowest'] or ''}</td>"
            f"<td class='n'>{s['tokens']:,}</td></tr>"
        )
    parts.append("</tbody></table>")

    for cond, recs in by_cond.items():
        parts.append(f"<h2>{escape(cond)}</h2>")
        by_task: dict[str, list[dict]] = {}
        for r in recs:
            by_task.setdefault(str(r.get("task", "(untagged)")), []).append(r)
        for task, trs in sorted(
            by_task.items(), key=lambda kv: (kv[0] == "(untagged)", kv[0])
        ):
            durs = [t["duration_ms"] for t in trs if isinstance(t.get("duration_ms"), int)]
            head = (
                f"task {escape(task)} — {len(trs)} call{'s' if len(trs) != 1 else ''}"
                + (f", {sum(durs) / 1000:.1f}s" if durs else "")
            )
            parts.append(
                f'<details class="task"><summary>{head}</summary><div class="body">'
                + "\n".join(render_call(r) for r in trs)
                + "</div></details>"
            )
    return "\n".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dirs", nargs="+", type=pathlib.Path,
                    help="trajectory dir(s) or .jsonl file(s) — one per condition")
    ap.add_argument("-o", "--out", type=pathlib.Path, help="output HTML (default: stdout dir)")
    ap.add_argument("--run", help="only records from this run id (also used as the title)")
    a = ap.parse_args()

    by_cond: dict[str, list[dict]] = {}
    for d in a.dirs:
        recs = load(d)
        if a.run:
            recs = [r for r in recs if r.get("run") == a.run]
        if recs:
            by_cond[d.name if d.is_dir() else d.stem] = recs
        else:
            print(f"  warn: no records in {d}"
                  + (f" for run {a.run}" if a.run else ""), file=sys.stderr)
    if not by_cond:
        print("no records found — is HARNESS_TRACE_DIR set on the harness?", file=sys.stderr)
        return 1

    html = render(by_cond, a.run)
    out = a.out or pathlib.Path("simulator-trace.html")
    out.write_text(html)
    total = sum(len(v) for v in by_cond.values())
    print(f"wrote {out}  ({total} calls across {len(by_cond)} condition(s))")
    return 0


if __name__ == "__main__":
    sys.exit(main())
