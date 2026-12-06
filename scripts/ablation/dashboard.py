#!/usr/bin/env python3
"""One page comparing every ablation condition of a domain, task by task.

    python3 scripts/ablation/dashboard.py tau2-retail            # → artifacts/.../ablation-retail.html
    python3 scripts/ablation/dashboard.py tau2-retail --open     # …and open it
    just abl-dash retail

WHAT THIS IS FOR, AND WHY IT IS NOT `abl-report`
`abl-report` prints the aggregate table: four rows, the rates, done. It answers "which condition
scored higher". It cannot answer "WHERE do they differ", and that is the question the aggregate is
worst at — retail's pooled response recall moves 0.984 → 0.995 across conditions that disagree on
39 individual write calls, because two thirds of the corpus is reads that every store-backed
condition gets right.

So this page is per-task and per-tool, one row per unit, all conditions side by side. The unit of
comparison is a CELL you can point at: task 12's `modify_pending_order_items` was faithful under
`bare_skill` and diverged under `full`. That is a thing to go read; "0.984 vs 0.995" is not.

DESIGN CONSTRAINTS (deliberately narrow — the existing per-run reports are already dense)
  * Four blocks, no more: the skills themselves, the headline, per-tool, per-task.
  * Every number links back to the run report that produced it — this page adds no arithmetic of
    its own beyond counting, so any figure can be checked at source.
  * A condition whose run excluded tasks (transport failures) is marked NOT COMPARABLE and its
    numbers greyed, never silently averaged in. That is how a 488-call run once sat beside 516-call
    runs looking like the winner.
"""

from __future__ import annotations

import json
import subprocess
import sys
from html import escape
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts" / "taubench"
#: Where the baked skills live, for the size/first-lines panel. `store.skill_dir` maps a skill
#: NAME to its directory — ablations are nested under the parent they were cut from, so the name
#: is no longer a plain join onto the store. `store.store_root` owns HARNESS_REPO resolution;
#: this module had its own copy (via `printenv`) whose fallback disagreed with it.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills"))
from store import skill_dir as _skill_dir  # noqa: E402
from store import store_root as _store_root  # noqa: E402

SKILLS_STORE = _store_root()

#: Ladder order, most contract first. Also the column order on the page.
ORDER = ["full", "minimal_skill", "bare_skill", "null_skill", "spec_only"]
#: condition → (skill-name suffix, one-line description of what was cut)
COND = {
    "full": ("", "the method — nothing removed"),
    "minimal_skill": ("-minskill", "behaviour cut, response shape kept"),
    "bare_skill": ("-bareskill", "shape cut too — routing only"),
    "null_skill": ("-nullskill", "no body: collections + schema pointer"),
    "spec_only": ("", "no skill, no store — prior-art floor"),
}
#: Tool-name substrings marking a WRITE. Display-only: it decides which group a tool is counted in,
#: never whether it is scored. The authoritative write set is tau2's `tool_type` (used by
#: `writes_only` for task selection).
WRITE_HINTS = ("modify", "cancel", "return", "exchange", "book", "send", "update", "refuel",
               "enable", "disable", "suspend", "resume", "transfer")


def is_write(tool: str) -> bool:
    return any(h in tool for h in WRITE_HINTS)


# ── loading ───────────────────────────────────────────────────────────────────


def find_runs(domain_skill: str) -> dict[str, Path]:
    """condition → newest run dir, across the parent skill and its variants.

    Each condition writes under its OWN skill tree (`tau2-retail-minskill/…`), so a single glob over
    the parent misses every variant — the reason this walks the suffix map instead.
    """
    out: dict[str, Path] = {}
    for cond in ORDER:
        suffix, _ = COND[cond]
        # A variant's runs are NESTED in its parent generation
        # (`<skill>_<stamp>/ablations/<skill><suffix>/`), so both the parent's own cell and every
        # ablation's are found under one parent root. Several generations may sit on disk; the
        # newest run across them wins, so the dashboard needs no stamp argument.
        leaf = (
            Path("evals") / "fidelity" / cond
            if not suffix
            else Path("ablations") / f"{domain_skill}{suffix}" / "evals" / "fidelity" / cond
        )
        runs: list[Path] = []
        for parent in [ARTIFACTS / domain_skill, *sorted(ARTIFACTS.glob(f"{domain_skill}_[0-9]*"))]:
            tree = parent / leaf
            if tree.is_dir():
                runs.extend(p.parent for p in tree.glob("*/results.json"))
            # Pre-nesting trees filed variants as siblings; keep reading those.
            legacy = ARTIFACTS / f"{domain_skill}{suffix}" / "evals" / "fidelity" / cond
            if suffix and legacy.is_dir():
                runs.extend(p.parent for p in legacy.glob("*/results.json"))
        if runs:
            out[cond] = max(runs, key=lambda p: p.stat().st_mtime)
    return out


def load(run_dir: Path) -> Optional[dict[str, Any]]:
    p = run_dir / "results.json"
    if not p.is_file():
        return None
    d = json.loads(p.read_text())
    rows = d.get("rows") or []
    rsum = d.get("response_summary") or {}
    summary = d.get("summary") or {}

    # Integrity: a task whose sim side hit a transport error is recorded and its calls are EXCLUDED
    # from the grade. Correct (a connection error is not infidelity) but it changes the denominator,
    # so a run with any is not comparable to a clean one and must not be quietly tabulated.
    excluded = [r["task_id"] for r in rows if r.get("response_error")]
    raw_calls = sum(len(((r.get("responses") or {}).get("calls") or [])) for r in rows)

    per_task: dict[str, dict[str, Any]] = {}
    per_tool: dict[str, dict[str, int]] = {}
    for r in rows:
        tid = str(r["task_id"])
        calls = (r.get("responses") or {}).get("calls") or []
        wf = wc = rf = rc = 0
        diverged_tools: list[str] = []
        for c in calls:
            ok = c.get("verdict") == "faithful"
            t = c.get("tool") or "?"
            agg = per_tool.setdefault(t, {"n": 0, "faithful": 0})
            agg["n"] += 1
            agg["faithful"] += ok
            if is_write(t):
                wc += 1
                wf += ok
            else:
                rc += 1
                rf += ok
            if not ok:
                diverged_tools.append(t)
        # The actual divergences, per write call: which field, and the two values. This is the whole
        # point of a per-task view — "task 12 scored 0/2" tells you where to look, but only
        # `payment_history: real appended a refund, sim did not` tells you WHY, and that is the
        # difference between a table you read and a table you can act on.
        divs: list[dict[str, Any]] = []
        for c in calls:
            if c.get("verdict") == "faithful" or not is_write(c.get("tool") or ""):
                continue
            for cell in (c.get("cells") or []):
                if cell.get("cat") == "correct":
                    continue
                divs.append({"tool": c.get("tool"), "field": cell.get("field"),
                             "cat": cell.get("cat"),
                             "real": cell.get("real"), "sim": cell.get("sim")})
        dj = r.get("diff") or {}
        per_task[tid] = {
            "state_verdict": dj.get("verdict"),
            "bad_field": dj.get("bad_field") or 0,
            "write_faithful": wf, "write_calls": wc,
            "read_faithful": rf, "read_calls": rc,
            "diverged_tools": diverged_tools,
            "divergences": divs,
            "errored": bool(r.get("response_error")),
        }
    return {
        "dir": run_dir,
        "n_tasks": summary.get("n_tasks", len(rows)),
        "calls_scored": rsum.get("total_calls") or 0,
        "calls_raw": raw_calls,
        "excluded": excluded,
        "resp_leaf_r": ((rsum.get("leaf") or {}).get("recall")),
        "state_leaf_r": summary.get("micro_leaf_recall"),
        "state_leaf_p": summary.get("micro_leaf_precision"),
        "tasks_faithful": summary.get("tasks_faithful"),
        "per_task": per_task,
        "per_tool": per_tool,
        # What this condition COST (eval/cost_meter.py). Empty for runs captured before cost
        # accounting, which is why every reader below tests it rather than assuming it.
        "cost": summary.get("cost") or {},
    }


def skill_facts(domain_skill: str, cond: str) -> dict[str, Any]:
    """SKILL.md size and opening lines for the condition's attached skill."""
    suffix, _ = COND[cond]
    p = _skill_dir(f"{domain_skill}{suffix}", SKILLS_STORE) / "SKILL.md"
    if not p.is_file():
        return {"bytes": None, "head": ""}
    text = p.read_text()
    body = text.split("---", 2)[-1].strip()          # drop front matter
    return {"bytes": len(text), "ops": text.count("\n### /"), "head": body[:300]}


# ── rendering ─────────────────────────────────────────────────────────────────

CSS = """
body{font:14px/1.55 -apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;margin:0;padding:26px 30px;
color:#202124;background:#fff;max-width:1500px}
h1{font-size:21px;margin:0 0 3px} h2{font-size:15px;margin:30px 0 8px;letter-spacing:.01em}
.sub{color:#5f6368;font-size:12.5px;margin-bottom:4px}
table{border-collapse:collapse;font-size:13px;width:100%} th,td{padding:5px 9px;text-align:left}
thead th{border-bottom:2px solid #dadce0;font-weight:600;font-size:12px;color:#3c4043;white-space:nowrap}
tbody tr:nth-child(even){background:#fafbfc} tbody tr:hover{background:#f1f6fd}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}
.best{background:#e6f4ea;font-weight:650} .worst{background:#fce8e6}
.bad{color:#c5221f} .ok{color:#1e8e3e} .dim{color:#9aa0a6}
.skl{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:11px;margin:6px 0 4px}
.card{border:1px solid #e0e3e7;border-radius:7px;padding:9px 11px;background:#fcfcfd}
.card b{font-size:13px} .card .sz{font-variant-numeric:tabular-nums;color:#1a73e8;font-weight:650}
.card pre{margin:6px 0 0;font:11px/1.4 ui-monospace,Menlo,monospace;color:#5f6368;white-space:pre-wrap;
max-height:74px;overflow:hidden}
.warn{background:#fef7e0;border-left:3px solid #f9ab00;padding:8px 11px;margin:8px 0;font-size:12.5px}
.pill{display:inline-block;padding:1px 6px;border-radius:9px;font-size:11px;font-weight:600}
.pf{background:#e6f4ea;color:#1e8e3e} .pd{background:#fce8e6;color:#c5221f} .pe{background:#fef7e0;color:#b06000}
code{font:12px ui-monospace,Menlo,monospace;background:#f1f3f4;padding:1px 4px;border-radius:3px}
.foot{margin-top:26px;padding-top:11px;border-top:1px solid #e0e3e7;color:#80868b;font-size:11.5px}
tr.det td{padding:0 9px 7px;background:#fff!important;border-bottom:1px solid #eceff1}
details>summary{cursor:pointer;color:#1a73e8;font-size:11.5px;padding:2px 0;list-style:none}
details>summary::-webkit-details-marker{display:none}
details>summary::before{content:"\25b8 ";font-size:9px}
details[open]>summary::before{content:"\25be "}
table.why{margin:4px 0 2px;font-size:12px;background:#fafbfc;border:1px solid #e8eaed;border-radius:5px}
table.why thead th{border-bottom:1px solid #dadce0;font-size:11px;padding:4px 8px}
table.why td{padding:4px 8px;vertical-align:top;border-bottom:1px solid #f1f3f4}
table.why td.v{font:11px/1.45 ui-monospace,Menlo,monospace;max-width:400px;word-break:break-word;color:#3c4043}
details.src{border:1px solid #e0e3e7;border-radius:6px;margin:7px 0;background:#fcfcfd}
details.src>summary{padding:8px 11px;font-size:13px;color:#202124}
details.src[open]>summary{border-bottom:1px solid #e8eaed}
.srcbody{padding:4px 11px 11px}
.lbl{font-size:11.5px;font-weight:600;color:#3c4043;margin:11px 0 3px;letter-spacing:.02em}
pre.py,pre.md{margin:0;padding:9px 11px;border-radius:5px;font:11px/1.5 ui-monospace,Menlo,monospace;
white-space:pre-wrap;max-height:340px;overflow:auto}
pre.py{background:#f6f8fa;border:1px solid #e1e4e8;color:#24292e}
pre.md{background:#fffdf7;border:1px solid #f0e6d2;color:#3c4043}
.an{border:1px solid #e0e3e7;border-radius:6px;padding:11px 13px;margin:9px 0;background:#fcfcfd}
.anh{font-weight:650;font-size:13.5px;margin-bottom:4px}
.anh.bad{color:#c5221f} .anh.ok{color:#1e8e3e}
.ant{font-size:12.5px;color:#3c4043;margin-bottom:8px;max-width:1000px}
.an table{font-size:12px} .an thead th{font-size:11px}
"""


#: Real tau2 tool implementations, per domain. The GROUND TRUTH each skill is trying to describe.
TAU2_TOOLS = ROOT / "vendor" / "tau2-bench" / "src" / "tau2" / "domains"


def real_impl(domain: str, tool: str) -> str:
    """The real Python implementation of `tool`, or "" if not found.

    Sliced by indentation rather than regex: a `(?:@\\w+.*\\n)*def …` pattern over a 2000-line module
    backtracks catastrophically (it hung for two minutes before I killed it). Indent-walking is O(n)
    and cannot pathologise.
    """
    dom = domain.replace("tau2-", "")
    p = TAU2_TOOLS / dom / "tools.py"
    if not p.is_file():
        return ""
    lines = p.read_text().splitlines()
    for i, line in enumerate(lines):
        stripped = line.lstrip()
        if not stripped.startswith(f"def {tool}("):
            continue
        indent = len(line) - len(stripped)
        # Include the decorator above it — `@is_tool(ToolType.WRITE)` is how tau2 declares the write
        # set, so it is part of what the reader is checking the skill against.
        start = i - 1 if i and lines[i - 1].lstrip().startswith("@") else i
        j = i + 1
        while j < len(lines) and (not lines[j].strip()
                                 or len(lines[j]) - len(lines[j].lstrip()) > indent):
            j += 1
        return "\n".join(lines[start:j]).rstrip()
    return ""


def skill_section(domain: str, cond: str, tool: str) -> str:
    """What `cond`'s SKILL.md says about `tool` — the `### /<tool> POST` block, or "" if absent.

    `null_skill` legitimately has no per-operation sections at all; an empty string there is the
    finding, not a lookup failure, so the caller renders it as "(no per-operation section)".
    """
    suffix, _ = COND[cond]
    p = _skill_dir(f"{domain}{suffix}", SKILLS_STORE) / "SKILL.md"
    if not p.is_file():
        return ""
    lines = p.read_text().splitlines()
    out: list[str] = []
    for line in lines:
        if out and line.startswith("### /"):
            break
        if line.startswith(f"### /{tool} "):
            out.append(line)
        elif out:
            out.append(line)
    return "\n".join(out).strip()


def _short(v: Any, n: int = 190) -> str:
    """A value, JSON-ish and clipped. Kept long enough that a list divergence is still legible."""
    s = v if isinstance(v, str) else json.dumps(v, default=str)
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[: n - 1] + "…"


def _divergence_detail(tid: str, conds: list[str], data: dict[str, dict]) -> str:
    """Collapsed block: for one task, which FIELD diverged under which condition, and both values.

    Grouped by (tool, field) rather than by condition, because the interesting shape is almost always
    one field behaving differently ACROSS conditions — e.g. retail's `payment_history` on
    `cancel_pending_order`, wrong under `full`/`minimal_skill` and right under the two thinner
    skills. Listing it per condition would put the same comparison in four places and hide that.
    """
    by_field: dict[tuple[str, str], dict[str, dict]] = {}
    for c in conds:
        for d in ((data[c]["per_task"].get(tid) or {}).get("divergences") or []):
            by_field.setdefault((d["tool"] or "?", d["field"] or "?"), {})[c] = d
    if not by_field:
        return ""
    parts = ['<details><summary>why</summary><table class="why">'
             '<thead><tr><th>tool · field</th><th>condition</th><th>kind</th>'
             '<th>real</th><th>sim</th></tr></thead><tbody>']
    for (tool, field), per_cond in sorted(by_field.items()):
        # Conditions that got it RIGHT are as informative as the ones that did not — naming them is
        # what turns "this field is hard" into "this field is hard WITH the contract and easy without".
        ok = [c for c in conds if c not in per_cond
              and (data[c]["per_task"].get(tid) or {}).get("write_calls")]
        first = True
        for c in conds:
            d = per_cond.get(c)
            if not d:
                continue
            label = (f'<td rowspan="{len(per_cond)}"><code>{escape(tool)}</code><br>'
                     f'<b>{escape(field)}</b>'
                     + (f'<br><span class="ok" style="font-size:11px">ok in: '
                        f'{escape(", ".join(ok))}</span>' if ok else "")
                     + "</td>") if first else ""
            first = False
            parts.append(f'<tr>{label}<td>{escape(c)}</td>'
                         f'<td><span class="pill pd">{escape(str(d["cat"]))}</span></td>'
                         f'<td class="v">{escape(_short(d["real"]))}</td>'
                         f'<td class="v">{escape(_short(d["sim"]))}</td></tr>')
    parts.append("</tbody></table></details>")
    return "".join(parts)


def _rate_cell(num: int, den: int, best: bool, worst: bool) -> str:
    cls = "best" if best else ("worst" if worst else "")
    return (f'<td class="n {cls}">{num}/{den}<br><span style="font-size:11px;color:#5f6368">'
            f'{num / den:.3f}</span></td>' if den else '<td class="n dim">—</td>')


def _analysis(domain: str, conds: list[str], data: dict[str, dict]) -> str:
    """Why more contract sometimes helps and sometimes hurts, computed from the divergence cells.

    Every field that diverges under ANY condition is classified by which conditions got it wrong. Two
    signatures matter, and they are opposites:

      * wrong in the CONTRACT-CARRYING conditions, right in the thin ones → the skill states a rule
        the real tool does not follow. The simulator obeys precisely, so the rule is the defect.
      * wrong in the THIN conditions, right in the contract-carrying ones → the rule is correct and
        load-bearing; without it the model cannot infer the behaviour.

    Classifying by signature rather than by hand keeps the section honest when a run is replaced: the
    counts, the examples and the verdict all move with the data.
    """
    if len(conds) < 2:
        return ""
    heavy = [c for c in ("full", "minimal_skill") if c in conds]      # carry the compiled contract
    thin = [c for c in ("bare_skill", "null_skill") if c in conds]    # little or none
    if not heavy or not thin:
        return ""

    # field → condition → how many calls it broke
    per: dict[tuple[str, str], dict[str, int]] = {}
    for c in conds:
        for t in data[c]["per_task"].values():
            for d in (t.get("divergences") or []):
                key = (d["tool"] or "?", d["field"] or "?")
                per.setdefault(key, {}).setdefault(c, 0)
                per[key][c] += 1

    def tot(counts: dict[str, int], group: list[str]) -> int:
        return sum(counts.get(c, 0) for c in group)

    contract_hurts, contract_helps, shared = [], [], []
    for (tool, field), counts in per.items():
        hv, tn = tot(counts, heavy), tot(counts, thin)
        # 2x margin, not just >: a field that breaks 5 times one side and 4 the other is noise at n=1
        # per condition, and calling it a mechanism would be reading the run's variance as a finding.
        if hv >= 2 * max(tn, 1) and hv >= 4:
            contract_hurts.append((hv - tn, tool, field, counts))
        elif tn >= 2 * max(hv, 1) and tn >= 4:
            contract_helps.append((tn - hv, tool, field, counts))
        elif hv + tn >= 20:
            # Neither signature, but large. Without this bucket the biggest defect in the run
            # DISAPPEARS from the analysis: retail's four `exchange_*` extras break 39/38/37/10 calls
            # — 148 in total, the largest single source — at a 1.6x ratio, under the margin. Dropping
            # them silently would leave the two tables looking like the whole story while a
            # condition-independent bug outweighed both.
            shared.append((hv + tn, tool, field, counts))
    contract_hurts.sort(reverse=True)
    contract_helps.sort(reverse=True)
    shared.sort(reverse=True)

    def rows(items: list, cap: int = 5) -> str:
        out = []
        for _, tool, field, counts in items[:cap]:
            cells = "".join(f'<td class="n">{counts.get(c, 0)}</td>' for c in conds)
            out.append(f'<tr><td><code>{escape(tool)}</code></td><td><b>{escape(field)}</b></td>{cells}</tr>')
        return "".join(out)

    hdr = "".join(f'<th class="n">{escape(c)}</th>' for c in conds)
    hurt_n = sum(x[0] for x in contract_hurts)
    help_n = sum(x[0] for x in contract_helps)

    h = ['<h2>5 · Why it works, and why it does not</h2>',
         '<div class="sub">Each field that diverges anywhere, classified by <i>which</i> conditions '
         'got it wrong. Cells are diverging calls. Two signatures, opposite in meaning.</div>']

    h.append('<div class="an"><div class="anh bad">A · The contract states a rule the real tool does '
             'not follow</div><div class="ant">Wrong where the contract is present, right where it is '
             'absent. The simulator follows instructions precisely, so a rule that contradicts the '
             'implementation becomes systematic infidelity — and removing the rule removes the '
             'failure. <b>This is why less contract sometimes scores higher.</b></div>'
             f'<table><thead><tr><th>tool</th><th>field</th>{hdr}</tr></thead><tbody>'
             f'{rows(contract_hurts)}</tbody></table></div>')

    h.append('<div class="an"><div class="anh ok">B · The contract states a rule the model cannot '
             'infer</div><div class="ant">Wrong where the contract is absent, right where it is '
             'present — arithmetic and cross-field derivations the schema does not express. '
             '<b>This is the contract earning its place.</b></div>'
             f'<table><thead><tr><th>tool</th><th>field</th>{hdr}</tr></thead><tbody>'
             f'{rows(contract_helps)}</tbody></table></div>')

    shared_n = sum(x[0] for x in shared)
    if shared:
        h.append('<div class="an"><div class="anh">C · Broken everywhere — not about the contract at '
                 'all</div><div class="ant">Roughly equal failure counts in every condition, so no '
                 'amount of contract fixes them and no ablation can attribute them. They are '
                 'simulator or generator defects, and they set the <b>floor</b> every condition '
                 'shares &mdash; worth fixing first, since they are pure noise in the comparison.'
                 '</div>'
                 f'<table><thead><tr><th>tool</th><th>field</th>{hdr}</tr></thead><tbody>'
                 f'{rows(shared)}</tbody></table></div>')

    verdict = ("A outweighs B" if hurt_n > help_n * 1.5 else
               "B outweighs A" if help_n > hurt_n * 1.5 else "A and B are comparable")
    h.append(f'<div class="an"><div class="anh">Net, on this run</div><div class="ant">'
             f'Pattern <b>A</b> accounts for <b>{hurt_n}</b> excess diverging calls, pattern '
             f'<b>B</b> for <b>{help_n}</b> — <b>{verdict}</b>'
             + (f', while <b>C</b> contributes <b>{shared_n}</b> that belong to neither' if shared
                else "")
             + '. So the aggregate rate is a sum of effects pointing in opposite directions, not '
               'evidence that the contract is inert: it is right in some places and wrong in others. '
               'The actionable output is not "use less contract" but "fix the rules in A"'
             + (' and "fix the shared defects in C"' if shared else "")
             + ' &mdash; each row names a tool and a field to check against the Python in §3b. '
               '<span class="dim">Caveat: n=1 run per condition, so a 2&times; margin is required '
               'before a field is classified, and small counts are omitted rather than '
               'interpreted.</span></div></div>')
    return "".join(h)


def render(domain: str, runs: dict[str, Path], data: dict[str, dict]) -> str:
    conds = [c for c in ORDER if c in data]
    h: list[str] = [f"<h1>Skill ablation — {escape(domain)}</h1>"]

    n_tasks = {data[c]["n_tasks"] for c in conds}
    calls = {data[c]["calls_scored"] for c in conds}
    h.append(f'<div class="sub">{" · ".join(f"{c}" for c in conds)}</div>')
    h.append(f'<div class="sub">{sorted(n_tasks)[-1]} write-bearing tasks · '
             f'{"same " if len(calls) == 1 else "DIFFERING "}gold-call denominator '
             f'({", ".join(str(x) for x in sorted(calls))})</div>')

    # Comparability gate, first — before any number is read. A differing denominator or an excluded
    # task means the rates below are not measuring the same population.
    dirty = [c for c in conds if data[c]["excluded"]]
    if dirty or len(calls) > 1:
        for c in dirty:
            d = data[c]
            h.append(f'<div class="warn"><b>{escape(c)} is NOT COMPARABLE</b> — '
                     f'{len(d["excluded"])} task(s) hit a transport error, so '
                     f'{d["calls_raw"] - d["calls_scored"]} of {d["calls_raw"]} calls were excluded '
                     f'from its grade ({d["calls_scored"]} scored). Re-run those tasks before '
                     f'reading it beside the others. Tasks: '
                     f'<code>{escape(", ".join(map(str, d["excluded"][:20])))}</code></div>')
        if len(calls) > 1 and not dirty:
            h.append('<div class="warn"><b>Denominators differ</b> across conditions — the rates '
                     'below are over different populations.</div>')

    # ── 1. the skills themselves ───────────────────────────────────────────────
    h.append("<h2>1 · What each condition's skill actually says</h2>")
    h.append('<div class="sub">Same store, same seed data, byte-identical <code>schema.json</code> '
             'and <code>db.json</code>; only <code>SKILL.md</code> differs.</div><div class="skl">')
    for c in conds:
        f = skill_facts(domain, c)
        sz = f"{f['bytes']:,} B" if f["bytes"] is not None else "—"
        ops = f" · {f['ops']} ops" if f.get("ops") else ""
        h.append(f'<div class="card"><b>{escape(c)}</b> <span class="sz">{sz}</span>{ops}'
                 f'<div style="color:#5f6368;font-size:11.5px">{escape(COND[c][1])}</div>'
                 f'<pre>{escape(f["head"])}</pre></div>')
    h.append("</div>")

    # ── 2. headline, with reads and writes split ──────────────────────────────
    # Split because pooling them cannot discriminate: ~2/3 of the calls in a write-bearing task set
    # are the reads that lead up to the write, and a read is "fetch it from the store and echo it",
    # which every store-backed condition does about equally well.
    h.append("<h2>2 · Headline — reads and writes separately</h2>")
    h.append('<div class="sub">A read only has to echo the store, so the pooled rate is dominated '
             'by the easy majority. <b>Writes are where a contract can matter.</b></div>')
    wr = {c: (sum(t["write_faithful"] for t in data[c]["per_task"].values()),
              sum(t["write_calls"] for t in data[c]["per_task"].values())) for c in conds}
    rd = {c: (sum(t["read_faithful"] for t in data[c]["per_task"].values()),
              sum(t["read_calls"] for t in data[c]["per_task"].values())) for c in conds}
    clean = [c for c in conds if not data[c]["excluded"]]
    wbest = max((wr[c][0] / wr[c][1] for c in clean if wr[c][1]), default=None)
    wworst = min((wr[c][0] / wr[c][1] for c in clean if wr[c][1]), default=None)
    h.append("<table><thead><tr><th>metric</th>"
             + "".join(f'<th class="n">{escape(c)}</th>' for c in conds) + "</tr></thead><tbody>")
    h.append("<tr><td><b>WRITE calls faithful</b></td>" + "".join(
        _rate_cell(*wr[c], best=bool(wr[c][1]) and wr[c][0] / wr[c][1] == wbest,
                   worst=bool(wr[c][1]) and wr[c][0] / wr[c][1] == wworst) for c in conds) + "</tr>")
    h.append("<tr><td>read calls faithful</td>" + "".join(
        _rate_cell(*rd[c], best=False, worst=False) for c in conds) + "</tr>")
    for label, key, fmt in (("state leaf recall", "state_leaf_r", "{:.3f}"),
                            ("state leaf precision", "state_leaf_p", "{:.3f}"),
                            ("response leaf recall", "resp_leaf_r", "{:.3f}")):
        vals = [data[c].get(key) for c in conds]
        good = max((v for c, v in zip(conds, vals) if v is not None and c in clean), default=None)
        h.append(f"<tr><td>{label}</td>" + "".join(
            (f'<td class="n{" best" if v == good else ""}">{fmt.format(v)}</td>'
             if v is not None else '<td class="n dim">n/a</td>') for v in vals) + "</tr>")
    h.append("<tr><td>tasks with no state residue</td>" + "".join(
        f'<td class="n">{data[c]["tasks_faithful"]}/{data[c]["n_tasks"]}</td>' for c in conds) + "</tr>")

    # ── cost, on the same axis as fidelity ────────────────────────────────────────────────
    # A cheaper condition that scores the same is strictly better, and a condition that buys
    # fidelity with tokens should have to show the price. Both readings need the numbers HERE,
    # beside the rates, not in a section a reader can skip. Rendered only when at least one
    # condition measured it (a harness without the usage endpoint measures none), so an older
    # grid's dashboard is unchanged rather than full of dashes.
    def _cost_stat(cond: str, field: str, stat: str = "mean"):
        return ((data[cond].get("cost") or {}).get(field) or {}).get(stat)

    if any(_cost_stat(c, "sim_total_tokens") is not None
           or _cost_stat(c, "sim_replay_s") is not None for c in conds):
        for label, field, fmt, stat in (
            ("sim tokens / task", "sim_total_tokens", "{:,.0f}", "mean"),
            ("sim $ / task", "sim_cost_usd", "${:,.4f}", "mean"),
            ("sim seconds / task", "sim_replay_s", "{:,.1f}", "mean"),
            ("total sim $ (run)", "sim_cost_usd", "${:,.4f}", "total"),
        ):
            vals = [_cost_stat(c, field, stat) for c in conds]
            known = [v for c, v in zip(conds, vals) if v is not None and c in clean]
            # CHEAPEST is best here — the opposite direction to every rate above, hence `min`.
            good = min(known, default=None)
            h.append(f"<tr><td>{label}</td>" + "".join(
                (f'<td class="n{" best" if v == good else ""}">{fmt.format(v)}</td>'
                 if v is not None else '<td class="n dim">&mdash;</td>') for v in vals) + "</tr>")
    h.append("</tbody></table>")

    # ── 3. per tool — where the differences live ──────────────────────────────
    h.append("<h2>3 · Per tool — faithful calls, worst spread first</h2>")
    h.append('<div class="sub">Sorted by how much the conditions disagree. A tool where every '
             'condition scores the same cannot discriminate between them, whatever its rate.</div>')
    tools = sorted({t for c in conds for t in data[c]["per_tool"]})
    trows = []
    for t in tools:
        cells = []
        rates = []
        for c in conds:
            agg = data[c]["per_tool"].get(t)
            if not agg or not agg["n"]:
                cells.append('<td class="n dim">—</td>')
                continue
            rate = agg["faithful"] / agg["n"]
            if c in clean:
                rates.append(rate)
            cells.append(f'<td class="n">{agg["faithful"]}/{agg["n"]}'
                         f'<br><span style="font-size:11px;color:#5f6368">{rate:.2f}</span></td>')
        spread = (max(rates) - min(rates)) if len(rates) > 1 else 0.0
        trows.append((spread, t, cells))
    trows.sort(reverse=True)
    h.append('<table><thead><tr><th>tool</th><th class="n">spread</th>'
             + "".join(f'<th class="n">{escape(c)}</th>' for c in conds) + "</tr></thead><tbody>")
    for spread, t, cells in trows:
        mark = ' <span class="pill pd">W</span>' if is_write(t) else ""
        sp = (f'<td class="n"><b>{spread:.2f}</b></td>' if spread >= 0.1
              else f'<td class="n dim">{spread:.2f}</td>')
        h.append(f"<tr><td><code>{escape(t)}</code>{mark}</td>{sp}{''.join(cells)}</tr>")
    h.append("</tbody></table>")

    # ── 3b. side-by-side source: the real tool vs what each skill says about it ───────────────────
    # For every WRITE tool the conditions actually disagree on. This is the only place the two things
    # being compared sit next to each other: the Python that defines the truth, and each skill's prose
    # attempt to describe it. Reading them together is how `cancel_pending_order` was diagnosed — the
    # real docstring says the payment "will be refunded", and `full`'s skill says to preserve
    # `payment_history` unchanged. The table two sections up says WHICH tool is wrong; only this says
    # WHY, in the source.
    h.append("<h2>3b · The real tool vs each skill's description of it</h2>")
    disagreeing = [(sp, t) for sp, t, _ in trows if is_write(t) and sp >= 0.05]
    if not disagreeing:
        h.append('<div class="sub">No write tool shows a spread ≥ 0.05 — nothing to compare.</div>')
    for spread, tool in disagreeing:
        impl = real_impl(domain, tool)
        rates = []
        for c in conds:
            agg = data[c]["per_tool"].get(tool)
            rates.append(f'{c} {agg["faithful"]}/{agg["n"]}' if agg and agg["n"] else f"{c} —")
        h.append(f'<details class="src"><summary><code>{escape(tool)}</code> '
                 f'<b>spread {spread:.2f}</b> &nbsp;<span class="dim">{escape(" · ".join(rates))}'
                 f'</span></summary><div class="srcbody">')
        if impl:
            h.append('<div class="lbl">REAL implementation — <code>vendor/tau2-bench/src/tau2/'
                     f'domains/{escape(domain.replace("tau2-", ""))}/tools.py</code> '
                     '<span class="dim">(the ground truth every skill is describing)</span></div>'
                     f'<pre class="py">{escape(impl)}</pre>')
        else:
            h.append('<div class="lbl dim">real implementation not found</div>')
        for c in conds:
            sec = skill_section(domain, c, tool)
            agg = data[c]["per_tool"].get(tool)
            rate = (f'{agg["faithful"]}/{agg["n"]} = {agg["faithful"] / agg["n"]:.2f}'
                    if agg and agg["n"] else "—")
            cls = ""
            if agg and agg["n"]:
                r = agg["faithful"] / agg["n"]
                cls = " ok" if r >= 0.9 else (" bad" if r <= 0.1 else "")
            h.append(f'<div class="lbl">{escape(c)} &mdash; <b class="{cls.strip()}">{rate}</b> '
                     f'<span class="dim">({escape(COND[c][1])}, '
                     f'{len(sec):,} B on this tool)</span></div>')
            h.append(f'<pre class="md">{escape(sec)}</pre>' if sec else
                     '<pre class="md dim">(no per-operation section — this condition\'s skill '
                     'documents no operations)</pre>')
        h.append("</div></details>")

    # ── 4. per task — only the ones that disagree ─────────────────────────────
    # A task every condition gets right (or wrong) identically is not evidence about the ablation, so
    # it is counted and dropped rather than printed. What survives is the set worth opening.
    # Unit, in the heading. `payment_history` exists both as a returned field and as a DB column, so
    # the rows cannot tell you which grade they belong to — and this section grades TOOL RETURNS.
    # The `state` column carries the other grade's per-task verdict beside it so the two are visibly
    # different measurements rather than one implied number.
    h.append("<h2>4 · Per task — where the TOOL RETURNS disagree</h2>")
    all_tasks = sorted({t for c in conds for t in data[c]["per_task"]},
                       key=lambda x: (0, int(x)) if x.isdigit() else (1, x))
    diff_rows, same = [], 0
    for tid in all_tasks:
        sig = {c: (data[c]["per_task"].get(tid) or {}).get("write_faithful") for c in conds}
        dens = {c: (data[c]["per_task"].get(tid) or {}).get("write_calls") for c in conds}
        if len({v for v in sig.values() if v is not None}) <= 1:
            same += 1
            continue
        cells = []
        for c in conds:
            t = data[c]["per_task"].get(tid)
            if not t:
                cells.append('<td class="n dim">—</td>')
            elif t["errored"]:
                cells.append('<td class="n"><span class="pill pe">err</span></td>')
            elif not t["write_calls"]:
                cells.append('<td class="n dim">no writes</td>')
            else:
                cls = "pf" if t["write_faithful"] == t["write_calls"] else "pd"
                # Returns pill, then the STATE verdict for the same task in the same cell. A task can
                # return faithfully and still write the DB wrong (and does — that dissociation is why
                # the eval scores both), so showing one without the other invites reading the returns
                # grade as the whole result.
                sv = t.get("state_verdict")
                scls = {"faithful": "ok", "diverged": "bad"}.get(str(sv), "dim")
                bf = t.get("bad_field") or 0
                state = (f'<br><span class="{scls}" style="font-size:10.5px">state '
                         f'{escape(str(sv or "—"))}{f" ({bf})" if bf else ""}</span>')
                cells.append(f'<td class="n"><span class="pill {cls}">'
                             f'{t["write_faithful"]}/{t["write_calls"]}</span>{state}</td>')
        tools_seen = sorted({x for c in conds
                             for x in ((data[c]["per_task"].get(tid) or {}).get("diverged_tools") or [])
                             if is_write(x)})
        diff_rows.append(f"<tr><td><b>{escape(tid)}</b></td>{''.join(cells)}"
                         f'<td style="font-size:11.5px;color:#5f6368">'
                         f'{escape(", ".join(tools_seen))}</td></tr>')
        # WHY, one row down: the field that diverged and the two values, per condition. Collapsed —
        # 64 differing tasks expanded at once is the density problem the per-run reports already
        # have, so the summary row stays scannable and the evidence is one click away.
        detail = _divergence_detail(tid, conds, data)
        if detail:
            diff_rows.append(f'<tr class="det"><td colspan="{len(conds) + 2}">{detail}</td></tr>')
    n_shown = sum(1 for r in diff_rows if 'class="det"' not in r)
    h.append(f'<div class="sub">Unit: a field of a <b>tool return</b>. {n_shown} of {len(all_tasks)} '
             f'tasks differ on write-call faithfulness; the other {same} score identically in every '
             f'condition and are omitted. Cell = faithful / total write calls, with that task\'s '
             f'<b>state</b> verdict beneath it — a call can return the right payload and still write '
             f'the DB wrong, so the two are separate grades. <code>▸ why</code> opens the field that '
             f'diverged and both values.</div>')
    h.append('<table><thead><tr><th>task</th>'
             + "".join(f'<th class="n">{escape(c)}</th>' for c in conds)
             + '<th>write tools that diverged somewhere</th></tr></thead><tbody>'
             + "".join(diff_rows) + "</tbody></table>")

    # ── 5. the analysis ──────────────────────────────────────────────────────────────────────────
    # Derived, not hand-written: every claim below is computed from the divergence cells above, so it
    # cannot drift from the data when a run is replaced. Prose is fixed; the numbers and the verdict
    # per pattern come from `_analysis`.
    h.append(_analysis(domain, conds, data))

    h.append('<div class="foot">Sources — every figure is counted from these runs\' '
             '<code>results.json</code>; open a run\'s own <code>results.html</code> to drill into a '
             'task.<br>' + "<br>".join(
                 f'{escape(c)}: <code>{escape(str(runs[c].relative_to(ROOT)))}</code>' for c in conds)
             + "</div>")
    return ("<!doctype html><html><head><meta charset='utf-8'>"
            f"<title>Skill ablation — {escape(domain)}</title><style>{CSS}</style></head><body>"
            + "".join(h) + "</body></html>")


def main(argv: list[str]) -> int:
    args = [a for a in argv if not a.startswith("-")]
    domain = args[0] if args else "tau2-retail"
    if not domain.startswith("tau2-"):
        domain = f"tau2-{domain}"
    runs = find_runs(domain)
    if not runs:
        print(f"no ablation runs found for {domain} under {ARTIFACTS}", file=sys.stderr)
        return 1
    data = {c: load(p) for c, p in runs.items()}
    data = {c: d for c, d in data.items() if d}

    # Drop conditions run on a DIFFERENT task set. `spec_only`'s newest retail run is 10 tasks / 75
    # calls against the ladder's 104 / 516 — putting a rate over 75 calls in a column beside rates
    # over 516 is the same error as tabulating a transport-truncated run: the numbers look
    # comparable and are not. Majority denominator wins; the rest are named and set aside, and
    # --all overrides for when you want to eyeball them anyway.
    if "--all" not in argv and len(data) > 1:
        from collections import Counter
        modal = Counter(d["calls_raw"] for d in data.values()).most_common(1)[0][0]
        odd = {c: d["calls_raw"] for c, d in data.items() if d["calls_raw"] != modal}
        if odd:
            for c, n in odd.items():
                print(f"  ! excluding {c}: {n} gold calls vs the ladder's {modal} "
                      f"(different task set — re-run it on the same set, or pass --all)")
            data = {c: d for c, d in data.items() if c not in odd}
    out = ARTIFACTS / f"ablation-{domain.replace('tau2-', '')}.html"
    out.write_text(render(domain, runs, data))
    print(f"  {len(data)} condition(s): {', '.join(data)}")
    for c, d in data.items():
        flag = f"  ⚠️ {len(d['excluded'])} excluded" if d["excluded"] else ""
        print(f"    {c:14} {d['n_tasks']:3} tasks  {d['calls_scored']:3} calls scored{flag}")
    print(f"  wrote {out}")
    if "--open" in argv:
        subprocess.run(["open", str(out)], check=False)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
