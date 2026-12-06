#!/usr/bin/env python3
"""Compare simulating-agent trajectories across conditions: what each one read, and what it wrote.

Reads the JSONL written by simulation-harness's `agent/trajectory.py` (HARNESS_TRACE_DIR=...),
one file per condition, and answers the questions the ablation turns on but the fidelity
scores cannot:

  DISCLOSURE  Did the agent open its SKILL.md at all? SkillsMiddleware injects only
              name+description into the system prompt; the body is fetched with `read_file`.
              A condition that never opens its skill is not testing skill CONTENT — it is
              testing discovery, which would explain non-monotonic fidelity with no appeal
              to the seed. Unanswerable before trajectories existed.

  EXPOSURE    Did a convention-bearing seed record reach the context? Retail's db.json has
              102 cancelled orders, every one carrying a payment/refund pair in
              payment_history that no SKILL.md variant states. Flagged by ORDER ID, not by
              the word "refund", so it marks what the agent SAW rather than what it echoed.

  EMISSION    Did the response actually use the convention? Cross with EXPOSURE to get the
              2x2 that can falsify the seed-copy hypothesis: emitting WITHOUT exposure means
              something other than the seed supplies it (skill, prior, or the request).

IMPORTANT — the checkpointer accumulates, so record N contains every earlier turn of its
session. Everything here slices from the LAST human message so per-call counts are not
inflated by replayed history; `--all-turns` overrides for full-session views.

    scripts/trace/trajectory_report.py /tmp/traj/full /tmp/traj/null_skill --seed eval-skills/tau2-retail/db.json
    scripts/trace/trajectory_report.py /tmp/traj/* --seed eval-skills/tau2-retail/db.json --op cancel_pending_order
"""
import argparse
import collections
import json
import pathlib
import sys

FS_TOOLS = ("read_file", "grep", "ls", "glob")  # deepagents FilesystemMiddleware tool names
# The convention under test. Kept narrow on purpose: a generic "refund" match would fire on
# the request itself, and the claim is specifically about tau2's transaction-type vocabulary.
CONVENTION = "refund"


def load(path):
    """One condition's records. Accepts the trace dir or the .jsonl itself."""
    p = pathlib.Path(path)
    if p.is_dir():
        p = p / "trajectory.jsonl"
    if not p.exists():
        return None
    return [json.loads(l) for l in p.read_text(errors="ignore").splitlines() if l.strip()]


def cancelled_ids(seed):
    """Order ids whose seed record demonstrates the payment/refund pair."""
    if not seed:
        return set()
    db = json.loads(pathlib.Path(seed).read_text())
    orders = db.get("orders") or []
    orders = orders if isinstance(orders, list) else list(orders.values())
    return {o.get("order_id") for o in orders if o.get("status") == "cancelled"} - {None}


def text(content):
    return content if isinstance(content, str) else (json.dumps(content, default=str) if content else "")


def this_turn(messages, all_turns=False):
    """Slice to the messages belonging to THIS simulated call (see module docstring)."""
    if all_turns:
        return messages
    idxs = [i for i, m in enumerate(messages) if m.get("role") == "human"]
    return messages[idxs[-1]:] if idxs else messages


def analyze(recs, ids, all_turns=False, op=None):
    rows = []
    for r in recs:
        if op and r["tool"] != op:
            continue
        msgs = this_turn(r["messages"], all_turns)
        calls = [tc for m in msgs for tc in (m.get("tool_calls") or [])]
        names = [c["name"] for c in calls]

        # EXPOSURE must be scored over the WHOLE session, not this call's turn.
        # The checkpointer keeps every prior turn in context, so a demonstrating record
        # fetched three calls ago is still visible when this call decides. Scoring exposure
        # on the own-turn slice reported `null_skill` 0% exposed / 0% emitting when it in
        # fact emits refunds on 4 of 9 cancel calls — the demonstration arrived earlier in
        # the same session. Counting (n_calls, state_calls) stays per-turn; exposure does not.
        prior = r["messages"][: len(r["messages"]) - len(msgs)]
        own_results = [text(m.get("content")) for m in msgs if m.get("role") == "tool"]
        prior_results = [text(m.get("content")) for m in prior if m.get("role") == "tool"]
        exposed = any(any(i in res for i in ids) for res in prior_results + own_results)
        # A refund-bearing record anywhere in context is the sharper predictor: the
        # convention is carried by the payment_history CONTENT, not by the order id.
        demo_in_context = any(f'"{CONVENTION}"' in res for res in prior_results + own_results)
        # Did the skill body itself mention the convention? Separates skill-supplied from
        # seed-supplied — without this, a `full` emission is unattributable.
        skill_bodies = [
            text(m.get("content")) for m in msgs
            if m.get("role") == "tool" and m.get("name") in FS_TOOLS
        ]
        in_skill = any(CONVENTION in b.lower() for b in skill_bodies)

        # EMISSION: the final AI message is the response the harness returns.
        finals = [text(m.get("content")) for m in msgs if m.get("role") == "ai" and m.get("content")]
        emitted = CONVENTION in finals[-1].lower() if finals else False

        rows.append({
            "tool": r["tool"],
            "n_calls": len(names),
            "state_calls": sum(n.startswith("state_") for n in names),
            "skill_read": any(n in FS_TOOLS for n in names),
            "exposed": exposed,
            "demo": demo_in_context,
            "in_skill": in_skill,
            "emitted": emitted,
            "out_tokens": sum((m.get("usage") or {}).get("output_tokens", 0) for m in msgs),
        })
    return rows


def pct(n, d):
    return f"{100*n/d:4.0f}%" if d else "   -"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", help="one trace dir (or .jsonl) per condition")
    ap.add_argument("--seed", help="db.json, to flag convention-bearing records")
    ap.add_argument("--op", help="restrict to one operation, e.g. cancel_pending_order")
    ap.add_argument("--all-turns", action="store_true",
                    help="count replayed session history too (default: this call only)")
    a = ap.parse_args()

    ids = cancelled_ids(a.seed)
    if a.seed:
        print(f"seed: {len(ids)} cancelled orders demonstrate the payment/refund pair\n")
    else:
        print("no --seed given: EXPOSURE cannot be computed (shown as '-')\n", file=sys.stderr)

    conds = {}
    for d in a.dirs:
        recs = load(d)
        name = pathlib.Path(d).name if pathlib.Path(d).is_dir() else pathlib.Path(d).stem
        if not recs:
            print(f"  [{name}] no records yet — skipped", file=sys.stderr)
            continue
        conds[name] = analyze(recs, ids, a.all_turns, a.op)

    if not conds:
        sys.exit("no condition had any records")

    scope = f"  (op={a.op})" if a.op else ""
    print(f"=== PER-CONDITION SUMMARY{scope} — one row per simulated API call")
    print(f"{'condition':16} {'calls':>6} {'tool/call':>10} {'state/call':>11} "
          f"{'skill_read':>11} {'exposed':>8} {'emitted':>8} {'out_tok':>9}")
    for name, rows in conds.items():
        n = len(rows)
        print(f"{name:16} {n:6} "
              f"{sum(r['n_calls'] for r in rows)/n:10.1f} "
              f"{sum(r['state_calls'] for r in rows)/n:11.1f} "
              f"{pct(sum(r['skill_read'] for r in rows), n):>11} "
              f"{pct(sum(r['exposed'] for r in rows), n):>8} "
              f"{pct(sum(r['emitted'] for r in rows), n):>8} "
              f"{sum(r['out_tokens'] for r in rows)/n:9.0f}")

    # The falsifiable cell. Emitting WITHOUT exposure and WITHOUT the skill saying it means
    # neither the seed nor the contract supplied the convention.
    print("\n=== EXPOSURE x EMISSION — can the seed account for what came out?")
    print(f"{'condition':16} {'exp+emit':>9} {'exp+no':>8} {'NOexp+EMIT':>11} {'neither':>8}  {'in_skill':>9}")
    for name, rows in conds.items():
        a1 = sum(r["exposed"] and r["emitted"] for r in rows)
        a2 = sum(r["exposed"] and not r["emitted"] for r in rows)
        a3 = sum(not r["exposed"] and r["emitted"] for r in rows)
        a4 = sum(not r["exposed"] and not r["emitted"] for r in rows)
        sk = sum(r["in_skill"] for r in rows)
        print(f"{name:16} {a1:9} {a2:8} {a3:11} {a4:8}  {sk:9}")
    print("  NOexp+EMIT is the cell that falsifies seed-copy: convention with no seed record"
          "\n  in context. Check in_skill for those — the skill may have stated it.")

    # The sharper cross: a refund-BEARING record in context (session-wide) vs emission.
    # `exposed` only says a cancelled order id appeared; `demo` says the payment/refund pair
    # itself was visible. On null_skill the latter separates emitters from non-emitters
    # perfectly, which is the seed-copy mechanism observed at run scale.
    print("\n=== DEMONSTRATION x EMISSION — was the payment/refund pair visible in context?")
    print(f"{'condition':16} {'demo+emit':>10} {'demo+no':>8} {'NOdemo+EMIT':>12} {'neither':>8}  {'in_skill':>9}")
    for name, rows in conds.items():
        b1 = sum(r["demo"] and r["emitted"] for r in rows)
        b2 = sum(r["demo"] and not r["emitted"] for r in rows)
        b3 = sum(not r["demo"] and r["emitted"] for r in rows)
        b4 = sum(not r["demo"] and not r["emitted"] for r in rows)
        sk = sum(r["in_skill"] for r in rows)
        print(f"{name:16} {b1:10} {b2:8} {b3:12} {b4:8}  {sk:9}")
    print("  NOdemo+EMIT = the convention with NO demonstration in context — must come from"
          "\n  the skill (check in_skill) or the model prior. That is the contrast that"
          "\n  separates prose-supplied from seed-supplied.")

    print("\n=== BY OPERATION — where the conditions actually diverge")
    ops = sorted({r["tool"] for rows in conds.values() for r in rows})
    print(f"{'operation':30} " + " ".join(f"{n[:13]:>15}" for n in conds))
    for op in ops:
        cells = []
        for rows in conds.values():
            sub = [r for r in rows if r["tool"] == op]
            cells.append(f"{len(sub):3} n {pct(sum(r['emitted'] for r in sub), len(sub))}"
                         if sub else "              -")
        print(f"{op:30} " + " ".join(f"{c:>15}" for c in cells))
    print("  cell = calls, % emitting the convention")


if __name__ == "__main__":
    main()
