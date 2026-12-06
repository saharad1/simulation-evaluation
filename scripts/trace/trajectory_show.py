#!/usr/bin/env python3
"""Render the simulating agent's trajectory for one simulated API call, as a readable walk.

Reads the JSONL written by simulation-harness's `agent/trajectory.py`
(HARNESS_TRACE_DIR=...). One record per simulated API call: the request, every AI turn with
its tool_calls, every tool result, and the final JSON response.

This is the instrument for "how did it get to what it got" — read ten of these by hand
before writing any analysis code, because a mechanism nobody hypothesised will only show up
in the raw walk.

    scripts/trace/trajectory_show.py trace/trajectory.jsonl                    # index of calls
    scripts/trace/trajectory_show.py trace/trajectory.jsonl -n 3               # walk call #3
    scripts/trace/trajectory_show.py trace/trajectory.jsonl --tool cancel_pending_order
    scripts/trace/trajectory_show.py trace/trajectory.jsonl --grep refund      # calls whose
                                                                         # trajectory shows it
    # Mark records the seed demonstrates a convention on, so incidental exposure is visible:
    scripts/trace/trajectory_show.py trace/trajectory.jsonl -n 3 --seed eval-skills/tau2-retail/db.json
"""
import argparse
import json
import pathlib
import sys
import textwrap

# The convention under investigation: retail's seed has 102 cancelled orders, every one
# carrying a payment/refund pair in payment_history that no SKILL.md variant states.
# A record flagged here is a demonstration the model got for free.
MARK = "  ← SEED DEMONSTRATES CONVENTION"


def load(path):
    for line in pathlib.Path(path).read_text(errors="ignore").splitlines():
        line = line.strip()
        if line:
            yield json.loads(line)


def seed_marker(seed_path):
    """Return f(text) -> bool: does this tool result contain a convention-bearing record?

    Keyed on the cancelled order ids rather than on the word "refund", so it flags exposure
    even when the model has not (yet) echoed the vocabulary — the point is what it SAW.
    """
    if not seed_path:
        return lambda _text: False
    db = json.loads(pathlib.Path(seed_path).read_text())
    orders = db.get("orders") or []
    orders = orders if isinstance(orders, list) else list(orders.values())
    ids = {o.get("order_id") for o in orders if o.get("status") == "cancelled"}
    ids.discard(None)
    return lambda text: any(i in text for i in ids)


def as_text(content):
    """Content may be a string or a list of parts, depending on the provider."""
    if isinstance(content, str):
        return content
    return json.dumps(content, default=str) if content is not None else ""


def walk(call, mark, width, full):
    print(f"=== {call['tool']}  args={json.dumps(call['arguments'], default=str)}")
    print(f"    thread={call['thread_id']}  {call['n_messages']} messages\n")
    for i, m in enumerate(call["messages"]):
        role = m.get("role", "?")
        body = as_text(m.get("content"))
        label = role.upper()
        if m.get("name"):
            label += f" [{m['name']}]"

        # A tool RESULT is where a seeded record enters the context. Flag it there.
        flag = MARK if role == "tool" and mark(body) else ""
        print(f"--- [{i}] {label}{flag}")

        for c in m.get("tool_calls") or []:
            print(f"    CALL {c['name']}({json.dumps(c['args'], default=str)})")

        if body:
            shown = body if full else textwrap.shorten(body, width=width, placeholder=" …")
            for line in shown.splitlines() or [""]:
                print(f"    {line}")
        print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    ap.add_argument("-n", "--index", type=int, help="walk this call (0-based)")
    ap.add_argument("--tool", help="only calls to this operation")
    ap.add_argument("--grep", help="only calls whose trajectory text contains this")
    ap.add_argument("--seed", help="db.json, to flag convention-bearing records")
    ap.add_argument("--width", type=int, default=600, help="truncate bodies (default 600)")
    ap.add_argument("--full", action="store_true", help="untruncated bodies")
    a = ap.parse_args()

    calls = list(load(a.jsonl))
    if not calls:
        sys.exit(f"no records in {a.jsonl} (was HARNESS_TRACE_DIR set?)")
    mark = seed_marker(a.seed)

    # Filters keep the original index so -n refers to the same call before and after.
    kept = list(enumerate(calls))
    if a.tool:
        kept = [(i, c) for i, c in kept if c["tool"] == a.tool]
    if a.grep:
        kept = [
            (i, c) for i, c in kept
            if a.grep in json.dumps(c["messages"], default=str)
        ]

    if a.index is not None:
        for i, c in kept:
            if i == a.index:
                walk(c, mark, a.width, a.full)
                return
        sys.exit(f"call {a.index} not in the {len(kept)} matching call(s)")

    # Index view: one line per call, with the two facts the ablation turns on — did it
    # open its SKILL.md, and did a convention-bearing record reach its context?
    print(f"{len(kept)} call(s) of {len(calls)}\n")
    for i, c in kept:
        tools = [tc["name"] for m in c["messages"] for tc in (m.get("tool_calls") or [])]
        read_skill = any(t in ("read_file", "grep", "ls", "glob") for t in tools)
        exposed = any(
            m.get("role") == "tool" and mark(as_text(m.get("content")))
            for m in c["messages"]
        )
        print(
            f"  [{i:4}] {c['tool']:32} {len(tools):3} tool calls"
            f"  skill_read={'Y' if read_skill else 'n'}"
            f"  seed_exposed={'Y' if exposed else 'n'}"
        )


if __name__ == "__main__":
    main()
