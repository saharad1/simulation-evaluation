#!/usr/bin/env python3
"""Analyze the simulator's state_* call trace from a harness log.

Answers the Tier-2 questions of the seed-leakage analysis (docs/phases/PHASE_SEED_LEAKAGE.md):

  E8  does the simulator ever issue a BROAD query (no/high limit, or a status filter) that would
      return seeded records demonstrating a convention it was never told?
  E9  incidental vs deliberate: when it produced a refund, had it seen a cancelled order — and did
      it go looking, or did one arrive in a result it fetched for another reason?

Usage:  scripts/trace/analyze.py /tmp/harness-grid/null_skill.log [--skill tau2-retail-nullskill]
"""
import argparse, collections, json, re, sys, pathlib

TRACE = re.compile(r'state_trace tool=(\w+) args=(\{.*?\}) result=(\S+)')


def parse(path):
    """Yield (tool, args, result) per trace line, tolerating the JSON log envelope."""
    for line in pathlib.Path(path).read_text(errors="ignore").splitlines():
        msg = line
        if line.lstrip().startswith("{"):
            try:
                msg = json.loads(line).get("event", "") or ""
            except Exception:
                pass
        m = TRACE.search(msg)
        if not m:
            continue
        tool, raw, result = m.groups()
        try:
            args = json.loads(raw)
        except Exception:
            args = {}
        yield tool, args, result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--skill", help="skills-store dir, to report what a broad query would expose")
    a = ap.parse_args()

    calls = list(parse(a.log))
    if not calls:
        sys.exit(f"no state_trace lines in {a.log} (was HARNESS_TRACE_STATE=1 set?)")

    print(f"{len(calls)} state_* calls\n")
    print("by tool:")
    for tool, n in collections.Counter(t for t, _, _ in calls).most_common():
        print(f"  {tool:14} {n:5}")

    print("\nby store:")
    for store, n in collections.Counter(ar.get("store", "?") for _, ar, _ in calls).most_common():
        print(f"  {store:18} {n:5}")

    # E8 — broad reads. A list with no limit (or a large one) returns every match; on retail's seed
    # that is up to 102 cancelled orders, each carrying the payment/refund pair.
    lists = [(ar, res) for t, ar, res in calls if t in ("state_list", "state_count")]
    def size(res):
        m = re.match(r"list\[(\d+)\]", res)
        return int(m.group(1)) if m else 0
    broad = [(ar, res) for ar, res in lists if size(res) > 5 or ar.get("limit") in (None, 0)]
    print(f"\nE8 — list/count calls: {len(lists)};  broad (>5 results or no limit): {len(broad)}")
    for ar, res in broad[:12]:
        print(f"  store={ar.get('store'):16} where={json.dumps(ar.get('where'))[:90]:<92} -> {res}")

    # Did any query filter on a lifecycle status whose seeded records demonstrate a convention?
    status_q = [(ar, res) for ar, res in lists
                if isinstance(ar.get("where"), dict)
                and any("status" in k for k in ar["where"])]
    print(f"\nE9 — queries filtering on a status field: {len(status_q)}")
    for ar, res in status_q[:12]:
        print(f"  store={ar.get('store'):16} where={json.dumps(ar['where'])[:90]:<92} -> {res}")
    if not status_q:
        print("  none — the simulator never asked for records BY lifecycle state, so any convention it")
        print("  reproduced came from records fetched for another reason (incidental), from the skill,")
        print("  or from the request itself. Cross-check against what it actually wrote.")

    # Largest single result: the upper bound on how many seeded examples entered context at once.
    biggest = max(lists, key=lambda x: size(x[1]), default=None)
    if biggest:
        print(f"\nlargest single result: {size(biggest[1])} records "
              f"(store={biggest[0].get('store')}, where={json.dumps(biggest[0].get('where'))[:70]})")

    if a.skill:
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "skills"))
        from store import skill_dir  # ablations nest under their parent — not a plain join

        db = skill_dir(a.skill) / "db.json"
        if db.exists():
            d = json.loads(db.read_text())
            orders = d.get("orders") or []
            orders = orders if isinstance(orders, list) else list(orders.values())
            canc = [o for o in orders if o.get("status") == "cancelled"]
            print(f"\nseed exposure: an unfiltered state_list('orders') returns {len(orders)} records, "
                  f"{len(canc)} of them cancelled-with-refund")


if __name__ == "__main__":
    main()
