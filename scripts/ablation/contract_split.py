#!/usr/bin/env python3
"""E10 — split fidelity by WHICH CONTRACT each task requires.

The seed-leakage hypothesis makes a testable prediction. Retail's db.json demonstrates exactly one
behavioural rule: 102/102 cancelled orders carry a payment/refund pair mirroring the original
payment. It demonstrates NOTHING about returns, exchanges or modifications — no order in the seed
populates return_items, exchange_items or cancel_reason.

So if a thin skill is riding on the seed, it should close the gap to `full` on cancellation-bearing
tasks and NOT on the others. If the gap is flat across both partitions, the seed is not what makes
the thin skills competitive, and the inversion needs a different explanation.

Usage: scripts/ablation/contract_split.py [--json]
"""
import argparse, collections, json, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2] / "artifacts" / "taubench"
# (label, condition-dir, skill). The label is separate from the condition because a SKILL SWAP
# reuses another condition's process: `tau2-retail-fix` is served by the `full` harness, so its
# runs are filed under .../full/ and would otherwise collide with the real `full` row.
CONDITIONS = [("full", "full", "tau2-retail"),
              ("full+fix", "full", "tau2-retail-fix"),
              ("minimal_skill", "minimal_skill", "tau2-retail-minskill"),
              ("bare_skill", "bare_skill", "tau2-retail-bareskill"),
              ("null_skill", "null_skill", "tau2-retail-nullskill"),
              ("no_skill", "no_skill", "tau2-retail")]

# Seeded orders demonstrate the cancel->refund pair and nothing else, so `cancel_pending_order` is
# the only operation whose contract the seed can teach.
SEED_TAUGHT = {"cancel_pending_order"}

#: Below this, the run is a pinned subset, not the n=104 `writes` grid.
MIN_TASKS = 50


def newest_clean(cond, skill):
    base = ROOT / skill / "evals" / "fidelity" / cond
    if not base.is_dir():
        return None
    c = [d for d in base.iterdir()
         if d.is_dir() and d.name[:4].isdigit() and (d / "results.json").exists()]
    return max(c, key=lambda d: d.name) if c else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--json", action="store_true")
    ap.add_argument("--latex", action="store_true")
    a = ap.parse_args()
    out = {}
    for label, cond, skill in CONDITIONS:
        d = newest_clean(cond, skill)
        if not d:
            continue
        r = json.loads((d / "results.json").read_text())
        if r["summary"].get("n_tasks", 0) < MIN_TASKS:
            print(f"  SKIP {label}: only {r['summary']['n_tasks']} tasks (<{MIN_TASKS}) — "
                  f"a pinned subset (e.g. cancel18) is not comparable with the writes grid")
            continue
        if r["summary"].get("tasks_response_error"):
            print(f"  SKIP {label}: {r['summary']['tasks_response_error']} errored tasks (run not clean)")
            continue
        # state=off conditions cannot write, so a state verdict is structurally void for them.
        if not (r["config"].get("ablation") or {}).get("state", True):
            print(f"  SKIP {label}: state=off — no store to write to, state fidelity is n/a")
            continue
        buckets = collections.defaultdict(lambda: [0, 0])   # [faithful, total]
        for x in r["rows"]:
            tid = x["task_id"]
            acts = d / "tasks" / tid / "actions.json"
            if not acts.exists():
                continue
            tools = {t.get("tool") for t in json.loads(acts.read_text())}
            key = "seed-taught" if tools & SEED_TAUGHT else "not-taught"
            v = (x.get("diff") or {}).get("verdict")
            if v is None:
                continue
            buckets[key][1] += 1
            if v == "faithful":
                buckets[key][0] += 1
        out[label] = {k: {"faithful": v[0], "n": v[1], "rate": round(v[0] / v[1], 3) if v[1] else None}
                     for k, v in buckets.items()}
        out[label]["run"] = d.name

    if a.json:
        print(json.dumps(out, indent=2)); return

    if a.latex:
        print(r"% scripts/ablation/contract_split.py --latex")
        print(r"\begin{tabular}{lrrr}")
        print(r"\toprule")
        print(r"Condition & Cancellation & Other & $\Delta$ \\")
        print(r"\midrule")
        for cond, v in out.items():
            st, nt = v.get("seed-taught", {}), v.get("not-taught", {})
            if not st.get("n") or not nt.get("n"):
                continue
            print(f"{cond.replace('_', chr(92) + '_')} & {st['rate']:.2f} ({st['faithful']}/{st['n']}) "
                  f"& {nt['rate']:.2f} ({nt['faithful']}/{nt['n']}) & {st['rate'] - nt['rate']:+.2f} \\\\")
        print(r"\bottomrule")
        print(r"\end{tabular}")
        return

    print(f"\n{'condition':16} {'seed-taught (cancel)':>22} {'not-taught (rest)':>20}   gap")
    print("-" * 70)
    base = None
    for cond, v in out.items():
        st, nt = v.get("seed-taught", {}), v.get("not-taught", {})
        if not st.get("n") or not nt.get("n"):
            continue
        line = (f"{cond:16} {st['faithful']:>3}/{st['n']:<3} = {st['rate']:.0%}      "
                f"{nt['faithful']:>3}/{nt['n']:<3} = {nt['rate']:.0%}")
        if cond == "full":
            base = (st["rate"], nt["rate"]); print(line + "   (reference)")
        elif base:
            print(line + f"   {st['rate']-base[0]:+.0%} / {nt['rate']-base[1]:+.0%}")
        else:
            print(line)
    print("\nH1 predicts thin skills gain on seed-taught and not on not-taught.")
    print("A flat gap across both partitions means the seed is not what makes them competitive.")


if __name__ == "__main__":
    main()
