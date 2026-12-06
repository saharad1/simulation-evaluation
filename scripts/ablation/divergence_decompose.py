#!/usr/bin/env python3
"""Decompose each condition's divergences by KIND, not just count.

`tasks_faithful` is exact-match, so it says a run was wrong but not how. That matters here because
the retail ladder inverted (thin skills scoring at or above the full skill), and the two failure
modes point at opposite conclusions:

  OVER-WRITE   the sim touched fields real did not (field_touched_sim > field_touched_real).
               Rich prose instructing many field updates would produce this — the skill drives
               writes that the reference implementation does not make.
  WRONG-VALUE  the sim touched the right fields with wrong contents (bad_field with no excess).
               A contract-comprehension failure: it knew what to write, not what to put there.
  UNDER-WRITE  the sim missed fields real wrote (recall < 1). Missing contract knowledge.

If the full skill over-writes while thin skills under-write, the inversion is an artifact of
exact-match scoring rather than evidence that skills do not help — and the headline metric is wrong.

Usage: scripts/ablation/divergence_decompose.py            # every clean run of every condition
       scripts/ablation/divergence_decompose.py --json     # machine-readable
"""
import argparse, collections, json, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[2] / "artifacts" / "taubench"
#: Runs smaller than this are stale/partial and not comparable with the n=104 `writes` set.
MIN_TASKS = 50
# (label, condition-dir, skill). Label is distinct from the condition dir because a SKILL SWAP is
# hosted by another condition's process: `tau2-retail-fix` is served by `full`, so its runs land in
# .../full/ and would otherwise overwrite the real `full` row.
CONDITIONS = [
    ("full", "full", "tau2-retail"),
    ("full+fix", "full", "tau2-retail-fix"),
    ("minimal_skill", "minimal_skill", "tau2-retail-minskill"),
    ("bare_skill", "bare_skill", "tau2-retail-bareskill"),
    ("null_skill", "null_skill", "tau2-retail-nullskill"),
    ("spec_only", "spec_only", "tau2-retail"),
]


def newest_clean(cond, skill):
    """Newest run dir that is a real timestamp (not PREFIX-/INVALID-) and has results.json."""
    base = ROOT / skill / "evals" / "fidelity" / cond
    if not base.is_dir():
        return None
    cands = [d for d in base.iterdir()
             if d.is_dir() and d.name[:4].isdigit() and (d / "results.json").exists()]
    return max(cands, key=lambda d: d.name) if cands else None


def classify(diff):
    """Bucket one diverged task by its dominant failure mode."""
    tr, ts = diff.get("field_touched_real", 0), diff.get("field_touched_sim", 0)
    recall = diff.get("field_recall", 1.0)
    if recall < 1.0 and ts < tr:
        return "under_write"
    if ts > tr:
        return "over_write"
    return "wrong_value"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--latex", action="store_true")
    a = ap.parse_args()

    out = {}
    for label, cond, skill in CONDITIONS:
        d = newest_clean(cond, skill)
        if not d:
            continue
        r = json.loads((d / "results.json").read_text())
        s, rows = r["summary"], r["rows"]
        if s.get("tasks_response_error"):
            print(f"  SKIP {label}: {s['tasks_response_error']} errored tasks — run is not clean")
            continue
        # With state=off the simulator holds no world, so every gold write is dropped and the state
        # metrics read as total failure (recall 0, precision nan). That is the wiring, not fidelity:
        # the condition was never asked to hold a world. Response fidelity IS valid for it — see
        # `just abl-report` — but this script decomposes STATE divergences, so skip it here rather
        # than print a 0 that invites the misreading.
        if not (r.get("config", {}).get("ablation") or {}).get("state", True):
            print(f"  n/a  {label:15} state=off — no world to diff; response axis only "
                  f"(abl-report shows resp F1)")
            continue
        # A partial or short run is not comparable with a full one; the newest-dir pick can land on a
        # stale small run while the real one is still going.
        if s["n_tasks"] < MIN_TASKS:
            print(f"  SKIP {label}: only {s['n_tasks']} tasks (<{MIN_TASKS}) — stale or partial run")
            continue
        kinds = collections.Counter()
        excess = []          # how many MORE fields the sim wrote than real, per diverged task
        for x in rows:
            diff = x.get("diff") or {}
            if diff.get("verdict") != "diverged":
                continue
            kinds[classify(diff)] += 1
            excess.append(diff.get("field_touched_sim", 0) - diff.get("field_touched_real", 0))
        out[label] = {
            "run": d.name, "faithful": s["tasks_faithful"], "n": s["n_tasks"],
            "diverged": sum(kinds.values()), **kinds,
            "field_precision": s["micro_field_precision"], "field_recall": s["micro_field_recall"],
            "fields_written_sim": s["micro_field_touched_sim"],
            "fields_written_real": s["micro_field_touched_real"],
            "mean_excess_fields": round(sum(excess) / len(excess), 2) if excess else 0.0,
        }

    if a.json:
        print(json.dumps(out, indent=2)); return

    if a.latex:
        print(r"% scripts/ablation/divergence_decompose.py --latex")
        print(r"\begin{tabular}{lrrrrrr}")
        print(r"\toprule")
        print(r" & & \multicolumn{3}{c}{Divergence kind} & \multicolumn{2}{c}{Field-level} \\")
        print(r"\cmidrule(lr){3-5} \cmidrule(lr){6-7}")
        print(r"Condition & Faithful & Over & Wrong & Under & Recall & Prec. \\")
        print(r"\midrule")
        for cond, v in out.items():
            print(f"{cond.replace('_', chr(92) + '_')} & {v['faithful']}/{v['n']} "
                  f"& {v.get('over_write', 0)} & {v.get('wrong_value', 0)} & {v.get('under_write', 0)} "
                  f"& {v['field_recall']:.3f} & {v['field_precision']:.3f} \\\\")
        print(r"\bottomrule")
        print(r"\end{tabular}")
        return

    print(f"{'condition':15} {'faith':>6} {'div':>4} | {'over':>5} {'wrong':>6} {'under':>6} |"
          f" {'recall':>7} {'prec':>7} | {'fields sim/real':>17} {'excess':>7}")
    print("-" * 108)
    for cond, v in out.items():
        print(f"{cond:15} {v['faithful']:>3}/{v['n']:<3} {v['diverged']:>4} |"
              f" {v.get('over_write',0):>5} {v.get('wrong_value',0):>6} {v.get('under_write',0):>6} |"
              f" {v['field_recall']:>7.3f} {v['field_precision']:>7.3f} |"
              f" {v['fields_written_sim']:>7} /{v['fields_written_real']:>6}   {v['mean_excess_fields']:>+6.2f}")
    print("\nrecall = did it write the fields it should.  precision = were the fields it wrote correct.")
    print("excess = mean extra fields per diverged task (sim minus real); positive means over-writing.")


if __name__ == "__main__":
    main()
