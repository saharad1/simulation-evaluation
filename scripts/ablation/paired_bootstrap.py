#!/usr/bin/env python3
"""Paired bootstrap CIs for the ablation table.

    python3 scripts/ablation/paired_bootstrap.py tau2-retail [--latex] [--ref no_skill] [-B 10000]
    python3 scripts/ablation/paired_bootstrap.py --self-check

WHY THIS EXISTS
`abl-report` prints five point estimates. At n~104 the MARGINAL standard error on a rate near
0.5 is ~4.9pp, so 49 vs 56 looks like noise and a reader has no way to tell that it is not.
But the conditions are not independent samples: every condition replays the SAME task ids, so
the comparison is PAIRED and its variance is much smaller than the marginals imply. That
variance is what this reports.

Resampling is over TASK IDS, not over conditions: one bootstrap draw picks n task ids with
replacement and recomputes every condition's rate on that same draw, which preserves the
pairing. Per-task outcomes come from results.json `rows`, so nothing is re-scored here.

Only tasks present in EVERY condition are used — a task that errored in one condition would
otherwise contribute to some rates and not others, which silently unpairs the comparison.
"""

import json
import pathlib
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

B_DEFAULT = 10000
SEED = 20260823  # fixed: a CI that moves when you re-run it is not a CI


ARTIFACTS = pathlib.Path(__file__).resolve().parents[2] / "artifacts" / "taubench"


def resolve_runs(args: list[str]) -> list[str]:
    """Newest STAMP-NAMED run per condition, for a skill name or explicit dirs.

    Not `ablation_report.resolve_args`: that one picks the newest by directory name, and the
    quarantine prefixes this repo uses (`SUPERSEDED-`, `INVALID-`, `PREFIX-`) sort AFTER digits in
    ASCII, so a quarantined run wins "newest" and enters the table. On 2026-08-23 that put a pre-fix
    parent's run beside the promoted family. Filtering after the pick is too late — the good run has
    already lost — so the filter has to be inside the max().
    """
    if any(pathlib.Path(a).exists() for a in args):
        out = []
        for a in args:
            q = pathlib.Path(a)
            if (q / "results.json").exists():
                out.append(a)
            elif q.is_dir():
                out += [str(f.parent) for f in sorted(q.rglob("results.json"))
                        if f.parent.name[:4].isdigit()]
        return out
    runs_by_cond: dict[str, list[pathlib.Path]] = {}
    for root in sorted(ARTIFACTS.glob(f"{args[0]}*")):
        base = root / "evals" / "fidelity"
        if not base.is_dir():
            continue
        for cond_dir in sorted(base.iterdir()):
            if not cond_dir.is_dir():
                continue
            runs = [d for d in cond_dir.iterdir()
                    if d.is_dir() and d.name[:4].isdigit() and (d / "results.json").exists()]
            if runs:
                runs_by_cond.setdefault(cond_dir.name, []).extend(runs)
    if not runs_by_cond:
        return []
    # The sweep = the stamp appearing under the most conditions. A repeat run of one condition
    # (full-r2) has a stamp of its own and must not be allowed to evict that condition's sweep run.
    from collections import Counter
    tally: Counter = Counter()
    for cond, runs in runs_by_cond.items():
        for name in {d.name for d in runs}:
            tally[name] += 1
    sweep, width = tally.most_common(1)[0]
    out = []
    for cond, runs in sorted(runs_by_cond.items()):
        match = [d for d in runs if d.name == sweep]
        if match:
            out.append(str(match[0]))
        elif width > 1:
            print(f"  (excluded {cond}: no run in this sweep {sweep}; newest is "
                  f"{max(runs, key=lambda d: d.name).name})", file=sys.stderr)
        else:
            out.append(str(max(runs, key=lambda d: d.name)))
    return out


def outcomes(run_dir: str) -> tuple[str, dict[str, dict[str, float]]]:
    """condition -> {task_id: {metric: value}} for one run."""
    d = json.loads((Path(run_dir) / "results.json").read_text())
    cond = ((d.get("config") or {}).get("ablation") or {}).get("condition", "?")
    out: dict[str, dict[str, float]] = {}
    for row in d.get("rows") or []:
        tid = str(row.get("task_id"))
        resp = row.get("responses") or {}
        diff = row.get("diff") or {}
        score = resp.get("score") or {}
        n_calls = resp.get("n_calls") or 0
        # exact: every response in the task matched cell-for-cell. The strict metric.
        # faithful: the eval's own verdict (allows equivalent renderings).
        # field_f1: cell-level, so a task that gets most fields right is not scored 0.
        out[tid] = {
            "exact": 1.0 if n_calls and resp.get("exact") == n_calls else 0.0,
            "faithful": 1.0 if resp.get("verdict") == "faithful" else 0.0,
            "field_f1": float(score.get("f1") or 0.0),
            "state_faithful": 1.0 if diff.get("verdict") == "faithful" else 0.0,
        }
    return cond, out


def bootstrap(data: dict[str, dict[str, dict[str, float]]], metric: str, ref: str, B: int):
    """Paired bootstrap over the shared task ids. Returns per-condition (rate, lo, hi, dlo, dhi)."""
    conds = list(data)
    shared = sorted(set.intersection(*(set(data[c]) for c in conds)))
    if not shared:
        raise SystemExit("no task ids common to every condition — cannot pair")
    rng = random.Random(SEED)
    n = len(shared)

    def rate(c: str, ids: list[str]) -> float:
        return sum(data[c][i][metric] for i in ids) / len(ids)

    point = {c: rate(c, shared) for c in conds}
    draws: dict[str, list[float]] = {c: [] for c in conds}
    deltas: dict[str, list[float]] = {c: [] for c in conds}
    for _ in range(B):
        ids = [shared[rng.randrange(n)] for _ in range(n)]
        r = {c: rate(c, ids) for c in conds}
        for c in conds:
            draws[c].append(r[c])
            deltas[c].append(r[c] - r[ref])

    def pct(xs: list[float], q: float) -> float:
        xs = sorted(xs)
        return xs[min(len(xs) - 1, max(0, int(q * len(xs))))]

    return n, shared, {
        c: (point[c], pct(draws[c], 0.025), pct(draws[c], 0.975),
            point[c] - point[ref], pct(deltas[c], 0.025), pct(deltas[c], 0.975))
        for c in conds
    }


def _self_check() -> None:
    # A condition that is strictly better on every task must have a delta CI entirely above 0;
    # two identical conditions must have a delta CI containing 0 (and, being perfectly paired,
    # a degenerate one at exactly 0). That is the property the pairing buys, so test it.
    tasks = [str(i) for i in range(40)]
    good = {t: {"exact": 1.0} for t in tasks}
    bad = {t: {"exact": 1.0 if int(t) < 20 else 0.0} for t in tasks}
    n, _, res = bootstrap({"a": good, "b": bad, "c": dict(bad)}, "exact", "b", 2000)
    assert n == 40, n
    assert res["a"][4] > 0, f"strictly-better delta CI must exclude 0: {res['a']}"
    assert res["c"][4] == 0 and res["c"][5] == 0, f"identical conditions must pair to 0: {res['c']}"
    assert abs(res["b"][0] - 0.5) < 1e-9
    print("self-check OK: strictly-better excludes 0, identical pairs to exactly 0")


def main(argv: list[str]) -> int:
    if "--self-check" in argv:
        _self_check()
        return 0
    args = [a for a in argv[1:] if not a.startswith("-")]
    if not args:
        print(__doc__)
        return 2
    B = int(next((a.split("=")[1] for a in argv if a.startswith("-B=")), B_DEFAULT))
    ref = next((a.split("=")[1] for a in argv if a.startswith("--ref=")), "no_skill")
    dirs = resolve_runs(args)
    data: dict[str, dict[str, dict[str, float]]] = {}
    for d in dirs:
        cond, o = outcomes(d)
        if o:
            data[cond] = o
    if ref not in data:
        ref = sorted(data)[0]
        print(f"(reference condition not in the grid; using {ref!r})", file=sys.stderr)
    print(f"paired bootstrap  B={B}  ref={ref}  conditions={len(data)}")
    for metric in ("exact", "faithful", "field_f1", "state_faithful"):
        n, shared, res = bootstrap(data, metric, ref, B)
        print(f"\n{metric}   (n={n} tasks common to all conditions)")
        print(f"  {'condition':<16}{'rate':>8}{'95% CI':>18}{'Δ vs ' + ref:>12}{'95% CI':>18}")
        for c, (p, lo, hi, d, dlo, dhi) in sorted(res.items(), key=lambda kv: -kv[1][0]):
            sig = "*" if (dlo > 0 or dhi < 0) else " "
            print(f"  {c:<16}{p:>8.3f}  [{lo:>.3f}, {hi:>.3f}]{d:>+12.3f}  [{dlo:>+.3f}, {dhi:>+.3f}] {sig}")
        print("  * = paired 95% CI on the difference excludes 0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
