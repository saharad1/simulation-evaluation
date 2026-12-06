#!/usr/bin/env python3
"""How much of a run's measured infidelity was ANSWERABLE from the seed the generator produced?

    python3 scripts/fidelity/seed_ceiling.py <run_dir> [--latex] [--json]
    python3 scripts/fidelity/seed_ceiling.py --self-check

A fidelity rate silently assumes 1.000 was reachable. It often is not. The generation pipeline
writes ``db.json`` from the OpenAPI spec, and when the evaluation corpus then asks about a row
that seed does not contain, the simulator cannot answer correctly no matter how well it reasons.
Airline's transform keys Flight by ``flight_number`` alone, collapsing 30 dates to one, so a gold
plan booking ``HAT023`` on ``2024-05-28`` is asking about a world the sim was never given.

Charging that to the simulator conflates two defects with different fixes:

    seed gap      the generated world lacks the row        -> fix the generation pipeline
    sim defect    the row was there and the sim got it wrong -> fix the skill or the agent

This script separates them and reports every rate against its ACHIEVABLE CEILING rather than
against 1.000. A run at .55 against a .51 ceiling is a near-perfect simulator on an impoverished
world; the same .55 against a 1.00 ceiling is a broken one. The unnormalized number cannot tell
those apart, and it is the one the paper currently reports.

WHERE THE VERDICT COMES FROM
Reachability is not re-implemented here. ``fidelity_taxonomy`` already decides it, with two
deliberately conservative predicates (``_unreachable`` resolves an element to a seed row by
PRIMARY KEY before comparing, and ``_unsatisfiable`` requires a search's filters to be
unsatisfiable on WHOLE rows), and this script imports them through ``collect()``. One source of
truth: if the taxonomy calls a divergence forgivable, so does the ceiling, and neither can drift
from the other. The taxonomy prints the ceiling as a one-line warning for a single run; this
promotes it to a per-task, per-store, corpus-level metric that a results table can cite.

THE CEILING IS AN UPPER BOUND, NOT A SCORE
``ceiling = 1 - unanswerable / scored`` says what fraction of the observed divergences COULD have
been avoided. It is computed over divergences the scorer actually found, so it bounds the rate the
simulator could have reached on this corpus — it does not predict what a better-seeded run would
score, because fixing the seed changes which questions get asked. Reported as a bound, never as a
counterfactual result.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def _rate(num: int, den: int) -> float:
    """An empty denominator is 1.0 HERE and only here: no divergence found means nothing was
    unanswerable, so the ceiling is genuinely unlimited. (Contrast the fidelity rates, where an
    empty denominator means no evidence and must not read as perfect.)"""
    return num / den if den else 1.0


def ceiling_from_hits(hits: list[dict]) -> dict[str, Any]:
    """Split the taxonomy's classified divergences into answerable vs not.

    ``harness-artifact`` provenance (float noise, real-side calls) is excluded from the
    denominator entirely: those are scorer concessions already counted elsewhere, and leaving
    them in would let a scorer fix look like a ceiling change.
    """
    scored = [h for h in hits if h["provenance"] in ("sim-bug", "seed-unreachable")]
    unreachable = [h for h in scored if h["provenance"] == "seed-unreachable"]
    by_store: dict[str, Counter[str]] = defaultdict(Counter)
    for h in scored:
        by_store[h.get("store") or "(response)"][
            "unanswerable" if h["provenance"] == "seed-unreachable" else "sim"
        ] += 1
    by_task: dict[str, Counter[str]] = defaultdict(Counter)
    for h in scored:
        by_task[h["task"]]["unanswerable" if h["provenance"] == "seed-unreachable" else "sim"] += 1
    # Why the seed could not answer — the generator-facing signal. Deduplicated per distinct
    # reason so one missing row referenced by 29 findings reads as one seed gap, not 29.
    reasons = Counter(h.get("unreachable") for h in unreachable if h.get("unreachable"))
    return {
        "n_scored": len(scored),
        "n_unanswerable": len(unreachable),
        "n_sim_defect": len(scored) - len(unreachable),
        "ceiling": _rate(len(scored) - len(unreachable), len(scored)),
        "per_store": {s: dict(c) for s, c in sorted(
            by_store.items(), key=lambda kv: -sum(kv[1].values()))},
        "per_task": {t: dict(c) for t, c in sorted(by_task.items(), key=lambda kv: (len(kv[0]), kv[0]))},
        "seed_gaps": dict(reasons.most_common()),
        "n_distinct_seed_gaps": len(reasons),
    }


def normalized_rates(results: dict[str, Any], ceiling: float) -> dict[str, Any]:
    """Re-express the run's headline micro rates against the ceiling.

    ``normalized = observed + (1 - observed) * (1 - ceiling)`` — credit the simulator for the
    share of its remaining error that was unanswerable. Clamped at 1.0, and 1.0 is reported as
    "at ceiling" rather than as perfect fidelity: it means no divergence remained that the seed
    could have answered, which is a weaker claim than exactness.
    """
    s = results.get("summary", {})
    out: dict[str, Any] = {"ceiling": ceiling}
    for key in ("micro_field_recall", "micro_field_precision",
                "micro_leaf_recall", "micro_leaf_precision"):
        obs = s.get(key)
        if obs is None:
            continue
        out[key] = {"observed": obs,
                    "normalized": min(1.0, obs + (1.0 - obs) * (1.0 - ceiling))}
    return out


def analyze(run_dir: Path) -> dict[str, Any]:
    from taxonomy import collect  # noqa: E402 — sibling script, one reachability source

    hits = collect(run_dir, use_seed=False)
    cfg = json.loads((run_dir / "config.used.json").read_text())
    res_path = run_dir / "results.json"
    results = json.loads(res_path.read_text()) if res_path.exists() else {}
    c = ceiling_from_hits(hits)
    return {
        "run_dir": str(run_dir),
        "skill": cfg.get("skill") or f"tau2-{cfg.get('domain')}",
        "condition": run_dir.parent.name,
        **c,
        "rates": normalized_rates(results, c["ceiling"]),
    }


def print_report(res: dict[str, Any]) -> None:
    print(f"\n=== Achievable ceiling — {res['skill']} [{res['condition']}] ===")
    print(f"  scored divergences   {res['n_scored']:>5}")
    print(f"    unanswerable       {res['n_unanswerable']:>5}   (the seed lacked the row)")
    print(f"    sim defect         {res['n_sim_defect']:>5}   (the row was there)")
    print(f"  ceiling              {res['ceiling']:>5.3f}   "
          f"= fraction of divergences that were avoidable")
    if res["ceiling"] < 1.0:
        print(f"  -> this run COULD NOT have scored clean; {res['n_distinct_seed_gaps']} distinct "
              f"seed gap(s) account for {res['n_unanswerable']} divergence(s)")

    if res["rates"] and len(res["rates"]) > 1:
        print("\n  headline rates against the ceiling:")
        print(f"    {'metric':<26}{'observed':>10}{'ceiling-normalized':>21}")
        for k, v in res["rates"].items():
            if k == "ceiling":
                continue
            at = "  (at ceiling)" if v["normalized"] >= 1.0 else ""
            print(f"    {k:<26}{v['observed']:>10.3f}{v['normalized']:>21.3f}{at}")
        print("  Normalized credits the simulator for error the seed made unavoidable. It is an "
              "upper\n  bound on this corpus, not a prediction of what a better-seeded run "
              "would score.")

    if res["per_store"]:
        print("\n  by store (where the seed falls short vs where the sim does):")
        print(f"    {'store':<26}{'unanswerable':>13}{'sim':>6}")
        for store, c in res["per_store"].items():
            print(f"    {store:<26}{c.get('unanswerable', 0):>13}{c.get('sim', 0):>6}")

    if res["seed_gaps"]:
        print("\n  the seed gaps themselves (distinct reasons, most-referenced first):")
        for reason, n in list(res["seed_gaps"].items())[:10]:
            print(f"    x{n:<4} {reason}")
        extra = len(res["seed_gaps"]) - 10
        if extra > 0:
            print(f"    ... and {extra} more distinct gap(s)")
        print("  These are generation-pipeline defects, not simulator defects: the world handed "
              "to the\n  sim did not contain the rows the evaluation corpus asks about.")


def latex(res: dict[str, Any]) -> str:
    rows = []
    for k, v in res["rates"].items():
        if k == "ceiling":
            continue
        label = k.replace("micro_", "").replace("_", " ")
        rows.append(f"{label} & {v['observed']:.3f} & {v['normalized']:.3f} \\\\")
    return "\n".join([
        r"\begin{table}[t]", r"\centering\small",
        r"\begin{tabular}{lrr}", r"\toprule",
        r"Metric & Observed & Ceiling-norm. \\", r"\midrule", *rows,
        r"\midrule",
        f"achievable ceiling & \\multicolumn{{2}}{{r}}{{{res['ceiling']:.3f}}} \\\\",
        f"unanswerable / scored & \\multicolumn{{2}}{{r}}{{{res['n_unanswerable']} / {res['n_scored']}}} \\\\",
        r"\bottomrule", r"\end{tabular}",
        r"\caption{Fidelity against the \emph{achievable ceiling}. A divergence is "
        r"\emph{unanswerable} when the entity the real corpus references is absent from the "
        r"generated seed, so no simulator behaviour could have matched it; the ceiling is the "
        r"share of divergences that were avoidable. Ceiling-normalized rates credit the "
        r"simulator for the unavoidable share. The ceiling bounds what was reachable on this "
        r"corpus and is not a prediction for a better-seeded run, since a different seed changes "
        r"which questions the corpus asks. Unanswerable divergences are generation-pipeline "
        r"defects rather than simulator defects, and the two have different fixes.}",
        r"\label{tab:ceiling}", r"\end{table}",
    ])


def self_check() -> None:
    """Pure-logic checks on the split and the normalization. No run directory needed."""
    hits = [
        {"task": "1", "provenance": "sim-bug", "store": "orders"},
        {"task": "1", "provenance": "seed-unreachable", "store": "flights",
         "unreachable": "flights/HAT023 exists but with date='2024-05-16'"},
        {"task": "2", "provenance": "seed-unreachable", "store": "flights",
         "unreachable": "flights/HAT023 exists but with date='2024-05-16'"},
        # A scorer concession, not a divergence: must leave the denominator entirely.
        {"task": "2", "provenance": "harness-artifact", "store": "orders"},
    ]
    c = ceiling_from_hits(hits)
    assert c["n_scored"] == 3, c["n_scored"]          # the artifact is excluded
    assert c["n_unanswerable"] == 2 and c["n_sim_defect"] == 1
    assert abs(c["ceiling"] - 1 / 3) < 1e-9, c["ceiling"]
    # One missing row referenced twice is ONE seed gap, not two.
    assert c["n_distinct_seed_gaps"] == 1, c["seed_gaps"]
    assert c["per_store"]["flights"] == {"unanswerable": 2}
    assert c["per_task"]["1"] == {"sim": 1, "unanswerable": 1}

    # No divergence at all -> nothing was unanswerable -> ceiling is unlimited.
    assert ceiling_from_hits([])["ceiling"] == 1.0
    # All unanswerable -> the run could not have scored above 0.
    assert ceiling_from_hits(hits[1:3])["ceiling"] == 0.0

    r = normalized_rates({"summary": {"micro_leaf_recall": 0.5}}, 0.5)
    assert r["micro_leaf_recall"]["normalized"] == 0.75  # .5 + .5*.5
    # A ceiling of 1.0 must leave the observed rate untouched.
    assert normalized_rates({"summary": {"micro_leaf_recall": 0.5}}, 1.0
                            )["micro_leaf_recall"]["normalized"] == 0.5
    # A ceiling of 0 clamps to 1.0 ("at ceiling"), never above it.
    assert normalized_rates({"summary": {"micro_field_recall": 0.2}}, 0.0
                            )["micro_field_recall"]["normalized"] == 1.0
    assert "micro_leaf_recall" not in normalized_rates({"summary": {}}, 0.5)
    print("self-check OK")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dir", nargs="?", help="a fidelity run directory (holds config.used.json)")
    ap.add_argument("--latex", action="store_true", help="also emit the LaTeX ceiling table")
    ap.add_argument("--json", action="store_true", help="print the full JSON to stdout")
    ap.add_argument("--self-check", action="store_true", help="run logic checks and exit")
    args = ap.parse_args()

    if args.self_check:
        self_check()
        return 0
    if not args.run_dir:
        ap.error("run_dir is required (or use --self-check)")

    run_dir = Path(args.run_dir)
    if not (run_dir / "config.used.json").exists():
        print(f"! {run_dir} has no config.used.json — not a fidelity run", file=sys.stderr)
        return 1

    res = analyze(run_dir)
    print_report(res)
    out = run_dir / "seed_ceiling.json"
    out.write_text(json.dumps(res, indent=2, default=str))
    print(f"\nwrote {out}")
    if args.latex:
        print("\n" + latex(res))
    if args.json:
        print(json.dumps(res, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
