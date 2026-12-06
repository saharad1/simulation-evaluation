#!/usr/bin/env python3
"""Do the same FAILURE MECHANISMS dominate across domains, or is each domain its own story?

    python3 scripts/fidelity/mechanism_transfer.py <run_dir> <run_dir> [<run_dir> ...] [--latex] [--json]
    python3 scripts/fidelity/mechanism_transfer.py --self-check

``fidelity_taxonomy`` classifies a divergence by what the sim did wrong to state (M0..M9) rather
than by which field it did it to, on the argument that field names die at the domain boundary and
mechanisms do not. That argument is a claim, and it has been tested on one domain at a time. This
script tests it: pool the classified divergences of several runs and ask whether the mechanism
distributions actually resemble each other.

Three things a cross-domain table can tell you, in descending order of what they cost the paper:

  UNCLASSIFIED share, per domain
      The taxonomy has no catch-all bin, so an unmodelled failure lands in UNCLASSIFIED. If that
      share is small in the domain the predicates were written against and large elsewhere, the
      taxonomy is overfit to the first domain and the generality claim fails outright. This is the
      one number that can falsify the claim, so it is reported first and never averaged away.

  overlap between each pair of domains
      Total-variation overlap, ``sum_m min(share_A[m], share_B[m])`` — the share of divergences
      that a single shared distribution explains. 1.0 means identical profiles, 0.0 means disjoint
      mechanisms. Chosen over a correlation because it needs no ordering assumption and is read
      directly as "this fraction of the mass is shared".

  transfer: does one domain's top-k explain another's mass
      The practical question. If airline's three commonest mechanisms cover most of retail's
      divergences too, a fix list derived from one domain is worth writing; if not, each domain
      needs its own diagnosis and the taxonomy is a vocabulary rather than a finding.

SHARES, NEVER COUNTS
Divergence totals differ by more than an order of magnitude across domains (telecom's derived
fields alone produce hundreds), so any statistic over raw counts is a statistic about corpus size.
Everything here is normalized within a domain first. The counts are still printed, because a share
computed over 12 divergences and one over 600 do not deserve equal trust and the reader must be
able to see which is which.

``harness-artifact`` and ``consequence`` provenance are excluded: the first is a scorer concession
and the second is a divergence that merely re-reports another one, so neither is an independent
mechanism. ``seed-unreachable`` is excluded too — it is a generation-pipeline defect, counted by
``seed_ceiling.py``, and leaving it in would let one domain's bad seed masquerade as a distinctive
simulator failure mode.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

#: Only these count as an independent simulator mechanism. See the docstring for why the other
#: provenances are dropped rather than binned.
_SIM = ("sim-bug",)


def profile(hits: list[dict]) -> dict[str, Any]:
    """Normalized mechanism distribution over one run's simulator defects."""
    mech = Counter(h["mechanism"] for h in hits if h["provenance"] in _SIM)
    n = sum(mech.values())
    return {
        "n": n,
        "counts": dict(mech.most_common()),
        # A zero total yields an empty share map, not a uniform one: no divergence means no
        # profile to compare, and the pairwise code must see that as absent rather than flat.
        "shares": {m: c / n for m, c in mech.most_common()} if n else {},
        "unclassified": mech.get("UNCLASSIFIED", 0),
        "unclassified_share": (mech.get("UNCLASSIFIED", 0) / n) if n else None,
    }


def overlap(a: dict[str, float], b: dict[str, float]) -> float:
    """Total-variation overlap of two share maps: the mass a shared distribution explains."""
    return sum(min(a.get(m, 0.0), b.get(m, 0.0)) for m in set(a) | set(b))


def transfer(src: dict[str, float], dst: dict[str, float], k: int = 3) -> dict[str, Any]:
    """How much of ``dst``'s mass falls in ``src``'s top-k mechanisms.

    Directional on purpose, and it does not equal the reverse: airline's top-3 can cover all of
    retail while retail's top-3 covers little of airline, which is exactly the asymmetry a
    "diagnose once, fix everywhere" claim needs to be checked against.
    """
    top = [m for m, _ in sorted(src.items(), key=lambda kv: -kv[1])[:k]]
    return {"top_k": top, "covered": sum(dst.get(m, 0.0) for m in top)}


def analyze(run_dirs: list[Path], k: int = 3) -> dict[str, Any]:
    from taxonomy import collect  # one classification source of truth

    domains: dict[str, dict[str, Any]] = {}
    for rd in run_dirs:
        cfg = json.loads((rd / "config.used.json").read_text())
        skill = cfg.get("skill") or f"tau2-{cfg.get('domain')}"
        # Same skill twice (two conditions) must not collide into one row.
        label = skill if skill not in domains else f"{skill} [{rd.parent.name}]"
        p = profile(collect(rd, use_seed=False))
        domains[label] = {"run_dir": str(rd), **p}

    labels = [d for d in domains if domains[d]["n"]]
    pairs = []
    for i, a in enumerate(labels):
        for b in labels[i + 1:]:
            sa, sb = domains[a]["shares"], domains[b]["shares"]
            pairs.append({
                "a": a, "b": b,
                "overlap": overlap(sa, sb),
                "shared_mechanisms": sorted(set(sa) & set(sb)),
                "only_a": sorted(set(sa) - set(sb)),
                "only_b": sorted(set(sb) - set(sa)),
                f"a_top{k}_covers_b": transfer(sa, sb, k),
                f"b_top{k}_covers_a": transfer(sb, sa, k),
            })

    # The union table: every mechanism seen anywhere, with its share in each domain, ordered by
    # how much total mass it carries. Absent is printed as absent, never as zero-with-evidence.
    all_mech = sorted({m for d in domains.values() for m in d["shares"]},
                      key=lambda m: -sum(d["shares"].get(m, 0.0) for d in domains.values()))
    return {
        "domains": domains,
        "k": k,
        "mechanisms": all_mech,
        "matrix": {m: {lab: domains[lab]["shares"].get(m) for lab in domains} for m in all_mech},
        "pairs": pairs,
        # Present in every scored domain -> the candidate domain-general mechanisms.
        "universal": [m for m in all_mech if all(m in domains[lab]["shares"] for lab in labels)],
    }


def _pct(v: float | None) -> str:
    return "   ." if v is None else f"{100 * v:>4.0f}"


def print_report(res: dict[str, Any]) -> None:
    doms = res["domains"]
    labels = list(doms)
    k = res["k"]

    print("\n=== Mechanism transfer across domains ===")
    print("\n  UNCLASSIFIED share — the number that can falsify the generality claim:")
    for lab in labels:
        d = doms[lab]
        share = "n/a" if d["unclassified_share"] is None else f"{d['unclassified_share']:.3f}"
        print(f"    {lab:<28}{d['unclassified']:>4}/{d['n']:<5} = {share}")
    print("  A taxonomy overfit to one domain shows a low share there and a high one elsewhere.")

    width = max((len(l) for l in labels), default=8)
    print(f"\n  mechanism shares, % within each domain (n in the header, '.' = not observed):")
    print("    " + " " * 34 + "".join(f"{lab[:6]:>7}" for lab in labels))
    print("    " + " " * 34 + "".join(f"{doms[l]['n']:>7}" for l in labels))
    for m in res["mechanisms"]:
        row = "".join(f"{_pct(res['matrix'][m][l]):>7}" for l in labels)
        print(f"    {m:<34}{row}")
    print("  Shares, not counts: totals differ by an order of magnitude, so raw counts would\n"
          "  compare corpus sizes. The header n is there because a share over 12 divergences\n"
          "  and one over 600 do not deserve equal trust.")

    if res["universal"]:
        print(f"\n  observed in every domain ({len(res['universal'])}): "
              f"{', '.join(res['universal'])}")
    else:
        print("\n  NO mechanism was observed in every domain — mechanisms do not transfer here.")

    for p in res["pairs"]:
        print(f"\n  {p['a']}  vs  {p['b']}")
        print(f"    distribution overlap        {p['overlap']:.3f}   "
              f"(share of mass one profile explains)")
        ab, ba = p[f"a_top{k}_covers_b"], p[f"b_top{k}_covers_a"]
        print(f"    a's top-{k} covers b         {ab['covered']:.3f}   ({', '.join(ab['top_k'])})")
        print(f"    b's top-{k} covers a         {ba['covered']:.3f}   ({', '.join(ba['top_k'])})")
        if p["only_a"]:
            print(f"    only in a: {', '.join(p['only_a'])}")
        if p["only_b"]:
            print(f"    only in b: {', '.join(p['only_b'])}")
        print("    The two coverage numbers are not symmetric, and the asymmetry is the point:\n"
              "    a fix list derived from one domain transfers only in the direction that scores "
              "high.")


def latex(res: dict[str, Any]) -> str:
    labels = [l for l in res["domains"] if res["domains"][l]["n"]]
    head = " & ".join(l.replace("tau2-", "").replace("_", r"\_") for l in labels)
    rows = []
    for m in res["mechanisms"]:
        cells = " & ".join(
            "--" if res["matrix"][m][l] is None else f"{100 * res['matrix'][m][l]:.0f}"
            for l in labels)
        rows.append(f"\\texttt{{{m.replace('_', chr(92) + '_')}}} & {cells} \\\\")
    ns = " & ".join(str(res["domains"][l]["n"]) for l in labels)
    ov = "; ".join(f"{p['a'].replace('tau2-', '')}/{p['b'].replace('tau2-', '')} "
                   f"{p['overlap']:.2f}" for p in res["pairs"])
    return "\n".join([
        r"\begin{table}[t]", r"\centering\small",
        r"\begin{tabular}{l" + "r" * len(labels) + r"}", r"\toprule",
        f"Mechanism & {head} \\\\", r"\midrule", *rows, r"\midrule",
        f"divergences ($n$) & {ns} \\\\", r"\bottomrule", r"\end{tabular}",
        r"\caption{Failure mechanisms as a share (\%) of each domain's simulator defects; "
        r"``--'' means the mechanism was not observed. Shares rather than counts, because totals "
        r"differ by an order of magnitude and counts would compare corpus sizes; $n$ is given so "
        r"a share over few divergences is not read as strongly as one over many. Pairwise "
        r"distribution overlap ($\sum_m \min$ of the two shares, the mass a single shared profile "
        r"explains): " + ov + r". \texttt{UNCLASSIFIED} is the falsifying row: the taxonomy has no "
        r"catch-all bin, so a mechanism it does not model lands there, and a share that is small "
        r"in one domain and large in another would show the predicates are overfit to the first. "
        r"Seed-unreachable and scorer-concession divergences are excluded --- neither is an "
        r"independent simulator mechanism.}",
        r"\label{tab:mechtransfer}", r"\end{table}",
    ])


def self_check() -> None:
    """Pure-logic checks on normalization, overlap, and directional transfer. No run dir needed."""
    hits = [
        {"mechanism": "M7-value-differs", "provenance": "sim-bug"},
        {"mechanism": "M7-value-differs", "provenance": "sim-bug"},
        {"mechanism": "M3-slot-omitted", "provenance": "sim-bug"},
        {"mechanism": "UNCLASSIFIED", "provenance": "sim-bug"},
        # None of these are independent simulator mechanisms — all must leave the denominator.
        {"mechanism": "M7-value-differs", "provenance": "harness-artifact"},
        {"mechanism": "M7-value-differs", "provenance": "seed-unreachable"},
        {"mechanism": "M7-value-differs", "provenance": "consequence"},
    ]
    p = profile(hits)
    assert p["n"] == 4, p["n"]
    assert p["shares"]["M7-value-differs"] == 0.5
    assert p["unclassified"] == 1 and p["unclassified_share"] == 0.25
    # No divergence -> no profile. Empty, not uniform, and unclassified_share is None not 0.
    empty = profile([])
    assert empty["shares"] == {} and empty["unclassified_share"] is None

    # Identical profiles overlap fully; disjoint ones not at all.
    a = {"M1": 0.6, "M2": 0.4}
    assert overlap(a, a) == 1.0
    assert overlap(a, {"M3": 1.0}) == 0.0
    assert abs(overlap(a, {"M1": 0.2, "M2": 0.8}) - 0.6) < 1e-9   # .2 + .4
    assert overlap({}, a) == 0.0

    # Transfer is DIRECTIONAL: a's top-1 explains all of b, b's top-1 explains little of a.
    b = {"M1": 0.95, "M9": 0.05}
    assert transfer(a, b, k=1)["covered"] == 0.95
    assert transfer(b, a, k=1)["covered"] == 0.6
    assert transfer(a, b, k=1)["top_k"] == ["M1"]
    # A top-k wider than the profile is not an error, it just covers what exists.
    assert abs(transfer(a, b, k=9)["covered"] - 0.95) < 1e-9
    print("self-check OK")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dirs", nargs="*", help="two or more fidelity run directories")
    ap.add_argument("-k", type=int, default=3, help="top-k for the transfer test (default 3)")
    ap.add_argument("--latex", action="store_true", help="also emit the LaTeX table")
    ap.add_argument("--json", action="store_true", help="print the full JSON to stdout")
    ap.add_argument("--self-check", action="store_true", help="run logic checks and exit")
    ap.add_argument("--out", help="where to write the JSON (default: alongside the first run)")
    args = ap.parse_args()

    if args.self_check:
        self_check()
        return 0
    if len(args.run_dirs) < 2:
        ap.error("at least two run_dirs are needed to compare (or use --self-check)")

    dirs = [Path(d) for d in args.run_dirs]
    for d in dirs:
        if not (d / "config.used.json").exists():
            print(f"! {d} has no config.used.json — not a fidelity run", file=sys.stderr)
            return 1

    res = analyze(dirs, k=args.k)
    if len([l for l in res["domains"] if res["domains"][l]["n"]]) < 2:
        print("! fewer than two runs had any classified simulator defect — nothing to compare",
              file=sys.stderr)
        return 1
    print_report(res)
    out = Path(args.out) if args.out else dirs[0] / "mechanism_transfer.json"
    out.write_text(json.dumps(res, indent=2, default=str))
    print(f"\nwrote {out}")
    if args.latex:
        print("\n" + latex(res))
    if args.json:
        print(json.dumps(res, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
