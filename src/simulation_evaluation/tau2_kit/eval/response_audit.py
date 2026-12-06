"""Response-scorer audit — is the RESPONSE fidelity metric itself trustworthy?

The companion to ``identity_check`` (which audits the STATE scorer). That one needs the real tau2
env to build a perfect sim; this one is **pure offline** over a run's dumped
``tasks/<id>/{real,sim}/responses.json``, so it can be run against any past run in seconds, with no
harness, no env and no LLM.

Five checks, each of which a correct scorer must pass:

1. **IDENTITY** — score each side against ITSELF. Must be F1 1.0 at both grains with 0 diverged
   calls. Anything less is the scorer manufacturing divergence that isn't there (the failure mode
   that would inflate every reported number).
2. **SYMMETRY** — swap real and sim. Recall and precision must swap exactly and F1 must not move.
   A break here means one side is privileged by the arithmetic.
3. **INVARIANTS** — rates in [0,1]; ``correct`` never exceeds either denominator; each reported
   rate equals correct ÷ its denominator; the four cell categories partition the cell count;
   an ``exact`` call scores 1.0 at field grain.
4. **POOLING** — call → task → run and the per-tool cross-cut must agree cell-for-cell and
   leaf-for-leaf. Levels that disagree would make "one metric, four levels" a lie.
5. **ALIGNMENT SENSITIVITY** — re-score the leaf grain with the STATE metric's keyless-list rule
   (``_leaf_map``'s canonical-sorted index) instead of this module's multiset, and report the delta.
   This is not pass/fail: it QUANTIFIES the leaf metric's one free parameter. Keep an eye on it —
   measured at ≤0.01 F1 on the 2026-08-04 runs; a large value would mean the reported leaf grade
   had become an artifact of the alignment heuristic.

Usage::

    python -m simulation_evaluation.tau2_kit.eval.response_audit --run <run_dir> [--run <dir> ...]

Exit code is non-zero if any of checks 1-4 fails.

**The absolute grades printed here will NOT match the run's reported grade, by design.** The audit
scores with an empty ``id_map`` so it depends on nothing but the dumped responses, whereas production
reuses the state diff's ``id_map`` to reconcile server-generated ids. Unreconciled ids read as
divergences, so audit F1 sits slightly below the reported F1 (e.g. leaf 0.9033 here vs 0.9075
reported on ``tau2-airline/2026-08-04-115958``). The audit tests the SCORER's properties — identity,
symmetry, invariants, pooling — not the run's score.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

from .response_diff import diff_responses, summarize_responses
from .state_diff import _canonical, _equal, _LEAF_MISS, _leaf_counts, _leaf_map

#: Volatile names ignored when scoring. Read per-skill in production (``volatile_field_names``);
#: hard-coded here so the audit stays dependency-free and identical across runs.
_VOL = frozenset({"created_at"})


def _load(task_dir: Path, side: str) -> Optional[list[dict[str, Any]]]:
    try:
        return json.loads((task_dir / side / "responses.json").read_text())
    except Exception:  # noqa: BLE001 — a missing/malformed capture just drops that task
        return None


def _task_dirs(run_dir: Path) -> list[Path]:
    d = run_dir / "tasks"
    return sorted((p for p in d.iterdir() if p.is_dir()), key=lambda p: (len(p.name), p.name)) if d.is_dir() else []


def _rates(correct: int, real: int, sim: int) -> tuple[float, float, float]:
    rec = correct / real if real else float("nan")
    pre = correct / sim if sim else float("nan")
    f1 = (2 * rec * pre / (rec + pre)) if (real and sim and (rec + pre)) else 0.0
    return rec, pre, f1


def _path_leaf(real: Any, sim: Any) -> tuple[int, int, int]:
    """Leaf counts under the STATE metric's rule: flatten to ``{path: scalar}``, keyless lists
    aligned by canonical-sorted index (``_leaf_map``) rather than as a multiset."""
    rm = _leaf_map(_canonical(real)) if real is not _LEAF_MISS else {}
    sm = _leaf_map(_canonical(sim)) if sim is not _LEAF_MISS else {}
    correct = sum(1 for p, v in rm.items() if p in sm and _equal(v, sm[p]))
    return correct, len(rm), len(sm)


def audit_run(run_dir: Path) -> tuple[list[str], list[str]]:
    """Audit one run dir. Returns ``(lines, failures)`` — report lines and hard failures."""
    lines: list[str] = []
    fails: list[str] = []
    tds = _task_dirs(run_dir)
    pairs = [(td, _load(td, "real"), _load(td, "sim")) for td in tds]
    pairs = [(td, r, s) for td, r, s in pairs if r is not None and s is not None]
    if not pairs:
        return [f"  no response captures under {run_dir}"], []

    # 1. IDENTITY — each side against itself.
    for side, idx in (("real", 1), ("sim", 2)):
        rows = [{"responses": diff_responses(p[idx], p[idx], _VOL, {})} for p in pairs]
        s = summarize_responses(rows)
        ok = s["score"]["f1"] == 1.0 and s["leaf"]["f1"] == 1.0 and s["calls_diverged"] == 0
        lines.append(f"  identity({side:4s})  field F1 {s['score']['f1']:.6f}  leaf F1 "
                     f"{s['leaf']['f1']:.6f}  diverged {s['calls_diverged']}   {'ok' if ok else 'FAIL'}")
        if not ok:
            fails.append(f"identity({side}) not perfect in {run_dir.name}")

    # 2. SYMMETRY — swapping sides swaps recall and precision.
    fwd = summarize_responses([{"responses": diff_responses(r, s, _VOL, {})} for _, r, s in pairs])
    rev = summarize_responses([{"responses": diff_responses(s, r, _VOL, {})} for _, r, s in pairs])
    for grain in ("score", "leaf"):
        d = max(abs(fwd[grain]["recall"] - rev[grain]["precision"]),
                abs(fwd[grain]["precision"] - rev[grain]["recall"]),
                abs(fwd[grain]["f1"] - rev[grain]["f1"]))
        lines.append(f"  symmetry({grain:5s}) max|swap delta| {d:.2e}   {'ok' if d < 1e-12 else 'FAIL'}")
        if not (d < 1e-12):
            fails.append(f"symmetry({grain}) broken in {run_dir.name}")

    # 3+4. INVARIANTS and POOLING, over the production scoring of this run.
    n = 0
    run_c = {"correct": 0, "wrong": 0, "missing": 0, "extra": 0}
    run_l = {"correct": 0, "real_leaves": 0, "sim_leaves": 0}
    for _, r, s in pairs:
        task = diff_responses(r, s, _VOL, {})
        tc = {k: 0 for k in run_c}
        tl = {k: 0 for k in run_l}
        for c in task["calls"]:
            sc, lf = c.get("score"), c.get("leaf")
            if not sc:
                continue
            cells = c.get("cells") or []
            n += 1
            if len(cells) != sum(sc[k] for k in run_c):
                fails.append(f"{run_dir.name} #{c['index']}: four-way split != cell count")
            for g, dk in ((sc, "real_cells"), (sc, "sim_cells"), (lf, "real_leaves"), (lf, "sim_leaves")):
                if g["correct"] > g[dk]:
                    fails.append(f"{run_dir.name} #{c['index']}: correct > {dk}")
            for g, dk in ((sc, "real_cells"), (lf, "real_leaves")):
                if g[dk] and abs(g["recall"] - g["correct"] / g[dk]) > 1e-12:
                    fails.append(f"{run_dir.name} #{c['index']}: recall != correct/{dk}")
            for g in (sc, lf):
                for k in ("recall", "precision", "f1"):
                    v = g[k]
                    if v == v and not (0.0 <= v <= 1.0):
                        fails.append(f"{run_dir.name} #{c['index']}: {k} out of [0,1]")
            # A byte-`exact` call is perfect at FIELD grain. Reads the strict BIT, not the verdict:
            # `exact` stopped being a verdict when those went two-way, and a merely `faithful` call
            # can legitimately score below 1.0 at this grain. NOT asserted at leaf grain either: a
            # response with no scalar leaves at all (both sides `[]`) has 0/0 → nan, correct not a bug.
            if c.get("exact") and not (sc["recall"] == 1.0 and sc["precision"] == 1.0):
                fails.append(f"{run_dir.name} #{c['index']}: exact but field rates != 1.0")
            for k in tc:
                tc[k] += sc[k]
            for k in tl:
                tl[k] += lf[k]
        for k in tc:
            if task["score"][k] != tc[k]:
                fails.append(f"{run_dir.name}: task {k} != sum(calls)")
            run_c[k] += tc[k]
        for k in tl:
            if task["leaf"][k] != tl[k]:
                fails.append(f"{run_dir.name}: task leaf {k} != sum(calls)")
            run_l[k] += tl[k]
    for k in run_c:
        if fwd["score"][k] != run_c[k]:
            fails.append(f"{run_dir.name}: run {k} != sum(tasks)")
        if sum(v["score"][k] for v in fwd["per_tool"].values()) != run_c[k]:
            fails.append(f"{run_dir.name}: per_tool {k} != run")
    for k in run_l:
        if sum(v["leaf"][k] for v in fwd["per_tool"].values()) != run_l[k]:
            fails.append(f"{run_dir.name}: per_tool leaf {k} != run")
    lines.append(f"  invariants+pooling over {n} calls   "
                 f"{'ok' if not fails else str(len(fails)) + ' FAIL'}")

    # 5. ALIGNMENT SENSITIVITY — quantify the leaf metric's one free parameter (not pass/fail).
    mc = mr = ms = pc = pr = ps = 0
    for _, r, s in pairs:
        for c in diff_responses(r, s, _VOL, {})["calls"]:
            for cell in (c.get("cells") or []):
                rv = _LEAF_MISS if cell["cat"] == "extra" else cell.get("real")
                sv = _LEAF_MISS if cell["cat"] == "missing" else cell.get("sim")
                a, b, cc = _leaf_counts(rv, sv)
                mc, mr, ms = mc + a, mr + b, ms + cc
                a, b, cc = _path_leaf(rv, sv)
                pc, pr, ps = pc + a, pr + b, ps + cc
    m, p = _rates(mc, mr, ms), _rates(pc, pr, ps)
    lines.append(f"  leaf alignment sensitivity: multiset F1 {m[2]:.4f} vs sorted-index F1 "
                 f"{p[2]:.4f}   delta {p[2] - m[2]:+.4f}")
    lines.append(f"     (informational — the keyless-list rule is the leaf metric's only free "
                 f"parameter; a large delta means the grade is an artifact of it)")
    return lines, fails


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Audit the response-fidelity scorer over captured runs.")
    ap.add_argument("--run", "-r", action="append", required=True, metavar="DIR",
                    help="fidelity run directory (repeatable)")
    args = ap.parse_args(argv)
    all_fails: list[str] = []
    for rd in args.run:
        run_dir = Path(rd)
        print(f"\n{run_dir}")
        lines, fails = audit_run(run_dir)
        for ln in lines:
            print(ln)
        all_fails += fails
    print()
    if all_fails:
        print(f"AUDIT FAILED — {len(all_fails)} problem(s):")
        for f in all_fails[:20]:
            print(f"   {f}")
        return 1
    print("AUDIT PASSED — identity, symmetry, invariants and pooling all clean.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
