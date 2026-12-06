#!/usr/bin/env python3
"""Assemble the ablation comparison into one table (+ LaTeX).

Reads the ``results.json`` of each run tagged by ``scripts/fidelity/run.sh`` and prints the
paper-facing comparison over the three current conditions (docs/plans/20-ablation-redesign.md):

    full           store on,  full compiled skill   the method
    minimal_skill  store on,  shapes only           the ablation — isolates the CONTRACT
    spec_only      store off, raw OpenAPI           the baseline — prior-art floor

Response fidelity is comparable across all three; state fidelity is reported ONLY where the state
store was enabled, i.e. `full` and `minimal_skill`.

    just abl-report <skill>              # newest run of each condition — the current grid
    just abl-report <skill> --all        # every run of every condition
    just abl-report <skill> --latex      # the paper table
    python3 scripts/ablation/report.py <dir> ...   # explicit run / condition dirs

A skill name is the normal way to call this: runs are timestamped, and typing a stamp to read the
run you just produced is friction with no upside.

THE ONE RULE THIS SCRIPT ENFORCES
    With ``state=off`` the simulator holds no world, so there is no final state to diff. The
    eval still writes state numbers for such a run (it reads the harness's state endpoint,
    which answers with an empty world), and those numbers look like catastrophic failure —
    recall 0, precision nan. Reporting them as fidelity would be a strawman: the condition
    did not fail to reproduce the state, it was never asked to hold one. They are printed as
    ``n/a (no state)`` and are never emitted into LaTeX.

Response fidelity has no such caveat, which is exactly why it is the comparison axis: both
sides replay the same gold sequence, so returns align by index whether or not a world exists.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Optional

# Display order = the argument's story: the method, then the one ablation, then the baseline. Not
# alphabetical, so the table reads as an argument rather than a list. See docs/plans/20.
#
# `minimal_skill` keeps the STORE and strips only the compiled contract, so it is the one condition
# comparable to `full` on both metrics. `spec_only` has no store and is response-only.
# The old no_state/no_skill cells are retained for reading ARCHIVED runs only — each changed two
# variables at once (store AND data; contract AND response-shape description), so their gaps were
# unattributable. They are not produced any more.
ORDER = ["full", "minimal_skill", "bare_skill", "null_skill", "spec_only", "no_state", "no_skill"]
LABEL = {
    "full": ("Full method", "on", "on"),
    "minimal_skill": ("-- behaviour (shape kept)", "red", "on"),
    "bare_skill": ("-- behaviour + shape", "bare", "on"),
    "null_skill": ("-- all content (floor)", "null", "on"),
    "spec_only": ("Spec only (ToolEmu-style)", "off", "off"),
    "no_state": ("[archived] -- state store", "on", "off"),
    "no_skill": ("[archived] -- skill", "off", "on"),
}
#: Conditions the grid is complete WITHOUT. Archived cells must not make a current grid read partial.
#: The two skill-variant rows are a LADDER — bare_skill's cut is a superset of minimal_skill's — so a
#: grid missing the middle rung is reported partial rather than silently read as a two-point result.
CURRENT = ("full", "minimal_skill", "bare_skill", "null_skill", "spec_only")


def _fmt(x: Any) -> str:
    """Rate as .3f, with nan rendered as n/a — never as 0.000, which reads as a measurement."""
    if x is None:
        return "--"
    if isinstance(x, float) and x != x:
        return "n/a"
    return f"{x:.3f}"


def load(run_dir: str) -> Optional[dict[str, Any]]:
    p = Path(run_dir) / "results.json"
    if not p.exists():
        print(f"  ! no results.json in {run_dir}", file=sys.stderr)
        return None
    d = json.loads(p.read_text())
    abl = (d.get("config") or {}).get("ablation") or {}
    if not abl:
        # An untagged run is almost certainly a normal full-method run, but guessing that
        # would silently mislabel a baseline as the method it is meant to be compared against.
        print(f"  ! {run_dir} carries no ablation tag — skipping (re-run via `just fid`)",
              file=sys.stderr)
        return None
    s = d.get("summary") or {}
    r = d.get("response_summary") or {}
    leaf = r.get("leaf") or {}
    score = r.get("score") or {}
    return {
        "dir": run_dir,
        "condition": abl.get("condition", "?"),
        "state_on": bool(abl.get("state")),
        "skill_on": bool(abl.get("skill")),
        # The stamp of the invocation that produced this run. Conditions sharing a stamp were run
        # together; differing stamps mean the grid was assembled from separate invocations.
        "sweep": abl.get("sweep"),
        "domain": (d.get("config") or {}).get("domain"),
        "skill": (d.get("config") or {}).get("skill"),
        # STATE (only meaningful with state=on — see module docstring)
        "n_touched": s.get("n_touched_tasks"),
        "tasks_faithful": s.get("tasks_faithful"),
        "state_leaf_r": s.get("micro_leaf_recall"),
        "state_leaf_p": s.get("micro_leaf_precision"),
        "entity_r": s.get("micro_entity_recall"),
        "entity_p": s.get("micro_entity_precision"),
        # RESPONSE (comparable across every condition)
        "calls": r.get("total_calls"),
        "calls_faithful": r.get("calls_faithful"),
        "calls_diverged": r.get("calls_diverged"),
        "calls_empty": r.get("calls_empty"),
        "resp_field_r": score.get("recall"),
        "resp_field_p": score.get("precision"),
        "resp_leaf_r": leaf.get("recall"),
        "resp_leaf_p": leaf.get("precision"),
        **_read_write_split(d),
    }


#: Tool-name substrings that mark a WRITE. Matched on the tool name because that is what the
#: response rows carry; the authoritative write set is tau2's own ``tool_type``, which the eval
#: already uses for task selection (``writes_only``). Kept here as a display-only heuristic — it
#: decides which ROW a call is printed in, never whether it is scored.
_WRITE_HINTS = ("modify", "cancel", "return", "exchange", "book", "send", "update", "refuel",
                "enable", "disable", "suspend", "resume", "transfer")


def _read_write_split(d: dict[str, Any]) -> dict[str, Any]:
    """Faithful-call counts and write-only leaf recall, split by read vs write.

    Recomputed from ``rows`` rather than read from a summary field: the eval pools every call into
    one response score, and that pooled number cannot show a contract effect (see the split table's
    comment). Every call lands in exactly one of the two buckets, so the two rows still account for
    the whole corpus.
    """
    rc = rf = wc = wf = 0
    w_correct = w_real = 0
    for row in d.get("rows") or []:
        for c in ((row.get("responses") or {}).get("calls") or []):
            tool = c.get("tool") or ""
            is_write = any(h in tool for h in _WRITE_HINTS)
            faithful = c.get("verdict") == "faithful"
            if is_write:
                wc += 1
                wf += faithful
                lf = c.get("leaf") or {}
                w_correct += lf.get("correct") or 0
                w_real += lf.get("real_leaves") or 0
            else:
                rc += 1
                rf += faithful
    return {
        "read_calls": rc, "read_faithful": rf,
        "write_calls": wc, "write_faithful": wf,
        "write_leaf_r": (w_correct / w_real) if w_real else None,
    }


ARTIFACTS = Path(__file__).resolve().parents[2] / "artifacts" / "taubench"


def resolve_args(args: list[str], want_all: bool = False) -> list[str]:
    """Turn what the user typed into a list of condition directories.

    Accepts, in order of how often it is actually useful:
      * a SKILL name  -> the newest run of each condition (ablation/<condition>/<stamp>/)
      * any directory -> every finished run beneath it
      * a run dir     -> used as given
    Resolving "newest" here is what keeps the timestamps from becoming something you type. With
    ``want_all``, every run of every condition is returned instead of just the newest.
    """
    # Explicit paths win: a run dir is used as given; any other directory is expanded one level
    # (a condition dir holding stamps, or an ablation root holding conditions).
    if any(Path(a).exists() for a in args):
        out: list[str] = []
        for a in args:
            p = Path(a)
            if (p / "results.json").exists():
                out.append(a)  # named outright: honoured even if quarantined
            elif p.is_dir():
                # Expanding a directory must not sweep in quarantined runs — see the stamp-name
                # guard below. Naming one directly still works.
                out.extend(
                    str(f.parent)
                    for f in sorted(p.rglob("results.json"))
                    if f.parent.name[:4].isdigit()
                )
        return out

    # Otherwise treat the argument as a skill name: layout is ablation/<condition>/<stamp>/, so
    # the newest run OF EACH CONDITION is what forms the current grid. Conditions are independent
    # here — you may have run `full` today and `spec_only` last week — which is exactly why the
    # report warns when the runs it assembled do not share a stamp.
    skill = args[0]
    # One tree per skill: <skill>/evals/fidelity/<condition>/<stamp>/. A `full` run and an ordinary
    # fidelity run are the same measurement — `full` is the method, the rest are ablations of it —
    # so there is no separate ablation/ tree to look in.
    #
    # But the skill-swap conditions run against a VARIANT skill (`minimal_skill` attaches
    # `<skill>-minskill`), and a run is filed under the skill that served it. So the grid for
    # `tau2-retail` is spread over `tau2-retail`, `tau2-retail-minskill`, `tau2-retail-bareskill`.
    # Globbing the sibling dirs is deliberately suffix-AGNOSTIC: harness_grid.sh owns the suffix
    # list, and a hardcoded copy here would silently drop a condition the day one is added.
    # A generation directory holds the parent's own runs AND `ablations/<variant>/` for every cut
    # from that draw, so one rglob over `<skill>*` reaches the whole ladder wherever it sits:
    # nested under a generation, or as a pre-nesting sibling directory.
    roots = [
        d
        for parent in sorted(ARTIFACTS.glob(f"{skill}*"))
        for d in [parent / "evals" / "fidelity", *sorted(parent.glob("ablations/*/evals/fidelity"))]
    ]
    roots = [r for r in roots if r.is_dir()]
    if not roots:
        print(f"no ablation runs for {skill!r} (looked in {ARTIFACTS / skill}*)", file=sys.stderr)
        return []
    out: list[str] = []
    for cond in ORDER:
        # A condition normally lives under exactly one root, but pool across all of them and take
        # the newest by stamp — not the newest per root, which would list one condition twice.
        cdirs = [r / cond for r in roots if (r / cond).is_dir()]
        # Only STAMP-NAMED runs are eligible. The quarantine prefixes (`SUPERSEDED-`, `INVALID-`,
        # `PREFIX-`) sort AFTER digits in ASCII, so an unfiltered max() hands "newest" to a run that
        # was explicitly retired — on 2026-08-23 that put a pre-fix parent's run in the table. The
        # filter must be inside the pick, not after it, or the good run has already lost. Same guard
        # as paired_bootstrap.resolve_runs.
        runs = sorted(
            (
                d
                for c in cdirs
                for d in c.iterdir()
                if d.name[:4].isdigit() and (d / "results.json").exists()
            ),
            key=lambda d: d.name,
            reverse=True,
        )
        if not runs:
            continue
        out.extend(str(r) for r in (runs if want_all else runs[:1]))
    if not out:
        print(f"no finished runs under {', '.join(str(r) for r in roots)}", file=sys.stderr)
    else:
        print(f"# {skill}: {'all runs' if want_all else 'newest run per condition'}", file=sys.stderr)
    return out


#: Every skill-variant suffix harness_grid.sh's CONDITIONS attaches (test_report.py checks the two
#: lists agree). Missing one made the "runs span multiple skills" warning fire on a correct grid.
VARIANT_SUFFIXES = ("-minskill", "-bareskill", "-nullskill", "-noschema", "-fullnoschema", "-behav")


def base_skill(name: Any) -> Any:
    """``tau2-retail-minskill`` → ``tau2-retail``: the parent a skill-variant condition ablates."""
    s = str(name)
    for suffix in VARIANT_SUFFIXES:
        if s.endswith(suffix):
            return s[: -len(suffix)]
    return name


def _completeness_warnings(rows: list[dict[str, Any]]) -> list[str]:
    """Say plainly when the set of runs is not a full grid, or spans more than one sweep.

    A partial grid is a legitimate thing to LOOK at — you might deliberately run two cells — but it
    must not look like a finished comparison. The dangerous case is silent: point the report at one
    condition's directory and it prints a tidy one-row table headed "Ablation grid", which reads as
    a result rather than as a fragment.

    Mixed sweeps are reported separately because conditions from different sweeps are not strictly
    comparable — corpus, model and code may all differ between them, so a gap between them is not
    attributable to the ablation.
    """
    out: list[str] = []
    present = {r["condition"] for r in rows}
    # Completeness is judged against CURRENT only: an archived no_state/no_skill run showing up does
    # not make a grid more complete, and its absence must not make a current grid read partial.
    missing = [c for c in CURRENT if c not in present]
    if missing:
        n = len(present & set(CURRENT))
        out.append(f"PARTIAL grid — {n}/{len(CURRENT)} conditions present (missing: "
                   f"{', '.join(missing)}). A fragment of the comparison, not the comparison.")
    archived = sorted(present - set(CURRENT))
    if archived:
        out.append(f"ARCHIVED conditions in this table ({', '.join(archived)}) — each changed two "
                   f"variables at once, so their gaps are not attributable. See docs/plans/20.")
    # A sweep name is absent on default-path runs, so `None` is itself a value here: mixing named
    # and unnamed runs is exactly as suspect as mixing two named ones.
    sweeps = {r.get("sweep") for r in rows}
    if len(sweeps) > 1:
        named = ", ".join(sorted(s or "(default)" for s in sweeps))
        out.append(f"MIXED sweeps — runs span {len(sweeps)} sweeps ({named}). Corpus, model and "
                   f"code may differ between them, so differences are NOT attributable to the ablation.")
    return out


def print_axes(rows: list[dict[str, Any]]) -> None:
    """State which comparison each condition supports, before showing any numbers.

    The grid mixes conditions that are scoreable on different axes, and that is the single easiest
    thing to get wrong when reading it: response fidelity is defined everywhere (both sides replay
    the same gold calls), state fidelity only where a store exists. Printing the matrix first means
    the reader never has to infer it from a row of dashes.
    """
    print("\nCOMPARISON AXES")
    print(f"  {'condition':<26} {'skill':>5} {'state':>5}   {'responses':>9}  {'state diff':>10}")
    print("  " + "-" * 62)
    for r in rows:
        lbl, sk, st = LABEL.get(r["condition"], (r["condition"], "?", "?"))
        print(f"  {lbl:<26} {sk:>5} {st:>5}   {'yes':>9}  {('yes' if r['state_on'] else 'n/a'):>10}")


def print_text(rows: list[dict[str, Any]]) -> None:
    print("\nRESPONSE FIDELITY — comparable across all conditions")
    print("(both sides replay the same gold call sequence, so returns align by index)\n")
    hdr = (f"  {'condition':<26} {'skill':>5} {'state':>5} {'calls':>6} {'faith':>6} {'empty':>6} "
           f"{'field R/P':>15} {'leaf R/P':>15}")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for r in rows:
        lbl, sk, st = LABEL.get(r["condition"], (r["condition"], "?", "?"))
        print(f"  {lbl:<26} {sk:>5} {st:>5} {r['calls'] or 0:>6} {r['calls_faithful'] or 0:>6} "
              f"{r['calls_empty'] if r['calls_empty'] is not None else '-':>6} "
              f"{_fmt(r['resp_field_r']) + '/' + _fmt(r['resp_field_p']):>15} "
              f"{_fmt(r['resp_leaf_r']) + '/' + _fmt(r['resp_leaf_p']):>15}")

    # READ vs WRITE split. The pooled row above cannot discriminate between conditions: ~2/3 of the
    # gold calls in a write-bearing task set are the reads that lead up to the write (find user ->
    # get order -> modify), and a read is "look it up in the store and echo it", which every
    # store-on condition does about equally well. Pooling them dilutes any contract effect by 3x.
    #
    # This is a presentation split, not a filter — every call is still counted, just grouped. The
    # write rows are where a contract can matter, so that is where the comparison should be read.
    if any(r.get("read_calls") for r in rows):
        print("\n  same calls, split by kind — WRITE is where a contract can matter")
        sub = f"  {'condition':<26} {'READ faith':>14} {'WRITE faith':>14}  {'WRITE leaf R':>12}"
        print(sub)
        print("  " + "-" * (len(sub) - 2))
        for r in rows:
            lbl = LABEL.get(r["condition"], (r["condition"],))[0]
            rc, rf = r.get("read_calls") or 0, r.get("read_faithful") or 0
            wc, wf = r.get("write_calls") or 0, r.get("write_faithful") or 0
            rs = f"{rf}/{rc} ({rf / rc:.3f})" if rc else "--"
            ws = f"{wf}/{wc} ({wf / wc:.3f})" if wc else "--"
            print(f"  {lbl:<26} {rs:>14} {ws:>14}  {_fmt(r.get('write_leaf_r')):>12}")

    print("\nSTATE FIDELITY — only where a state store exists")
    print("(a condition without a store has no final state to diff — that is not a score of 0)\n")
    hdr2 = (f"  {'condition':<26} {'n':>4} {'faithful':>9} {'entity R/P':>15} {'leaf R/P':>15}")
    print(hdr2)
    print("  " + "-" * (len(hdr2) - 2))
    for r in rows:
        lbl = LABEL.get(r["condition"], (r["condition"],))[0]
        if not r["state_on"]:
            # The whole point: absence of a world is not a failure to reproduce one.
            print(f"  {lbl:<26} {'--':>4} {'n/a (no state — nothing to diff)':>9}")
            continue
        print(f"  {lbl:<26} {r['n_touched'] or 0:>4} "
              f"{str(r['tasks_faithful']) + '/' + str(r['n_touched']):>9} "
              f"{_fmt(r['entity_r']) + '/' + _fmt(r['entity_p']):>15} "
              f"{_fmt(r['state_leaf_r']) + '/' + _fmt(r['state_leaf_p']):>15}")
    print()


def print_latex(rows: list[dict[str, Any]]) -> None:
    """Emit the response-fidelity table only — the one axis every condition can be scored on."""
    print(r"\begin{table}[t]")
    print(r"\centering\small")
    print(r"\begin{tabular}{lccrrcc}")
    print(r"\toprule")
    print(r"Condition & Skill & State & Calls & Empty & Field R\,/\,P & Leaf R\,/\,P \\")
    print(r"\midrule")
    for r in rows:
        lbl, sk, st = LABEL.get(r["condition"], (r["condition"], "?", "?"))
        f = lambda x: _fmt(x).lstrip("0") if isinstance(x, float) and x == x else _fmt(x)  # noqa: E731
        print(f"{lbl} & {sk} & {st} & {r['calls'] or 0} & "
              f"{r['calls_empty'] if r['calls_empty'] is not None else '--'} & "
              f"{f(r['resp_field_r'])}\\,/\\,{f(r['resp_field_p'])} & "
              f"{f(r['resp_leaf_r'])}\\,/\\,{f(r['resp_leaf_p'])} \\\\")
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\caption{Component ablation over tool returns. The simulator's two components --- the "
          r"compiled skill and the session-scoped state store --- are toggled independently; the "
          r"last row, given the API specification alone, is a ToolEmu-style emulator. Response "
          r"fidelity is the comparison axis because it is defined for every condition: both sides "
          r"replay the same gold call sequence, so returns align one-to-one by index. State "
          r"fidelity is reported only for the state-enabled conditions, since a simulator without "
          r"a persistent world has no final state to compare.}")
    print(r"\label{tab:ablation}")
    print(r"\end{table}")


def main(argv: list[str]) -> int:
    args = [a for a in argv[1:] if not a.startswith("--")]
    latex = "--latex" in argv
    if not args:
        print(__doc__)
        return 2
    dirs = resolve_args(args, want_all="--all" in argv)
    if not dirs:
        return 1
    rows = [r for r in (load(a) for a in dirs) if r]
    if not rows:
        print("no tagged runs found", file=sys.stderr)
        return 1
    rows.sort(key=lambda r: ORDER.index(r["condition"]) if r["condition"] in ORDER else 99)

    # Compare BASE skills, not skill names: the skill-swap conditions legitimately run against
    # `<skill>-minskill` / `-bareskill`, which is the ablation itself, not a domain change. What
    # must stay fixed is the domain — so strip the variant suffix before checking, or the warning
    # fires on every correct grid and is learned to be ignored.
    doms = {base_skill(r.get("skill")) for r in rows}
    if len(doms) > 1:
        # Conditions differing in domain are not an ablation, they are separate experiments.
        print(f"WARNING: runs span multiple skills {doms} — an ablation must hold the domain "
              f"fixed. Compare within one skill.", file=sys.stderr)

    warnings = _completeness_warnings(rows)
    for w in warnings:
        print(f"WARNING: {w}", file=sys.stderr)

    complete = {r["condition"] for r in rows} >= set(CURRENT)
    if latex and not complete and "--force" not in argv:
        # A partial grid typeset into the paper is the failure this guard exists to prevent: the
        # table would carry the full caption ("the two components are toggled independently")
        # while showing only some of the cells that sentence describes. Text output stays
        # available — it is for looking, not for publishing.
        print("refusing to emit LaTeX for a partial grid (missing: "
              f"{', '.join(c for c in ORDER if c not in {r['condition'] for r in rows})}).\n"
              "Run the remaining conditions, or pass --force if you really mean to typeset a "
              "subset — and then say so in the caption.", file=sys.stderr)
        return 1

    if latex:
        print_latex(rows)
    else:
        head = "Ablation grid" if complete else "Ablation grid (PARTIAL)"
        print(f"\n{head} — skill={sorted(d for d in doms if d)}")
        print_axes(rows)
        print_text(rows)
        if complete:
            print("Re-run with --latex for the paper table.\n")
        else:
            print("Complete the grid before typesetting; --latex is blocked while cells are missing.\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
