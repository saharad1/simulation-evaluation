#!/usr/bin/env python3
"""Pass criteria for one row of the telecom smoke sheet (scripts/telecom/smoke_all.sh).

    smoke_check.py fid      <out-dir> --n 3 [--solve-real 3]   # just fid telecom smoke [<cond>]
    smoke_check.py fid_pay  <out-dir>                          # just fid telecom smoke_pay
    smoke_check.py run      <run-dir> --n 4                    # just exp runs/{sim,real} telecom_smoke
    smoke_check.py agree    <sim-cell> <real-cell> --n 4       # just agree tau2-telecom smoke
    smoke_check.py abl      <skill> full=<dir> minimal_skill=<dir> ...   # just abl-report <skill>

Prints one line, ``PASS <headline>`` or ``FAIL <reason>``, and exits 0 / 1. Reads only the JSON the
pipelines already write (results.json, step files, behavior.json) and reuses the readers the
reports use (ablation/report.py's run resolution, agreement/outcome.py's per-task success), so a
check cannot disagree with the report it vouches for. No HTML is parsed — only its presence checked.

What each check proves, and what it deliberately does NOT require:
  fid      every task scored, the real control solved them, the HTML report exists. Sim success
           is a measurement, not a criterion.
  fid_pay  the payment path: real solved; sim graded (not a pipeline error); and the write-back
           happened — every bill the real run paid is ``Paid`` in the sim's final state. The sim
           may still fail the task (the generated schema rejects resume_line's null — a finding).
  run      every task finished with a grade (reward_info with env_assertions, no grading_error,
           no infrastructure-class termination) and the transcripts carry customer tool calls.
           Customer calls are required across the run, not per task: an agent that never asks the
           customer to touch the phone is agent behaviour, not a pipeline fault.
  agree    both legs graded on every task, compare/behavior outputs present,
           behavior.json ``unscored_outcome == []``.
  abl      the newest run per condition (what ``abl-report <skill>`` tabulates) is exactly this
           sheet's run for each of the four conditions — a stale or foreign run in a row fails.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

SCRIPTS = Path(__file__).resolve().parents[1]

#: Terminations that mean the run never really happened — the task is not "finished".
_BROKEN_TERMINATIONS = {"infrastructure_error", "agent_error", "user_error", "unexpected_error"}


@dataclass
class Result:
    ok: bool
    detail: str


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _read(path: Path) -> Optional[Any]:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _frac(k: Any, n: Any) -> str:
    return f"{k}/{n}"


# --- fidelity ------------------------------------------------------------------------------------

def check_fid(out: Path, n: int, solve_real: Optional[int]) -> Result:
    d = _read(Path(out) / "results.json")
    if d is None:
        return Result(False, f"no readable results.json in {out}")
    s = d.get("summary") or {}
    n_tasks, scored, sr, ss = (s.get("n_tasks"), s.get("n_scored"), s.get("solve_real"),
                               s.get("solve_sim"))
    head = (f"scored {_frac(scored, n_tasks)}, solve_real {_frac(sr, n_tasks)}, "
            f"solve_sim {_frac(ss, n_tasks)}, sim_state_invalid {s.get('n_sim_state_invalid')}")
    problems = []
    if n_tasks != n:
        problems.append(f"n_tasks {n_tasks} != {n}")
    if scored != n:
        problems.append(f"scored {scored}/{n}")
    if solve_real is not None and sr != solve_real:
        problems.append(f"solve_real {sr} != {solve_real}")
    if not (Path(out) / "results.html").exists():
        problems.append("results.html missing")
    return Result(not problems, head if not problems else "; ".join(problems) + f" [{head}]")


def _bill_status(state: Any) -> dict[str, Any]:
    bills = (state or {}).get("bills") or []
    items = bills.values() if isinstance(bills, dict) else bills
    return {str(b.get("bill_id")): b.get("status") for b in items if isinstance(b, dict)}


def check_fid_pay(out: Path) -> Result:
    base = check_fid(out, n=1, solve_real=1)
    if not base.ok:
        return base
    d = _read(Path(out) / "results.json") or {}
    row = (d.get("rows") or [{}])[0]
    grade_sim = row.get("grade_sim")
    if row.get("sim_error") or not isinstance(grade_sim, dict) or grade_sim.get("reward") is None:
        return Result(False, f"sim not graded (sim_error={row.get('sim_error')!r}) [{base.detail}]")
    notes = []
    for t in sorted(p for p in (Path(out) / "tasks").glob("*") if p.is_dir()):
        real0 = _bill_status(_read(t / "real" / "step-00.json"))
        real1 = _bill_status(_read(t / "real" / "step-01.json"))
        sim1 = _bill_status(_read(t / "sim" / "step-01.json"))
        paid = sorted(b for b, st in real1.items() if st == "Paid" and real0.get(b) != "Paid")
        if not paid:
            return Result(False, f"real run paid no bill in {t.name} — nothing to write back")
        missing = [f"{b}={sim1.get(b)!r}" for b in paid if sim1.get(b) != "Paid"]
        if missing:
            return Result(False, f"write-back missing: sim final {', '.join(missing)} "
                                 f"(real paid {', '.join(paid)})")
        notes.append(f"write-back {','.join(paid)} Paid on sim")
    if not notes:
        return Result(False, f"no task dirs under {out}/tasks")
    return Result(True, f"{base.detail}; sim reward {grade_sim.get('reward')}; {'; '.join(notes)}")


# --- agent runs ----------------------------------------------------------------------------------

def _sims(cell: Path) -> Optional[list[dict[str, Any]]]:
    d = _read(Path(cell) / "results.json")
    return None if d is None else (d.get("simulations") or [])


def _graded_problems(s: dict[str, Any], need_env: bool) -> list[str]:
    tid = str(s.get("task_id"))[:40]
    out = []
    ge = (s.get("info") or {}).get("grading_error") if isinstance(s.get("info"), dict) else None
    if ge:
        out.append(f"{tid}: grading_error {' '.join(str(ge).split())[:100]}")
    ri = s.get("reward_info")
    if not ri:
        out.append(f"{tid}: no reward_info")
    elif need_env and not ri.get("env_assertions"):
        out.append(f"{tid}: no env_assertions")
    if s.get("termination_reason") in _BROKEN_TERMINATIONS:
        out.append(f"{tid}: {s['termination_reason']}")
    return out


def _customer_calls(s: dict[str, Any]) -> int:
    return sum(len(m.get("tool_calls") or []) for m in s.get("messages") or []
               if m.get("role") == "user")


def check_run(cell: Path, n: int) -> Result:
    sims = _sims(cell)
    if sims is None:
        return Result(False, f"no readable results.json in {cell}")
    problems = [p for s in sims for p in _graded_problems(s, need_env=True)]
    finished = sum(1 for s in sims if not _graded_problems(s, need_env=True))
    rewards = [(s.get("reward_info") or {}).get("reward") for s in sims]
    cust = [_customer_calls(s) for s in sims]
    terms = sorted({str(s.get("termination_reason")) for s in sims})
    head = (f"finished {finished}/{n}, reward {sum(1 for r in rewards if r == 1.0)}/{n}, "
            f"customer calls per task {cust}, terminations {terms}")
    if len(sims) != n:
        problems.insert(0, f"{len(sims)}/{n} tasks in results.json")
    if not any(cust):
        problems.append("no customer tool calls in any transcript")
    return Result(not problems, head if not problems else "; ".join(problems) + f" [{head}]")


# --- agreement -----------------------------------------------------------------------------------

def check_agree(sim_cell: Path, real_cell: Path, n: int) -> Result:
    outcome = _load_module("agreement_outcome", SCRIPTS / "agreement" / "outcome.py")
    problems, heads = [], []
    for leg, cell in (("sim", sim_cell), ("real", real_cell)):
        sims = _sims(cell)
        if sims is None:
            problems.append(f"{leg}: no readable results.json")
            continue
        succ = outcome.cell_success(Path(cell))
        graded = [v for v in succ.values() if v is not None]
        heads.append(f"{leg} {len(graded)}/{n} graded, success {sum(graded)}/{n}")
        if len(sims) != n or len(graded) != n:
            problems.append(f"{leg}: {len(sims)} tasks, {len(graded)} graded (want {n})")
        problems += [f"{leg}: {p}" for s in sims for p in _graded_problems(s, need_env=False)]
    for f in ("compare.json", "compare.html", "behavior.json", "behavior.html"):
        if not (Path(sim_cell) / f).exists():
            problems.append(f"{f} missing in sim cell")
    beh = _read(Path(sim_cell) / "behavior.json") or {}
    for key in ("unscored_outcome", "errored", "unpaired"):
        if beh.get(key):
            problems.append(f"behavior.json {key} = {beh[key]}")
    if "unscored_outcome" not in beh:
        problems.append("behavior.json has no unscored_outcome")
    head = "; ".join(heads) + "; unscored_outcome []"
    return Result(not problems, head if not problems else "; ".join(problems))


# --- ablation report -----------------------------------------------------------------------------

def check_abl(skill: str, expected: dict[str, Path], artifacts: Optional[Path] = None) -> Result:
    report = _load_module("ablation_report", SCRIPTS / "ablation" / "report.py")
    if artifacts is not None:
        report.ARTIFACTS = Path(artifacts)
    rows = [r for r in (report.load(d) for d in report.resolve_args([skill])) if r]
    newest = {r["condition"]: Path(r["dir"]).resolve() for r in rows}
    problems = []
    for cond, want in expected.items():
        got = newest.get(cond)
        if got is None:
            problems.append(f"{cond}: not in the report")
        elif got != Path(want).resolve():
            problems.append(f"{cond}: report shows {got.name}, sheet ran {Path(want).name}")
    head = "report rows " + ", ".join(f"{c}={newest[c].name}" for c in expected if c in newest)
    return Result(not problems, head if not problems else "; ".join(problems))


# --- CLI -----------------------------------------------------------------------------------------

def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="kind", required=True)
    p = sub.add_parser("fid")
    p.add_argument("out")
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--solve-real", type=int)
    p = sub.add_parser("fid_pay")
    p.add_argument("out")
    p = sub.add_parser("run")
    p.add_argument("out")
    p.add_argument("--n", type=int, required=True)
    p = sub.add_parser("agree")
    p.add_argument("sim_cell")
    p.add_argument("real_cell")
    p.add_argument("--n", type=int, required=True)
    p = sub.add_parser("abl")
    p.add_argument("skill")
    p.add_argument("expected", nargs="+", help="condition=<run dir>")
    a = ap.parse_args(argv)

    if a.kind == "fid":
        r = check_fid(Path(a.out), a.n, a.solve_real)
    elif a.kind == "fid_pay":
        r = check_fid_pay(Path(a.out))
    elif a.kind == "run":
        r = check_run(Path(a.out), a.n)
    elif a.kind == "agree":
        r = check_agree(Path(a.sim_cell), Path(a.real_cell), a.n)
    else:
        exp = dict(e.split("=", 1) for e in a.expected)
        r = check_abl(a.skill, {k: Path(v) for k, v in exp.items()})
    print(("PASS " if r.ok else "FAIL ") + r.detail)
    return 0 if r.ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
