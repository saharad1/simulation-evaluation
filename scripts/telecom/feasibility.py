#!/usr/bin/env python3
"""Telecom feasibility: replay gold actions on the real env and against a sim backend, compare.

    uv run --extra explore python scripts/telecom/feasibility.py --skill tau2-telecom_<stamp> \
        [--real-only] [--backend harness|perfect] [--ids ID ...] [--url URL]
    uv run --extra explore python scripts/telecom/feasibility.py --self-check
    uv run --extra explore python scripts/telecom/feasibility.py --rescore DIR [--out NEWDIR]

Writes artifacts/taubench/telecom/feasibility/<stamp>/{summary.json,tasks/<id>/{real,sim,compare}.json}.
The harness URL comes from --url or SIM_MCP_URL (live telecom harness: http://localhost:8096/mcp/sse).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from collections import Counter
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from simulation_evaluation.tau2_kit.eval.state_transform import skill_dir  # noqa: E402
from simulation_evaluation.tau2_kit.eval.response_diff import diff_call, diff_responses, summarize_responses  # noqa: E402
from simulation_evaluation.tau2_kit.telecom.replay import (  # noqa: E402
    Mapping,
    ReplayResult,
    Step,
    harness_mapping,
    replay_real,
    replay_sim,
    unscored_reason,
)
from simulation_evaluation.tau2_kit.telecom.sim_backend import HarnessBackend, HarnessError, PerfectSimBackend  # noqa: E402
from simulation_evaluation.tau2_kit.telecom.tasks import SMOKE_IDS, base_tasks  # noqa: E402

DEFAULT_SKILL = "tau2-telecom_261022-073958"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def answers_equal(a: str, b: str) -> bool:
    """Whole-call faithful verdict from the repo's response_diff (envelope unwrapped, numbers coerced)."""
    return diff_call(a, b)["verdict"] == "faithful"


def load_result(path: Path) -> ReplayResult:
    d = json.loads(path.read_text())
    d["steps"] = [Step(**s) for s in d["steps"]]
    return ReplayResult(**d)


def state_diff(real_final: dict, sim_final: dict, modeled: dict[str, set[str]]) -> list[str]:
    """Dotted paths ``table[pk].field`` where the two DBs differ, over modeled fields only."""
    pks = {"plans": "plan_id", "customers": "customer_id", "lines": "line_id", "bills": "bill_id", "devices": "device_id"}
    out: list[str] = []
    for table, fields in modeled.items():
        pk = pks.get(table)
        if pk is None:
            continue
        r = {x[pk]: x for x in real_final.get(table, [])}
        s = {x[pk]: x for x in sim_final.get(table, [])}
        for k in sorted(set(r) | set(s), key=str):
            if k not in r or k not in s:
                out.append(f"{table}[{k}]")
                continue
            for f in sorted(fields):
                if r[k].get(f) != s[k].get(f):
                    out.append(f"{table}[{k}].{f}")
    return out


def compare(real: ReplayResult, sim: ReplayResult | None, modeled: dict[str, set[str]]) -> dict:
    solved = lambda r: bool(r and r.grade and r.grade["reward"] == 1.0)  # noqa: E731
    out = {"task_id": real.task_id, "solved_real": solved(real), "solved_sim": solved(sim)}
    if sim is None:
        return out
    rs = {s.i: s for s in real.steps if s.requestor == "assistant"}
    ss = {s.i: s for s in sim.steps if s.requestor == "assistant"}
    # Real side: the `_serialize`d result (number types kept); sim side: what the harness returned.
    idx = sorted(rs)
    real_resp = [{"tool": rs[i].name, "args": rs[i].arguments, "response": rs[i].raw_answer or rs[i].answer} for i in idx]
    # A sim that stopped early leaves trailing calls absent -> diff_responses scores them missing_call.
    sim_resp = []
    for i in idx:
        if i not in ss:
            break
        sim_resp.append({"tool": ss[i].name, "args": ss[i].arguments, "response": ss[i].answer})
    resp = diff_responses(real_resp, sim_resp)
    for c in resp["calls"]:
        c["i"] = idx[c["index"]]
    out["calls"] = resp["calls"]
    out["verdict"] = resp["verdict"]
    out["score"], out["leaf"] = resp["score"], resp["leaf"]
    out["state_diff"] = state_diff(real.final, sim.final, modeled) if sim.status == "ok" and real.status == "ok" else None
    return out


def response_summary(rows: list[dict]) -> dict:
    """Run-level response_diff pooling (the same helper airline/retail use).

    Rows carrying ``response_error`` are excluded, as ``summarize_responses`` excludes them.
    """
    r = summarize_responses(rows)
    tags = Counter(
        c["tag"] for row in rows if not row.get("response_error") for c in row["responses"]["calls"] if c.get("tag")
    )
    return {
        "calls": {"faithful": r["calls_faithful"], "diverged": r["calls_diverged"]},
        "tags": dict(tags),
        "per_tool": {t: {"faithful": v["faithful"], "diverged": v["diverged"]} for t, v in sorted(r["per_tool"].items())},
        "recall": r["score"]["recall"],
        "precision": r["score"]["precision"],
        "f1": r["score"]["f1"],
    }


def run_summary(entries: list[tuple[ReplayResult, ReplayResult | None, dict]], *, real_only: bool) -> dict:
    """Run-level counts and rates from ``(real, sim, compare)`` per task, over scored tasks only."""
    status: Counter = Counter()
    unscored: dict[str, str] = {}
    rows: list[dict] = []
    n_scored = real_ok = sim_ok = n_diff = 0
    for real, sim, cmp in entries:
        status[f"real:{real.status}"] += 1
        if sim is not None:
            status[f"sim:{sim.status}"] += 1
        reason = unscored_reason(real, sim)
        if sim is not None and "calls" in cmp:
            row = {"task_id": real.task_id, "responses": {k: cmp[k] for k in ("verdict", "score", "leaf", "calls")}}
            if reason:
                row["response_error"] = reason
            rows.append(row)
        if reason:
            unscored[real.task_id] = reason
            continue
        n_scored += 1
        real_ok += cmp["solved_real"]
        if sim is not None:
            sim_ok += cmp["solved_sim"]
            n_diff += bool(cmp.get("state_diff"))
    rate = lambda k: k / n_scored if n_scored else None  # noqa: E731
    out = {
        "n_tasks": len(entries),
        "status_counts": dict(status),
        "n_scored": n_scored,
        "unscored": unscored,
        "solved_real": real_ok,
        "solved_sim": None if real_only else sim_ok,
        "solve_rate_real": rate(real_ok),
        "solve_rate_sim": None if real_only else rate(sim_ok),
        "state_diff_tasks": None if real_only else n_diff,
    }
    if any(not r.get("response_error") for r in rows):
        out.update(response_summary(rows))
    return out


def harness_repo() -> Path:
    """The simulation-harness clone: $HARNESS_REPO, else the sibling of this repo's main checkout.

    The main checkout is the parent of git's common dir, so this resolves the same from the main
    checkout and from any worktree under it.
    """
    env = os.environ.get("HARNESS_REPO")
    if env:
        return Path(env)
    common = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "--path-format=absolute", "--git-common-dir"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return Path(common).parent.parent / "simulation-harness"


def harness_commit() -> str:
    try:
        repo = str(harness_repo())
        return subprocess.run(
            ["git", "-C", repo, "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skill", default=DEFAULT_SKILL)
    ap.add_argument("--real-only", action="store_true")
    ap.add_argument("--backend", choices=["harness", "perfect"], default="harness")
    ap.add_argument("--ids", nargs="+")
    ap.add_argument("--url")
    ap.add_argument("--out")
    ap.add_argument("--rescore", metavar="DIR", help="re-run the real side against DIR's saved sim.json files into a new dir")
    ap.add_argument("--self-check", action="store_true")
    a = ap.parse_args(argv)
    if a.self_check:
        a.backend, a.ids, a.real_only = "perfect", SMOKE_IDS[:1], False

    folder = skill_dir(a.skill)
    if folder is None:
        print(f"no eval overlay for {a.skill!r}", file=sys.stderr)
        return 2
    check = _load(ROOT / "scripts/telecom/check_generation.py", "_feas_check")
    modeled = check.modeled_fields(a.skill)

    if a.backend == "perfect":
        mapping = Mapping(to_sim=lambda d: d, from_sim=lambda s, base: s)
    else:
        mapping = harness_mapping(a.skill)

    by_id = {t.id: t for t in base_tasks()}
    src = Path(a.rescore) if a.rescore else None
    if src is not None:
        if not src.is_dir():
            print(f"--rescore dir not found: {src}", file=sys.stderr)
            return 2
        ids = sorted(p.parent.name for p in (src / "tasks").glob("*/sim.json"))
    else:
        ids = a.ids or SMOKE_IDS
    missing = [i for i in ids if i not in by_id]
    if missing:
        print(f"unknown task ids: {missing}", file=sys.stderr)
        return 2

    if src is None and not a.real_only and a.backend == "harness":
        # Fail fast, before any write: a seed PUT resets the harness thread, so it must be ours.
        try:
            HarnessBackend(a.url).verify_target()
        except (HarnessError, RuntimeError, OSError) as e:
            print(f"harness check failed: {e}", file=sys.stderr)
            return 2

    out = Path(a.out) if a.out else ROOT / "artifacts/taubench/telecom/feasibility" / datetime.now().strftime("%Y-%m-%d-%H%M%S")
    if src is not None and out.resolve() == src.resolve():
        print("--rescore must write to a new directory", file=sys.stderr)
        return 2
    run_id = out.name
    entries = []
    for n, tid in enumerate(ids):
        task = by_id[tid]
        d = out / "tasks" / tid
        d.mkdir(parents=True, exist_ok=True)
        try:
            real = replay_real(task)
        except Exception as e:  # noqa: BLE001 - one task must not crash the run
            real = ReplayResult(task_id=tid, side="real", status="pipeline_error", error=f"{type(e).__name__}: {e}")
        (d / "real.json").write_text(json.dumps(asdict(real), indent=2, default=str))
        sim = None
        if src is not None:
            sim = load_result(src / "tasks" / tid / "sim.json")
            (d / "sim.json").write_text((src / "tasks" / tid / "sim.json").read_text())
        elif not a.real_only:
            backend = PerfectSimBackend() if a.backend == "perfect" else HarnessBackend(a.url, task_id=tid, run_id=run_id)
            try:
                sim = replay_sim(task, backend, mapping)
            except Exception as e:  # noqa: BLE001
                sim = ReplayResult(task_id=tid, side="sim", status="pipeline_error", error=f"{type(e).__name__}: {e}")
            finally:
                backend.close()
            (d / "sim.json").write_text(json.dumps(asdict(sim), indent=2, default=str))
        cmp = compare(real, sim, modeled)
        cmp["unscored"] = unscored_reason(real, sim)
        (d / "compare.json").write_text(json.dumps(cmp, indent=2))
        entries.append((real, sim, cmp))
        print(f"[{n + 1}/{len(ids)}] real={real.status} sim={sim.status if sim else '-'} {tid[:60]}", flush=True)

    summary = {
        "skill": a.skill,
        "backend": None if a.real_only else a.backend,
        "harness_commit": harness_commit() if a.backend == "harness" and not a.real_only else None,
        **run_summary(entries, real_only=a.real_only and src is None),
        "output_dir": str(out),
    }
    if src is not None:
        old = json.loads((src / "summary.json").read_text()) if (src / "summary.json").exists() else {}
        summary["backend"] = old.get("backend")
        summary["harness_commit"] = old.get("harness_commit")
        summary["rescored_from"] = str(src)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
