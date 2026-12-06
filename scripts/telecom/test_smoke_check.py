"""smoke_check.py: the pass criteria of the telecom smoke sheet, on synthetic outputs."""

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import smoke_check as sc  # noqa: E402

PAY = "[service_issue]overdue_bill_suspension"


def _w(path: Path, obj) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(obj if isinstance(obj, str) else json.dumps(obj))
    return path


# --- fidelity ------------------------------------------------------------------------------------

def _fid(d: Path, n=3, scored=3, solve_real=3, solve_sim=3, html=True, rows=None):
    _w(d / "results.json", {
        "summary": {"n_tasks": n, "n_scored": scored, "solve_real": solve_real,
                    "solve_sim": solve_sim, "n_sim_state_invalid": 0, "tasks_incomplete": 0},
        "rows": rows or [],
    })
    if html:
        _w(d / "results.html", "<html></html>")
    return d


def test_fid_passes(tmp_path):
    r = sc.check_fid(_fid(tmp_path), n=3, solve_real=3)
    assert r.ok, r.detail
    assert "scored 3/3" in r.detail and "solve_real 3/3" in r.detail


@pytest.mark.parametrize("kw,why", [
    ({"scored": 2}, "scored"),
    ({"solve_real": 2}, "solve_real"),
    ({"n": 4, "scored": 4, "solve_real": 4}, "n_tasks"),
    ({"html": False}, "results.html"),
])
def test_fid_fails(tmp_path, kw, why):
    r = sc.check_fid(_fid(tmp_path, **kw), n=3, solve_real=3)
    assert not r.ok
    assert why in r.detail


def test_fid_without_solve_real_requirement(tmp_path):
    assert sc.check_fid(_fid(tmp_path, solve_real=1), n=3, solve_real=None).ok


def test_fid_missing_results(tmp_path):
    r = sc.check_fid(tmp_path, n=3, solve_real=3)
    assert not r.ok and "results.json" in r.detail


# --- fidelity, payment ---------------------------------------------------------------------------

def _bills(*pairs):
    return [{"bill_id": b, "status": s} for b, s in pairs]


def _pay(d: Path, sim_final="Paid", real_final="Paid", grade_sim=True, solve_real=1,
         sim_error=None):
    row = {"task_id": PAY, "status_real": "ok",
           "status_sim": "ok" if not sim_error else None, "sim_error": sim_error,
           "grade_real": {"reward": 1.0},
           "grade_sim": {"reward": 0.0} if grade_sim else None}
    _fid(d, n=1, scored=1, solve_real=solve_real, solve_sim=0, rows=[row])
    t = d / "tasks" / "task0"
    _w(t / "task.json", {"id": PAY})
    _w(t / "real" / "step-00.json", {"bills": _bills(("B1", "Paid"), ("B9", "Overdue"))})
    _w(t / "real" / "step-01.json", {"bills": _bills(("B1", "Paid"), ("B9", real_final))})
    _w(t / "sim" / "step-01.json", {"bills": _bills(("B1", "Paid"), ("B9", sim_final))})
    return d


def test_fid_pay_passes_even_when_sim_unsolved(tmp_path):
    r = sc.check_fid_pay(_pay(tmp_path))
    assert r.ok, r.detail
    assert "B9" in r.detail and "solve_sim 0/1" in r.detail


def test_fid_pay_fails_when_writeback_missing(tmp_path):
    r = sc.check_fid_pay(_pay(tmp_path, sim_final="Awaiting Payment"))
    assert not r.ok and "B9" in r.detail


def test_fid_pay_fails_when_real_paid_nothing(tmp_path):
    r = sc.check_fid_pay(_pay(tmp_path, real_final="Overdue", solve_real=1))
    assert not r.ok and "no bill" in r.detail


def test_fid_pay_fails_when_sim_ungraded(tmp_path):
    r = sc.check_fid_pay(_pay(tmp_path, grade_sim=False, sim_error="pipeline_error: x"))
    assert not r.ok and "sim not graded" in r.detail


def test_fid_pay_fails_when_real_unsolved(tmp_path):
    r = sc.check_fid_pay(_pay(tmp_path, solve_real=0))
    assert not r.ok and "solve_real" in r.detail


# --- agent runs ----------------------------------------------------------------------------------

def _sim(tid, reward=0.0, env=True, customer=True, grading_error=None, reward_info=True,
         term="user_stop"):
    msgs = [{"role": "assistant", "tool_calls": [{"name": "get_customer_by_phone"}]}]
    if customer:
        msgs.append({"role": "user", "tool_calls": [{"name": "toggle_airplane_mode"}]})
    ri = None
    if reward_info:
        ri = {"reward": reward,
              "env_assertions": [{"met": reward == 1.0}] if env else None}
    return {"task_id": tid, "trial": 0, "termination_reason": term, "reward_info": ri,
            "messages": msgs, "info": {"grading_error": grading_error} if grading_error else {}}


def _run(d: Path, sims):
    _w(d / "results.json", {"simulations": sims})
    return d


def test_run_passes(tmp_path):
    sims = [_sim(f"t{i}", reward=float(i == 1), customer=(i != 0)) for i in range(4)]
    r = sc.check_run(_run(tmp_path, sims), n=4)
    assert r.ok, r.detail
    assert "finished 4/4" in r.detail and "reward 1/4" in r.detail


@pytest.mark.parametrize("bad,why", [
    ({"env": False}, "env_assertions"),
    ({"grading_error": "scoring failed: x"}, "grading_error"),
    ({"reward_info": False}, "reward_info"),
    ({"term": "infrastructure_error"}, "infrastructure_error"),
])
def test_run_fails_per_task(tmp_path, bad, why):
    sims = [_sim(f"t{i}") for i in range(3)] + [_sim("t3", **bad)]
    r = sc.check_run(_run(tmp_path, sims), n=4)
    assert not r.ok and why in r.detail


def test_run_fails_on_missing_tasks(tmp_path):
    r = sc.check_run(_run(tmp_path, [_sim("t0")]), n=4)
    assert not r.ok and "1/4" in r.detail


def test_run_fails_without_any_customer_call(tmp_path):
    r = sc.check_run(_run(tmp_path, [_sim(f"t{i}", customer=False) for i in range(4)]), n=4)
    assert not r.ok and "customer" in r.detail


# --- agreement -----------------------------------------------------------------------------------

def _agree(tmp_path, unscored=(), sim_n=4, real_n=4, files=True):
    sim, real = tmp_path / "full" / "s", tmp_path / "real" / "s"
    _run(sim, [_sim(f"t{i}") for i in range(sim_n)])
    _run(real, [_sim(f"t{i}") for i in range(real_n)])
    if files:
        _w(sim / "compare.json", {"x": 1})
        _w(sim / "compare.html", "<html/>")
        _w(sim / "behavior.html", "<html/>")
    _w(sim / "behavior.json", {"unscored_outcome": list(unscored), "errored": [],
                               "unpaired": [], "summary": {}})
    return sim, real


def test_agree_passes(tmp_path):
    r = sc.check_agree(*_agree(tmp_path), n=4)
    assert r.ok, r.detail


def test_agree_fails_on_unscored_outcome(tmp_path):
    r = sc.check_agree(*_agree(tmp_path, unscored=["t2"]), n=4)
    assert not r.ok and "unscored_outcome" in r.detail


def test_agree_fails_on_short_leg(tmp_path):
    r = sc.check_agree(*_agree(tmp_path, real_n=3), n=4)
    assert not r.ok and "real" in r.detail


def test_agree_fails_on_missing_report(tmp_path):
    r = sc.check_agree(*_agree(tmp_path, files=False), n=4)
    assert not r.ok and "compare.json" in r.detail


# --- ablation report -----------------------------------------------------------------------------

def _abl_run(root: Path, sub: str, cond: str, stamp: str, skill: str) -> Path:
    d = root / sub / "evals" / "fidelity" / cond / stamp
    _w(d / "results.json", {"config": {"skill": skill, "domain": "telecom",
                                       "ablation": {"condition": cond, "state": True,
                                                    "skill": True}},
                            "summary": {}, "response_summary": {}})
    return d


def _grid(tmp_path):
    g = "tau2-telecom_x"
    return {
        "full": _abl_run(tmp_path, g, "full", "2026-10-21-200000", "tau2-telecom"),
        "minimal_skill": _abl_run(tmp_path, f"{g}/ablations/tau2-telecom-minskill",
                                  "minimal_skill", "2026-10-21-200100", "tau2-telecom-minskill"),
        "bare_skill": _abl_run(tmp_path, f"{g}/ablations/tau2-telecom-bareskill",
                               "bare_skill", "2026-10-21-200200", "tau2-telecom-bareskill"),
        "null_skill": _abl_run(tmp_path, f"{g}/ablations/tau2-telecom-nullskill",
                               "null_skill", "2026-10-21-200300", "tau2-telecom-nullskill"),
    }


def test_abl_passes_when_newest_runs_are_the_sheets(tmp_path):
    grid = _grid(tmp_path)
    r = sc.check_abl("tau2-telecom", grid, artifacts=tmp_path)
    assert r.ok, r.detail
    assert "full" in r.detail and "null_skill" in r.detail


def test_abl_fails_when_a_newer_run_shadows_the_sheets(tmp_path):
    grid = _grid(tmp_path)
    _abl_run(tmp_path, "tau2-telecom_x", "full", "2026-10-21-235959", "tau2-telecom")
    r = sc.check_abl("tau2-telecom", grid, artifacts=tmp_path)
    assert not r.ok and "full" in r.detail


def test_abl_fails_when_a_condition_is_missing(tmp_path):
    grid = _grid(tmp_path)
    import shutil
    shutil.rmtree(grid["bare_skill"])
    r = sc.check_abl("tau2-telecom", grid, artifacts=tmp_path)
    assert not r.ok and "bare_skill" in r.detail


# --- CLI -----------------------------------------------------------------------------------------

def test_cli_exit_codes(tmp_path, capsys):
    good = _fid(tmp_path / "g")
    bad = _fid(tmp_path / "b", scored=2)
    assert sc.main(["fid", str(good), "--n", "3", "--solve-real", "3"]) == 0
    assert "PASS" in capsys.readouterr().out
    assert sc.main(["fid", str(bad), "--n", "3", "--solve-real", "3"]) == 1
    assert "FAIL" in capsys.readouterr().out
