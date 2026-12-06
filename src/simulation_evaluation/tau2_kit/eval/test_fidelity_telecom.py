"""The telecom branch of ``run_fidelity``: per-task seed, phone sync, grades, standard outputs."""

from __future__ import annotations

import io
import json
import urllib.request

import pytest

from simulation_evaluation.tau2_kit.eval import fidelity
from simulation_evaluation.tau2_kit.eval.config import EvalConfig
from simulation_evaluation.tau2_kit.telecom.replay import ReplayResult, Step, to_fidelity_shapes
from simulation_evaluation.tau2_kit.telecom.sim_backend import HarnessBackend, HarnessError

SKILL = "tau2-telecom_261021-141038"


# ── to_fidelity_shapes ───────────────────────────────────────────────────────


def _steps(raw: bool) -> list[Step]:
    return [
        Step(0, "toggle_roaming", "user", {}, "user-ans", False, "user-raw" if raw else None),
        Step(1, "get_customer_by_phone", "assistant", {"phone_number": "1"}, "ans-1", False,
             '{"n": 1.0}' if raw else None),
        Step(2, "refuel_data", "assistant", {"line_id": "L1", "gb_amount": 2.0}, "ans-2", False,
             '{"n": 2}' if raw else None),
    ]


def test_to_fidelity_shapes_real_uses_raw_answer_and_assistant_steps_only():
    r = ReplayResult(task_id="t", side="real", status="ok", steps=_steps(True), s0={"a": 0}, final={"a": 1})
    states, responses = to_fidelity_shapes(r)
    assert states == [{"a": 0}, {"a": 1}]
    assert responses == [
        {"tool": "get_customer_by_phone", "args": {"phone_number": "1"}, "response": '{"n": 1.0}'},
        {"tool": "refuel_data", "args": {"line_id": "L1", "gb_amount": 2.0}, "response": '{"n": 2}'},
    ]


def test_to_fidelity_shapes_sim_uses_harness_states_and_answers():
    r = ReplayResult(task_id="t", side="sim", status="ok", steps=_steps(False), s0={"a": 0}, final={"a": 1},
                     raw_s0={"sim": 0}, raw_final={"sim": 1})
    states, responses = to_fidelity_shapes(r)
    # The sim side is diffed in the SIM schema (what _diff_final / _seed_check expect).
    assert states == [{"sim": 0}, {"sim": 1}]
    assert [x["response"] for x in responses] == ["ans-1", "ans-2"]


def test_to_fidelity_shapes_without_final_has_no_states():
    r = ReplayResult(task_id="t", side="sim", status="sim_state_invalid", steps=_steps(False)[:2],
                     s0={"a": 0}, final=None, raw_s0={"sim": 0}, raw_final=None)
    states, responses = to_fidelity_shapes(r)
    assert states is None
    assert len(responses) == 1  # the sim stopped early: diff_responses scores the rest missing


# ── verify_target / expected_sim ─────────────────────────────────────────────


class _Resp:
    status = 200

    def __init__(self, body: bytes) -> None:
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_verify_target_uses_expected_sim(monkeypatch):
    monkeypatch.setattr(urllib.request, "urlopen",
                        lambda *a, **k: _Resp(json.dumps({"name": "tau2-telecom-minskill"}).encode()))
    HarnessBackend("http://h:1/mcp/sse", expected_sim="tau2-telecom-minskill").verify_target()
    with pytest.raises(HarnessError) as ei:
        HarnessBackend("http://h:1/mcp/sse").verify_target()  # default: tau2-telecom
    assert ei.value.status == 409


def test_expected_sim_is_the_harness_start_name():
    assert fidelity._telecom_expected_sim("tau2-telecom") == "tau2-telecom"
    assert fidelity._telecom_expected_sim("tau2-telecom_261021-141038") == "tau2-telecom"
    assert fidelity._telecom_expected_sim("tau2-telecom-minskill") == "tau2-telecom-minskill"


# ── outcome → row fields ─────────────────────────────────────────────────────


def _res(side, status="ok", reward=1.0, error=None, seed_ok=None):
    return ReplayResult(task_id="t", side=side, status=status, error=error,
                        grade=None if reward is None else {"reward": reward}, seed_ok=seed_ok)


def test_outcome_scored():
    out = fidelity._telecom_outcome(_res("real"), _res("sim", reward=0.0, seed_ok=True))
    assert out["real_error"] is None and out["sim_error"] is None
    assert out["grade_real"]["reward"] == 1.0 and out["grade_sim"]["reward"] == 0.0
    assert out["status_real"] == "ok" and out["status_sim"] == "ok" and out["seed_ok"] is True


def test_outcome_failed_control_is_unscored():
    out = fidelity._telecom_outcome(_res("real", reward=0.0), _res("sim"))
    assert out["real_error"].startswith("control_failed")


def test_outcome_real_pipeline_error_is_unscored():
    out = fidelity._telecom_outcome(_res("real", "pipeline_error", None, "boom"), None)
    assert "boom" in out["real_error"] and out["status_sim"] is None


def test_outcome_sim_pipeline_error_is_unscored():
    out = fidelity._telecom_outcome(_res("real"), _res("sim", "pipeline_error", None, "seed_mismatch: /x", False))
    assert out["sim_error"].startswith("pipeline_error: seed_mismatch")
    assert out["seed_ok"] is False


def test_outcome_sim_state_invalid_stays_scored():
    out = fidelity._telecom_outcome(_res("real"), _res("sim", "sim_state_invalid", None, "KeyError: x", True))
    # NOT sim_error: `_summarize` counts sim_error rows as `tasks_incomplete` ("excluded").
    assert out["sim_error"] is None and out["real_error"] is None
    assert out["grade_sim"]["reward"] == 0.0
    assert out["status_sim"] == "sim_state_invalid" and "KeyError" in out["sim_invalid"]


def test_telecom_seed_check_and_summary():
    rows = [
        {"task_id": "a", "seed_ok": True, "real_error": None, "sim_error": None,
         "grade_real": {"reward": 1.0}, "grade_sim": {"reward": 1.0}},
        {"task_id": "b", "seed_ok": False, "real_error": None, "sim_error": "pipeline_error: x",
         "grade_real": {"reward": 1.0}, "grade_sim": None},
        {"task_id": "c", "seed_ok": True, "real_error": None, "sim_error": None,
         "grade_real": {"reward": 1.0}, "grade_sim": {"reward": 0.0}},
    ]
    sc = fidelity._telecom_seed_check(rows)
    assert sc == {"per_task": True, "ok": False, "seed_ok": False, "failed": ["b"]}
    s = fidelity._telecom_summary(rows)
    assert s == {"n_scored": 2, "solve_real": 3, "solve_sim": 1, "n_sim_state_invalid": 0}


def test_airline_fidelity_untouched():
    assert fidelity._is_telecom("telecom")
    assert not fidelity._is_telecom("airline") and not fidelity._is_telecom("retail")
    # The per-task replay pair for non-telecom domains is still the module's MCP replay.
    assert fidelity.replay_real.__module__ == fidelity.__name__
    assert fidelity.replay_sim.__module__ == fidelity.__name__


# ── end to end, perfect backend ──────────────────────────────────────────────


class _SchemaPerfectBackend:
    """A PerfectSimBackend that speaks the SIM schema (overlay transform), like the harness."""

    def __init__(self, task_id: str) -> None:
        from simulation_evaluation.tau2_kit.telecom.replay import build_env
        from simulation_evaluation.tau2_kit.telecom.sim_backend import PerfectSimBackend
        from simulation_evaluation.tau2_kit.telecom.tasks import base_tasks

        task = next(t for t in base_tasks() if t.id == task_id)
        self.base = build_env(task).tools.db.model_dump(mode="json")
        self.inner = PerfectSimBackend()

    def put_database(self, db: dict) -> None:
        from simulation_evaluation.tau2_kit.eval.state_transform import reverse_real_state

        self.inner.put_database(reverse_real_state(SKILL, db, self.base))

    def get_state(self) -> dict:
        from simulation_evaluation.tau2_kit.eval.state_transform import transform_real_state

        return transform_real_state(SKILL, self.inner.get_state())

    def call_tool(self, name: str, arguments: dict) -> str:
        return self.inner.call_tool(name, arguments)

    def close(self) -> None:
        pass


@pytest.mark.slow
def test_run_fidelity_telecom_perfect_backend(tmp_path, monkeypatch):
    from simulation_evaluation.tau2_kit.telecom.tasks import SMOKE_P2

    monkeypatch.setenv("SIM_MCP_URL", "http://127.0.0.1:9/mcp/sse")  # nothing listens: no harness reads
    monkeypatch.setenv("HARNESS_TRACE_DIR", str(tmp_path / "no-trace"))
    made = []

    def factory(url, task_id, run_id, expected_sim):
        made.append((task_id, expected_sim))
        return _SchemaPerfectBackend(task_id)

    monkeypatch.setattr(fidelity, "_telecom_backend", factory)
    ids = SMOKE_P2[:3]
    out = tmp_path / "run"
    cfg = EvalConfig(skill=SKILL, ids=list(ids), task_split="base", out=str(out))
    assert fidelity.run_fidelity(cfg) == out
    assert sorted(m[0] for m in made) == sorted(ids) and {m[1] for m in made} == {"tau2-telecom"}

    res = json.loads((out / "results.json").read_text())
    assert {"config", "summary", "response_summary", "seed_check", "rows"} <= set(res)
    assert res["config"]["domain"] == "telecom"
    assert res["seed_check"]["per_task"] is True and res["seed_check"]["ok"] is True
    assert res["summary"]["n_scored"] == 3 and res["summary"]["solve_real"] == 3
    assert res["summary"]["n_tasks"] == 3
    for row in res["rows"]:
        assert row["real_error"] is None and row["sim_error"] is None, row
        assert row["diff"]["verdict"] in {"faithful", "diverged", "exact"}
        assert isinstance(row["responses"]["calls"], list)  # empty for the phone-only task
        assert all(c["verdict"] == "faithful" for c in row["responses"]["calls"]), row["responses"]
        assert row["status_real"] == "ok" and row["status_sim"] == "ok"
        assert row["grade_real"]["reward"] == 1.0
    assert res["response_summary"]["total_calls"] > 0
    assert (out / "results.html").is_file() and (out / "responses.html").is_file()
    assert "every task&#x27;s seed verified" in (out / "results.html").read_text() or \
        "every task's seed verified" in (out / "results.html").read_text()

    tasks = fidelity.gold_actions("telecom", list(ids), None, task_split="base")
    assert set(fidelity._resume_rows(out, tasks)) == set(ids)
    # A re-run into the same dir resumes every row: no backend is built.
    made.clear()
    fidelity.run_fidelity(EvalConfig(skill=SKILL, ids=list(ids), task_split="base", out=str(out)))
    assert made == []
    res2 = json.loads((out / "results.json").read_text())
    assert res2["seed_check"]["ok"] is True and res2["summary"]["n_scored"] == 3


@pytest.mark.slow
@pytest.mark.parametrize(("status", "status_sim"), [(422, "sim_state_invalid"), (503, "pipeline_error")])
def test_writeback_rejection_class_reaches_the_fidelity_row(tmp_path, monkeypatch, status, status_sim):
    """The payment write-back PATCH refused by the sim's schema (4xx) is a scored sim failure in the
    fidelity row; a 5xx stays an unscored pipeline error."""
    from simulation_evaluation.tau2_kit.telecom.tasks import base_tasks, payment_smoke_id

    task = next(t for t in base_tasks() if t.id == payment_smoke_id())

    class Rejecting(_SchemaPerfectBackend):
        def update_record(self, store, record_id, patch):
            raise HarnessError(status, "suspension_start_date: None is not of type 'string'")

    monkeypatch.setattr(fidelity, "_telecom_backend", lambda url, tid, rid, exp: Rejecting(tid))
    row: dict = {}
    fidelity._telecom_replay(task, SKILL, "http://127.0.0.1:9/mcp/sse", "run", tmp_path, row, {})
    assert row["status_real"] == "ok" and row["grade_real"]["reward"] == 1.0
    assert row["status_sim"] == status_sim, row
    if status_sim == "sim_state_invalid":
        assert row["sim_error"] is None and row["grade_sim"]["reward"] == 0.0  # scored, unsolved
        assert f"HTTP {status}" in row["sim_invalid"]
    else:
        assert row["sim_error"].startswith("pipeline_error") and f"HTTP {status}" in row["sim_error"]


# ── sim_state_invalid is scored AND visible ──────────────────────────────────


def _invalid_row() -> dict:
    return {"task_id": "t-invalid", "n_actions": 2, "real_steps": 2, "sim_steps": 2,
            "real_error": None, "sim_error": None, "response_error": None,
            "diff": None, "diff_skipped": "sim_missing", "diff_error": None,
            "responses": None, "cost": {}, "status_real": "ok", "status_sim": "sim_state_invalid",
            "sim_invalid": "KeyError: 'line_id' " + "x" * 300, "seed_ok": True,
            "grade_real": {"reward": 1.0}, "grade_sim": {"reward": 0.0}}


def test_sim_state_invalid_marker_in_printed_row(capsys):
    fidelity._print_row(_invalid_row(), True)
    line = capsys.readouterr().out
    assert "sim_state_invalid: KeyError" in line
    assert "x" * 200 not in line  # truncated


def test_sim_state_invalid_count_in_summary():
    s = fidelity._telecom_summary([_invalid_row()])
    assert s["n_sim_state_invalid"] == 1 and s["n_scored"] == 1 and s["solve_sim"] == 0


def test_sim_state_invalid_marker_and_count_in_html(tmp_path):
    row = _invalid_row()
    summary = {**fidelity._summarize([row]), **fidelity._telecom_summary([row])}
    (tmp_path / "results.json").write_text(json.dumps(
        {"config": {"skill": SKILL, "domain": "telecom"}, "summary": summary, "response_summary": {},
         "seed_check": fidelity._telecom_seed_check([row]), "rows": [row]}))
    page = fidelity._write_html_report(tmp_path).read_text()
    assert "sim_state_invalid: KeyError" in page
    assert "1 sim_state_invalid" in page


# ── eval-recompute refuses telecom runs ──────────────────────────────────────


def _telecom_run_dir(tmp_path, cfg: dict):
    run = tmp_path / "run"
    (run / "tasks" / "t1" / "real").mkdir(parents=True)
    (run / "tasks" / "t1" / "sim").mkdir(parents=True)
    (run / "config.used.json").write_text(json.dumps(cfg))
    (run / "results.json").write_text('{"rows": [{"task_id": "t1", "grade_sim": {"reward": 1.0}}]}')
    (run / "results.html").write_text("<html>original</html>")
    return run


def _snapshot(run):
    return {p.relative_to(run): p.read_bytes() for p in sorted(run.rglob("*")) if p.is_file()}


@pytest.mark.parametrize("cfg", [{"skill": SKILL, "domain": "telecom"}, {"skill": SKILL}],
                         ids=["domain-recorded", "domain-from-skill"])
def test_recompute_refuses_telecom_and_writes_nothing(tmp_path, cfg):
    """recompute rebuilds rows without the telecom fields (grades, status, seed_ok) and would
    overwrite results.json/.html with wrong numbers: refuse before touching anything."""
    run = _telecom_run_dir(tmp_path, cfg)
    before = _snapshot(run)
    with pytest.raises(RuntimeError, match="telecom"):
        fidelity.recompute_fidelity(run)
    assert _snapshot(run) == before


def test_eval_recompute_cli_exits_nonzero_on_telecom(tmp_path, capsys):
    from simulation_evaluation.tau2_kit import cli

    run = _telecom_run_dir(tmp_path, {"skill": SKILL, "domain": "telecom"})
    before = _snapshot(run)
    assert cli.main(["eval-recompute", "--run", str(run)]) != 0
    assert "telecom" in capsys.readouterr().out
    assert _snapshot(run) == before
