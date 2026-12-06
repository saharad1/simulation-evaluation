import importlib.util
from pathlib import Path

_P = Path(__file__).resolve().parents[4] / "scripts/telecom/feasibility.py"
_spec = importlib.util.spec_from_file_location("_feasibility", _P)
feas = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(feas)


def test_envelope_dict_unwrapped():
    assert feas.answers_equal('{"returns": {"a": 1}}', '{"a": 1}')


def test_envelope_string_unwrapped():
    assert feas.answers_equal('{"returns": "x"}', "x")


def test_different_answers_differ():
    assert not feas.answers_equal('{"returns": "x"}', "y")


def test_diff_call_scores_refuel_faithful_on_numbers():
    from simulation_evaluation.tau2_kit.eval.response_diff import diff_call

    c = diff_call(
        '{"message": "A", "new_data_refueling_gb": 2.0, "charge": 4.0}',
        '{"returns": {"message": "B", "new_data_refueling_gb": 2, "charge": 4}}',
    )
    cat = {x["field"]: x["cat"] for x in c["cells"]}
    assert cat == {"message": "wrong", "new_data_refueling_gb": "correct", "charge": "correct"}
    print("observed verdict:", c["verdict"], c["tag"])


def test_rescore_writes_new_dir(tmp_path):
    import json

    src = tmp_path / "src"
    assert feas.main(["--self-check", "--out", str(src)]) == 0
    before = {p: p.read_bytes() for p in src.rglob("*") if p.is_file()}
    out = tmp_path / "rescored"
    assert feas.main(["--rescore", str(src), "--out", str(out)]) == 0
    s = json.loads((out / "summary.json").read_text())
    assert s["rescored_from"] == str(src)
    assert s["calls"]["diverged"] == 0 and s["calls"]["faithful"] > 0
    assert set(s) >= {"tags", "per_tool", "recall", "precision", "f1", "solve_rate_real", "solve_rate_sim"}
    assert {p: p.read_bytes() for p in src.rglob("*") if p.is_file()} == before
    cmp = json.loads(next((out / "tasks").glob("*/compare.json")).read_text())
    assert {"i", "tool", "verdict", "tag", "exact"} <= set(cmp["calls"][0])


def test_harness_run_refuses_a_non_telecom_harness(monkeypatch, tmp_path):
    import urllib.request

    seen = []

    class _R:
        status = 200

        def read(self):
            return b'{"name": "tau2-retail"}'

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def urlopen(req, timeout=None):
        seen.append(req.get_method())
        return _R()

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    out = tmp_path / "run"
    assert feas.main(["--url", "http://h:8086/mcp/sse", "--out", str(out)]) == 2
    assert seen == ["GET"] and not out.exists()


def test_harness_commit_honors_harness_repo(monkeypatch, tmp_path):
    import subprocess

    repo = tmp_path / "h"
    repo.mkdir()
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(git[:3] + ["init", "-q"], check=True)
    subprocess.run(git + ["commit", "-q", "--allow-empty", "-m", "x"], check=True)
    head = subprocess.run(git[:3] + ["rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    monkeypatch.setenv("HARNESS_REPO", str(repo))
    assert feas.harness_commit() == head


def test_harness_repo_default_is_sibling_of_main_checkout(monkeypatch):
    import subprocess
    from pathlib import Path

    monkeypatch.delenv("HARNESS_REPO", raising=False)
    common = subprocess.run(
        ["git", "-C", str(feas.ROOT), "rev-parse", "--path-format=absolute", "--git-common-dir"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    main_checkout = Path(common).parent
    assert feas.harness_repo() == main_checkout.parent / "simulation-harness"


# --- run summary: which tasks are scored --------------------------------------------------------

_ANS = '{"message": "ok", "charge": 4.0}'


def _real(tid, reward=1.0, status="ok"):
    from simulation_evaluation.tau2_kit.telecom.replay import ReplayResult, Step

    steps = [Step(0, "refuel_data", "assistant", {"line_id": "L1"}, _ANS, False, _ANS)]
    grade = {"reward": reward} if status == "ok" else None
    return ReplayResult(task_id=tid, side="real", status=status, steps=steps, grade=grade)


def _sim(tid, status="ok", answer=_ANS, reward=1.0):
    from simulation_evaluation.tau2_kit.telecom.replay import ReplayResult, Step

    steps = [] if status == "pipeline_error" else [Step(0, "refuel_data", "assistant", {"line_id": "L1"}, answer, False)]
    grade = {"reward": reward} if status == "ok" else None
    return ReplayResult(task_id=tid, side="sim", status=status, steps=steps, grade=grade)


def _entries(*pairs):
    return [(r, s, feas.compare(r, s, {})) for r, s in pairs]


def test_sim_pipeline_error_task_is_unscored():
    s = feas.run_summary(
        _entries((_real("a"), _sim("a")), (_real("b"), _sim("b", status="pipeline_error"))), real_only=False
    )
    assert s["n_scored"] == 1 and s["unscored"] == {"b": "sim_pipeline_error"}
    assert s["calls"] == {"faithful": 1, "diverged": 0}  # b's missing call is not pooled
    assert s["solved_sim"] == 1 and s["solve_rate_sim"] == 1.0
    assert s["solved_real"] == 1 and s["solve_rate_real"] == 1.0


def test_failed_control_task_is_unscored():
    s = feas.run_summary(
        _entries((_real("a"), _sim("a")), (_real("b", reward=0.0), _sim("b", answer='{"x": 1}'))), real_only=False
    )
    assert s["n_scored"] == 1 and s["unscored"] == {"b": "control_failed"}
    assert s["calls"] == {"faithful": 1, "diverged": 0}
    assert s["solve_rate_real"] == 1.0 and s["solve_rate_sim"] == 1.0


def test_real_pipeline_error_task_is_unscored():
    s = feas.run_summary(_entries((_real("a", status="pipeline_error"), _sim("a"))), real_only=False)
    assert s["n_scored"] == 0 and s["unscored"] == {"a": "real_pipeline_error"}
    assert s["solve_rate_real"] is None and s["solve_rate_sim"] is None


def test_sim_state_invalid_task_is_scored_and_unsolved():
    s = feas.run_summary(
        _entries((_real("a"), _sim("a")), (_real("b"), _sim("b", status="sim_state_invalid"))), real_only=False
    )
    assert s["n_scored"] == 2 and s["unscored"] == {}
    assert s["solved_sim"] == 1 and s["solve_rate_sim"] == 0.5
    assert s["calls"]["faithful"] == 2


def test_real_only_run_has_no_sim_numbers():
    s = feas.run_summary(_entries((_real("a"), None)), real_only=True)
    assert s["solved_sim"] is None and s["solve_rate_sim"] is None
    assert s["solved_real"] == 1 and s["n_scored"] == 1
