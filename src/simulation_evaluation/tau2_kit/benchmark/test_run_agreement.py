"""run_agreement: the sim side of a telecom cell runs with the skill the harness SERVES (ablations)."""

from __future__ import annotations

import json
import urllib.request
from types import SimpleNamespace

import pytest

from simulation_evaluation.tau2_kit.benchmark import runner
from simulation_evaluation.tau2_kit.eval import agreement_capture as cap


class _Stop(Exception):
    pass


def _quiet(monkeypatch, tmp_path, condition):
    """No .env, no LLM, no harness: keys/judge are no-ops, the harness reports ``condition``."""
    monkeypatch.setenv("SIM_MCP_URL", "http://127.0.0.1:9/mcp/sse")
    monkeypatch.setattr(runner, "load_keys", lambda: None)
    monkeypatch.setattr(runner, "set_judge_model", lambda *a, **k: None)
    monkeypatch.setattr(cap, "live_condition", lambda url: condition)
    monkeypatch.setattr(runner, "_flatten_into", lambda *a, **k: None)


def _stub_sides(monkeypatch):
    calls: dict = {}
    monkeypatch.setattr(runner, "run_sim", lambda domain, **kw: calls.setdefault("sim", (domain, kw)))
    monkeypatch.setattr(runner, "run_real", lambda domain, **kw: calls.setdefault("real", (domain, kw)))
    monkeypatch.setattr(runner, "_load_tasks", lambda config: [SimpleNamespace(id="t1")])
    return calls


@pytest.mark.parametrize(("active", "served"), [("tau2-telecom-minskill", "tau2-telecom-minskill"),
                                                ("tau2-telecom", "tau2-telecom"),
                                                (None, "tau2-telecom")])
def test_telecom_sim_side_gets_the_served_skill(monkeypatch, tmp_path, active, served):
    _quiet(monkeypatch, tmp_path, {"condition": "minimal_skill" if active and "min" in active else "full",
                                   "active_skill": active})
    calls = _stub_sides(monkeypatch)
    runner.run_agreement("telecom", skill="tau2-telecom", task_ids=["t1"], save_dir=tmp_path)
    assert calls["sim"][1]["skill"] == served
    # The real side is condition-independent: still captured with the cell's (parent) skill.
    assert calls["real"][1]["skill"] == "tau2-telecom"


@pytest.mark.parametrize("domain", ["retail", "airline"])
def test_airline_retail_sim_side_unchanged(monkeypatch, tmp_path, domain):
    skill = f"tau2-{domain}"
    _quiet(monkeypatch, tmp_path, {"condition": "minimal_skill", "active_skill": f"{skill}-minskill"})
    calls = _stub_sides(monkeypatch)
    runner.run_agreement(domain, skill=skill, task_ids=["t1"], save_dir=tmp_path)
    assert "skill" not in calls["sim"][1]  # run_sim never took a skill for these domains
    assert calls["real"][1]["skill"] == skill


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


def test_telecom_ablation_cell_passes_the_harness_identity_check(monkeypatch, tmp_path):
    """End to end through the real run_sim up to its first harness write: a minimal-skill harness
    (``GET /api/v1/simulation`` -> ``tau2-telecom-minskill``) is accepted, not refused with 409."""
    from simulation_evaluation.tau2_kit.telecom.tasks import SMOKE_P2

    _quiet(monkeypatch, tmp_path, {"condition": "minimal_skill", "active_skill": "tau2-telecom-minskill"})
    monkeypatch.setattr(urllib.request, "urlopen",
                        lambda *a, **k: _Resp(json.dumps({"name": "tau2-telecom-minskill"}).encode()))
    mapped: list = []
    real_mapping = runner._telecom_mapping
    monkeypatch.setattr(runner, "_telecom_mapping", lambda skill: mapped.append(skill) or real_mapping(skill))

    def stop(url):  # run_sim's first harness touch after the identity check
        raise _Stop

    monkeypatch.setattr(runner, "_reset_harness", stop)
    with pytest.raises(_Stop):
        runner.run_agreement("telecom", skill="tau2-telecom", task_ids=[SMOKE_P2[0]], task_split="base",
                             save_dir=tmp_path)
    assert mapped == ["tau2-telecom-minskill"]
