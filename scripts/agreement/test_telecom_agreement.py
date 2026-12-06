"""Telecom support in the agreement analysis scripts: write tools, domain resolution, outcome."""

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

import behavior  # noqa: E402
import compare  # noqa: E402
import outcome  # noqa: E402

# The hard-coded sets behavior.py carried before they were derived from tau2.
OLD_RETAIL = {"exchange_delivered_order_items", "return_delivered_order_items",
              "modify_pending_order_items", "modify_pending_order_address",
              "modify_pending_order_payment", "modify_user_address", "cancel_pending_order",
              "transfer_to_human_agents"}
OLD_AIRLINE = {"book_reservation", "cancel_reservation", "update_reservation_flights",
               "update_reservation_passengers", "update_reservation_baggages",
               "send_certificate", "transfer_to_human_agents"}


def test_behavior_write_tools_from_tau2():
    assert behavior.write_tools("telecom") == {
        "refuel_data", "enable_roaming", "disable_roaming", "suspend_line", "resume_line",
        "send_payment_request"}
    assert behavior.write_tools("retail") == OLD_RETAIL
    assert behavior.write_tools("airline") == OLD_AIRLINE
    assert not hasattr(behavior, "WRITES")


def test_behavior_unknown_domain_fails_loudly():
    with pytest.raises(SystemExit):
        behavior.write_tools("nonexistent_domain")


def _cell(root: Path, name: str, cfg: dict) -> Path:
    d = root / name
    d.mkdir(parents=True)
    (d / "config.used.json").write_text(json.dumps(cfg))
    return d


def test_compare_domain_not_defaulted(tmp_path, monkeypatch):
    cfg = {"skill": "no-such-skill", "task_ids": ["a"], "seed": 1, "model": "m"}
    sim, real = _cell(tmp_path, "sim", cfg), _cell(tmp_path, "real", cfg)
    with pytest.raises(SystemExit) as exc:
        compare.compare_cell(sim, real)
    assert "cannot resolve the domain" in str(exc.value)  # refused, not defaulted to retail
    # and a config that states its domain (or whose skill's meta.json does) is used as-is
    monkeypatch.setattr(compare, "_task_dirs", lambda cell: {})
    for c in (sim, real):
        (c / "config.used.json").write_text(json.dumps({**cfg, "domain": "telecom"}))
    with pytest.raises(SystemExit) as exc:
        compare.compare_cell(sim, real)
    assert "no tasks in common" in str(exc.value)


def test_resolve_domain_precedence(monkeypatch):
    monkeypatch.setattr(outcome, "_domain_of", lambda skill: "telecom")
    assert outcome.resolve_domain({"skill": "s", "domain": "airline"}) == "airline"
    assert outcome.resolve_domain({"skill": "s"}) == "telecom"
    assert outcome.resolve_domain({"skill": "s", "domain": None}) == "telecom"


def test_resolve_domain_fails_without_either(monkeypatch):
    def boom(skill):
        raise FileNotFoundError("meta.json missing")

    monkeypatch.setattr(outcome, "_domain_of", boom)
    with pytest.raises(SystemExit):
        outcome.resolve_domain({"skill": "s"})
    with pytest.raises(SystemExit):
        outcome.resolve_domain({})


def _results(cell: Path, sims: list[dict]) -> None:
    (cell / "results.json").write_text(json.dumps({"simulations": sims}))


def test_telecom_success_is_the_runs_own_reward(tmp_path):
    _results(tmp_path, [
        {"task_id": "A", "trial": 0, "reward_info": {"reward": 1.0}},
        {"task_id": "B", "trial": 0, "reward_info": {"reward": 0.0}},
        {"task_id": "C", "trial": 0, "reward_info": None},      # unscored (grading error)
        {"task_id": "D", "trial": 1, "reward_info": {"reward": 1.0}},
    ])
    got = outcome.cell_success(tmp_path)
    assert got == {"A": True, "B": False, "C": None, "D-trial1": True}


def test_telecom_success_missing_results_is_unscored(tmp_path):
    assert outcome.cell_success(tmp_path) == {}


def test_tasks_loaded_with_the_configs_split(monkeypatch):
    import tau2.runner as tr

    seen = {}

    def fake(task_set_name, task_split_name=None, **kw):
        seen["args"] = (task_set_name, task_split_name)
        return []

    monkeypatch.setattr(tr, "get_tasks", fake)
    outcome._tasks.cache_clear()
    outcome._tasks("telecom", "base")
    assert seen["args"] == ("telecom", "base")
    outcome._tasks.cache_clear()
    outcome._tasks("retail")
    assert seen["args"] == ("retail", None)
    outcome._tasks.cache_clear()


def test_agreement_config_loads_for_telecom():
    from simulation_evaluation.tau2_kit.benchmark import experiments
    from simulation_evaluation.tau2_kit.telecom.tasks import SMOKE_P2

    reg = experiments.load_registry(HERE.parents[1] / "configs" / "agreement" / "tau2-telecom.yaml")
    spec = reg["smoke"]
    assert (spec.skill, spec.domain, spec.task_split, spec.task_ids) == (
        "tau2-telecom", "telecom", "base", SMOKE_P2)


# ── per-task S0 (telecom) ────────────────────────────────────────────────────


def _pair(tmp_path, domain: str):
    cfg = {"skill": f"tau2-{domain}", "domain": domain, "task_ids": ["t"], "seed": 1, "model": "m"}
    sim, real = _cell(tmp_path, "sim", cfg), _cell(tmp_path, "real", cfg)
    for c in (sim, real):
        d = c / "tasks" / "t-trial0"
        d.mkdir(parents=True)
        (d / "calls.json").write_text("[]")
        (d / "state.json").write_text(json.dumps({"bills": [{"bill_id": "B1", "status": "Paid"}]}))
    return sim, real


def _record_compare_state(monkeypatch):
    seen = []

    def fake(sim_state, real_state, s0, skill, s0_real=None):
        seen.append({"s0": s0, "s0_real": s0_real})
        return {"identical": True, "entity_f1": 1.0, "field_accuracy": 1.0}

    monkeypatch.setattr(compare, "compare_state", fake)
    return seen


def test_compare_scopes_telecom_tasks_with_their_own_s0(tmp_path, monkeypatch):
    sim, real = _pair(tmp_path, "telecom")
    # The static seed (what a run-level S0 held) is NOT what this task started from.
    for c in (sim, real):
        (c / "S0.json").write_text(json.dumps({"bills": [{"bill_id": "B0", "status": "Paid"}]}))
    sim_s0 = {"bills": [{"bill_id": "B1", "status": "Overdue"}]}
    (sim / "tasks" / "t-trial0" / "S0.json").write_text(json.dumps(sim_s0))
    (real / "tasks" / "t-trial0" / "S0.json").write_text(json.dumps(sim_s0))
    seen = _record_compare_state(monkeypatch)
    out = compare.compare_cell(sim, real)
    assert seen == [{"s0": sim_s0, "s0_real": sim_s0}]
    assert out["summary"]["s0_equal"] is True and out["summary"]["s0_scope"] == "per_task"
    assert out["tasks"][0]["s0_equal"] is True

    (real / "tasks" / "t-trial0" / "S0.json").write_text(json.dumps({"bills": [{"bill_id": "B1", "status": "Paid"}]}))
    out = compare.compare_cell(sim, real)
    assert out["summary"]["s0_equal"] is False and out["summary"]["n_s0_differs"] == 1
    assert seen[-1]["s0_real"] == {"bills": [{"bill_id": "B1", "status": "Paid"}]}


def test_compare_telecom_task_missing_its_s0_is_uncomparable(tmp_path, monkeypatch):
    # A sim seed failure saves state.json but no per-task S0: scoring it unscoped would count every
    # field of a world that was never seeded. It must be uncomparable, not scored.
    sim, real = _pair(tmp_path, "telecom")
    (real / "tasks" / "t-trial0" / "S0.json").write_text(json.dumps({"bills": []}))
    seen = _record_compare_state(monkeypatch)
    out = compare.compare_cell(sim, real)
    assert seen == []
    assert "error" in out["tasks"][0]["state"] and out["summary"]["n_state_scored"] == 0


@pytest.mark.parametrize("domain", ["retail", "airline"])
def test_compare_run_level_s0_unchanged(tmp_path, monkeypatch, domain):
    sim, real = _pair(tmp_path, domain)
    s0 = {"bills": [{"bill_id": "B1", "status": "Overdue"}]}
    for c in (sim, real):
        (c / "S0.json").write_text(json.dumps(s0))
    seen = _record_compare_state(monkeypatch)
    out = compare.compare_cell(sim, real)
    assert seen == [{"s0": s0, "s0_real": None}]
    assert out["summary"]["s0_equal"] is True
    assert "s0_scope" not in out["summary"] and "s0_equal" not in out["tasks"][0]


def test_compare_state_scopes_each_side_with_its_own_s0():
    """real0 scopes the real side, sim0 the sim side: a field only the real side changed from ITS S0
    counts on the real side only."""
    s0_sim = {"bills": [{"bill_id": "B1", "customer_id": "C1", "status": "Paid"}],
              "customers": [{"customer_id": "C1"}]}
    s0_real = {"bills": [{"bill_id": "B1", "customer_id": "C1", "status": "Overdue"}],
               "customers": [{"customer_id": "C1"}]}
    final = {"bills": [{"bill_id": "B1", "customer_id": "C1", "status": "Paid"}], "customers": [{"customer_id": "C1"}]}
    split = compare.compare_state(final, final, s0_sim, "tau2-telecom", s0_real=s0_real)["state_prf"]["field"]
    shared = compare.compare_state(final, final, s0_real, "tau2-telecom")["state_prf"]["field"]
    assert (split["real"], split["sim"]) == (1, 0)
    assert (shared["real"], shared["sim"]) == (1, 1)
