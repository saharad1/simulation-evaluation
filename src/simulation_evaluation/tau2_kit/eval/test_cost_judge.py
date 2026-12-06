"""Tests for the two cost sources that are neither the agent nor the simulator:

* the NL-assertion JUDGE — a third LLM whose spend tau2 records nowhere (``NLAssertionCheck`` keeps
  only ``met`` and ``justification``), metered by wrapping the name its evaluator module calls;
* the concurrent BASELINE path, where our own stopwatch would time the batch rather than the task,
  so tau2's per-simulation timing is used instead.

The judge tests patch the REAL ``tau2.evaluator.evaluator_nl_assertions`` module. A fake module in
``sys.modules`` does not exercise the mechanism — ``import a.b.c as x`` resolves through the parent
package's attribute, so the wrapper would land on the real module while the test called the fake,
and the test would pass while production silently counted nothing.
"""

from __future__ import annotations

import pytest

from simulation_evaluation.tau2_kit.eval import cost_meter as cm


@pytest.fixture
def judge(monkeypatch):
    """The real evaluator module with a stub ``generate``, metered. Yields ``(module, calls)``."""
    import tau2.evaluator.evaluator_nl_assertions as nl

    calls: list = []

    class _JudgeMsg:
        usage = {"prompt_tokens": 900, "completion_tokens": 40}
        cost = 0.004

    def stub(**kwargs):
        calls.append(kwargs)
        return _JudgeMsg()

    # monkeypatch restores the original attribute afterwards, so the wrapper never leaks into
    # another test — and _judge_installed is reset so each test installs onto the stub.
    monkeypatch.setattr(nl, "generate", stub)
    cm._judge_installed = False
    cm._judge.update(calls=0, input_tokens=0, output_tokens=0, cost=0.0, priced=0, model=None)
    assert cm.install_judge_meter() is True
    yield nl, calls
    cm._judge_installed = False
    cm._judge.update(calls=0, input_tokens=0, output_tokens=0, cost=0.0, priced=0, model=None)


class _Msg:
    def __init__(self, role, usage=None, cost=None):
        self.role, self.usage, self.cost = role, usage, cost


class _Sim:
    def __init__(self, task_id, trial, duration, messages):
        self.task_id, self.trial, self.duration, self.messages = task_id, trial, duration, messages


# --------------------------------------------------------------------- judge
def test_judge_meter_counts_and_drains(judge):
    nl, calls = judge
    nl.generate(model="judge-1")
    nl.generate(model="judge-1")

    u = cm.drain_judge_usage()
    assert u["judge_calls"] == 2
    assert u["judge_total_tokens"] == 2 * 940
    assert u["judge_cost_usd"] == pytest.approx(0.008)
    assert u["judge_model"] == "judge-1"
    assert len(calls) == 2, "the judge's own call must still reach the evaluator"

    # Draining resets: the next task starts from zero, not from the last task's bill.
    assert cm.drain_judge_usage() == {}


def test_judge_meter_is_idempotent(judge):
    # Every run path calls set_judge_model, which installs. Double-wrapping would double-count.
    nl, _ = judge
    wrapped = nl.generate
    assert cm.install_judge_meter() is True
    assert nl.generate is wrapped, "installing twice must not wrap the wrapper"
    nl.generate(model="j")
    assert cm.drain_judge_usage()["judge_calls"] == 1


def test_judge_returns_the_message_untouched(judge):
    nl, _ = judge
    msg = nl.generate(model="j")
    assert msg.cost == 0.004 and msg.usage["prompt_tokens"] == 900


def test_judge_accounting_never_breaks_scoring(monkeypatch):
    """A judge message with no usage still returns normally — scoring outranks accounting."""
    import tau2.evaluator.evaluator_nl_assertions as nl

    sentinel = object()
    monkeypatch.setattr(nl, "generate", lambda **kw: sentinel)
    cm._judge_installed = False
    cm._judge.update(calls=0, input_tokens=0, output_tokens=0, cost=0.0, priced=0, model=None)
    cm.install_judge_meter()

    assert nl.generate(model="j") is sentinel
    u = cm.drain_judge_usage()
    assert u["judge_calls"] == 1          # a call happened, even if unpriceable
    assert u["judge_cost_usd"] is None    # unknown, not free
    cm._judge_installed = False
    cm._judge.update(calls=0, input_tokens=0, output_tokens=0, cost=0.0, priced=0, model=None)


def test_install_judge_meter_survives_an_absent_evaluator(monkeypatch):
    import builtins

    cm._judge_installed = False
    real_import = builtins.__import__

    def boom(name, *a, **k):
        if "evaluator_nl_assertions" in name:
            raise ImportError("no evaluator available")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", boom)
    assert cm.install_judge_meter() is False      # costs the field, never the run


def test_judge_fields_stay_separate_from_the_agents(judge):
    """Judging is SCORING spend. Folded into agent_cost_usd, "what this task cost" would mean one
    thing in agreement (which judges) and another in fidelity (which does not)."""
    nl, _ = judge
    nl.generate(model="j")

    row = cm.trajectory_usage([_Msg("assistant", {"prompt_tokens": 100, "completion_tokens": 10}, 0.01)])
    row.update(cm.drain_judge_usage())
    assert row["agent_cost_usd"] == pytest.approx(0.01)      # untouched by the judge
    assert row["agent_total_tokens"] == 110
    assert row["judge_cost_usd"] == pytest.approx(0.004)


def test_set_judge_model_installs_the_meter(monkeypatch):
    """The wiring itself: every scoring path goes through set_judge_model, so that is where the
    meter must be installed — not at each call site, which is what would get forgotten."""
    import tau2.evaluator.evaluator_nl_assertions as nl

    from simulation_evaluation.tau2_kit.benchmark.runner import set_judge_model

    monkeypatch.setattr(nl, "generate", lambda **kw: None)
    cm._judge_installed = False
    original = nl.generate
    set_judge_model("litellm_proxy/some-judge")
    assert nl.generate is not original, "set_judge_model must install the judge meter"
    assert nl.DEFAULT_LLM_NL_ASSERTIONS == "litellm_proxy/some-judge"
    cm._judge_installed = False


# ------------------------------------------------------------------ baseline
def test_costs_from_sims_uses_tau2_timing_and_has_no_sim_fields():
    sims = [
        _Sim("1", 0, 31.4, [_Msg("assistant", {"prompt_tokens": 1000, "completion_tokens": 50}, 0.01)]),
        _Sim("2", 1, 12.0, [_Msg("assistant", {"prompt_tokens": 500, "completion_tokens": 20}, 0.005)]),
    ]
    costs = cm.costs_from_sims(sims)
    assert sorted(costs) == [("1", 0), ("2", 1)]
    row = costs[("1", 0)]
    # The batch is concurrent, so a wall-clock stopwatch would time the batch. tau2 times each
    # simulation, and baseline has no capture step after it, so that duration IS the task.
    assert row["task_s"] == 31.4 and row["tau2_duration_s"] == 31.4
    assert row["agent_total_tokens"] == 1050
    # Baseline runs the real in-process env: no simulator, hence no sim_* fields at all.
    assert [k for k in row if k.startswith("sim_")] == []


def test_costs_from_sims_tolerates_a_missing_duration_and_no_sims():
    assert cm.costs_from_sims([_Sim("1", 0, None, [])])[("1", 0)]["task_s"] is None
    assert cm.costs_from_sims(None) == {}


def test_costs_from_sims_accepts_dict_shaped_sims():
    costs = cm.costs_from_sims([{"task_id": "9", "trial": 0, "duration": 5.0, "messages": []}])
    assert costs[("9", 0)]["task_s"] == 5.0
