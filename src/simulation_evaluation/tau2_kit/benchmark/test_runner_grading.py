"""run_real / run_sim transcript handling: merged transcript + recorded grading errors."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage, UserMessage

from .runner import _grade_real, _surface_sim


def _ts(n):
    return f"2026-10-21T12:00:{n:02d}.000000"


def _messages():
    u1 = UserMessage(role="user", content="help", timestamp=_ts(1))
    a_call = AssistantMessage(role="assistant", timestamp=_ts(2), tool_calls=[
        ToolCall(id="a1", name="get_customer_by_phone", arguments={}, requestor="assistant")])
    a_res = ToolMessage(id="a1", role="tool", content='{"x": 1}', requestor="assistant",
                        timestamp=_ts(3))
    r1 = AssistantMessage(role="assistant", content="toggle roaming", timestamp=_ts(4))
    u_call = UserMessage(role="user", timestamp=_ts(5), tool_calls=[
        ToolCall(id="u1", name="toggle_roaming", arguments={}, requestor="user")])
    u_res = ToolMessage(id="u1", role="tool", content="on", requestor="user", timestamp=_ts(6))
    orch = [u1, r1, u_call, u_res]
    traj = [u1, a_call, a_res, r1]
    return orch, traj


def _sim(messages):
    return SimpleNamespace(messages=list(messages), reward_info="ORIGINAL", info=None)


def _names(msgs):
    return [tc.name for m in msgs for tc in (getattr(m, "tool_calls", None) or [])]


def test_grade_real_scores_merged_transcript():
    orch, traj = _messages()
    sim = _sim(orch)
    seen = {}

    def evaluate(s, task, *a, **k):
        seen["names"] = _names(s.messages)
        return "SCORED"

    _grade_real(sim, "task", traj, domain="telecom", evaluate=evaluate)
    assert seen["names"] == ["get_customer_by_phone", "toggle_roaming"]
    assert sim.reward_info == "SCORED"
    assert _names(sim.messages) == ["get_customer_by_phone", "toggle_roaming"]
    assert not (sim.info or {}).get("grading_error")


def test_grade_real_telecom_records_scoring_error():
    orch, traj = _messages()
    sim = _sim(orch)

    def evaluate(*a, **k):
        raise ValueError("replay mismatch")

    _grade_real(sim, "task", traj, domain="telecom", evaluate=evaluate)
    assert sim.reward_info is None
    assert "replay mismatch" in sim.info["grading_error"]


def test_grade_real_other_domain_keeps_reward_on_scoring_error():
    orch, traj = _messages()
    sim = _sim(orch)

    def evaluate(*a, **k):
        raise ValueError("gold action raised")

    _grade_real(sim, "task", traj, domain="retail", evaluate=evaluate)
    assert sim.reward_info == "ORIGINAL"
    assert not (sim.info or {}).get("grading_error")


def test_grade_real_merge_failure_is_recorded_not_raised():
    orch, traj = _messages()
    orphan = ToolMessage(id="zz", role="tool", content="?", requestor="assistant",
                         timestamp=_ts(9))
    sim = _sim(orch)
    called = []
    _grade_real(sim, "task", traj + [orphan], domain="telecom",
                evaluate=lambda *a, **k: called.append(1))
    assert not called
    assert sim.reward_info is None
    assert "orphan" in sim.info["grading_error"]


def test_surface_sim_merges_and_reports_failure():
    orch, traj = _messages()
    sim = _sim(orch)
    assert _surface_sim(sim, traj) is True
    assert _names(sim.messages) == ["get_customer_by_phone", "toggle_roaming"]

    orphan = ToolMessage(id="zz", role="tool", content="?", requestor="assistant",
                         timestamp=_ts(9))
    sim = _sim(orch)
    assert _surface_sim(sim, traj + [orphan]) is False
    assert sim.reward_info is None
    assert "orphan" in sim.info["grading_error"]


def test_surface_normalizes_customer_tool_results_after_merge():
    orch, traj = _messages()
    orch[3] = ToolMessage(id="u1", role="tool", content='{"status":"on"}', requestor="user",
                          timestamp=_ts(6))
    sim = _sim(orch)
    assert _surface_sim(sim, traj) is True
    res = next(m for m in sim.messages if m.role == "tool" and m.requestor == "user")
    assert res.content == '{\n  "status": "on"\n}'


def test_in_run_evaluation_skips_the_replay_for_telecom_only():
    from tau2.evaluator.evaluator import EvaluationType

    from .runner import _in_run_evaluation

    assert _in_run_evaluation("telecom") == EvaluationType.ACTION
    assert _in_run_evaluation("retail") == EvaluationType.ALL_WITH_NL_ASSERTIONS
    assert _in_run_evaluation("airline") == EvaluationType.ALL_WITH_NL_ASSERTIONS


def test_grade_real_replays_mcp_error_answers_in_tau2_form():
    """The MCP layer words a raising tool as "ERROR calling 'x': ValueError: msg"; tau2's replay
    (Environment.get_response) produces "Error: msg". Grading must compare the two as equal --
    on a copy: the saved transcript keeps what the agent actually saw."""
    orch, traj = _messages()
    agent_err = "ERROR calling 'get_customer_by_phone': ValueError: no such customer"
    traj[2] = ToolMessage(id="a1", role="tool", content=agent_err, requestor="assistant",
                          timestamp=_ts(3), error=True)
    sim = _sim(orch)
    seen = {}

    def evaluate(s, task, *a, **k):
        seen["content"] = next(m.content for m in s.messages if m.role == "tool" and m.id == "a1")
        return "SCORED"

    _grade_real(sim, "task", traj, domain="telecom", evaluate=evaluate)
    assert seen["content"] == "Error: no such customer"
    assert next(m.content for m in sim.messages if m.role == "tool" and m.id == "a1") == agent_err
    assert sim.reward_info == "SCORED"


@pytest.mark.slow
def test_retail_mutating_tool_error_replays_through_tau2_set_state():
    """Cross-domain effect of _for_replay: a retail transcript whose agent hit an erroring
    MUTATING tool (MCP wording) used to make tau2's set_state raise (stale in-run reward kept);
    through _for_replay it replays and grades."""
    from tau2.data_model.simulation import SimulationRun, TerminationReason
    from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation
    from tau2.runner import get_tasks

    from .runner import _for_replay

    task = get_tasks("retail")[0]
    call = ToolCall(id="c1", name="cancel_pending_order", requestor="assistant",
                    arguments={"order_id": "#W0000000", "reason": "no longer needed"})
    msgs = [
        UserMessage(role="user", content="cancel my order", timestamp=_ts(1)),
        AssistantMessage(role="assistant", tool_calls=[call], timestamp=_ts(2)),
        ToolMessage(id="c1", role="tool", requestor="assistant", error=True, timestamp=_ts(3),
                    content="ERROR calling 'cancel_pending_order': ValueError: Order not found"),
        AssistantMessage(role="assistant", content="That order does not exist.", timestamp=_ts(4)),
    ]
    sim = SimulationRun(id="s", task_id=task.id, start_time=_ts(0), end_time=_ts(5), duration=1.0,
                        termination_reason=TerminationReason.USER_STOP, messages=msgs)

    def grade(s):
        return evaluate_simulation(s, task, EvaluationType.ENV, solo_mode=False, domain="retail")

    with pytest.raises(ValueError, match="Tool call"):
        grade(sim)  # the raw MCP wording: tau2's replay answers "Error: Order not found"
    ri = grade(_for_replay(sim))
    assert ri.reward in (0.0, 1.0) and ri.db_check is not None
