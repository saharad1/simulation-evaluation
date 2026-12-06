"""Tests for transcript.merge — the orchestrator ∪ agent transcript that grading replays."""

from __future__ import annotations

import itertools

import pytest
from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage, UserMessage

from .transcript import merge


def _ts(n: int) -> str:
    return f"2026-10-21T12:00:{n:02d}.000000"


def _user(n, text):
    return UserMessage(role="user", content=text, timestamp=_ts(n))


def _reply(n, text):
    return AssistantMessage(role="assistant", content=text, timestamp=_ts(n))


def _call(n, role, cid, name, requestor, **args):
    cls = UserMessage if role == "user" else AssistantMessage
    return cls(role=role, timestamp=_ts(n),
               tool_calls=[ToolCall(id=cid, name=name, arguments=args, requestor=requestor)])


def _result(n, cid, requestor, content="ok"):
    return ToolMessage(id=cid, role="tool", content=content, requestor=requestor, timestamp=_ts(n))


def _conversation():
    """greeting → user text → [agent inner call+result] → reply → user phone call+result →
    user text → reply. Orchestrator holds user calls; agent holds its inner calls."""
    greet = _reply(0, "Hi! How can I help?")
    u1 = _user(1, "My data is not working")
    a_call = _call(2, "assistant", "a1", "get_customer_by_phone", "assistant", phone="555")
    a_res = _result(3, "a1", "assistant")
    r1 = _reply(4, "Please toggle roaming")
    u_call = _call(5, "user", "u1", "toggle_roaming", "user")
    u_res = _result(6, "u1", "user")
    u2 = _user(7, "Done")
    r2 = _reply(8, "Great")
    orch = [greet, u1, r1, u_call, u_res, u2, r2]
    agent = [greet, u1, a_call, a_res, r1, u2, r2]
    return orch, agent


def _tool_names(msgs):
    return [tc.name for m in msgs for tc in (getattr(m, "tool_calls", None) or [])]


def test_merge_keeps_user_tool_calls():
    orch, agent = _conversation()
    merged = merge(orch, agent)
    assert "toggle_roaming" in _tool_names(merged)
    assert "get_customer_by_phone" in _tool_names(merged)
    assert any(m.role == "tool" and m.requestor == "user" for m in merged)


def test_merge_orders_inner_calls_between_user_and_reply():
    orch, agent = _conversation()
    merged = merge(orch, agent)
    texts = [(m.role, m.content, _tool_names([m])) for m in merged]
    assert texts == [
        ("assistant", "Hi! How can I help?", []),
        ("user", "My data is not working", []),
        ("assistant", None, ["get_customer_by_phone"]),
        ("tool", "ok", []),
        ("assistant", "Please toggle roaming", []),
        ("user", None, ["toggle_roaming"]),
        ("tool", "ok", []),
        ("user", "Done", []),
        ("assistant", "Great", []),
    ]
    assert [m.turn_idx for m in merged] == list(range(len(merged)))


def test_merge_dedupes_shared_messages():
    orch, agent = _conversation()
    # Shared messages arrive as distinct copies (tau2's get_trajectory deep-copies).
    orch = [m.model_copy(deep=True) for m in orch]
    merged = merge(orch, agent)
    assert len(merged) == 9
    assert [m.content for m in merged].count("My data is not working") == 1
    assert [m.content for m in merged].count("Great") == 1


def test_merge_does_not_mutate_inputs():
    orch, agent = _conversation()
    merge(orch, agent)
    assert all(m.turn_idx is None for m in agent)


def test_merge_rejects_orphan_tool_result():
    orch, agent = _conversation()
    orphan = _result(9, "zz", "assistant")
    with pytest.raises(ValueError):
        merge(orch, agent + [orphan])


def test_merge_rejects_misordered_tool_result():
    orch, agent = _conversation()
    # The agent's result is stamped after its reply: the call is no longer followed by it.
    agent[3] = _result(4, "a1", "assistant")
    agent[4] = orch[2] = _reply(3, "Please toggle roaming")
    with pytest.raises(ValueError):
        merge(orch, agent)


def test_merge_without_user_tool_calls_equals_agent_calls():
    """airline/retail: no customer tools, so the merge adds nothing to the agent's calls."""
    orch, agent = _conversation()
    orch = [m for m in orch if not (m.role == "tool" or getattr(m, "tool_calls", None))]
    merged = merge(orch, agent)
    def calls(msgs):
        return [(tc.id, tc.name, tc.arguments) for m in msgs
                for tc in (getattr(m, "tool_calls", None) or [])]
    assert calls(merged) == calls(agent)
    assert [m.content for m in merged] == [m.content for m in agent]


# --------------------------------------------------------------------------------------------
# Slow: the merged transcript replays into a real telecom env to the same final state.
# --------------------------------------------------------------------------------------------
TASK_ID = ("[mobile_data_issue]data_usage_exceeded|user_abroad_roaming_enabled_off"
           "[PERSONA:Easy]")


@pytest.mark.slow
def test_merged_replay_matches_live_env():
    from tau2.runner import build_environment

    from simulation_evaluation.tau2_kit.telecom.replay import build_env
    from simulation_evaluation.tau2_kit.telecom.tasks import base_tasks

    task = next(t for t in base_tasks() if t.id == TASK_ID)
    gold = task.evaluation_criteria.actions
    assert {a.requestor for a in gold} == {"user", "assistant"}

    live = build_env(task)
    clock = itertools.count()

    def ts():
        return f"2026-10-21T12:00:00.{next(clock):06d}"

    orch: list = []
    agent: list = []

    def shared(m):
        orch.append(m)
        agent.append(m)

    shared(AssistantMessage(role="assistant", content="Hi! How can I help?", timestamp=ts()))
    shared(UserMessage(role="user", content="My mobile data stopped working.", timestamp=ts()))
    # Turns follow gold order; each call goes through make_tool_call like the orchestrator /
    # MCP agent would, and the call + result are recorded on the requestor's side.
    for i, a in enumerate(gold):
        tc = ToolCall(id=f"c{i}", name=a.name, arguments=a.arguments, requestor=a.requestor)
        resp = live.get_response(tc)  # make_tool_call + sync_tools + to_json_str
        if a.requestor == "user":
            orch.append(UserMessage(role="user", tool_calls=[tc], timestamp=ts()))
            orch.append(resp.model_copy(update={"timestamp": ts()}))
            shared(UserMessage(role="user", content="Done.", timestamp=ts()))
        else:
            agent.append(AssistantMessage(role="assistant", tool_calls=[tc], timestamp=ts()))
            agent.append(resp.model_copy(update={"timestamp": ts()}))
            shared(AssistantMessage(role="assistant", content="Done on my side.", timestamp=ts()))

    merged = merge(orch, agent)

    def replay(history):
        env = build_environment("telecom")
        init = task.initial_state
        env.set_state(init.initialization_data, init.initialization_actions, history)
        return env

    fresh = replay(merged)
    assert fresh.get_db_hash() == live.get_db_hash()
    assert fresh.get_user_db_hash() == live.get_user_db_hash()

    # The bug this fixes: the agent's view alone loses the customer's phone writes.
    agent_only = replay(agent)
    assert agent_only.get_user_db_hash() != live.get_user_db_hash()


def test_task_conversation_carries_grading_error():
    from types import SimpleNamespace

    from .transcript import task_conversation

    sim = {"task_id": "t", "trial": 0, "reward_info": None, "messages": [],
           "info": {"grading_error": "scoring failed: boom"}}
    conv = task_conversation(sim, SimpleNamespace(model_dump=lambda: {}))
    assert conv["reward"] is None
    assert conv["grading_error"] == "scoring failed: boom"
    assert "grading_error" not in task_conversation({**sim, "info": None}, {})


def _meta_for(domain: str, mode: str) -> dict:
    from .transcript import build_meta

    data = {"info": {"environment_info": {"domain_name": domain}}, "simulations": []}
    return build_meta(data, mode=mode, run_name="r")


def test_meta_scored_for_telecom_sim_only():
    """Telecom sim runs are graded on the live sim-aware env; airline/retail sim runs stay unscored."""
    tel = _meta_for("telecom", "sim")
    assert tel["scored"] is True
    assert "unscored" not in tel["mcp"]["served_from"]
    for domain in ("airline", "retail"):
        m = _meta_for(domain, "sim")
        assert m["scored"] is False
        assert m["mcp"]["served_from"] == "simulation harness (LLM-faked, unscored)"
    assert _meta_for("retail", "real")["scored"] is True
