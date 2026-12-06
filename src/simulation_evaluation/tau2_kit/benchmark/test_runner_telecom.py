"""run_sim / run_real telecom wiring with tau2's run_single_task replaced by a scripted gold run.

tau2 has no scripted user (``DummyUser`` cannot generate messages), so the orchestrator itself
cannot run without an LLM. These tests stand in a fake ``run_single_task`` that drives the gold
actions the way a run does -- building the environment from the registry under the domain the
runner passes, agent calls to the platform, customer calls to the phone, a sync after every
step -- and check everything around it: per-task seed, sim-aware env registration, live-env
grading, the saved transcripts and companion files.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta

import pytest

_T0 = datetime(2026, 10, 21, 12, 0, 0)


class _Clock:
    def __init__(self):
        self.n = 0

    def __call__(self) -> str:
        self.n += 1
        return (_T0 + timedelta(milliseconds=self.n)).isoformat()


def _script(task, env, agent_call):
    """``(orchestrator_messages, agent_messages)`` for the task's gold actions.

    ``agent_call(name, arguments)`` executes an agent tool (sim: the backend over "MCP"; real:
    the orchestrator env's own tools, as the in-process MCP server does).
    """
    from tau2.data_model.message import (
        AssistantMessage,
        ToolCall,
        ToolMessage,
        UserMessage,
    )

    ts = _Clock()
    hello = UserMessage(role="user", content="my phone is broken", timestamp=ts())
    orch, agent = [hello], [hello]
    for i, a in enumerate(task.evaluation_criteria.actions or []):
        call = ToolCall(id=f"g{i}", name=a.name, arguments=a.arguments, requestor=a.requestor)
        if a.requestor == "assistant":
            agent.append(AssistantMessage(role="assistant", tool_calls=[call], timestamp=ts()))
            agent.append(ToolMessage(id=call.id, role="tool", requestor="assistant",
                                     content=agent_call(a.name, a.arguments), timestamp=ts()))
        else:
            ask = AssistantMessage(role="assistant", content=f"please {a.name}", timestamp=ts())
            orch.append(ask)
            agent.append(ask)
            orch.append(UserMessage(role="user", tool_calls=[call], timestamp=ts()))
            res = env.get_response(call)
            res.timestamp = ts()
            orch.append(res)
        env.sync_tools()
    bye = AssistantMessage(role="assistant", content="all fixed", timestamp=ts())
    orch.append(bye)
    agent.append(bye)
    return orch, agent


def _simulation(task, messages):
    from tau2.data_model.simulation import RewardInfo, SimulationRun, TerminationReason

    return SimulationRun(
        id="sim-1", task_id=task.id, start_time=_T0.isoformat(), end_time=_T0.isoformat(),
        duration=1.0, termination_reason=TerminationReason.AGENT_STOP, messages=messages,
        reward_info=RewardInfo(reward=0.0),
    )


def _fake_runner(monkeypatch, agent_call_for):
    """Patch tau2's run_single_task + the MCP agent's trajectory registry; returns the call log."""
    import tau2.runner as tau2_runner
    from tau2.runner import build_environment

    from simulation_evaluation.tau2_kit.mcp import mcp_agent

    trajectories: dict = {}
    log: list = []

    def run_single_task(config, task, seed=None, evaluation_type=None, **kw):
        env = build_environment(config.domain)
        init = task.initial_state
        env.set_state(init.initialization_data, init.initialization_actions, [])
        orch, agent = _script(task, env, agent_call_for(env))
        trajectories[task.id] = agent
        log.append({"domain": config.domain, "evaluation_type": evaluation_type, "env": env})
        return _simulation(task, orch)

    monkeypatch.setattr(tau2_runner, "run_single_task", run_single_task)
    monkeypatch.setattr(mcp_agent, "get_trajectory", lambda tid: trajectories.get(tid))
    return log


def _n_calls(messages, requestor=None):
    return sum(1 for m in messages for tc in (m.get("tool_calls") or [])
               if requestor is None or tc.get("requestor") == requestor)


def _task_id(i):
    from simulation_evaluation.tau2_kit.telecom.tasks import SMOKE_P2

    return SMOKE_P2[i]


@pytest.mark.slow
@pytest.mark.parametrize("i", [0, 3], ids=["refuel_roaming", "payment"])
def test_run_sim_telecom_grades_on_the_live_sim_env(monkeypatch, tmp_path, i):
    from tau2.evaluator.evaluator import EvaluationType

    from simulation_evaluation.tau2_kit.benchmark import runner
    from simulation_evaluation.tau2_kit.telecom.replay import Mapping
    from simulation_evaluation.tau2_kit.telecom.sim_backend import PerfectSimBackend

    backends: list = []

    def backend_factory(url, task_id, run_id, expected_sim):
        assert expected_sim == "tau2-telecom"
        backends.append(PerfectSimBackend())
        return backends[-1]

    monkeypatch.setenv("SIM_MCP_URL", "http://127.0.0.1:9/mcp/sse")  # nothing listens; best-effort reads fail fast
    monkeypatch.setattr(runner, "_telecom_sim_backend", backend_factory)
    monkeypatch.setattr(runner, "_telecom_mapping", lambda skill: Mapping(lambda d: d, lambda s, base: s))
    log = _fake_runner(monkeypatch, lambda env: lambda name, args: backends[-1].call_tool(name, args))

    sims = runner.run_sim("telecom", name="t", task_ids=[_task_id(i)], task_split="base",
                          save_dir=tmp_path, show=False)

    assert log[0]["domain"] == "telecom_sim"
    assert log[0]["evaluation_type"] == EvaluationType.ACTION  # no in-run replay of a sim-coupled phone
    live = log[0]["env"]
    assert live.sync_error is None
    # The live env's agent DB is the sim's state, which carries the agent's writes.
    assert live.tools.db.model_dump(mode="json") == backends[-1].get_state()

    ri = sims[0].reward_info
    assert ri is not None and ri.env_assertions, sims[0].info
    assert ri.reward == 1.0
    assert not (sims[0].info or {}).get("grading_error")

    out = tmp_path / "telecom" / "runs" / "sim" / "t"
    saved = json.loads((out / "results.json").read_text())["simulations"][0]
    assert saved["reward_info"]["env_assertions"]
    assert _n_calls(saved["messages"], "user") > 0  # customer tool calls kept
    n_agent = _n_calls(saved["messages"], "assistant")
    meta = json.loads((out / "meta.json").read_text())
    assert meta["per_task"][0]["n_tool_calls"] == n_agent  # companion counts the AGENT's calls only

    # The task's own S0 -- the sim's state right after this task's seed PUT, before any call --
    # beside its state; no run-level S0 (the reset world is no telecom task's starting point).
    from simulation_evaluation.tau2_kit.eval import agreement_capture as cap
    from simulation_evaluation.tau2_kit.telecom.replay import _agent_db, build_env
    from simulation_evaluation.tau2_kit.telecom.tasks import base_tasks

    task = next(t for t in base_tasks() if t.id == _task_id(i))
    assert json.loads((cap.task_dir(out, task.id, 0) / "S0.json").read_text()) == _agent_db(build_env(task))
    assert not (out / "S0.json").exists()


@pytest.mark.slow
def test_run_sim_telecom_seed_failure_is_unscored_and_skips_the_run(monkeypatch, tmp_path):
    from simulation_evaluation.tau2_kit.benchmark import runner
    from simulation_evaluation.tau2_kit.telecom.replay import Mapping
    from simulation_evaluation.tau2_kit.telecom.sim_backend import PerfectSimBackend

    class Lossy(PerfectSimBackend):
        def get_state(self):
            st = super().get_state()
            st["lines"] = st["lines"][1:]
            return st

    monkeypatch.setenv("SIM_MCP_URL", "http://127.0.0.1:9/mcp/sse")
    monkeypatch.setattr(runner, "_telecom_sim_backend", lambda *a, **k: Lossy())
    monkeypatch.setattr(runner, "_telecom_mapping", lambda skill: Mapping(lambda d: d, lambda s, base: s))
    log = _fake_runner(monkeypatch, lambda env: None)

    sims = runner.run_sim("telecom", name="t", task_ids=[_task_id(0)], task_split="base",
                          save_dir=tmp_path, show=False)
    assert log == []  # no agent/user spend on a task whose seed did not land
    assert sims[0].reward_info is None
    assert "seed_mismatch" in sims[0].info["grading_error"]


@pytest.mark.slow
def test_run_real_telecom_companions_count_agent_calls_only(monkeypatch, tmp_path):
    from simulation_evaluation.tau2_kit.benchmark import runner

    def agent_call_for(env):
        from tau2.data_model.message import ToolCall

        def call(name, args):
            return env.get_response(ToolCall(id="x", name=name, arguments=args, requestor="assistant")).content
        return call

    log = _fake_runner(monkeypatch, agent_call_for)
    sims = runner.run_real("telecom", name="t", task_ids=[_task_id(0)], task_split="base",
                           save_dir=tmp_path, show=False)

    from tau2.evaluator.evaluator import EvaluationType

    assert log[0]["evaluation_type"] == EvaluationType.ACTION
    ri = sims[0].reward_info
    assert ri is not None and ri.env_assertions and ri.reward == 1.0, sims[0].info
    out = tmp_path / "telecom" / "runs" / "real" / "t"
    saved = json.loads((out / "results.json").read_text())["simulations"][0]
    assert _n_calls(saved["messages"], "user") > 0
    meta = json.loads((out / "meta.json").read_text())
    assert meta["per_task"][0]["n_tool_calls"] == _n_calls(saved["messages"], "assistant")
    traj = json.loads((out / "trajectory.json").read_text())
    assert _n_calls(traj["tasks"][0]["messages"]) == _n_calls(saved["messages"], "assistant")


@pytest.mark.slow
def test_run_real_telecom_without_trajectory_is_unscored(monkeypatch, tmp_path):
    """No agent trajectory -> nothing to grade on: the in-run ACTION-only reward never checked the
    env assertions, so it must not stand."""
    from simulation_evaluation.tau2_kit.benchmark import runner
    from simulation_evaluation.tau2_kit.mcp import mcp_agent

    def agent_call_for(env):
        from tau2.data_model.message import ToolCall

        return lambda name, args: env.get_response(
            ToolCall(id="x", name=name, arguments=args, requestor="assistant")).content

    _fake_runner(monkeypatch, agent_call_for)
    monkeypatch.setattr(mcp_agent, "get_trajectory", lambda tid: None)
    sims = runner.run_real("telecom", name="t", task_ids=[_task_id(0)], task_split="base",
                           save_dir=tmp_path, show=False)
    assert sims[0].reward_info is None
    assert "no agent trajectory" in sims[0].info["grading_error"]


@pytest.mark.slow
def test_run_real_telecom_capture_replays_the_merged_transcript(monkeypatch, tmp_path):
    """Agreement's real-side state is the run's platform: the task env after the MERGED transcript
    (agent + customer calls). On the payment task the customer's make_payment pays the bill, which
    an agent-calls-only replay dropped. S0 is the task's own (initial state applied, no call)."""
    from simulation_evaluation.tau2_kit.benchmark import runner
    from simulation_evaluation.tau2_kit.eval import agreement_capture as cap
    from simulation_evaluation.tau2_kit.eval.state_transform import transform_real_state
    from simulation_evaluation.tau2_kit.telecom.replay import _agent_db, build_env
    from simulation_evaluation.tau2_kit.telecom.tasks import base_tasks, payment_smoke_id

    def agent_call_for(env):
        from tau2.data_model.message import ToolCall

        return lambda name, args: env.get_response(
            ToolCall(id="x", name=name, arguments=args, requestor="assistant")).content

    skill = "tau2-telecom"
    task = next(t for t in base_tasks() if t.id == payment_smoke_id())
    log = _fake_runner(monkeypatch, agent_call_for)
    sims = runner.run_real("telecom", name="t", task_ids=[task.id], task_split="base",
                           save_dir=tmp_path, show=False, skill=skill)
    assert sims[0].reward_info and sims[0].reward_info.reward == 1.0, sims[0].info

    out = tmp_path / "telecom" / "runs" / "real" / "t"
    d = cap.task_dir(out, task.id, 0)
    run_world = log[0]["env"].tools.db.model_dump(mode="json")  # the env the run itself used
    assert json.loads((d / "state.real-shape.json").read_text()) == run_world
    assert json.loads((d / "state.json").read_text()) == transform_real_state(skill, run_world)
    bill_id = next(a.arguments["bill_id"] for a in task.evaluation_criteria.actions
                   if a.name == "send_payment_request")
    bill = lambda st: next(b for b in st["bills"] if b["bill_id"] == bill_id)  # noqa: E731
    assert bill(json.loads((d / "state.real-shape.json").read_text()))["status"] == "Paid"

    s0 = _agent_db(build_env(task))
    assert json.loads((d / "S0.real-shape.json").read_text()) == s0
    assert json.loads((d / "S0.json").read_text()) == transform_real_state(skill, s0)
    assert bill(s0)["status"] != "Paid"  # the task's own S0 carries the unpaid bill
    assert not (out / "S0.json").exists()  # no run-level (static seed) S0 for telecom


# ── airline/retail capture unchanged ─────────────────────────────────────────


@pytest.mark.parametrize("domain", ["airline", "retail"])
def test_capture_real_airline_retail_unchanged(monkeypatch, tmp_path, domain):
    """Run-level S0 from an action-less replay; per-task state from replaying the AGENT's calls
    with the task's init -- no per-task S0."""
    from types import SimpleNamespace

    from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage

    from simulation_evaluation.tau2_kit.benchmark import runner
    from simulation_evaluation.tau2_kit.eval import agreement_capture as cap
    from simulation_evaluation.tau2_kit.eval import fidelity

    replays: list = []

    def fake_replay_real(dom, actions, init_actions=None, init_data=None):
        replays.append((dom, actions, init_actions, init_data))
        return [{"users": [0]}, {"users": [len(actions)]}], []

    monkeypatch.setattr(fidelity, "replay_real", fake_replay_real)
    saved: list = []
    monkeypatch.setattr(cap, "save_s0", lambda d, st, **kw: saved.append(("S0", st, kw)) or "ok")
    monkeypatch.setattr(cap, "save_state", lambda d, tid, tr, st, **kw: saved.append(("state", st, kw)) or "ok")
    monkeypatch.setattr(cap, "save_task_s0", lambda *a, **k: pytest.fail("no per-task S0 outside telecom"))

    assert runner._capture_real_s0(tmp_path, domain, "sk") == "ok"
    assert replays.pop() == (domain, [], None, None)

    call = ToolCall(id="c1", name="get_user_details", arguments={"user_id": "u"}, requestor="assistant")
    traj = [AssistantMessage(role="assistant", tool_calls=[call]),
            ToolMessage(id="c1", role="tool", requestor="assistant", content="{}")]
    task = SimpleNamespace(id="7", initial_state=SimpleNamespace(initialization_actions=["ia"],
                                                                 initialization_data="idata"))
    sim = SimpleNamespace(info={}, messages=["merged transcript, not replayed"])
    assert runner._capture_real_state(tmp_path, task, 0, sim, traj, domain=domain, skill="sk") == "ok"
    assert replays.pop() == (domain, [{"tool": "get_user_details", "args": {"user_id": "u"}}], ["ia"], "idata")
    assert saved == [("S0", {"users": [0]}, {"skill": "sk", "transform": True}),
                     ("state", {"users": [1]}, {"skill": "sk", "transform": True})]


# ── the graded live env must be coupled ──────────────────────────────────────


def test_uncoupled_live_env_is_never_graded():
    from types import SimpleNamespace

    from simulation_evaluation.tau2_kit.benchmark import runner

    ctor = lambda env: SimpleNamespace(last_env=lambda: env)  # noqa: E731
    with pytest.raises(RuntimeError, match="never built"):
        runner._coupled_live_env(ctor(None))
    with pytest.raises(RuntimeError, match="never coupled"):
        runner._coupled_live_env(ctor(SimpleNamespace(coupled=False, n_syncs=0)))
    with pytest.raises(RuntimeError, match="never coupled"):
        runner._coupled_live_env(ctor(SimpleNamespace(coupled=True, n_syncs=0)))
    env = SimpleNamespace(coupled=True, n_syncs=3)
    assert runner._coupled_live_env(ctor(env)) is env
