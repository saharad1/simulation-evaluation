"""The sim-aware telecom environment: the real phone coupled to the SIMULATED platform."""

from __future__ import annotations

import pytest

from .replay import Mapping
from .sim_backend import PerfectSimBackend

ID = Mapping(to_sim=lambda d: d, from_sim=lambda s, base: s)


def _seeded(task):
    """A PerfectSimBackend seeded with the task's S0, plus the sim-aware env built from it the way
    the orchestrator does (registry constructor, then the task's initial state)."""
    from tau2.registry import registry

    from . import sim_env
    from .replay import seed

    backend = PerfectSimBackend()
    _, s0, _ = seed(task, backend, ID)
    ctor = sim_env.make_constructor(backend, ID, s0)
    sim_env.activate(ctor)
    env = registry.get_env_constructor(sim_env.DOMAIN)(solo_mode=False)
    init = task.initial_state
    env.set_state(init.initialization_data, init.initialization_actions, [])
    assert ctor.last_env() is env
    return backend, env


def _phone_line(backend, env):
    return backend.tools._get_line_by_phone(env.user_tools.db.surroundings.phone_number)


def _task(i: int = 0):
    from .tasks import SMOKE_P2, base_tasks

    by_id = {t.id: t for t in base_tasks()}
    return by_id[SMOKE_P2[i]]


# ── registration ─────────────────────────────────────────────────────────────


def test_activate_is_idempotent_and_switches_the_active_constructor():
    from tau2.registry import registry

    from . import sim_env

    made = []

    def ctor_a(**kw):
        made.append(("a", kw))
        return "A"

    def ctor_b(**kw):
        made.append(("b", kw))
        return "B"

    sim_env.activate(ctor_a)
    sim_env.activate(ctor_a)  # a second run_sim in the same process
    assert registry.get_env_constructor(sim_env.DOMAIN)(solo_mode=False) == "A"
    sim_env.activate(ctor_b)
    assert registry.get_env_constructor(sim_env.DOMAIN)(solo_mode=False) == "B"
    assert made == [("a", {"solo_mode": False}), ("b", {"solo_mode": False})]
    assert registry.get_tasks_loader(sim_env.DOMAIN) is registry.get_tasks_loader("telecom")


def test_no_active_constructor_raises(monkeypatch):
    from tau2.registry import registry

    from . import sim_env

    sim_env.activate(lambda **kw: None)
    monkeypatch.setattr(sim_env, "_ACTIVE", None)
    with pytest.raises(RuntimeError, match="no active"):
        registry.get_env_constructor(sim_env.DOMAIN)()


# ── sync reads the backend ───────────────────────────────────────────────────


@pytest.mark.slow
def test_sim_env_sync_reads_backend():
    from tau2.domains.telecom.data_model import LineStatus

    backend, env = _seeded(_task(0))
    line = _phone_line(backend, env)
    assert env.user_tools.db.surroundings.line_active == (line.status == LineStatus.ACTIVE)

    # The agent's write lands on the SIM only; the phone must follow it after a sync.
    line.status = LineStatus.SUSPENDED if line.status == LineStatus.ACTIVE else LineStatus.ACTIVE
    env.sync_tools()
    assert env.sync_error is None
    assert env.user_tools.db.surroundings.line_active == (line.status == LineStatus.ACTIVE)
    assert env.tools.db.model_dump(mode="json") == backend.get_state()


@pytest.mark.slow
def test_sim_env_error_answer_still_syncs():
    """Review Focus 4: the harness answers a write with an error string -> the platform is
    unchanged, the phone still syncs from the mirrored platform, nothing raises."""
    task = _task(0)
    backend, env = _seeded(task)
    line = _phone_line(backend, env)
    before = backend.get_state()
    roaming_before = env.user_tools.db.surroundings.roaming_allowed

    answer = backend.call_tool("enable_roaming", {"customer_id": "nobody", "line_id": line.line_id})
    assert answer.startswith("Error")
    env.sync_tools()
    assert env.sync_error is None
    assert backend.get_state() == before
    assert env.user_tools.db.surroundings.roaming_allowed == roaming_before == bool(line.roaming_enabled)

    # ...and a write that does land reaches the phone.
    customer = backend.tools.get_customer_by_phone(env.user_tools.db.surroundings.phone_number)
    answer = backend.call_tool("enable_roaming", {"customer_id": customer.customer_id, "line_id": line.line_id})
    assert not answer.startswith("Error"), answer
    env.sync_tools()
    assert env.user_tools.db.surroundings.roaming_allowed is True


@pytest.mark.slow
def test_unusable_sim_state_is_recorded_not_raised():
    task = _task(0)
    backend, env = _seeded(task)
    line = _phone_line(backend, env)

    class Dropping(PerfectSimBackend):
        def get_state(self):
            st = super().get_state()
            st["lines"] = [x for x in st["lines"] if x["line_id"] != line.line_id]
            return st

    backend.__class__ = Dropping
    env.sync_tools()  # stock sync: "line not found for phone number" -> sim_state_invalid
    assert env.sync_error["kind"] == "sim_state_invalid", env.sync_error


@pytest.mark.slow
def test_transport_failure_is_a_pipeline_error():
    backend, env = _seeded(_task(0))

    def boom():
        raise OSError("connection reset")

    backend.get_state = boom
    env.sync_tools()
    assert env.sync_error["kind"] == "pipeline_error"
    assert "connection reset" in env.sync_error["error"]


@pytest.mark.slow
@pytest.mark.parametrize(("status", "kind"), [(422, "sim_state_invalid"), (404, "sim_state_invalid"),
                                              (409, "pipeline_error"), (500, "pipeline_error")])
def test_writeback_patch_rejection_is_classified(status, kind):
    """A sim schema rejection of the payment write-back (4xx, not the 409 identity refusal) is a
    sim failure; the identity refusal and 5xx stay pipeline errors."""
    from .sim_backend import HarnessError

    task = _task(3)  # the payment task
    backend, env = _seeded(task)

    def reject(store, record_id, patch):
        raise HarnessError(status, "rejected")

    backend.update_record = reject
    _scripted_run(task, backend, env)
    assert env.sync_error is not None
    assert env.sync_error["kind"] == kind, env.sync_error
    assert f"HTTP {status}" in env.sync_error["error"]


# ── live-env grading of a scripted run ───────────────────────────────────────


def _scripted_run(task, backend, env):
    """Drive the gold actions the way a run does: agent writes go to the sim (MCP), customer
    actions to the phone through the env, a sync after every step. Returns the merged-transcript
    messages (agent + customer tool calls with their results)."""
    from tau2.data_model.message import (
        AssistantMessage,
        ToolCall,
        ToolMessage,
        UserMessage,
    )

    msgs = []
    for i, a in enumerate(task.evaluation_criteria.actions or []):
        call = ToolCall(id=f"g{i}", name=a.name, arguments=a.arguments, requestor=a.requestor)
        if a.requestor == "assistant":
            msgs.append(AssistantMessage(role="assistant", tool_calls=[call]))
            msgs.append(ToolMessage(id=call.id, role="tool", requestor="assistant",
                                    content=backend.call_tool(a.name, a.arguments)))
        else:
            msgs.append(UserMessage(role="user", tool_calls=[call]))
            msgs.append(env.get_response(call))
        env.sync_tools()
    return msgs


@pytest.mark.slow
@pytest.mark.parametrize("i", [0, 3], ids=["refuel_roaming", "payment"])
def test_scripted_gold_run_is_graded_on_the_live_env(i):
    from types import SimpleNamespace

    from simulation_evaluation.tau2_kit.benchmark.runner import _evaluate_sim_checks

    task = _task(i)
    backend, env = _seeded(task)
    sim = SimpleNamespace(messages=_scripted_run(task, backend, env), reward_info=None, info=None)
    ri = _evaluate_sim_checks(sim, task, "telecom", live_env=env)
    assert ri.env_assertions, ri
    assert all(c.met for c in ri.env_assertions)
    assert ri.reward == 1.0
    assert env.sync_error is None


@pytest.mark.slow
def test_no_agent_writes_fails_the_env_assertions():
    """Same customer actions, but the agent never writes: graded on the live env, it is unsolved."""
    from types import SimpleNamespace

    from tau2.data_model.message import ToolCall, ToolMessage, UserMessage

    from simulation_evaluation.tau2_kit.benchmark.runner import _evaluate_sim_checks

    task = _task(0)
    _backend, env = _seeded(task)
    msgs = []
    for j, a in enumerate(task.evaluation_criteria.actions or []):
        if a.requestor == "user":
            call = ToolCall(id=f"g{j}", name=a.name, arguments=a.arguments, requestor="user")
            msgs += [UserMessage(role="user", tool_calls=[call]), env.get_response(call)]
            env.sync_tools()
    assert all(isinstance(m, (UserMessage, ToolMessage)) for m in msgs)
    ri = _evaluate_sim_checks(SimpleNamespace(messages=msgs, reward_info=None, info=None), task, "telecom", live_env=env)
    assert ri.env_assertions and ri.reward == 0.0


@pytest.mark.slow
def test_sim_state_invalid_scores_unsolved():
    from types import SimpleNamespace

    from simulation_evaluation.tau2_kit.benchmark.runner import _evaluate_sim_checks

    task = _task(0)
    backend, env = _seeded(task)
    msgs = _scripted_run(task, backend, env)
    env._record("sim_state_invalid", "ValueError: line vanished")
    ri = _evaluate_sim_checks(SimpleNamespace(messages=msgs, reward_info=None, info=None), task, "telecom", live_env=env)
    assert ri.reward == 0.0
    assert "line vanished" in ri.info["sim_state_invalid"]


@pytest.mark.slow
def test_pipeline_error_raises_for_the_runner_to_record():
    from types import SimpleNamespace

    from simulation_evaluation.tau2_kit.benchmark.runner import (
        SimPipelineError,
        _evaluate_sim_checks,
    )

    task = _task(0)
    _backend, env = _seeded(task)
    env._record("pipeline_error", "OSError: connection reset")
    with pytest.raises(SimPipelineError, match="connection reset"):
        _evaluate_sim_checks(SimpleNamespace(messages=[], reward_info=None, info=None), task, "telecom", live_env=env)


@pytest.mark.slow
@pytest.mark.skip(reason="live-only: tau2 has no scripted user (DummyUser cannot generate messages), so run_sim "
                         "needs a real LLM user simulator; covered by `just exp runs/sim telecom_smoke` and the "
                         "scripted live-env grading tests above")
def test_run_sim_telecom_scores_live_env():
    pass


@pytest.mark.slow
def test_premature_termination_scores_zero_like_the_real_side():
    """tau2's evaluate_simulation (the real side) gives 0 to any run not ended by AGENT_STOP /
    USER_STOP; a sim run cut off at max_steps must not score 1.0 on a solved live env."""
    from types import SimpleNamespace

    from tau2.data_model.simulation import TerminationReason

    from simulation_evaluation.tau2_kit.benchmark.runner import _evaluate_sim_checks

    task = _task(0)
    backend, env = _seeded(task)
    msgs = _scripted_run(task, backend, env)
    sim = SimpleNamespace(messages=msgs, reward_info=None, info=None,
                          termination_reason=TerminationReason.MAX_STEPS)
    ri = _evaluate_sim_checks(sim, task, "telecom", live_env=env)
    assert ri.reward == 0.0
    assert "max_steps" in ri.info["premature_termination"]
    assert ri.env_assertions and all(c.met for c in ri.env_assertions)  # kept for diagnosis
