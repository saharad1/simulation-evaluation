import pytest

from .replay import replay_real
from .tasks import smoke_tasks


@pytest.mark.slow
def test_real_replay_solves_every_smoke_task():
    failed = []
    for t in smoke_tasks():
        r = replay_real(t)
        if r.status != "ok" or r.grade["reward"] != 1.0:
            failed.append(t.id)
    assert not failed, f"real gold replay failed for: {failed}"


def _refuel_task():
    for t in smoke_tasks():
        if any(a.name == "refuel_data" for a in t.evaluation_criteria.actions or []):
            return t
    pytest.skip("no smoke task with refuel_data")


@pytest.mark.slow
def test_raw_answer_preserves_number_types():
    import json

    r = replay_real(_refuel_task())
    step = next(s for s in r.steps if s.name == "refuel_data")
    raw = json.loads(step.raw_answer)
    assert isinstance(raw["new_data_refueling_gb"], (int, float))
    assert raw["new_data_refueling_gb"] == 2.0
    assert '"new_data_refueling_gb": "2.0"' in step.answer


@pytest.mark.slow
def test_answer_unchanged_vs_get_response():
    from tau2.data_model.message import ToolCall

    from .replay import build_env

    for t in smoke_tasks():
        r = replay_real(t)
        env = build_env(t)
        for i, a in enumerate(t.evaluation_criteria.actions or []):
            msg = env.get_response(ToolCall(id=f"g{i}", name=a.name, arguments=a.arguments, requestor=a.requestor))
            assert r.steps[i].answer == (msg.content or ""), (t.id, i)
            assert r.steps[i].error == bool(msg.error), (t.id, i)
