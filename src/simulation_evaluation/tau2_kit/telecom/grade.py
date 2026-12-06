"""Grade a tool-call trajectory against a telecom task (ACTION + ENV_ASSERTION)."""

from __future__ import annotations

from tau2.data_model.message import ToolCall
from tau2.data_model.tasks import RewardType, Task
from tau2.environment.environment import Environment
from tau2.evaluator.evaluator_action import _check_actions


def grade(env: Environment, task: Task, tool_calls: list[ToolCall]) -> dict:
    crit = task.evaluation_criteria
    checks = []
    for a in crit.env_assertions or []:
        ok = env.run_env_assertion(a, raise_assertion_error=False)
        checks.append({"func_name": a.func_name, "env_type": str(getattr(a.env_type, "value", a.env_type)), "ok": bool(ok)})

    action_ok = None
    if RewardType.ACTION in crit.reward_basis:
        action_ok = all(c.action_match for c in _check_actions(tool_calls, crit.actions or []))

    reward = 1.0
    if RewardType.ENV_ASSERTION in crit.reward_basis and not all(c["ok"] for c in checks):
        reward = 0.0
    if action_ok is False:
        reward = 0.0
    return {"reward": reward, "env_assertions": checks, "action_ok": action_ok}
