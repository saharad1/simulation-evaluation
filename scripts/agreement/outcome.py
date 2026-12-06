#!/usr/bin/env python3
"""Did the agent succeed at the task — scored the same way on the real and the sim side.

    scripts/agreement/outcome.py --self-check

Imported by ``behavior.py``. Success here is tau2's own DATABASE criterion: replay the run's tool
calls into a fresh real environment and compare its database with the one tau2's gold actions
produce (``EnvironmentEvaluator.calculate_reward``'s DB check, reimplemented only in how the
calls are fed in).

WHY NOT THE RECORDED REWARD. The sim side's tau2 reward skips the DB check (the sim's world is
not tau2's), so it is inflated — 92 sim successes against 54 real on the 2026-10-19 retail cell.
And tau2's own scorer cannot simply be pointed at a sim conversation: ``Environment.set_state``
re-executes every write and RAISES if its result differs from the recorded one, which a sim
answer often does. Replaying the CALLS (not the conversation) into the real environment asks
the question that matters for an agent gap — had the agent done in the real world what it did
in the sim, would the task have succeeded — and it asks it identically for both sides.

TELECOM is different: its tau2 grade (env assertions on a phone-aware environment) IS the
success criterion, and a DB-hash replay of the agent's calls cannot see the phone. Both sides
carry that grade in their own ``results.json`` (``reward_info.reward``; the sim side is graded
on an environment mirrored from the sim), so telecom success is read from there: ``cell_success``.
A run with no grade (``reward_info`` None — a pipeline/grading error) is None: excluded, not 0.

NOT SCORED: tau2's NL assertions (40 of 114 retail tasks), which an LLM judges from what the
agent said. They measure the agent's wording, not the world it left, so they are left out of
both sides alike; the result is the DB component of the reward, not the whole reward.
"""

from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]


def _domain_of(skill: str) -> str:
    sys.path.insert(0, str(REPO / "src"))
    from simulation_evaluation.tau2_kit.eval.state_transform import domain_of

    return domain_of(skill)


def resolve_domain(cfg: dict[str, Any]) -> str:
    """The tau2 domain a cell was run in: the config's ``domain``, else the skill's overlay
    ``meta.json`` (``real_tau2_domain``), else fail. Never a silent default — the wrong domain
    means the wrong write-tool set and the wrong gold task pool, and still looks like a result."""
    if cfg.get("domain"):
        return cfg["domain"]
    skill = cfg.get("skill")
    if not skill:
        raise SystemExit("cannot resolve the domain: the cell's config.used.json has neither "
                         "`domain` nor `skill`")
    try:
        return _domain_of(skill)
    except Exception as exc:  # noqa: BLE001 — any failure to read meta.json is the same refusal
        raise SystemExit(
            f"cannot resolve the domain for skill {skill!r}: config.used.json has no `domain` and "
            f"its meta.json gave none ({type(exc).__name__}: {exc}). Not defaulting to a domain.")


@lru_cache(maxsize=None)
def _tasks(domain: str, task_split: str | None = None) -> dict[str, Any]:
    from tau2.runner import get_tasks

    return {str(t.id): t for t in get_tasks(task_set_name=domain, task_split_name=task_split)}


def cell_success(cell: Path) -> dict[str, bool | None]:
    """Per task (``<id>`` or ``<id>-trial<N>`` for N>0, the keys behavior.py uses): whether the
    run's own tau2 grade is 1.0, from the cell's ``results.json``. None = unscored."""
    path = Path(cell) / "results.json"
    if not path.exists():
        return {}
    out: dict[str, bool | None] = {}
    for sim in json.loads(path.read_text()).get("simulations") or []:
        trial = sim.get("trial") or 0
        key = str(sim["task_id"]) + (f"-trial{trial}" if trial else "")
        reward = (sim.get("reward_info") or {}).get("reward")
        out[key] = None if reward is None else reward == 1.0
    return out


def _env(domain: str, task: Any) -> Any:
    from tau2.registry import registry

    init = task.initial_state
    env = registry.get_env_constructor(domain)(solo_mode=False)
    env.set_state(
        initialization_data=init.initialization_data if init else None,
        initialization_actions=init.initialization_actions if init else None,
        message_history=(init.message_history or []) if init else [],
    )
    return env


@lru_cache(maxsize=None)
def _gold_hashes(domain: str, task_id: str, task_split: str | None = None) -> tuple[str, str]:
    task = _tasks(domain, task_split)[task_id]
    gold = _env(domain, task)
    for action in task.evaluation_criteria.actions or []:
        try:
            gold.make_tool_call(tool_name=action.name, requestor=action.requestor,
                                **action.arguments)
        except Exception:  # noqa: BLE001 — tau2 logs and continues the same way
            pass
    return gold.get_db_hash(), gold.get_user_db_hash()


def task_success(domain: str, task_id: str, calls: list[tuple[str, dict]],
                 task_split: str | None = None) -> bool | None:
    """Whether replaying ``calls`` (tool name, arguments) leaves tau2's expected database.

    A call that raises is skipped, as it changed nothing in the run either. ``None`` when the
    task has no database criterion to judge (nothing to compare, so no verdict).
    """
    task = _tasks(domain, task_split).get(str(task_id))
    crit = task.evaluation_criteria if task else None
    if crit is None or crit.actions is None:
        return None
    env = _env(domain, task)
    for tool, args in calls:
        try:
            env.make_tool_call(tool_name=tool, requestor="assistant", **(args or {}))
        except Exception:  # noqa: BLE001 — a failed write leaves the world as the run did
            pass
    return (env.get_db_hash(), env.get_user_db_hash()) == _gold_hashes(domain, str(task_id), task_split)


def _self_check() -> None:
    sys.path.insert(0, str(REPO / "src"))
    tasks = _tasks("retail")
    task = tasks["0"]
    gold = [(a.name, dict(a.arguments)) for a in task.evaluation_criteria.actions]
    assert task_success("retail", "0", gold) is True
    assert task_success("retail", "0", []) is False
    # A gold plan with its write's arguments changed must fail.
    wrong = [(n, {**a, "item_ids": list(reversed(a["item_ids"]))[:1]} if "item_ids" in a else a)
             for n, a in gold]
    assert task_success("retail", "0", wrong) is False
    # Reads alone change nothing: same as doing nothing.
    reads = [(n, a) for n, a in gold if n.startswith(("get_", "find_", "list_"))]
    assert task_success("retail", "0", reads) is False
    print("self-check OK")


if __name__ == "__main__":
    if "--self-check" in sys.argv:
        _self_check()
    else:
        print(__doc__)
