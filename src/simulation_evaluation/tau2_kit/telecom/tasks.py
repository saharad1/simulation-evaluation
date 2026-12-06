"""Telecom task selection: base split, intents, and the pinned smoke set."""

from __future__ import annotations

import re

from tau2.data_model.tasks import Task
from tau2.runner import get_tasks

PAYMENT_ACTIONS = {"send_payment_request", "make_payment"}
SMOKE_TOTAL = 10
SMOKE_PER_INTENT = 3

# Generated once by select_smoke(base_tasks()); pinned so the smoke set never drifts.
SMOKE_IDS: list[str] = [
    "[service_issue]airplane_mode_on|break_apn_settings|contract_end_suspension|lock_sim_card_pin[PERSONA:None]",
    "[mms_issue]airplane_mode_on|bad_network_preference|bad_wifi_calling|break_apn_mms_setting|break_app_both_permissions|data_mode_off|data_usage_exceeded|unseat_sim_card|user_abroad_roaming_disabled_off[PERSONA:Hard]",
    "[mms_issue]airplane_mode_on|bad_network_preference|bad_wifi_calling|break_apn_mms_setting|break_app_both_permissions|data_mode_off|data_usage_exceeded|unseat_sim_card|user_abroad_roaming_disabled_on[PERSONA:Hard]",
    "[mms_issue]airplane_mode_on|bad_network_preference|bad_wifi_calling|break_apn_mms_setting|break_app_both_permissions|unseat_sim_card|user_abroad_roaming_enabled_off[PERSONA:Hard]",
    "[mobile_data_issue]airplane_mode_on|bad_network_preference[PERSONA:Hard]",
    "[mobile_data_issue]airplane_mode_on|bad_network_preference|bad_vpn|data_mode_off|data_saver_mode_on|data_usage_exceeded|user_abroad_roaming_disabled_off[PERSONA:Hard]",
    "[mobile_data_issue]airplane_mode_on|bad_network_preference|bad_vpn|data_mode_off|data_saver_mode_on|data_usage_exceeded|user_abroad_roaming_disabled_on[PERSONA:None]",
    "[service_issue]airplane_mode_on|break_apn_settings[PERSONA:Hard]",
    "[service_issue]airplane_mode_on|break_apn_settings|contract_end_suspension|lock_sim_card_pin|unseat_sim_card[PERSONA:Easy]",
    "[mms_issue]airplane_mode_on|bad_network_preference|bad_wifi_calling|break_apn_mms_setting|break_app_sms_permission|data_mode_off|data_usage_exceeded|unseat_sim_card|user_abroad_roaming_disabled_on[PERSONA:None]",
]

# Phase 2 smoke set (<= 4 tasks per live run): [refuel+roaming write, phone-only, transfer, payment].
# First three are the first matching SMOKE_IDS entries; the payment task is the first `base` task
# (id order) whose gold has both send_payment_request and make_payment. Re-derived in test_tasks.
SMOKE_P2: list[str] = [
    SMOKE_IDS[1],
    SMOKE_IDS[3],
    SMOKE_IDS[0],
    "[service_issue]airplane_mode_on|break_apn_settings|overdue_bill_suspension[PERSONA:None]",
]


def payment_smoke_id() -> str:
    return SMOKE_P2[3]


def base_tasks() -> list[Task]:
    return get_tasks("telecom", task_split_name="base")


def intent(task: Task) -> str:
    m = re.match(r"\[([^\]]*)\]", task.id)
    if not m:
        raise ValueError(f"task id has no leading [intent]: {task.id}")
    return m.group(1)


def _gold_names(task: Task) -> set[str]:
    return {a.name for a in (task.evaluation_criteria.actions or [])}


def _init_funcs(task: Task) -> set[str]:
    acts = task.initial_state.initialization_actions if task.initial_state else None
    return {a.func_name for a in (acts or [])}


def is_payment_task(task: Task) -> bool:
    return bool(_gold_names(task) & PAYMENT_ACTIONS)


def select_smoke(tasks: list[Task]) -> list[str]:
    pool = sorted((t for t in tasks if not is_payment_task(t)), key=lambda t: t.id)
    chosen: list[Task] = []

    def add(t: Task | None) -> None:
        if t is not None and t not in chosen:
            chosen.append(t)

    def first(pred) -> Task | None:
        return next((t for t in pool if pred(t)), None)

    add(first(lambda t: any(r.value == "ACTION" for r in t.evaluation_criteria.reward_basis)))
    add(first(lambda t: "suspend_line_for_overdue_bill" in _init_funcs(t)))
    add(first(lambda t: "set_data_usage" in _init_funcs(t)))

    for name in sorted({intent(t) for t in pool}):
        for t in pool:
            if sum(intent(c) == name for c in chosen) >= SMOKE_PER_INTENT:
                break
            if intent(t) == name:
                add(t)
    for t in pool:
        if len(chosen) >= SMOKE_TOTAL:
            break
        add(t)
    return [t.id for t in chosen[:SMOKE_TOTAL]]


def smoke_tasks() -> list[Task]:
    by_id = {t.id: t for t in base_tasks()}
    return [by_id[i] for i in SMOKE_IDS]
