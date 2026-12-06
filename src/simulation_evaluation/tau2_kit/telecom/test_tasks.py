from .tasks import SMOKE_IDS, SMOKE_P2, base_tasks, intent, is_payment_task, payment_smoke_id, select_smoke


def _init_funcs(t):
    return {a.func_name for a in (t.initial_state.initialization_actions or [])}


def test_base_has_114():
    assert len(base_tasks()) == 114


def test_smoke_ids_pinned_and_valid():
    tasks = base_tasks()
    assert SMOKE_IDS == select_smoke(tasks)
    assert len(SMOKE_IDS) == 10 == len(set(SMOKE_IDS))
    smoke = [t for t in tasks if t.id in set(SMOKE_IDS)]
    assert len(smoke) == 10
    assert not any(is_payment_task(t) for t in smoke)
    assert {intent(t) for t in smoke} == {"mms_issue", "mobile_data_issue", "service_issue"}
    assert any("ACTION" in [r.value for r in t.evaluation_criteria.reward_basis] for t in smoke)
    assert any("suspend_line_for_overdue_bill" in _init_funcs(t) for t in smoke)
    assert any("set_data_usage" in _init_funcs(t) for t in smoke)


def test_smoke_p2_valid():
    by_id = {t.id: t for t in base_tasks()}
    assert len(SMOKE_P2) == 4 == len(set(SMOKE_P2))
    assert all(i in by_id for i in SMOKE_P2)
    assert is_payment_task(by_id[SMOKE_P2[3]])
    assert set(SMOKE_P2[:3]) <= set(SMOKE_IDS)
    assert payment_smoke_id() == SMOKE_P2[3]


def test_smoke_p2_rederived():
    from .tasks import _gold_names

    tasks = {t.id: t for t in base_tasks()}
    smoke = [tasks[i] for i in SMOKE_IDS]

    def agent_gold(t):
        return {a.name for a in (t.evaluation_criteria.actions or []) if a.requestor == "assistant"}

    refuel = next(t for t in smoke if {"refuel_data", "enable_roaming"} <= agent_gold(t))
    phone_only = next(t for t in smoke if not agent_gold(t))
    transfer = next(t for t in smoke if "transfer_to_human_agents" in agent_gold(t))
    pay = next(t for t in sorted(tasks.values(), key=lambda t: t.id) if {"send_payment_request", "make_payment"} <= _gold_names(t))
    assert SMOKE_P2 == [refuel.id, phone_only.id, transfer.id, pay.id]
