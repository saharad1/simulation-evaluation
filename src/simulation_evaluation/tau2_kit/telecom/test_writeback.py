"""Fast checks of the payment write-back diff: which local changes may be pushed to the sim."""

import copy

import pytest

from .replay import writeback_patches

_SKILL = "tau2-telecom_261021-141038"


def _db() -> dict:
    return {
        "plans": [{"plan_id": "P1", "name": "Basic"}],
        "customers": [{"customer_id": "C1", "bill_ids": ["B1", "B2"]}],
        "lines": [{"line_id": "L1", "roaming_enabled": False}],
        "bills": [
            {"bill_id": "B1", "status": "Awaiting Payment", "total_due": 10.0},
            {"bill_id": "B2", "status": "Paid", "total_due": 5.0},
        ],
        "devices": [],
    }


def _paid(db: dict, bill_id: str = "B1") -> dict:
    after = copy.deepcopy(db)
    next(b for b in after["bills"] if b["bill_id"] == bill_id)["status"] = "Paid"
    return after


def test_bill_status_change_is_one_patch():
    before = _db()
    assert writeback_patches(before, _paid(before), lambda d: d) == [("bills", "B1", {"status": "Paid"})]


def test_no_change_no_patch():
    assert writeback_patches(_db(), _db(), lambda d: d) == []


def test_patch_carries_the_sims_value_of_the_field():
    """The patch value comes from to_sim of the changed record, not the local record."""

    def to_sim(d: dict) -> dict:
        out = copy.deepcopy(d)
        for b in out["bills"]:
            b["status"] = b["status"].upper()
        return out

    before = _db()
    assert writeback_patches(before, _paid(before), to_sim) == [("bills", "B1", {"status": "PAID"})]


@pytest.mark.parametrize(
    ("mutate", "where"),
    [
        (lambda d: d["lines"][0].update(roaming_enabled=True), "lines"),
        (lambda d: d["bills"][0].update(total_due=0.0), "total_due"),
        (lambda d: d["bills"].append({"bill_id": "B3", "status": "Paid", "total_due": 1.0}), "bills"),
        (lambda d: d["bills"].pop(), "bills"),
    ],
)
def test_anything_but_bill_status_raises(mutate, where):
    before = _db()
    after = _paid(before)
    mutate(after)
    with pytest.raises(RuntimeError, match=where):
        writeback_patches(before, after, lambda d: d)


def test_unmodeled_bill_status_is_a_sim_schema_rejection():
    """If the sim does not model bills.status it cannot hold the payment: refuse, don't drop it --
    as a sim schema rejection (scored sim_state_invalid), not a pipeline fault."""
    from .replay import INVALID, SimSchemaRejected

    def to_sim(d: dict) -> dict:
        return {"bills": [{"bill_id": b["bill_id"]} for b in d["bills"]]}

    before = _db()
    with pytest.raises(SimSchemaRejected, match="status") as exc:
        writeback_patches(before, _paid(before), to_sim)
    assert isinstance(exc.value, INVALID)


@pytest.mark.slow
def test_overlay_transform_maps_a_paid_bill():
    from simulation_evaluation.tau2_kit.eval.state_transform import transform_real_state

    from .replay import build_env, _agent_db
    from .tasks import base_tasks, is_payment_task

    t = next(t for t in base_tasks() if is_payment_task(t))
    before = _agent_db(build_env(t))
    bill_id = next(a.arguments["bill_id"] for a in t.evaluation_criteria.actions if a.name == "send_payment_request")
    after = _paid(before, bill_id)
    patches = writeback_patches(before, after, lambda d: transform_real_state(_SKILL, d))
    assert patches == [("bills", bill_id, {"status": "Paid"})]
