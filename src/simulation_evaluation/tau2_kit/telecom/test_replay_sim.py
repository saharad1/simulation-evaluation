import pytest

from .replay import Mapping, replay_real, replay_sim
from .sim_backend import PerfectSimBackend
from .tasks import base_tasks, is_payment_task, smoke_tasks

ID = Mapping(to_sim=lambda d: d, from_sim=lambda s, base: s)


@pytest.mark.slow
def test_perfect_sim_matches_real():
    for t in smoke_tasks():
        real = replay_real(t)
        sim = replay_sim(t, PerfectSimBackend(), ID)
        assert sim.status == "ok", (t.id, sim.error)
        assert sim.grade["reward"] == real.grade["reward"]
        assert sim.final == real.final
        assert [s.answer for s in sim.steps] == [s.answer for s in real.steps]


@pytest.mark.slow
def test_dropped_line_is_scored_sim_failure():
    class Dropping(PerfectSimBackend):
        n = 0

        def get_state(self):
            st = super().get_state()
            self.n += 1
            if self.n > 1:
                st["lines"] = [x for x in st["lines"] if x["line_id"] != "L1002"]
            return st

    for t in smoke_tasks():
        if any(x.arguments.get("line_id") == "L1002" for x in t.evaluation_criteria.actions or []):
            break
    else:
        t = smoke_tasks()[0]
    r = replay_sim(t, Dropping(), ID)
    assert r.status == "sim_state_invalid"


@pytest.mark.slow
def test_error_answer_is_recorded():
    msg = "ERROR calling 'x': boom"

    class Erroring(PerfectSimBackend):
        first = True

        def call_tool(self, name, arguments):
            if self.first:
                self.first = False
                return msg
            return super().call_tool(name, arguments)

    for t in smoke_tasks():
        acts = t.evaluation_criteria.actions or []
        if any(a.requestor == "assistant" for a in acts):
            break
    r = replay_sim(t, Erroring(), ID)
    first = next(s for s in r.steps if s.requestor == "assistant")
    assert first.answer == msg
    assert len(r.steps) == len(t.evaluation_criteria.actions)


def _payment_task():
    return next(t for t in base_tasks() if is_payment_task(t))


def _paid_bill_id(task) -> str:
    return next(
        a.arguments["bill_id"]
        for a in task.evaluation_criteria.actions
        if a.name == "send_payment_request"
    )


@pytest.mark.slow
def test_payment_task_writes_back():
    t = _payment_task()

    class Recording(PerfectSimBackend):
        def __init__(self):
            super().__init__()
            self.patches = []

        def update_record(self, store, record_id, patch):
            self.patches.append((store, record_id, patch))
            super().update_record(store, record_id, patch)

    backend = Recording()
    r = replay_sim(t, backend, ID)
    assert r.status == "ok", r.error
    assert r.grade["reward"] == 1.0
    bill_id = _paid_bill_id(t)
    assert backend.patches == [("bills", bill_id, {"status": "Paid"})]
    bill = next(b for b in backend.get_state()["bills"] if b["bill_id"] == bill_id)
    assert bill["status"] == "Paid"
    assert r.final == replay_real(t).final


class _RejectingPatch(PerfectSimBackend):
    """The payment write-back PATCH fails with ``exc``."""

    def __init__(self, exc):
        super().__init__()
        self.exc = exc

    def update_record(self, store, record_id, patch):
        raise self.exc


def _patch_failures():
    from .sim_backend import HarnessError

    return [
        # (raised by the PATCH, expected status) -- a sim schema rejection is a sim failure (scored,
        # unsolved); the identity refusal, 5xx and transport stay pipeline errors (unscored).
        (HarnessError(422, "suspension_start_date: None is not of type string"), "sim_state_invalid"),
        (HarnessError(400, "bad record"), "sim_state_invalid"),
        (HarnessError(404, "no record 'B1' in store 'bills'"), "sim_state_invalid"),
        (HarnessError(409, "serves simulation 'x', expected 'tau2-telecom'; refusing to seed it"), "pipeline_error"),
        (HarnessError(503, "upstream down"), "pipeline_error"),
        (OSError("connection reset"), "pipeline_error"),
    ]


@pytest.mark.slow
@pytest.mark.parametrize(("exc", "status"), _patch_failures(), ids=["422", "400", "404", "409", "503", "transport"])
def test_writeback_patch_failure_classes(exc, status):
    r = replay_sim(_payment_task(), _RejectingPatch(exc), ID)
    assert r.status == status, (r.status, r.error)
    assert str(exc) in r.error


@pytest.mark.slow
def test_unmodeled_bill_status_is_sim_state_invalid():
    """The sim schema has no bills.status: the payment cannot be written back -> sim_state_invalid."""

    seeded_status: dict = {}

    def to_sim(d):
        seeded_status.update({b["bill_id"]: b["status"] for b in d["bills"]} if not seeded_status else {})
        return {**d, "bills": [{k: v for k, v in b.items() if k != "status"} for b in d["bills"]]}

    class NoStatusSim(PerfectSimBackend):
        """Holds the seed's bill statuses itself (the perfect backend's model requires them)."""

        def put_database(self, db):
            super().put_database({**db, "bills": [{**b, "status": seeded_status[b["bill_id"]]} for b in db["bills"]]})

    mapping = Mapping(to_sim=to_sim, from_sim=lambda s, base: s)
    r = replay_sim(_payment_task(), NoStatusSim(), mapping)
    assert r.status == "sim_state_invalid", (r.status, r.error)
    assert "does not model bills.status" in r.error


@pytest.mark.slow
def test_illegal_writeback_still_raises(monkeypatch):
    from . import replay as replay_mod

    real_build = replay_mod.build_env

    def build(task):
        env = real_build(task)
        stock = env.sync_tools

        def sync():
            stock()
            line = env.tools.db.lines[0]
            line.roaming_enabled = not line.roaming_enabled

        env.sync_tools = sync
        return env

    monkeypatch.setattr(replay_mod, "build_env", build)
    with pytest.raises(RuntimeError, match="lines"):
        replay_sim(smoke_tasks()[0], PerfectSimBackend(), ID)


_SKILL = "tau2-telecom_261021-141038"


def _overlay_mapping() -> Mapping:
    """Identity seed for PerfectSimBackend; sim state comes back through the overlay's reverse_db."""
    from simulation_evaluation.tau2_kit.eval.state_transform import reverse_real_state

    return Mapping(to_sim=lambda d: d, from_sim=lambda st, base: reverse_real_state(_SKILL, st, base))


def _sim_shape(real_state: dict) -> dict:
    from simulation_evaluation.tau2_kit.eval.state_transform import _load_overlay_module

    return _load_overlay_module(_SKILL).transform_db(real_state)


@pytest.mark.slow
def test_null_line_record_is_sim_state_invalid():
    class NullLine(PerfectSimBackend):
        n = 0

        def get_state(self):
            st = _sim_shape(super().get_state())
            self.n += 1
            if self.n > 1:
                st["lines"] = st["lines"] + [None]
            return st

    r = replay_sim(smoke_tasks()[0], NullLine(), _overlay_mapping())
    assert r.status == "sim_state_invalid", (r.status, r.error)


@pytest.mark.slow
def test_state_fetch_failure_on_invalid_branch_is_recorded():
    class FailingFetch(PerfectSimBackend):
        n = 0

        def get_state(self):
            self.n += 1
            if self.n > 2:
                raise OSError("connection reset")
            st = _sim_shape(super().get_state())
            if self.n == 2:
                st["lines"] = st["lines"] + [None]
            return st

    r = replay_sim(smoke_tasks()[0], FailingFetch(), _overlay_mapping())
    assert r.status == "sim_state_invalid", (r.status, r.error)
    assert r.final is None and "connection reset" in r.error
