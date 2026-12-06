"""Replay a task's gold actions against the real telecom environment."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from pydantic import ValidationError
from tau2.data_model.message import ToolCall
from tau2.data_model.tasks import Task
from tau2.environment.environment import Environment
from tau2.runner import build_environment

from tau2.domains.telecom.data_model import TelecomDB

from ..mcp.mcp_real_env_server import _serialize
from .grade import grade
from .sim_backend import HarnessError, SimBackend


@dataclass
class Step:
    i: int
    name: str
    requestor: str
    arguments: dict
    answer: str
    error: bool
    # The tool result serialized with the fidelity pipeline's `_serialize` (number types
    # preserved); `answer` is what the agent/customer sees (Environment.to_json_str).
    raw_answer: str | None = None


@dataclass
class ReplayResult:
    task_id: str
    side: str  # "real" | "sim"
    status: str  # "ok" | "sim_state_invalid" | "pipeline_error"
    error: str | None = None
    steps: list[Step] = field(default_factory=list)
    s0: dict = field(default_factory=dict)
    final: dict | None = field(default_factory=dict)  # None: sim_state_invalid and the state fetch failed
    grade: dict | None = None
    # Sim side only: the harness's own (sim-schema) states -- right after the seed PUT, and the
    # last one read (what the state diff compares). None on the real side / when never read.
    raw_s0: dict | None = None
    raw_final: dict | None = None
    # Sim side only: did the per-task seed PUT land as s0 (True), fail or mismatch (False)?
    seed_ok: bool | None = None


def build_env(task: Task, messages=None) -> Environment:
    """The task's real env: its initial state applied, then ``messages`` (a run's transcript)
    replayed with tau2's own ``Environment.set_state`` -- every tool call in it, the agent's AND
    the customer's (phone actions), each answer checked against the recorded one. With a run's
    merged transcript this is the env tau2's evaluator grades the real side on."""
    env = build_environment("telecom")
    init = task.initial_state
    env.set_state(init.initialization_data, init.initialization_actions, list(messages or []))
    return env


def _agent_db(env: Environment) -> dict:
    return env.tools.db.model_dump(mode="json")


def _call_env(env: Environment, call: ToolCall) -> tuple[str, str, bool]:
    """Replicates Environment.get_response, also returning the `_serialize`d raw result."""
    try:
        result = env.make_tool_call(call.name, requestor=call.requestor, **call.arguments)
        answer, raw, error = env.to_json_str(result), _serialize(result), False
        env.sync_tools()
    except Exception as e:  # noqa: BLE001
        answer = raw = f"Error: {e}"
        error = True
    return answer, raw, error


def replay_real(task: Task) -> ReplayResult:
    env = build_env(task)
    res = ReplayResult(task_id=task.id, side="real", status="ok", s0=_agent_db(env))
    calls: list[ToolCall] = []
    for i, a in enumerate(task.evaluation_criteria.actions or []):
        call = ToolCall(id=f"g{i}", name=a.name, arguments=a.arguments, requestor=a.requestor)
        calls.append(call)
        answer, raw, error = _call_env(env, call)
        res.steps.append(Step(i, a.name, a.requestor, a.arguments, answer, error, raw))
    res.final = _agent_db(env)
    res.grade = grade(env, task, calls)
    return res


@dataclass
class Mapping:
    to_sim: Callable[[dict], dict]  # real S0 -> sim seed
    from_sim: Callable[[dict, dict], dict]  # (sim_state, base_s0) -> TelecomDB dict


class SimStateInvalid(Exception):
    pass


def mirror(env: Environment, backend: SimBackend, mapping: Mapping, base_s0: dict) -> None:
    env.tools.db = TelecomDB.model_validate(mapping.from_sim(backend.get_state(), base_s0))


class BackendError(Exception):
    """A backend (transport / harness) failure, as opposed to an invalid sim state."""


def _first_diff(a, b, path: str = "") -> str:
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                return f"{path}/{k}"
            d = _first_diff(a[k], b[k], f"{path}/{k}")
            if d:
                return d
        return ""
    if isinstance(a, list) and isinstance(b, list):
        for i, (x, y) in enumerate(zip(a, b)):
            d = _first_diff(x, y, f"{path}[{i}]")
            if d:
                return d
        return f"{path}[len {len(a)} vs {len(b)}]" if len(a) != len(b) else ""
    return "" if a == b else (path or "/")


class SimSchemaRejected(ValueError):
    """The sim's schema cannot hold a legal platform write: the payment write-back PATCH was
    refused with a 4xx (other than the 409 identity refusal), or the sim does not model
    ``bills.status`` at all. A sim failure -- the task is scored ``sim_state_invalid`` (unsolved)
    -- not a pipeline fault. A ValueError, so it is one of ``INVALID``."""


def _is_schema_rejection(exc: BaseException) -> bool:
    """A harness 4xx refusing the record, as opposed to transport, a 5xx, or the 409 identity
    refusal (``verify_target``: the URL serves another simulation -- a wiring fault)."""
    return isinstance(exc, HarnessError) and 400 <= exc.status < 500 and exc.status != 409


#: What an unusable sim state raises while mirroring / syncing (sim_state_invalid, not a pipeline
#: error). Includes SimSchemaRejected (a ValueError).
INVALID = (ValidationError, KeyError, ValueError)
_ILLEGAL = "sync wrote to the platform beyond bills[*].status (the only legal write-back)"


def writeback_patches(before: dict, after: dict, to_sim: Callable[[dict], dict]) -> list[tuple[str, str, dict]]:
    """The sim record patches that carry the stock sync's platform change ``before`` -> ``after``.

    tau2-bench's ``sync_tools`` writes to the platform (agent DB) in one way only: a bill the
    customer paid on the phone becomes ``Paid``. So the only legal change is ``bills[*].status``;
    anything else (another table, another bill field, a bill added/removed) raises RuntimeError.
    Each changed bill is mapped through ``to_sim`` (the overlay's ``transform_db``) and the patch
    carries the SIM's value of only the changed field -- ``[("bills", bill_id, {"status": ...})]``.
    A sim schema without ``bills.status`` raises ``SimSchemaRejected`` (a sim failure).
    """
    if after == before:
        return []
    for table in sorted(set(before) | set(after)):
        if table != "bills" and before.get(table) != after.get(table):
            raise RuntimeError(f"{_ILLEGAL}: {table}{_first_diff(before.get(table), after.get(table))}")
    b_bills, a_bills = before.get("bills") or [], after.get("bills") or []
    if [b.get("bill_id") for b in b_bills] != [a.get("bill_id") for a in a_bills]:
        raise RuntimeError(f"{_ILLEGAL}: bills added, removed or reordered")
    changed: list[str] = []
    for b, a in zip(b_bills, a_bills):
        fields = {k for k in set(b) | set(a) if b.get(k, _MISSING) != a.get(k, _MISSING)}
        if fields - {"status"}:
            raise RuntimeError(f"{_ILLEGAL}: bills/{a['bill_id']}/{sorted(fields - {'status'})}")
        if fields:
            changed.append(a["bill_id"])
    sim_bills = {r.get("bill_id"): r for r in to_sim(after).get("bills") or [] if isinstance(r, dict)}
    patches = []
    for bill_id in changed:
        rec = sim_bills.get(bill_id)
        if rec is None or "status" not in rec:
            raise SimSchemaRejected(f"sim does not model bills.status for bill {bill_id!r}: cannot write the payment back")
        patches.append(("bills", bill_id, {"status": rec["status"]}))
    return patches


_MISSING = object()


class SeedFailed(Exception):
    """The per-task seed did not land: a harness/transport failure or a seed mismatch."""

    def __init__(self, message: str, s0: dict) -> None:
        super().__init__(message)
        self.s0 = s0


def seed(task: Task, backend: SimBackend, mapping: Mapping) -> tuple[Environment, dict, dict]:
    """Build the task's real env (init actions applied), PUT its agent DB to the sim and check
    the seed landed. Returns ``(env, s0, sim0)`` -- the real env, its agent DB (real schema) and
    the sim's own state right after the PUT. Raises SeedFailed on a HarnessError or a mismatch
    (``mapping.from_sim(sim0, s0) != s0``)."""
    env = build_env(task)
    s0 = _agent_db(env)
    try:
        backend.put_database(mapping.to_sim(s0))
        sim0 = backend.get_state()
    except HarnessError as e:
        raise SeedFailed(f"HarnessError: status={e.status} body={e.body}", s0) from e
    seeded = mapping.from_sim(sim0, s0)
    if seeded != s0:
        raise SeedFailed(f"seed_mismatch: {_first_diff(s0, seeded)}", s0)
    return env, s0, sim0


class MirrorSync:
    """tau2-bench's sync with the platform on the sim: mirror the sim's state into ``env``'s
    agent DB (``mapping.from_sim`` over ``base_s0``), run the stock sync (platform -> phone), then
    push the sync's one legal platform write (a bill paid on the phone) back to the sim.

    Raises ``BackendError`` (transport / 5xx / the 409 identity refusal), one of ``INVALID``
    (unusable sim state, incl. ``SimSchemaRejected``: the sim's schema refused the write-back) or
    RuntimeError (illegal or lost write-back). ``stock_sync`` defaults to ``env.sync_tools``
    (looked up at call time); a subclass overriding ``sync_tools`` passes the parent's.
    """

    def __init__(self, env: Environment, backend: SimBackend, mapping: Mapping, base_s0: dict,
                 stock_sync: Callable[[], None] | None = None) -> None:
        self.env, self.backend, self.mapping, self.base_s0 = env, backend, mapping, base_s0
        self.mirrored = base_s0  # the local agent DB as of the last mirror
        self.raw_state: dict | None = None  # the sim's own state, last read
        self._stock = stock_sync or (lambda: self.env.sync_tools())

    def remirror(self) -> None:
        try:
            state = self.backend.get_state()
        except Exception as e:  # noqa: BLE001 - transport failure, not a bad sim state
            raise BackendError(e) from e
        self.raw_state = state
        self.env.tools.db = TelecomDB.model_validate(self.mapping.from_sim(state, self.base_s0))
        self.mirrored = _agent_db(self.env)

    def write_back(self) -> None:
        """Push the stock sync's platform change (a bill paid on the phone) to the sim with
        single-record PATCHes -- the thread survives, unlike a PUT -- then re-mirror and require
        the sim to hold exactly the local agent DB. Illegal changes raise (writeback_patches)."""
        after = _agent_db(self.env)
        patches = writeback_patches(self.mirrored, after, self.mapping.to_sim)
        if not patches:
            return
        for store, record_id, patch in patches:
            try:
                self.backend.update_record(store, record_id, patch)
            except Exception as e:  # noqa: BLE001 - HarnessError / transport
                if _is_schema_rejection(e):
                    raise SimSchemaRejected(f"sim rejected the payment write-back {store}/{record_id} "
                                            f"{patch}: {e}") from e
                raise BackendError(e) from e
        self.remirror()
        if self.mirrored != after:
            raise RuntimeError(f"payment write-back did not land on the sim: {_first_diff(after, self.mirrored)}")

    def __call__(self) -> None:
        self.remirror()
        self._stock()
        self.write_back()


def replay_sim(task: Task, backend: SimBackend, mapping: Mapping) -> ReplayResult:
    try:
        env, s0, sim0 = seed(task, backend, mapping)
    except SeedFailed as e:
        return ReplayResult(task_id=task.id, side="sim", status="pipeline_error", error=str(e), s0=e.s0, seed_ok=False)
    res = ReplayResult(task_id=task.id, side="sim", status="ok", s0=s0)
    res.raw_s0 = res.raw_final = sim0
    res.seed_ok = True
    sync = MirrorSync(env, backend, mapping, s0)

    calls: list[ToolCall] = []
    try:
        for i, a in enumerate(task.evaluation_criteria.actions or []):
            call = ToolCall(id=f"g{i}", name=a.name, arguments=a.arguments, requestor=a.requestor)
            calls.append(call)
            if a.requestor == "assistant":
                try:
                    answer, error = backend.call_tool(a.name, a.arguments), False
                except Exception as e:  # noqa: BLE001 - HarnessError / transport / connection
                    raise BackendError(e) from e
                res.steps.append(Step(i, a.name, a.requestor, a.arguments, answer, error))
                sync()
            else:
                answer, raw, error = _call_env(env, call)
                res.steps.append(Step(i, a.name, a.requestor, a.arguments, answer, error, raw))
                sync.write_back()
        sync()
    except BackendError as e:
        res.raw_final = sync.raw_state if sync.raw_state is not None else res.raw_final
        cause = e.args[0]
        res.status = "pipeline_error"
        res.error = f"{type(cause).__name__}: {cause}"
        return res
    except INVALID as e:
        res.status = "sim_state_invalid"
        res.error = f"{type(e).__name__}: {e}"
        try:
            res.final = res.raw_final = backend.get_state()
        except Exception as fe:  # noqa: BLE001 - keep the invalid-state verdict, record the fetch failure
            res.final = res.raw_final = None
            res.error += f"; final state fetch failed: {type(fe).__name__}: {fe}"
        return res
    res.raw_final = sync.raw_state
    res.final = _agent_db(env)
    res.grade = grade(env, task, calls)
    return res


def to_fidelity_shapes(result: ReplayResult) -> tuple[list[dict] | None, list[dict]]:
    """``(states, responses)`` in the shapes ``run_fidelity``'s diffs take.

    ``states = [s0, final]``: the real side in the real schema; the sim side in the SIM schema
    the harness served (``raw_s0`` / ``raw_final``), since ``_diff_final`` and ``_seed_check``
    transform the real side and compare it with the sim's own state. None when the final state
    is missing. ``responses = [{tool, args, response}]`` for the ASSISTANT steps only (customer
    calls run on the phone, never on the sim); the real side answers with ``raw_answer`` (the
    ``_serialize``d result, number types kept, as airline/retail's real replay records).
    """
    if result.raw_s0 is not None:
        s0, final = result.raw_s0, result.raw_final
    else:
        s0, final = result.s0, result.final
    states = None if final is None else [s0, final]
    responses = [
        {"tool": s.name, "args": s.arguments,
         "response": (s.raw_answer if s.raw_answer is not None else s.answer) if result.side == "real" else s.answer}
        for s in result.steps
        if s.requestor == "assistant"
    ]
    return states, responses


def harness_mapping(skill: str) -> Mapping:
    """The real<->sim mapping for ``skill``'s harness: the overlay's ``transform_db`` (with the
    overlay's schema.json) to seed, its ``reverse_db`` to mirror the sim back onto the real DB."""
    from ..eval.state_transform import reverse_real_state, transform_real_state

    return Mapping(
        to_sim=lambda s0: transform_real_state(skill, s0),
        from_sim=lambda st, base: reverse_real_state(skill, st, base),
    )


def unscored_reason(real: ReplayResult, sim: ReplayResult | None) -> str | None:
    """Why a task is left out of the fidelity numbers, or None if it is scored (spec §5.1/§6a).

    The real side is the control: if it did not run cleanly and earn reward 1.0, the sim has
    nothing valid to be compared against. A sim pipeline_error is infrastructure (transport,
    seeding), not infidelity. A sim_state_invalid task stays scored -- a sim failure, unsolved.
    """
    if real.status != "ok":
        return f"real_{real.status}"
    if not (real.grade and real.grade.get("reward") == 1.0):
        return "control_failed"
    if sim is not None and sim.status == "pipeline_error":
        return "sim_pipeline_error"
    return None
