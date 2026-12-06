"""The sim-aware telecom environment for agent sim runs: the real phone coupled to the SIMULATED
platform.

In a sim run the agent's tools run on the harness (over MCP) while tau2-bench's orchestrator runs
the customer with a real phone and calls ``env.sync_tools()`` after every step. The stock sync
reads tau2's own agent DB, which the agent never touches in a sim run, so the phone would never
see the agent's writes. ``SimTelecomEnvironment.sync_tools`` mirrors the sim's state into that DB
first, then runs the stock sync unchanged, then writes a bill paid on the phone back to the sim
(``replay.MirrorSync`` -- the same logic gold replay uses).

It is registered with tau2-bench's registry under its own domain name, ``telecom_sim``, so
``run_single_task`` builds it like any domain (``vendor/`` untouched). The constructor is per task
(it closes over that task's backend, mapping and S0): ``run_sim`` builds one with
``make_constructor`` and ``activate``s it before each task; the registered entry dispatches to
the active one. The env keeps tau2's domain name ``telecom``, so tau2's own evaluator and policy
lookups see plain telecom.

Coupling starts once the task's initial state is in place (end of ``set_state``). Until then the
syncs are the stock ones -- the init actions build the local agent DB exactly as the real env
does, which is the S0 the sim was seeded with; mirroring during init would hand the remaining
assistant-side init actions (``suspend_line_for_overdue_bill``) a platform that already holds
their effect, and they raise.

Errors never escape a coupled ``sync_tools`` (a raise would abort tau2's orchestrator mid-run and lose the
task): they are recorded on the env (``sync_error``, the first one) for grading to read --
``pipeline_error`` (transport, a harness 5xx or 409 identity refusal, an illegal or lost
write-back) leaves the task unscored, ``sim_state_invalid`` (the sim's state cannot be mirrored or
synced, or its schema refused the payment write-back -- ``replay.SimSchemaRejected``) scores it
unsolved.
"""

from __future__ import annotations

from collections.abc import Callable

from tau2.domains.telecom.environment import (
    TelecomEnvironment,
    get_environment_manual_policy,
)
from tau2.environment.environment import Environment
from tau2.registry import registry

from .replay import INVALID, BackendError, Mapping, MirrorSync
from .sim_backend import SimBackend

DOMAIN = "telecom_sim"

#: The constructor of the task being run (see ``activate``).
_ACTIVE: Callable[..., Environment] | None = None


class SimTelecomEnvironment(TelecomEnvironment):
    def __init__(self, *, backend: SimBackend, mapping: Mapping, base_s0: dict, **kwargs) -> None:
        # Set before super().__init__, which already calls sync_tools().
        self.sync_errors: list[dict] = []
        self.n_syncs = 0
        self.coupled = False  # becomes True once set_state has applied the task's initial state
        self._mirror = MirrorSync(self, backend, mapping, base_s0,
                                  stock_sync=lambda: TelecomEnvironment.sync_tools(self))
        super().__init__(**kwargs)

    @property
    def sync_error(self) -> dict | None:
        """The first recorded sync failure ``{"kind", "error"}``, or None."""
        return self.sync_errors[0] if self.sync_errors else None

    @property
    def sim_state(self) -> dict | None:
        """The sim's own state as last read by a sync."""
        return self._mirror.raw_state

    def _record(self, kind: str, error: str) -> None:
        self.sync_errors.append({"kind": kind, "error": error, "sync": self.n_syncs})

    def set_state(self, initialization_data, initialization_actions, message_history) -> None:
        super().set_state(initialization_data, initialization_actions, message_history)
        self.coupled = True
        self.sync_tools()

    def sync_tools(self) -> None:
        if not self.coupled:
            TelecomEnvironment.sync_tools(self)
            return
        self.n_syncs += 1
        try:
            self._mirror()
        except BackendError as e:
            cause = e.args[0]
            self._record("pipeline_error", f"{type(cause).__name__}: {cause}")
        except INVALID as e:  # incl. SimSchemaRejected: the sim's schema refused the write-back
            self._record("sim_state_invalid", f"{type(e).__name__}: {e}")
        except Exception as e:  # noqa: BLE001 - illegal / lost write-back: a pipeline fault
            self._record("pipeline_error", f"{type(e).__name__}: {e}")


def make_constructor(backend: SimBackend, mapping: Mapping, base_s0: dict) -> Callable[..., Environment]:
    """A tau2 environment constructor for one task, bound to that task's backend (already seeded
    with ``mapping.to_sim(base_s0)``). ``constructor.last_env()`` is the env it built last -- the
    live env the orchestrator ran, graded at the end of the run."""
    built: list[SimTelecomEnvironment] = []

    def construct(solo_mode: bool = False, **kwargs) -> SimTelecomEnvironment:
        stock = get_environment_manual_policy(solo_mode=solo_mode, **kwargs)
        env = SimTelecomEnvironment(
            backend=backend, mapping=mapping, base_s0=base_s0,
            domain_name=stock.domain_name, policy=stock.policy,
            tools=stock.tools, user_tools=stock.user_tools,
        )
        if solo_mode:
            env.set_solo_mode(True)
        built.append(env)
        return env

    construct.last_env = lambda: built[-1] if built else None  # type: ignore[attr-defined]
    return construct


def _dispatch(**kwargs) -> Environment:
    if _ACTIVE is None:
        raise RuntimeError(f"no active {DOMAIN} constructor: call sim_env.activate(make_constructor(...)) first")
    return _ACTIVE(**kwargs)


def activate(constructor: Callable[..., Environment]) -> None:
    """Make ``constructor`` the one ``telecom_sim`` builds with, registering the domain (and
    telecom's task loader under the same name) on first use. Safe to call any number of times."""
    global _ACTIVE
    _ACTIVE = constructor
    if DOMAIN not in registry.get_domains():
        registry.register_domain(_dispatch, DOMAIN)
    if DOMAIN not in registry.get_task_sets():
        registry.register_tasks(
            registry.get_tasks_loader("telecom"), DOMAIN,
            get_task_splits=registry.get_task_splits_loader("telecom"),
        )
