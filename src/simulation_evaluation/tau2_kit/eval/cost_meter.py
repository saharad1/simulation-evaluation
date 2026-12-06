"""
cost_meter — what one task COST us: tokens, wall-clock, dollars.

Every experiment in this repo reports how *good* a run was. None of them reported what it
cost, so "the simulator is cheaper than the real environment" was an assertion rather than a
measurement, and a skill ablation could only be compared on fidelity. This module is the one
place that answers the cost question, for both experiments:

    fidelity   — replays gold actions; the ONLY LLM in its loop is the harness simulator, so
                 its whole token bill is the sim side's. Wall-clock is ours to measure.
    agreement  — runs a live tau2 agent against sim and against real, so it has TWO bills:
                 the agent's (ours, from the trajectory) and the simulator's (the harness's).

Three deliberate choices, because each has a wrong version that silently produces numbers
that look fine:

**The harness reports tokens; we price them.** The harness talks to ``ChatOpenAI`` with an
optional custom ``base_url`` and has no pricing dependency, so a gateway model name may map
to no public price table at all. Pricing lives here, beside the agent pricing we already do
through tau2/litellm. An unknown model yields ``cost_usd=None`` with the token counts and the
model name intact — priceable later, rather than silently priced wrong now.

**Usage is read as a counter delta, never carried in the tool response.** Fidelity DIFFS the
simulator's MCP response payloads; adding usage fields there would corrupt the very thing it
measures. So the harness keeps a monotonic accumulator and we bracket each task with a read.
This is exact only because both run loops are strictly sequential — the same assumption the
existing ``SIM_TRIAL`` / ``SIM_RUN_ID`` env vars already rest on. If either loop is ever
parallelised, the accumulator has to become per-``thread_id`` before this stays true.

**Accounting never fails a paid run.** Every function here degrades to ``None`` on any
failure: an older harness with no usage endpoint, a timeout, a message with no usage. A run
that loses its cost row still keeps its science; a run that dies at task 40 of 52 because a
counter read raised does not.
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any, Iterator, Optional
from urllib.parse import urlsplit, urlunsplit

PROJECT_ROOT = Path(__file__).resolve().parents[4]

#: The harness accumulator's fields. Integer counters plus one float of LLM wall-time.
#: ``llm_seconds`` is the time the harness spent *inside* its LLM calls, which is strictly
#: less than the sim-side wall-clock we measure here — the gap is harness overhead, and
#: keeping both is what makes that gap visible.
USAGE_INT_FIELDS = (
    "calls",
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "cached_input_tokens",
)
USAGE_FLOAT_FIELDS = ("llm_seconds",)


# ---------------------------------------------------------------------------
# time
# ---------------------------------------------------------------------------
class Stopwatch:
    """Wall-clock for one phase. ``perf_counter``, so it is immune to clock adjustments.

    Used as a context manager; ``seconds`` is available after the block and is ``None``
    while still running, so a half-finished measurement can never be mistaken for a fast one::

        with Stopwatch() as sw:
            ...
        row["sim_replay_s"] = sw.seconds
    """

    __slots__ = ("_start", "seconds")

    def __init__(self) -> None:
        self._start: Optional[float] = None
        self.seconds: Optional[float] = None

    @classmethod
    def started(cls) -> "Stopwatch":
        """A running stopwatch, for spans that do not fit one block — a task whose start and end
        sit either side of several branches. Pair with :meth:`stop`."""
        sw = cls()
        sw._start = time.perf_counter()
        return sw

    def stop(self) -> Optional[float]:
        """Freeze and return the elapsed seconds (also left on ``.seconds``)."""
        if self._start is not None:
            self.seconds = round(time.perf_counter() - self._start, 3)
        return self.seconds

    def __enter__(self) -> "Stopwatch":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc: Any) -> bool:
        # Records the elapsed time even when the block raised: a task that failed after 90s
        # of replay still cost those 90 seconds, and the caller's except-branch wants them.
        self.stop()
        return False  # never swallow


@contextmanager
def timed(into: dict, key: str) -> Iterator[Stopwatch]:
    """``with timed(row, "sim_replay_s"):`` — time a block straight into a dict field."""
    sw = Stopwatch()
    try:
        with sw:
            yield sw
    finally:
        into[key] = sw.seconds


# ---------------------------------------------------------------------------
# the harness's simulator spend
# ---------------------------------------------------------------------------
def _rest_base(sim_url: str) -> str:
    """``http://host:port/mcp/sse`` → ``http://host:port`` (same derivation replay_sim uses)."""
    parts = urlsplit(sim_url)
    return urlunsplit((parts.scheme, parts.netloc, "", "", ""))


def harness_usage(sim_url: str, *, timeout: int = 15) -> Optional[dict[str, Any]]:
    """The harness's cumulative LLM usage via ``GET /api/v1/simulation/usage``.

    ``None`` on ANY failure — including a 404 from a harness predating the endpoint, which is
    the expected answer when running against an older grid rather than an error. The caller
    records ``None`` fields and prints a note.
    """
    try:
        url = f"{_rest_base(sim_url)}/api/v1/simulation/usage"
        with urllib.request.urlopen(url, timeout=timeout) as r:  # noqa: S310 (trusted local)
            data = json.loads(r.read().decode())
        return data if isinstance(data, dict) else None
    except Exception:  # noqa: BLE001 — None means "could not measure"
        return None


def reset_harness_usage(sim_url: str, *, timeout: int = 15) -> bool:
    """Zero the harness accumulator (``DELETE /api/v1/simulation/usage``). ``True`` if it took.

    Not required — a before/after delta works on a running counter — but resetting at the top
    of a task makes the "after" read the task's own bill even if the "before" read failed,
    which turns one lost datapoint into zero lost datapoints.
    """
    try:
        req = urllib.request.Request(
            f"{_rest_base(sim_url)}/api/v1/simulation/usage", method="DELETE"
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 (trusted local)
            r.read()
        return True
    except Exception:  # noqa: BLE001 — best effort; the delta still works without it
        return False


def usage_delta(
    before: Optional[dict[str, Any]], after: Optional[dict[str, Any]]
) -> Optional[dict[str, Any]]:
    """``after - before``, field-wise, for one task's share of a cumulative counter.

    ``None`` when ``after`` is missing — with no end reading there is no measurement. A
    missing ``before`` is treated as zeroes, which is correct when the counter was reset at
    the task's start and is the reason ``reset_harness_usage`` is called there.

    A NEGATIVE delta means the harness restarted mid-task (its counter went back to zero), so
    the reading spans two processes and is not this task's bill: the field is dropped to
    ``None`` rather than reported as a small number.
    """
    if not isinstance(after, dict):
        return None
    base = before if isinstance(before, dict) else {}
    out: dict[str, Any] = {}
    for field in USAGE_INT_FIELDS + USAGE_FLOAT_FIELDS:
        a, b = after.get(field), base.get(field)
        if not isinstance(a, (int, float)) or isinstance(a, bool):
            out[field] = None
            continue
        b = b if isinstance(b, (int, float)) and not isinstance(b, bool) else 0
        d = a - b
        if d < 0:
            out[field] = None          # counter went backwards → harness restarted
        elif field in USAGE_FLOAT_FIELDS:
            out[field] = round(float(d), 3)
        else:
            out[field] = int(d)
    # The model is a label, not a counter: carried through so an unpriceable run can be
    # priced later, and so a mid-run model change is visible instead of averaged away.
    out["model"] = after.get("model") or base.get("model")
    return out


# ---------------------------------------------------------------------------
# pricing
# ---------------------------------------------------------------------------
#: Optional operator-supplied prices, for models litellm's table does not know — typically a
#: gateway's private name for a public model. Two keys, both optional::
#:
#:     {"aliases":          {"our-gateway-gpt4o": "gpt-4o"},
#:      "prices_usd_per_1m": {"some-local-model": {"input": 0.5, "output": 1.5}}}
#:
#: Aliases are tried first (rename to something litellm knows), then explicit prices. Absent
#: file → no overrides, which is the normal case.
_PRICES_ENV = "SIM_MODEL_PRICES"
_PRICES_DEFAULT = PROJECT_ROOT / "configs" / "model_prices.json"
_overrides_cache: Optional[dict[str, Any]] = None


def _overrides() -> dict[str, Any]:
    global _overrides_cache
    if _overrides_cache is None:
        path = Path(os.environ.get(_PRICES_ENV) or _PRICES_DEFAULT)
        try:
            data = json.loads(path.read_text())
            _overrides_cache = data if isinstance(data, dict) else {}
        except Exception:  # noqa: BLE001 — absent/malformed overrides are not an error
            _overrides_cache = {}
    return _overrides_cache


def price(
    model: Optional[str], input_tokens: Optional[int], output_tokens: Optional[int]
) -> Optional[float]:
    """Dollars for ``input_tokens``/``output_tokens`` on ``model`` — or ``None`` if unknown.

    ``None`` is a first-class answer here, and the reason this returns it rather than 0.0: a
    zero cost pools into a mean and reads as "free", while a ``None`` is visibly missing. The
    caller keeps the token counts and the model name either way.
    """
    if not model or input_tokens is None or output_tokens is None:
        return None
    ov = _overrides()
    name = (ov.get("aliases") or {}).get(model, model)

    explicit = (ov.get("prices_usd_per_1m") or {}).get(name) or (
        ov.get("prices_usd_per_1m") or {}
    ).get(model)
    if isinstance(explicit, dict):
        try:
            return round(
                input_tokens * float(explicit["input"]) / 1e6
                + output_tokens * float(explicit["output"]) / 1e6,
                6,
            )
        except Exception:  # noqa: BLE001 — a malformed entry falls through to litellm
            pass

    try:
        from litellm import cost_per_token

        # litellm prints a multi-line "Provider List: …" banner to stdout for a model it does not
        # know. Unknown models are the NORMAL case behind a gateway, and one banner per task would
        # bury the run's own output — so the noise is swallowed while the exception still decides
        # the answer.
        with open(os.devnull, "w") as devnull, redirect_stdout(devnull), redirect_stderr(devnull):
            prompt_cost, completion_cost = cost_per_token(
                model=name, prompt_tokens=int(input_tokens), completion_tokens=int(output_tokens)
            )
        return round(float(prompt_cost) + float(completion_cost), 6)
    except Exception:  # noqa: BLE001 — unknown model: say so with None, never guess
        return None


def priced_usage(delta: Optional[dict[str, Any]]) -> dict[str, Any]:
    """A ``usage_delta`` result, flattened and priced, ready to drop into a results row.

    Keys are ``sim_``-prefixed because in both experiments this side is the simulator: the
    agent's own spend is named ``agent_``/``user_`` by ``trajectory_usage``, so a row never
    has two same-named token counts meaning different things.
    """
    d = delta or {}
    inp, out = d.get("input_tokens"), d.get("output_tokens")
    model = d.get("model")
    total = d.get("total_tokens")
    if total is None and isinstance(inp, int) and isinstance(out, int):
        total = inp + out
    calls = d.get("calls")
    return {
        "sim_calls": calls,
        "sim_input_tokens": inp,
        "sim_output_tokens": out,
        "sim_total_tokens": total,
        "sim_cached_input_tokens": d.get("cached_input_tokens"),
        "sim_llm_s": d.get("llm_seconds"),
        "sim_model": model,
        "sim_cost_usd": price(model, inp, out),
        # Per-call intensity is the number that survives a change in task length, so it is
        # the comparable one across task sets and conditions.
        "sim_tokens_per_call": (
            round(total / calls, 1) if isinstance(total, int) and isinstance(calls, int) and calls else None
        ),
    }


# ---------------------------------------------------------------------------
# the agent's own spend (agreement only)
# ---------------------------------------------------------------------------
def _as_dict(msg: Any) -> dict[str, Any]:
    if isinstance(msg, dict):
        return msg
    for attr in ("model_dump", "dict"):
        fn = getattr(msg, attr, None)
        if callable(fn):
            try:
                return fn()
            except Exception:  # noqa: BLE001 — fall through to attribute reads
                break
    return {
        "role": getattr(msg, "role", None),
        "usage": getattr(msg, "usage", None),
        "cost": getattr(msg, "cost", None),
    }


def trajectory_usage(messages: Any) -> dict[str, Any]:
    """Tokens and dollars for one task's agent run, from the SURFACED trajectory.

    Read from the trajectory rather than from ``SimulationRun.agent_cost`` on purpose:
    tau2's orchestrator computes that field before ``benchmark/runner.py`` replaces
    ``sim.messages`` with the recorded inner-MCP loop, so it omits every turn our MCP agent
    took internally — which on a tool-heavy task is most of the bill.

    Differs from tau2's ``get_cost`` in one way, deliberately: that helper returns ``None``
    for the WHOLE run as soon as a single message lacks a cost. Here the known costs are
    summed and the gaps are counted (``n_missing_cost``), because "we know at least this
    much, over this many messages" is usable and "unknown" is not. When nothing at all is
    priced the totals are ``None``, not 0.0.
    """
    agent = {"input_tokens": 0, "output_tokens": 0, "cost": 0.0, "n": 0, "cost_n": 0}
    user = {"input_tokens": 0, "output_tokens": 0, "cost": 0.0, "n": 0, "cost_n": 0}
    missing_usage = 0
    missing_cost = 0

    for raw in list(messages or []):
        m = _as_dict(raw)
        role = m.get("role")
        # Tool messages carry no LLM call of their own — tau2 skips them for exactly this
        # reason, and counting them would double-count the assistant turn that produced them.
        if role == "tool":
            continue
        bucket = agent if role == "assistant" else user if role == "user" else None
        if bucket is None:
            continue
        bucket["n"] += 1

        usage = m.get("usage")
        if isinstance(usage, dict):
            # tau2 names these prompt/completion (litellm's spelling); the harness side names
            # them input/output. Accept both so one function reads either.
            inp = usage.get("prompt_tokens", usage.get("input_tokens"))
            out = usage.get("completion_tokens", usage.get("output_tokens"))
            if isinstance(inp, int):
                bucket["input_tokens"] += inp
            if isinstance(out, int):
                bucket["output_tokens"] += out
            if not isinstance(inp, int) and not isinstance(out, int):
                missing_usage += 1
        else:
            missing_usage += 1

        cost = m.get("cost")
        if isinstance(cost, (int, float)) and not isinstance(cost, bool):
            bucket["cost"] += float(cost)
            bucket["cost_n"] += 1
        else:
            missing_cost += 1

    def cost_of(b: dict) -> Optional[float]:
        return round(b["cost"], 6) if b["cost_n"] else None

    return {
        "agent_input_tokens": agent["input_tokens"],
        "agent_output_tokens": agent["output_tokens"],
        "agent_total_tokens": agent["input_tokens"] + agent["output_tokens"],
        "agent_cost_usd": cost_of(agent),
        "user_input_tokens": user["input_tokens"],
        "user_output_tokens": user["output_tokens"],
        "user_total_tokens": user["input_tokens"] + user["output_tokens"],
        "user_cost_usd": cost_of(user),
        "n_llm_messages": agent["n"] + user["n"],
        # Both counts are the honesty of the row above: a total priced over 3 of 40 messages
        # is not a total, and without these the reader cannot tell the difference.
        "n_missing_usage": missing_usage,
        "n_missing_cost": missing_cost,
    }


# ---------------------------------------------------------------------------
# the NL-assertion judge's spend
# ---------------------------------------------------------------------------
#: The judge is a THIRD LLM in the loop, after the agent and the user simulator, and its spend
#: appears nowhere in tau2's data model: `NLAssertionCheck` carries only `met` and `justification`,
#: and the judge's `AssistantMessage` (which does carry usage and cost) is discarded once parsed.
#: So a run's real bill was unknowable, not merely unrecorded.
#:
#: Kept under its own `judge_*` names rather than folded into the task's cost, on purpose: judging
#: is SCORING spend, not simulation spend. Adding it to `agent_cost_usd` would make "what this task
#: cost" mean one thing in agreement (which judges) and another in fidelity (which does not), and
#: an incomparable number is worse than a separately-named one.
_judge = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost": 0.0, "priced": 0, "model": None}
_judge_installed = False


def install_judge_meter() -> bool:
    """Wrap tau2's NL-assertion judge so its tokens are counted. Idempotent; never raises.

    The evaluator does ``from tau2.utils.llm_utils import generate`` at import time, so the name it
    actually calls is ``evaluator_nl_assertions.generate`` — the same module-level rebinding
    ``runner.set_judge_model`` already relies on for the judge MODEL. Wrapping there needs no change
    to the pinned tau2 submodule (which must never be edited), and it is the only LLM call that
    module makes, so nothing else is caught by accident.
    """
    global _judge_installed
    if _judge_installed:
        return True
    try:
        import tau2.evaluator.evaluator_nl_assertions as nl

        original = nl.generate

        def metered(*args: Any, **kwargs: Any) -> Any:
            msg = original(*args, **kwargs)
            try:
                _judge["calls"] += 1
                usage = getattr(msg, "usage", None)
                if isinstance(usage, dict):
                    inp = usage.get("prompt_tokens", usage.get("input_tokens"))
                    out = usage.get("completion_tokens", usage.get("output_tokens"))
                    _judge["input_tokens"] += inp if isinstance(inp, int) else 0
                    _judge["output_tokens"] += out if isinstance(out, int) else 0
                cost = getattr(msg, "cost", None)
                if isinstance(cost, (int, float)) and not isinstance(cost, bool):
                    _judge["cost"] += float(cost)
                    _judge["priced"] += 1
                _judge["model"] = kwargs.get("model") or _judge["model"]
            except Exception:  # noqa: BLE001 — accounting must never break scoring
                pass
            return msg

        nl.generate = metered
        _judge_installed = True
        return True
    except Exception:  # noqa: BLE001 — an unwrappable judge costs the field, not the run
        return False


def drain_judge_usage() -> dict[str, Any]:
    """The judge's spend since the last drain, as ``judge_*`` fields, and reset.

    Drained per task by the SEQUENTIAL runners, where scoring happens inside the task's own
    iteration and the attribution is exact. The concurrent baseline path drains once at the end
    instead — with overlapping tasks a global ledger cannot say whose judge call was whose, and a
    guessed attribution would be worse than a run-level total.
    """
    out = {
        "judge_calls": _judge["calls"],
        "judge_input_tokens": _judge["input_tokens"],
        "judge_output_tokens": _judge["output_tokens"],
        "judge_total_tokens": _judge["input_tokens"] + _judge["output_tokens"],
        "judge_cost_usd": round(_judge["cost"], 6) if _judge["priced"] else None,
        "judge_model": _judge["model"],
    }
    _judge.update(calls=0, input_tokens=0, output_tokens=0, cost=0.0, priced=0)
    return out if out["judge_calls"] else {}


def costs_from_sims(sims: Any) -> dict[tuple[Any, int], dict[str, Any]]:
    """``{(task_id, trial): cost}`` built from finished ``SimulationRun``s.

    For the CONCURRENT baseline path (``run_batch``), where tasks overlap in wall-clock and our
    own stopwatch would measure the batch rather than the task. tau2 times each simulation
    itself, so ``duration`` is the task's true span — and in baseline there is no capture or
    re-scoring step afterwards, so that span IS the task, which is why it is recorded as
    ``task_s`` here rather than only as ``tau2_duration_s``.

    No ``sim_*`` fields: the baseline talks to the real in-process tau2 env, so there is no
    simulator to bill. That absence is the point of the comparison.
    """
    out: dict[tuple[Any, int], dict[str, Any]] = {}
    for sim in list(sims or []):
        get = (lambda k: sim.get(k)) if isinstance(sim, dict) else (lambda k: getattr(sim, k, None))
        cost = trajectory_usage(get("messages"))
        dur = get("duration")
        cost["task_s"] = round(dur, 3) if isinstance(dur, (int, float)) else None
        cost["tau2_duration_s"] = cost["task_s"]
        out[(get("task_id"), get("trial") or 0)] = cost
    return out


# ---------------------------------------------------------------------------
# rollup
# ---------------------------------------------------------------------------
def _nums(rows: list[dict[str, Any]], key: str) -> list[float]:
    out = []
    for r in rows:
        v = (r or {}).get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out.append(float(v))
    return out


def summarize_cost(cost_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Totals, means and medians over a run's per-task cost blocks.

    Sums are over the tasks that HAVE the field, and ``n_missing`` says how many did not —
    so a partial measurement reads as partial instead of as a cheap run. Medians are carried
    beside means because one runaway task (a 50-step agent loop) drags a mean far off the
    typical task, and the typical task is what a cost claim is usually about.
    """
    rows = [r for r in cost_rows if isinstance(r, dict)]

    def stats(key: str) -> dict[str, Any]:
        vals = _nums(rows, key)
        if not vals:
            return {"total": None, "mean": None, "median": None, "max": None, "n": 0}
        s = sorted(vals)
        mid = len(s) // 2
        median = s[mid] if len(s) % 2 else (s[mid - 1] + s[mid]) / 2
        total = sum(vals)
        # Keep token and call COUNTS integral in the JSON: `86430.0` tokens invites the reader to
        # wonder what the fraction means. Seconds and dollars stay float.
        if all(float(v).is_integer() for v in vals):
            total = int(total)
        return {
            "total": total if isinstance(total, int) else round(total, 6),
            "mean": round(sum(vals) / len(vals), 3),
            "median": round(median, 3),
            "max": round(max(vals), 3),
            "n": len(vals),
        }

    # Every field any experiment records, so nothing a task measured is missing from the run's
    # bill. A field absent from this tuple is silently dropped from the totals, which is how the
    # judge's spend would have been collected per task and then never shown anywhere.
    tracked = (
        "task_s", "tau2_duration_s", "real_replay_s", "sim_replay_s", "diff_s",
        "sim_calls", "sim_input_tokens", "sim_output_tokens", "sim_total_tokens",
        "sim_cached_input_tokens", "sim_llm_s", "sim_cost_usd",
        "agent_input_tokens", "agent_output_tokens", "agent_total_tokens", "agent_cost_usd",
        "user_input_tokens", "user_output_tokens", "user_total_tokens", "user_cost_usd",
        "judge_calls", "judge_input_tokens", "judge_output_tokens", "judge_total_tokens",
        "judge_cost_usd",
    )
    out: dict[str, Any] = {"n_tasks": len(rows)}
    for key in tracked:
        out[key] = stats(key)
    out["n_missing_sim_tokens"] = sum(1 for r in rows if r.get("sim_total_tokens") is None)
    out["n_missing_sim_cost"] = sum(1 for r in rows if r.get("sim_cost_usd") is None)
    models = sorted({r.get("sim_model") for r in rows if r.get("sim_model")})
    out["sim_models"] = models
    return out


def rollup_usd(rollup: Optional[dict[str, Any]], stat: str = "total") -> Optional[float]:
    """Every dollar in one side's rollup: simulator + agent + user simulator (+ anything added
    later that ends in ``_cost_usd``).

    One rule for "what this side cost", used by every display. Summing a hand-picked subset is how
    a report ends up showing a side total that disagrees with its own ratio — the user simulator is
    a real LLM in the loop on both sides, and dropping it understated the sim side by ~1.4% and the
    real side by ~8%. ``None`` when nothing in the rollup is priced.
    """
    if not isinstance(rollup, dict):
        return None
    vals = [
        (v or {}).get(stat)
        for k, v in rollup.items()
        if k.endswith("_cost_usd") and isinstance(v, dict)
    ]
    known = [v for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return round(sum(known), 6) if known else None


def format_cost(cost: Optional[dict[str, Any]]) -> str:
    """One compact terminal fragment for a task's cost, e.g.
    ``12.4s · 7 calls · 86.4k tok · $0.0421``. Empty string when nothing was measured, so a
    caller can append it unconditionally."""
    if not isinstance(cost, dict):
        return ""
    bits = []
    t = cost.get("task_s")
    if isinstance(t, (int, float)):
        bits.append(f"{t:.1f}s")
    calls = cost.get("sim_calls")
    if isinstance(calls, int):
        bits.append(f"{calls} calls")
    tok = cost.get("sim_total_tokens")
    if isinstance(tok, int):
        bits.append(f"{tok / 1000:.1f}k tok" if tok >= 1000 else f"{tok} tok")
    atok = cost.get("agent_total_tokens")
    if isinstance(atok, int) and atok:
        bits.append(f"agent {atok / 1000:.1f}k" if atok >= 1000 else f"agent {atok}")
    usd = [v for k, v in cost.items() if k.endswith("_cost_usd") and isinstance(v, (int, float))]
    if usd:
        bits.append(f"${sum(usd):.4f}")
    return " · ".join(bits)
