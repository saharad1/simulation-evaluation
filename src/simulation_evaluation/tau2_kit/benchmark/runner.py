"""
Run tau2-bench tasks from our own code.

Wraps tau2's real (v1.0.0) API:
    - tau2.runner.get_tasks          load tasks for a domain/task-set/split
    - tau2.runner.run_single_task    run ONE task -> SimulationRun (no save)
    - tau2.runner.run_tasks          run a BATCH -> Results (saved + metrics)
    - tau2.data_model.simulation.TextRunConfig   the run configuration

Two entry points:
    run_one(...)    fast loop for "feel how it works" — one task, returns the
                    SimulationRun in memory so you can poke at messages/reward.
    run_batch(...)  real eval — N tasks x num_trials, concurrent, saved to
                    artifacts/taubench/<domain>/runs/<mode>/<name>/results.json, prints
                    tau2's metrics panel. Resumable (re-run same path to continue).

All LLM calls (agent, user, NL-assertion judge) route through the IBM litellm
proxy using the single LLM_API_KEY in .env — so no per-provider keys are
needed. Pass --model / model=... to change the agent+user model.
"""

from __future__ import annotations

import os
import re
from datetime import datetime
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

# tau2 imports are deferred into functions so that importing this module (e.g.
# for DEFAULT_MODEL or to read docs) never triggers tau2's heavy registry load.

# Route through the IBM litellm proxy (one key serves every provider). litellm's
# `litellm_proxy/<model>` provider reads LITELLM_PROXY_API_BASE/KEY, which
# load_keys() populates from the .env's LLM_API_BASE/LLM_API_KEY.
# Cheap + fast model for exploration; swap with --model / model=... .
DEFAULT_MODEL = "litellm_proxy/claude-haiku-4-5-20251001"

# Judge for NL-assertion tasks (e.g. airline "agent should refuse"). tau2's own
# default judge is gpt-4.1; we use the same family via the proxy. A gpt judge
# returns clean JSON (Claude models tend to wrap it in ```json fences).
DEFAULT_JUDGE_MODEL = "litellm_proxy/Azure/gpt-4.1"

# Other models this team's proxy key is allowed to use (handy reference):
#   litellm_proxy/claude-sonnet-4-6        litellm_proxy/claude-opus-4-8
#   litellm_proxy/gemini-2.5-pro           litellm_proxy/Azure/gpt-4o
# Query the live list with: GET {LLM_API_BASE}/v1/models

# Project root = the repo root (this file is src/simulation_evaluation/tau2_kit/benchmark/runner.py)
PROJECT_ROOT = Path(__file__).resolve().parents[4]
# Artifacts are organised per-domain under one root:
#   artifacts/taubench/<domain>/{runs,openapi,mcp_specs,evals}
# Every run (`run`, `run-real`, `run-sim`) saves a timestamped folder under that
# domain's runs/, nested one level deep by MODE (real/ baseline/ sim/) — see
# _run_dir. Mode is a validity boundary: `real`/`baseline` rewards are scored &
# comparable, `sim` rewards are LLM-faked & unscored, so they never share a folder
# (or a reward column in `tau2 view --dir`, which is non-recursive).
# OpenAPI/MCP exports go to artifacts/taubench/<domain>/{openapi,mcp_specs}/
# (see simulation/native_openapi_export.py); evals to <domain>/evals/ (see eval/fidelity.py).
DEFAULT_TAUBENCH_ROOT = PROJECT_ROOT / "artifacts" / "taubench"


def _run_dir(save_dir: Optional[Path], domain: str, mode: str, run_name: str) -> Path:
    """Resolve the output folder for a run: ``<root>/<domain>/runs/<mode>/<run_name>``.

    Runs are filed under their ``domain`` first, then by ``mode`` (real/baseline/sim)
    — so each domain owns a self-contained ``runs/`` tree and the group-by-mode
    invariant still holds within it. An explicit ``save_dir`` overrides the root
    (the same ``<domain>/runs/<mode>/`` layout is built beneath it). Resume-by-
    ``name`` still resolves because each command always passes the same domain+mode,
    and the leaf name keeps its own ``-domain-mode-`` tokens so a folder stays
    self-identifying if moved.
    """
    return (save_dir or DEFAULT_TAUBENCH_ROOT) / _safe(domain) / "runs" / _safe(mode) / run_name


def load_keys() -> None:
    """Load API keys from the project .env and wire up the litellm proxy.

    The .env stores the gateway as LLM_API_BASE / LLM_API_KEY (the same names the
    simulation harness uses — one canonical pair for both halves). litellm's
    ``litellm_proxy/`` provider reads LITELLM_PROXY_API_BASE / LITELLM_PROXY_API_KEY,
    so we map our .env values onto those library-owned vars here. Idempotent.
    """
    load_dotenv(PROJECT_ROOT / ".env")
    base = os.getenv("LLM_API_BASE")
    key = os.getenv("LLM_API_KEY")
    if base:
        os.environ.setdefault("LITELLM_PROXY_API_BASE", base.rstrip("/"))
    if key:
        os.environ.setdefault("LITELLM_PROXY_API_KEY", key)


def set_judge_model(model: str = DEFAULT_JUDGE_MODEL, *, temperature: float = 0.0) -> None:
    """Point tau2's NL-assertion LLM judge at ``model``.

    tau2 hardwires the judge to ``config.DEFAULT_LLM_NL_ASSERTIONS = "gpt-4.1-..."``
    (a bare name litellm sends straight to OpenAI) and does NOT expose it on the
    CLI. We rebind it to a proxy model so the judge goes through the gateway like
    everything else. The evaluator reads the name imported into its own module,
    so we patch it there (patching ``tau2.config`` alone would not take effect).
    """
    import tau2.evaluator.evaluator_nl_assertions as nl

    nl.DEFAULT_LLM_NL_ASSERTIONS = model
    nl.DEFAULT_LLM_NL_ASSERTIONS_ARGS = {"temperature": temperature}

    # Every path that scores NL assertions comes through here, so this is the one place the judge's
    # own token bill can be metered — tau2 keeps no record of it (see cost_meter.install_judge_meter).
    from simulation_evaluation.tau2_kit.eval.cost_meter import install_judge_meter

    install_judge_meter()


def _llm_timeout() -> Optional[float]:
    """Per-call timeout (s) for the agent and user-simulator LLMs, from ``TAU2_LLM_TIMEOUT_S``.

    Passed per call in ``llm_args`` because that is the only route that bounds the wait: litellm's
    ``completion()`` falls back to its own 600 s when a call carries no ``timeout``, so the
    ``REQUEST_TIMEOUT`` env var (which only sets ``litellm.request_timeout``) changes nothing —
    verified 2026-10-18 against a socket that accepts and never answers: 90 via the env var still
    hung past 120 s; ``timeout=3`` per call gave up at 3.5 s. tau2 retries each call
    (``DEFAULT_MAX_RETRIES``), so a hung gateway costs ``timeout`` per attempt, not 10 minutes.

    Unset means no ``timeout`` key, so a run that does not ask for one is unchanged.
    """
    raw = os.environ.get("TAU2_LLM_TIMEOUT_S", "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"TAU2_LLM_TIMEOUT_S={raw!r} is not a number of seconds") from None
    if value <= 0:
        raise ValueError(f"TAU2_LLM_TIMEOUT_S={raw!r} must be positive")
    return value


def make_config(
    domain: str = "retail",
    *,
    agent: str = "llm_agent",
    model: str = DEFAULT_MODEL,
    agent_model: Optional[str] = None,
    user_model: Optional[str] = None,
    num_tasks: Optional[int] = None,
    task_ids: Optional[list[str]] = None,
    task_set_name: Optional[str] = None,
    task_split_name: Optional[str] = None,
    task_split: Optional[str] = None,
    num_trials: int = 1,
    max_steps: int = 100,
    max_concurrency: int = 1,
    seed: int = 300,
    temperature: float = 0.0,
    log_level: str = "WARNING",
):
    """Build a tau2 ``TextRunConfig``.

    ``model`` sets both agent and user LLMs; ``agent_model`` / ``user_model``
    override either side independently (handy for asymmetric experiments).
    """
    from tau2.data_model.simulation import TextRunConfig

    agent_llm = agent_model or model
    user_llm = user_model or model
    llm_args = {"temperature": temperature}
    timeout = _llm_timeout()
    if timeout is not None:
        llm_args["timeout"] = timeout

    return TextRunConfig(
        domain=domain,
        agent=agent,
        llm_agent=agent_llm,
        llm_args_agent=dict(llm_args),
        user="user_simulator",
        llm_user=user_llm,
        llm_args_user=dict(llm_args),
        task_set_name=task_set_name,
        task_split_name=task_split or task_split_name,
        task_ids=task_ids,
        num_tasks=num_tasks,
        num_trials=num_trials,
        max_steps=max_steps,
        max_concurrency=max_concurrency,
        seed=seed,
        log_level=log_level,
    )


def _load_tasks(config):
    """Resolve the task list for a config (domain default set unless overridden)."""
    from tau2.runner import get_tasks

    return get_tasks(
        task_set_name=config.task_set_name or config.domain,
        task_split_name=config.task_split_name,
        task_ids=config.task_ids,
        num_tasks=config.num_tasks,
    )


def run_one(
    domain: str = "retail",
    *,
    task_index: int = 0,
    model: str = DEFAULT_MODEL,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    seed: int = 300,
    max_steps: int = 100,
    config=None,
):
    """Run a single task and return the in-memory ``SimulationRun``.

    Nothing is saved to disk. Use this to interactively inspect one run:

        sim = run_one("retail", task_index=0)
        print(sim.reward_info.reward)
        # then: simulation_evaluation.tau2_kit.benchmark.transcript.print_simulation(sim)
    """
    load_keys()
    set_judge_model(judge_model)
    from tau2.evaluator.evaluator import EvaluationType
    from tau2.runner import run_single_task

    if config is None:
        config = make_config(domain, model=model, max_steps=max_steps, seed=seed)
    tasks = _load_tasks(config)
    if not tasks:
        raise ValueError(f"No tasks found for domain {domain!r}")
    if task_index >= len(tasks):
        raise IndexError(
            f"task_index {task_index} out of range ({len(tasks)} tasks available)"
        )
    task = tasks[task_index]
    print(f"Running 1 task (id={task.id}, domain={domain}, model={config.llm_agent}) ...")
    sim = run_single_task(
        config,
        task,
        seed=seed,
        evaluation_type=EvaluationType.ALL_WITH_NL_ASSERTIONS,
    )
    # Nothing is saved on this path, so the cost is PRINTED rather than recorded — every path
    # that spends tokens says what it spent, even the interactive one.
    from simulation_evaluation.tau2_kit.eval import cost_meter as cm

    money = cm.format_cost(next(iter(cm.costs_from_sims([sim]).values()), {}))
    if money:
        print(f"  cost: {money}")
    return sim


def _model_short(model: str) -> str:
    """Last path segment of a litellm model id, for use in run folder names."""
    return model.split("/")[-1]


def _safe(token) -> str:
    """Filesystem-safe token for run-folder names (alnum . _ - kept)."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(token))


def default_run_name(
    domain: str,
    model: str,
    *,
    task_ids,
    num_trials: int = 1,
    mode: str = "baseline",
) -> str:
    """Self-describing, sortable, collision-proof run-folder name.

    Format: ``YYMMDD-HHmmss-<domain>-<mode>-<scope>[-k<K>]-<model>``
      - **mode**  — which command produced it: ``real`` (run-real: MCP + real env,
        scored) | ``sim`` (run-sim: MCP + harness, unscored) | ``baseline``
        (plain run: no MCP, scored reference).
      - **scope** — ``t<id>`` for a single task (so the task number is in the
        name), otherwise ``n<count>``.
      - ``-k<K>`` is appended only when ``num_trials > 1``.

    Seconds in the timestamp keep back-to-back runs from clobbering each other;
    names still sort chronologically in ``tau2 view``.

    Examples:
        260608-144305-airline-real-t7-claude-haiku-4-5-20251001
        260608-144312-retail-baseline-n5-k2-claude-haiku-4-5-20251001
    """
    ts = datetime.now().strftime("%y%m%d-%H%M%S")
    ids = list(task_ids)
    scope = f"t{_safe(ids[0])}" if len(ids) == 1 else f"n{len(ids)}"
    parts = [ts, _safe(domain), _safe(mode), scope]
    if num_trials and num_trials > 1:
        parts.append(f"k{num_trials}")
    parts.append(_safe(_model_short(model)))
    return "-".join(parts)


def run_batch(
    domain: str = "retail",
    *,
    agent: str = "llm_agent",
    name: Optional[str] = None,
    mode: str = "baseline",
    model: str = DEFAULT_MODEL,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    num_tasks: Optional[int] = None,
    task_ids: Optional[list[str]] = None,
    task_split: Optional[str] = None,
    num_trials: int = 1,
    temperature: float = 0.0,
    max_concurrency: int = 3,
    seed: int = 300,
    max_steps: int = 100,
    save_dir: Optional[Path] = None,
    config=None,
):
    """Run a batch of tasks, save results, and print tau2's metrics panel.

    ``task_ids`` runs only those specific tasks (overrides ``num_tasks``);
    otherwise the first ``num_tasks`` are run.

    Naming / logging:
      - If ``name`` is omitted, each run logs to its OWN self-describing folder
        ``artifacts/taubench/<domain>/runs/<mode>/<YYMMDDTHHmmss-domain-mode-scope[-kK]-model>/``
        (see ``default_run_name`` / ``_run_dir``) — runs are grouped by ``domain``
        then ``mode`` (real/baseline/sim), never clobber each other, and sort
        chronologically within each mode.
      - Pass an explicit ``name`` ONLY when you want to RESUME/extend a specific
        run (re-running the same name continues that folder via tau2 checkpoints).

    Returns the tau2 ``Results`` object. View later with::

        tau2 view --dir artifacts/taubench/airline/runs/real  # browse one domain+mode (--dir is non-recursive)
        tau2 view --file <path>/results.json        # one run, tau2's TUI
        python -m simulation_evaluation.tau2_kit show <path>   # plain transcript
    """
    load_keys()
    set_judge_model(judge_model)
    from tau2.evaluator.evaluator import EvaluationType
    from tau2.runner import run_tasks

    if config is None:
        config = make_config(
            domain,
            agent=agent,
            model=model,
            num_tasks=num_tasks,
            task_ids=task_ids,
            task_split=task_split,
            num_trials=num_trials,
            temperature=temperature,
            max_concurrency=max_concurrency,
            seed=seed,
            max_steps=max_steps,
        )
    tasks = _load_tasks(config)
    if not tasks:
        raise ValueError(f"No tasks found for domain {domain!r}")

    run_name = name or default_run_name(
        domain,
        config.llm_agent,
        task_ids=[t.id for t in tasks],
        num_trials=num_trials,
        mode=mode,
    )
    out_dir = _run_dir(save_dir, domain, mode, run_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_path = out_dir / "results.json"

    print(
        f"{mode}: {len(tasks)} task(s) × {num_trials} trial(s) "
        f"[ids={', '.join(str(t.id) for t in tasks)}, domain={domain}, agent={agent}, "
        f"model={config.llm_agent}, temp={temperature}, seed={seed}, max_steps={max_steps}, "
        f"concurrency={config.max_concurrency}]"
    )
    print(f"Saving to: {save_path}")
    results = run_tasks(
        config,
        tasks,
        save_path=save_path,
        evaluation_type=EvaluationType.ALL_WITH_NL_ASSERTIONS,
        console_display=True,
    )
    summarize(results)
    # NOTE: the MCP-client paths (run-sim / run-real) have their own runners that
    # surface the inner tool loop; run_batch is the baseline (agent runs tools in-env,
    # so results.json already carries them — no trajectory side-channel needed).
    #
    # Cost is derived from the finished simulations rather than timed around the call: this path
    # is CONCURRENT (max_concurrency), so a stopwatch here would measure the batch, not the task.
    # tau2 times each simulation itself. There are no `sim_*` fields because the baseline runs
    # against the real in-process env — no simulator to bill, which is exactly the comparison.
    from simulation_evaluation.tau2_kit.eval import cost_meter as cm
    from simulation_evaluation.tau2_kit.benchmark import transcript

    costs = cm.costs_from_sims(getattr(results, "simulations", None) or [])
    # The judge's spend for the WHOLE batch, not per task: these tasks ran concurrently, so a
    # global ledger cannot say whose judge call was whose. Attached to the run, where it is true.
    judge = cm.drain_judge_usage()
    transcript.write_run_artifacts(out_dir, results, mode=mode, run_name=run_name, costs=costs,
                                   run_cost=judge)
    totals = cm.summarize_cost(list(costs.values()))
    if (totals.get("agent_total_tokens") or {}).get("total"):
        print(f"\nCost: agent {totals['agent_total_tokens']['total']:,} tok"
              + (f" · ${totals['agent_cost_usd']['total']:.4f}"
                 if (totals.get("agent_cost_usd") or {}).get("total") is not None else "")
              + (f" · {totals['task_s']['mean']:.1f}s/task (tau2-timed; runs overlap)"
                 if (totals.get("task_s") or {}).get("mean") is not None else "")
              + "   (baseline: real env, no simulator)")
    print(f"\nSaved:    {save_path}")
    print(f"Readable: {out_dir}/  → conversation.md · trajectory.json · meta.json · pipeline.json")
    print(f"View:     tau2 view {save_path}")
    return results


def per_seed_line(sims, *, base_seed: int) -> Optional[str]:
    """One line breaking a multi-trial run down BY SEED, or None for a single-trial run.

    ``num_trials: N`` runs every task at ``base_seed + trial``, so a trial IS a seed and the
    pooled mean is an average over N independent replications. Reporting only that mean hides
    whether the seeds agreed: 0.70 from (0.70, 0.70, 0.70) and from (0.35, 0.75, 1.00) are the
    same number and very different results. So we print each seed's own mean and pass count plus
    the spread across seeds.

    ``spread`` is the population standard deviation over the N per-seed means (N is the whole set
    of replications we ran, not a sample from a larger pool). It is NOT a confidence interval —
    with N=3 it is a rough agreement indicator, so it is labeled as a spread and no interval is
    implied.
    """
    by_trial: dict[int, list[float]] = {}
    for s in sims:
        if s.reward_info is None:
            continue
        by_trial.setdefault(getattr(s, "trial", 0) or 0, []).append(s.reward_info.reward)
    if len(by_trial) < 2:
        return None
    parts, means = [], []
    for trial in sorted(by_trial):
        rw = by_trial[trial]
        m = sum(rw) / len(rw)
        means.append(m)
        parts.append(f"{base_seed + trial}→{m:.3f} ({sum(1 for r in rw if r >= 0.999)}/{len(rw)})")
    mean = sum(means) / len(means)
    spread = (sum((m - mean) ** 2 for m in means) / len(means)) ** 0.5
    return f"  per-seed: {'  '.join(parts)}   mean {mean:.3f} ± {spread:.3f} (spread over {len(means)} seeds)"


def summarize(results) -> dict:
    """Print and return a compact reward summary for a ``Results`` object."""
    sims = results.simulations
    rewards = [s.reward_info.reward for s in sims if s.reward_info is not None]
    n = len(rewards)
    avg = sum(rewards) / n if n else 0.0
    n_pass = sum(1 for r in rewards if r >= 0.999)
    summary = {
        "n_simulations": len(sims),
        "n_scored": n,
        "avg_reward": avg,
        "pass_rate": (n_pass / n) if n else 0.0,
        "n_pass": n_pass,
    }
    print(
        f"\n=== summary === simulations={summary['n_simulations']} "
        f"avg_reward={avg:.3f} pass={n_pass}/{n} ({summary['pass_rate']:.0%})"
    )
    return summary


def run_real(
    domain: str = "airline",
    *,
    name: Optional[str] = None,
    model: str = DEFAULT_MODEL,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    num_tasks: Optional[int] = 1,
    task_ids: Optional[list[str]] = None,
    task_split: Optional[str] = None,
    num_trials: int = 1,
    temperature: float = 0.0,
    seed: int = 300,
    max_steps: int = 100,
    save_dir: Optional[Path] = None,
    show: Optional[bool] = None,
    log_level: str = "WARNING",
    skill: Optional[str] = None,
):
    """Run tau-bench through our MCP layer against the REAL env, and SCORE it.

    ``task_ids`` runs only those specific tasks (overrides ``num_tasks``).
    ``log_level`` controls tau2's loguru verbosity ("WARNING" quiets the step-by-step
    DEBUG stream; pass "DEBUG" to watch the run live). ``show`` prints the readable
    trajectory in the terminal afterward: True = always, False = never, None = auto
    (print when the run has few simulations).

    The ``mcp_client_agent`` gets its tools over MCP from an in-process server built
    from the REAL env tools, executes them itself, and returns a content-only message
    — so the orchestrator's transcript has no tool calls. tau-bench reward REPLAYS
    tool calls from the transcript, so we surface the agent's recorded trajectory
    (incl. its tool calls) into ``simulation.messages`` and re-evaluate. Because the
    tools are real, the resulting ENV + ACTION + NL reward is VALID (it matches plain
    ``run`` task-for-task).

    Results (with the surfaced trajectories) are saved to
    ``artifacts/taubench/<domain>/runs/real/<name>/results.json`` in tau2's own format, so they
    are viewable with ``tau2 view`` or ``python -m simulation_evaluation.tau2_kit show``.
    Omit ``name`` for an auto folder name tagged ``-real-`` (see default_run_name).

    For the LLM-faked harness instead (UNSCORED, fidelity only), use ``run_batch``
    with ``agent="mcp_client_agent"`` — the ``run-sim`` CLI command.

    ``skill`` (e.g. ``tau2-retail``) turns on per-task **state capture for comparison**: each
    task's final world is recovered by replaying its own calls into a fresh env, then mapped
    into the sim's shape via the skill's real→sim transform, so it is directly diffable
    against a ``run_sim`` capture. Omit it and only ``calls.json`` is written. See
    ``eval/agreement_capture.py``.
    """
    import os

    load_keys()
    set_judge_model(judge_model)
    os.environ["SIM_MCP_BACKEND"] = "real"

    from simulation_evaluation.tau2_kit.benchmark.transcript import (
        normalize_tool_result_json,
        task_conversation,
    )
    from simulation_evaluation.tau2_kit.mcp.mcp_agent import (
        clear_discovery,
        clear_trajectory,
        get_discovery,
        get_trajectory,
        register,
    )
    from tau2.data_model.simulation import Results
    from tau2.evaluator.evaluator import evaluate_simulation
    from tau2.runner import run_single_task
    from tau2.runner.helpers import get_info

    # Quiet tau2's step-by-step DEBUG stream (the batch runner does this too; the
    # low-level run_single_task path we use does not, so we set it ourselves).
    import sys
    from loguru import logger
    logger.remove()
    logger.add(sys.stderr, level=log_level)

    register()
    config = make_config(
        domain,
        agent="mcp_client_agent",
        model=model,
        num_tasks=num_tasks,
        task_ids=task_ids,
        task_split=task_split,
        num_trials=num_trials,
        temperature=temperature,
        seed=seed,
        max_steps=max_steps,
        log_level=log_level,
    )
    tasks = _load_tasks(config)
    if not tasks:
        raise ValueError(f"No tasks found for domain {domain!r}")

    # Each run logs to its own folder so trajectories are saved + viewable.
    run_name = name or default_run_name(
        domain,
        config.llm_agent,
        task_ids=[t.id for t in tasks],
        num_trials=num_trials,
        mode="real",
    )
    out_dir = _run_dir(save_dir, domain, "real", run_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_path = out_dir / "results.json"

    print(
        f"run-real: {len(tasks)} task(s) × {num_trials} trial(s) "
        f"[ids={', '.join(str(t.id) for t in tasks)}, domain={domain}, backend=real, "
        f"model={config.llm_agent}, temp={temperature}, seed={seed}, max_steps={max_steps}]"
    )
    print(f"Saving to: {save_path}")

    # Per-task capture, real side — see eval/agreement_capture.py. `skill` enables the
    # real→sim state transform, so a real run's state.json is directly diffable against a sim
    # run's. Without it we still capture calls + real-shape state, but nothing downstream can
    # compare them.
    #
    # The real world is captured by REPLAYING the run into a fresh env, not by snapshotting the
    # env the run used: run_single_task builds its env internally and does not expose it. Replay
    # is deterministic real tau2 logic with no LLM calls, so it reproduces that env's final state
    # — see _capture_real_state (telecom replays the merged transcript, phone actions included).
    from simulation_evaluation.tau2_kit.eval import agreement_capture as cap

    if skill:
        print(f"  S0: {_capture_real_s0(out_dir, domain, skill)}")
    else:
        print("  S0: skipped (no --skill; pass one to capture state for comparison)")

    sims = []
    discovery = {}  # task_id -> MCP discovery info (for pipeline.json)
    trajectories: dict = {}  # (task_id, trial) -> the agent's own messages (companion files)
    # Identify this eval run to the harness (same id as the output folder) — see run_sim.
    # Harmless on the `real` backend, which talks to an in-process server and never sends it.
    os.environ["SIM_RUN_ID"] = run_name
    from simulation_evaluation.tau2_kit.eval import cost_meter as cm

    # (task_id, trial) -> cost. The real side has NO simulator, so these rows carry the agent's
    # bill and no `sim_*` fields — which is the point of the comparison: sim tokens against zero
    # sim tokens, at the same task and the same agent.
    costs: dict = {}
    # num_trials runs each task k times (pass^k). Safe to reuse the task_id-keyed
    # trajectory/discovery registries because we read+clear them every iteration and
    # the loop is sequential — no cross-trial collision. (Varying the seed per trial
    # gives independent runs; meaningful only when the LLM temperature > 0.)
    for task in tasks:
        for trial in range(num_trials):
            task_watch = cm.Stopwatch.started()
            # Lets the MCP agent label its harness traces per RUN rather than per task, so
            # the k repeats of one task stay separable in the trace UI. An env var because
            # run_single_task is tau2's and takes no trial argument; safe here because the
            # loop is sequential (same reason the task_id-keyed registries above are safe).
            os.environ["SIM_TRIAL"] = str(trial)
            sim = run_single_task(
                config, task, seed=seed + trial,
                evaluation_type=_in_run_evaluation(config.domain),
            )
            traj = get_trajectory(task.id)
            if traj:
                normalize_tool_result_json(traj)  # consistent indent=2 in tau2 view
                # The companion files (trajectory.json, meta.json's n_tool_calls / tools_used)
                # describe the AGENT's behaviour, so they read this agent-only view; results.json
                # and the per-task conversation carry the merged transcript below.
                trajectories[(task.id, trial)] = traj
                # Grade on the MERGED transcript: tau2's orchestrator view (customer text, the
                # customer's own tool calls — telecom phone actions — and agent replies) plus the
                # agent's inner MCP calls. Replacing it with `traj` alone lost every customer
                # tool call, so telecom grades replayed a phone the customer never touched.
                #
                # SCORING must not be able to kill the run. tau2's evaluator replays the task's GOLD
                # actions into a fresh env to compute the DB/ENV reward, and a gold action can raise
                # from real tool logic — on 2026-09-01 task 11 of retail died with
                # `ValueError: Payment method should be the original payment method`, aborting a
                # 52-task run at task 11 and stranding the 41 that would have followed (an
                # unscorable task keeps its captures, which is what `agreement` reads). So
                # _grade_real never raises: airline/retail keep their computed reward on a scoring
                # exception (as before); telecom records `grading_error` and reward=None; a merge
                # failure is a recorded `grading_error` in every domain.
                _grade_real(sim, task, traj, domain=config.domain, evaluate=evaluate_simulation)
            else:
                if config.domain.startswith("telecom"):
                    # The in-run reward is ACTION only (see _in_run_evaluation): it never checked
                    # the env assertions, so it must not stand.
                    _record_grading_error(sim, "no agent trajectory recorded")
                    print(f"  ⚠️  task {task.id} trial {trial}: no trajectory recorded — "
                          "recorded as grading_error, reward=None")
                else:
                    print(f"  ⚠️  task {task.id} trial {trial}: no trajectory recorded; "
                          "reward left as run_single_task computed it")
            sim.trial = trial
            discovery[task.id] = get_discovery(task.id)
            clear_trajectory(task.id)
            clear_discovery(task.id)
            ri = sim.reward_info
            n_tool_calls = sum(1 for m in (traj or []) if getattr(m, "tool_calls", None))
            label = f"task {task.id}" + (f" trial {trial + 1}/{num_trials}" if num_trials > 1 else "")
            grading_error = (sim.info or {}).get("grading_error")
            print(f"  {label}: reward={ri.reward if ri else None} "
                  f"(tool calls surfaced: {n_tool_calls})"
                  + (f" — grading_error: {grading_error[:160]}" if grading_error else ""))

            n_calls = cap.save_calls(out_dir, task.id, trial, traj)
            if skill:
                verdict = _capture_real_state(out_dir, task, trial, sim, traj,
                                              domain=domain, skill=skill)
                print(f"    captured: {n_calls} call(s), state {verdict}")
            else:
                print(f"    captured: {n_calls} call(s), state skipped (no --skill)")
            # The agent's spend on the real env — the baseline every sim number is compared to.
            # From the surfaced trajectory for the same reason as the sim side: tau2's
            # `agent_cost` predates the inner-MCP-loop swap above and undercounts it.
            cost = cm.trajectory_usage(traj)
            cost.update(cm.drain_judge_usage())      # same reasoning as the sim side
            task_watch.stop()
            cost["task_s"] = task_watch.seconds
            cost["tau2_duration_s"] = getattr(sim, "duration", None)
            costs[(task.id, trial)] = cost
            cap.save_cost(out_dir, task.id, trial, cost)
            # Per task, not only at the end: a killed run must keep its transcripts too.
            conv_verdict = cap.save_conversation(out_dir, task.id, trial,
                                                 task_conversation(sim, task))
            if conv_verdict != "saved":
                print(f"    conversation {conv_verdict}")
            money = cm.format_cost(cost)
            if money:
                print(f"    cost: {money}")
            sims.append(sim)

    # Save in tau2's own format → viewable with `tau2 view` / `... show`,
    # plus readable companions (trajectory.json + meta.json + pipeline.json).
    results = Results(info=get_info(config), tasks=tasks, simulations=sims)
    results.save(save_path, format="json")
    from simulation_evaluation.tau2_kit.benchmark import transcript
    transcript.write_run_artifacts(out_dir, results, mode="real", run_name=run_name,
                                   discovery=discovery, trajectories=trajectories, costs=costs)
    real_totals = cm.summarize_cost(list(costs.values()))
    if (real_totals.get("task_s") or {}).get("total") is not None:
        print(f"\nCost: {real_totals['task_s']['total'] / 60:.1f} min wall"
              + (f" · agent {real_totals['agent_total_tokens']['total']:,} tok"
                 if (real_totals.get("agent_total_tokens") or {}).get("total") else "")
              + (f" · ${real_totals['agent_cost_usd']['total']:.4f}"
                 if (real_totals.get("agent_cost_usd") or {}).get("total") is not None else "")
              + "   (no simulator on this side — that is the baseline)")

    rewards = [s.reward_info.reward for s in sims if s.reward_info is not None]
    avg = sum(rewards) / len(rewards) if rewards else 0.0
    n_pass = sum(1 for r in rewards if r >= 0.999)
    trials_note = f" trials={num_trials}" if num_trials > 1 else ""
    print(f"\n=== run-real summary === tasks={len(tasks)}{trials_note} sims={len(sims)} "
          f"avg_reward={avg:.3f} pass={n_pass}/{len(rewards)}")
    seed_line = per_seed_line(sims, base_seed=seed)
    if seed_line:
        print(seed_line)
    print(f"Saved:    {save_path}")
    print(f"Readable: {out_dir}/  → conversation.md · trajectory.json · meta.json · pipeline.json")
    print(f"View:     tau2 view {save_path}")

    # Print the readable trajectory in the terminal (auto for small runs).
    do_show = show if show is not None else (len(sims) <= 3)
    if do_show:
        from simulation_evaluation.tau2_kit.benchmark import transcript

        task_by_id = {t.id: t for t in tasks}
        for sim in sims:
            print()
            transcript.print_simulation(sim, task=task_by_id.get(sim.task_id))
    elif len(sims) > 3:
        print(f"\n({len(sims)} trajectories not printed — view with "
              f"`python -m simulation_evaluation.tau2_kit show {save_path}` or pass --show)")
    return sims


def _reset_harness(sim_url: str) -> bool:
    """Best-effort ``POST /api/v1/simulation/reset`` so the NEXT trial starts from
    the skill's seeded ``db.json``.

    The harness keeps one stateful thread per *simulation* (shared across MCP
    sessions), so consecutive trials would otherwise inherit each other's writes.
    ``reset`` clears the agent sessions + drops all data stores (reseeded on next
    access). Derives the API base from the MCP ``sim_url`` (…/mcp/sse → …). Never
    aborts the run; returns whether the reset succeeded.
    """
    import urllib.request

    base = sim_url.split("/mcp")[0].rstrip("/")
    url = f"{base}/api/v1/simulation/reset"
    try:
        req = urllib.request.Request(
            url, data=b"{}", headers={"Content-Type": "application/json"}, method="POST"
        )
        urllib.request.urlopen(req, timeout=30)
        return True
    except Exception as exc:  # noqa: BLE001 — best-effort; trial still runs
        print(f"  ⚠️  harness reset failed ({type(exc).__name__}: {exc}); "
              "trial state may carry over from the previous trial")
        return False


def _capture_real_s0(out_dir: Path, domain: str, skill: str) -> str:
    """run_real's run-level ``S0.json`` (the seeded world, in sim shape); returns the verdict.

    Telecom writes none: every task starts from its own initial state, so the static seed is no
    task's S0 — each task's is saved beside its state by ``_capture_real_state``.
    """
    from simulation_evaluation.tau2_kit.eval import agreement_capture as cap

    if domain.startswith("telecom"):
        return "per task (telecom: each task's own initial state, tasks/<id>-trial<N>/S0.json)"
    from simulation_evaluation.tau2_kit.eval.fidelity import replay_real

    s0_states, _ = replay_real(domain, [])   # no actions → S0 only
    return cap.save_s0(out_dir, s0_states[0], skill=skill, transform=True)


def _capture_real_state(out_dir: Path, task, trial: int, sim, traj, *, domain: str, skill: str) -> str:
    """Recover one real task's final world by replay and save it (sim shape); returns the
    verdict. Never raises: a tool that errors mid-replay must not lose the whole capture.

    Airline/retail: the agent's own calls (``traj``) replayed into a fresh env with the task's
    initial state (fidelity's ``replay_real``) — the customer has no tools there.

    Telecom: the customer acts on the phone too (``make_payment`` …), and the platform reflects
    it, so the agent's calls alone are not the run. The world is the task env after replaying
    the MERGED transcript (``sim.messages``, as ``_grade_real`` surfaced and graded it) with
    tau2's own ``set_state`` — the same replay tau2's evaluator grades on (``telecom.replay
    .build_env``, through ``_for_replay``). The task's S0 (initial state applied, no call yet) is
    saved beside it as ``S0.json``.
    """
    from simulation_evaluation.tau2_kit.eval import agreement_capture as cap

    if domain.startswith("telecom"):
        from simulation_evaluation.tau2_kit.telecom.replay import _agent_db, build_env

        try:
            s0_verdict = cap.save_task_s0(out_dir, task.id, trial, _agent_db(build_env(task)),
                                          skill=skill, transform=True)
        except Exception as exc:  # noqa: BLE001 — capture never aborts a paid run
            s0_verdict = f"FAILED — {type(exc).__name__}: {exc}"
        merge_error = str((sim.info or {}).get("grading_error") or "")
        if not traj:
            verdict = "FAILED — no agent trajectory: the run's transcript cannot be rebuilt"
        elif merge_error.startswith("transcript merge failed"):
            verdict = f"FAILED — {merge_error}"
        else:
            try:
                env = build_env(task, _for_replay(sim).messages)
                verdict = cap.save_state(out_dir, task.id, trial, _agent_db(env),
                                         skill=skill, transform=True)
            except Exception as exc:  # noqa: BLE001 — capture never aborts a paid run
                verdict = f"FAILED — replay {type(exc).__name__}: {exc}"
        return f"{verdict}; S0 {s0_verdict}"

    from simulation_evaluation.tau2_kit.eval.fidelity import replay_real

    init = getattr(task, "initial_state", None)
    try:
        calls = cap.extract_calls(traj)
        states, _ = replay_real(
            domain,
            [{"tool": c["tool"], "args": c["arguments"]} for c in calls],
            getattr(init, "initialization_actions", None) if init else None,
            getattr(init, "initialization_data", None) if init else None,
        )
        return cap.save_state(out_dir, task.id, trial, states[-1], skill=skill, transform=True)
    except Exception as exc:  # noqa: BLE001 — capture never aborts a paid run
        return f"FAILED — replay {type(exc).__name__}: {exc}"


def _record_grading_error(sim, error: str) -> None:
    """Mark a task unscored with the reason, saved with the simulation (``results.json`` and the
    per-task conversation) — so a grading failure is visible instead of a stale reward."""
    sim.reward_info = None
    sim.info = {**(sim.info or {}), "grading_error": error}


def _surface_transcript(sim, traj) -> bool:
    """Replace ``sim.messages`` (tau2's orchestrator view) with the merged transcript: the
    orchestrator's messages — incl. the customer's own tool calls, which telecom grading must
    replay onto the phone — plus the agent's inner MCP tool loop (see ``transcript.merge``).

    On a merge failure (orphan / misordered tool results) the task is recorded as a grading
    error and ``sim.messages`` falls back to the agent's view; the batch carries on.
    """
    from simulation_evaluation.tau2_kit.benchmark.transcript import merge

    from simulation_evaluation.tau2_kit.benchmark.transcript import normalize_tool_result_json

    orchestrator_messages = list(sim.messages or [])
    try:
        # Normalized after merging so the customer's tool results get the same indent=2 as the
        # agent's (whitespace only; the data is unchanged).
        sim.messages = normalize_tool_result_json(merge(orchestrator_messages, traj))
        return True
    except ValueError as exc:
        sim.messages = traj
        _record_grading_error(sim, f"transcript merge failed: {exc}")
        return False


def _surface_sim(sim, traj) -> bool:
    """run_sim's transcript swap (merged, so ACTION sees the customer's calls too)."""
    return _surface_transcript(sim, traj)


_MCP_ERROR = re.compile(r"\AERROR calling '[^']*': [A-Za-z_][\w.]*: (.*)\Z", re.DOTALL)


def _for_replay(sim):
    """A shallow copy of ``sim`` whose agent tool errors read as tau2's replay will produce them.

    The MCP layer (``mcp_real_env_server`` / ``mcp_agent``) words a raising tool as
    ``ERROR calling '<tool>': <Type>: <msg>``; ``Environment.get_response`` -- what tau2's
    evaluator replays the transcript with -- answers ``Error: <msg>``. Same failure, different
    words, and ``set_state`` raises on the mismatch. Only the graded copy is rewritten: the
    saved transcript keeps what the agent actually saw.
    """
    import copy

    msgs = []
    for m in sim.messages or []:
        content = getattr(m, "content", None)
        if getattr(m, "role", None) == "tool" and getattr(m, "requestor", None) == "assistant" \
                and isinstance(content, str) and (hit := _MCP_ERROR.match(content)):
            m = m.model_copy(update={"content": f"Error: {hit.group(1)}"})
        msgs.append(m)
    graded = copy.copy(sim)
    graded.messages = msgs
    return graded


def _grade_real(sim, task, traj, *, domain: str, evaluate) -> None:
    """run_real: merge the transcript, then re-score with ``evaluate`` (tau2's
    ``evaluate_simulation``) on it.

    Telecom: a scoring exception is recorded as ``grading_error`` with ``reward_info=None`` —
    its reward depends on replaying the customer's phone actions, so a stale reward would be
    wrong. Other domains keep the long-standing behaviour: warn and keep the reward
    run_single_task computed (a gold action raising must not abort a paid run).
    """
    if not _surface_transcript(sim, traj):
        print(f"  ⚠️  task {getattr(task, 'id', task)}: {sim.info['grading_error'][:200]}")
        return
    try:
        sim.reward_info = evaluate(
            _for_replay(sim), task, _all_with_nl_assertions(), solo_mode=False, domain=domain,
        )
    except Exception as exc:  # noqa: BLE001 — never abort a paid run over scoring
        msg = f"{type(exc).__name__}: {exc}"
        if domain.startswith("telecom"):
            _record_grading_error(sim, f"scoring failed: {msg}")
            print(f"  ⚠️  task {getattr(task, 'id', task)}: scoring failed ({msg[:160]}) — "
                  "recorded as grading_error, reward=None")
        else:
            print(f"  ⚠️  task {getattr(task, 'id', task)}: gold-action scoring failed "
                  f"({msg[:120]}) — reward left as computed; "
                  f"trajectory and state capture are unaffected")


def _all_with_nl_assertions():
    from tau2.evaluator.evaluator import EvaluationType

    return EvaluationType.ALL_WITH_NL_ASSERTIONS


def _in_run_evaluation(domain: str):
    """The evaluation ``run_single_task`` runs while the task executes.

    Telecom: ACTION only. tau2's in-run ENV check replays the ORCHESTRATOR's transcript into a
    fresh env, but that transcript lacks the agent's inner MCP calls -- so a customer tool result
    that depends on an agent write (the phone's status bar after a line resume / roaming change)
    comes out different on replay and ``Environment.set_state`` raises, killing the task. Both
    runners re-grade telecom afterwards anyway (run_real: tau2's evaluator on the merged
    transcript; run_sim: env assertions on the live sim-aware env), and telecom tasks carry no
    NL assertions or communicate checks. Other domains are unchanged.
    """
    from tau2.evaluator.evaluator import EvaluationType

    if domain.startswith("telecom"):
        return EvaluationType.ACTION
    return EvaluationType.ALL_WITH_NL_ASSERTIONS


class SimPipelineError(Exception):
    """A telecom sim run whose platform coupling failed for pipeline reasons (transport, harness,
    write-back): the task is left unscored, never graded on a state the run did not reach."""


#: The skill a telecom sim run maps real<->sim with when none is given (the `full` harness).
TELECOM_DEFAULT_SKILL = "tau2-telecom"


def _telecom_sim_backend(url: str, task_id: str, run_id: str, expected_sim: str):
    """The sim backend for one telecom task (module-level so tests can substitute it)."""
    from simulation_evaluation.tau2_kit.telecom.sim_backend import HarnessBackend

    return HarnessBackend(url, task_id=task_id, run_id=run_id, expected_sim=expected_sim)


def _telecom_mapping(skill: str):
    """The real<->sim mapping for ``skill`` (module-level so tests can substitute it)."""
    from simulation_evaluation.tau2_kit.telecom.replay import harness_mapping

    return harness_mapping(skill)


def _coupled_live_env(live_ctor):
    """The sim-aware env the orchestrator ran (``live_ctor.last_env()``), checked to be COUPLED to
    the sim. An uncoupled env (``set_state`` never ran, so no sync mirrored the sim) holds tau2's
    own agent DB, which the agent never wrote in a sim run: grading it would score a world the
    run did not produce. Raises RuntimeError instead (recorded as the task's grading_error)."""
    live_env = live_ctor.last_env()
    if live_env is None:
        raise RuntimeError("the orchestrator never built the sim-aware env")
    if not getattr(live_env, "coupled", False) or not getattr(live_env, "n_syncs", 0):
        raise RuntimeError(
            "the sim-aware env was never coupled to the sim (coupled="
            f"{getattr(live_env, 'coupled', None)}, n_syncs={getattr(live_env, 'n_syncs', None)}): "
            "refusing to grade tau2's local agent DB as the sim's world")
    return live_env


def _tool_calls(messages) -> list:
    """Every tool call in a transcript, agent's and customer's, in order."""
    return [tc for m in messages or [] if getattr(m, "role", None) in ("assistant", "user")
            for tc in (getattr(m, "tool_calls", None) or [])]


def _telecom_live_reward(sim, task, live_env, action_ri, comm_ri):
    """Telecom sim-run grading on the live sim-aware env (see ``_evaluate_sim_checks``)."""
    from tau2.data_model.simulation import EnvAssertionCheck, RewardInfo

    from simulation_evaluation.tau2_kit.telecom.grade import grade

    live_env.sync_tools()  # mirror once more: the agent's last writes reach the agent DB + phone
    err = live_env.sync_error
    if err and err["kind"] == "pipeline_error":
        raise SimPipelineError(err["error"])
    g = grade(live_env, task, _tool_calls(sim.messages))
    checks = [
        EnvAssertionCheck(env_assertion=a, met=c["ok"], reward=1.0 if c["ok"] else 0.0)
        for a, c in zip(task.evaluation_criteria.env_assertions or [], g["env_assertions"])
    ]
    info: dict = {
        "sim_eval": (
            "telecom: ENV_ASSERTION run on the live sim-aware env at the end of the run (agent DB "
            "mirrored from the sim, real phone that received every customer tool call); ACTION on "
            "the merged transcript."
        ),
        "n_syncs": live_env.n_syncs,
    }
    reward = g["reward"]
    if err:  # sim_state_invalid: a sim failure -- scored, unsolved
        reward = 0.0
        info["sim_state_invalid"] = err["error"]
    # Same rule as tau2's evaluate_simulation (the real side): a run that did not end with
    # AGENT_STOP / USER_STOP (max_steps, timeout, errors) scores 0. The env assertions stay in the
    # result for diagnosis.
    term = getattr(sim, "termination_reason", None)
    if term is not None and str(getattr(term, "value", term)) not in ("agent_stop", "user_stop"):
        reward = 0.0
        info["premature_termination"] = (
            f"Simulation terminated prematurely. Termination reason: {getattr(term, 'value', term)}")
    breakdown = {}
    basis = set(task.evaluation_criteria.reward_basis)
    for rtype in basis:
        if rtype.value == "ENV_ASSERTION":
            breakdown[rtype] = float(all(c.met for c in checks))
        elif rtype.value == "ACTION":
            breakdown[rtype] = action_ri.reward
    return RewardInfo(
        reward=reward,
        db_check=None,
        env_assertions=checks,
        action_checks=action_ri.action_checks,
        communicate_checks=comm_ri.communicate_checks,
        nl_assertions=sim.reward_info.nl_assertions if sim.reward_info else None,
        reward_basis=task.evaluation_criteria.reward_basis,
        reward_breakdown=breakdown or None,
        info=info,
    )


def _evaluate_sim_checks(sim, task, domain: str, live_env=None):
    """Recompute the env-independent tau-bench checks on a sim run's *surfaced*
    trajectory and return a fresh ``RewardInfo``.

    Why this exists: ``run_single_task`` scores the run while it executes, but in
    sim the agent runs its tool loop out-of-band against the harness and hands
    tau2 only a content-only message — so tau2's evaluator sees zero tool calls
    and the ACTION checks come back falsely 0. We surface the real inner-loop
    tool calls into ``sim.messages`` afterwards (see ``run_sim``), then re-run the
    checks here against that correct trajectory — the same thing ``run_real`` does
    at its ``evaluate_simulation`` call.

    What we recompute: ACTION + COMMUNICATE + NL assertions. These read only the
    conversation and the agent's tool calls, all of which the surfaced trajectory
    contains.

    What we DON'T: DB / ENV. Those replay the trajectory into a real tau2 env and
    compare DB hashes, but in sim the tool results were fabricated by the harness,
    so there is no real environment state to compare. We set ``db_check=None`` (so
    tau2's viewer shows no DB row instead of a vacuous ✅ 1.0) and note the reason
    in ``info`` (the viewer renders it under "Additional Info").

    Headline ``reward`` is the product over the components in the task's
    ``reward_basis`` that we can actually compute in sim (DB/ENV excluded), so a
    DB-basis task gets no fabricated pass. It is NOT comparable to a real run.

    **Telecom** (``live_env`` = the sim-aware env the orchestrator ran, see
    ``telecom/sim_env.py``): the run's agent DB mirrors the sim and its phone received every
    customer tool call, so tau2's env assertions are valid on it. It is synced once more, then
    graded with ``telecom.grade.grade`` (env assertions x ACTION on the merged transcript) and
    returned with ``env_assertions`` filled. A ``sim_state_invalid`` sync scores it 0 (recorded in
    ``info``); a ``pipeline_error`` raises ``SimPipelineError`` for the caller to record unscored.
    """
    from tau2.data_model.simulation import RewardInfo
    from tau2.data_model.tasks import RewardType
    from tau2.environment.toolkit import get_tool_types
    from tau2.evaluator.evaluator_action import ActionEvaluator
    from tau2.evaluator.evaluator_communicate import CommunicateEvaluator
    from tau2.registry import registry

    if task.evaluation_criteria is None:
        return sim.reward_info

    traj = sim.messages

    # Read/write tool-type labels come from the env's tool *schemas* — this reads
    # definitions only, it does NOT replay actions, so it is sim-safe.
    tool_types = None
    try:
        env = registry.get_env_constructor(domain)(solo_mode=False)
        if env.tools is not None:
            tool_types = get_tool_types(env.tools)
        if env.user_tools is not None:
            tool_types = {**(tool_types or {}), **get_tool_types(env.user_tools)}
    except Exception:  # noqa: BLE001 — labels are cosmetic; fall back to none
        pass

    # ACTION needs the tool calls (the part run_single_task got wrong) and
    # COMMUNICATE is deterministic — recompute both on the surfaced trajectory.
    action_ri = ActionEvaluator.calculate_reward(
        task=task, full_trajectory=traj, tool_types=tool_types
    )
    comm_ri = CommunicateEvaluator.calculate_reward(task=task, full_trajectory=traj)
    if live_env is not None:
        return _telecom_live_reward(sim, task, live_env, action_ri, comm_ri)

    # NL assertions are judged on message *content* only (tool calls are ignored),
    # so run_single_task already scored them correctly — reuse those rather than
    # pay for a second LLM judge call. Reward = 1.0 iff every assertion was met
    # (matching NLAssertionsEvaluator).
    prev = sim.reward_info
    nl_assertions = prev.nl_assertions if prev else None
    nl_reward = 1.0 if not nl_assertions else float(all(a.met for a in nl_assertions))

    basis = set(task.evaluation_criteria.reward_basis)
    reward = 1.0
    breakdown: dict = {}
    computed_any = False
    for rtype, rval, rbd in (
        (RewardType.ACTION, action_ri.reward, action_ri.reward_breakdown),
        (RewardType.COMMUNICATE, comm_ri.reward, comm_ri.reward_breakdown),
        (RewardType.NL_ASSERTION, nl_reward, {RewardType.NL_ASSERTION: nl_reward}),
    ):
        if rtype in basis:
            if rbd:
                breakdown.update(rbd)
            reward *= rval
            computed_any = True

    excluded = sorted(b.value for b in basis & {RewardType.DB, RewardType.ENV_ASSERTION})
    info: dict = {
        "sim_eval": (
            "ACTION/COMMUNICATE/NL recomputed on the surfaced trajectory; "
            "DB/ENV NOT evaluated in simulation (the harness fabricates tool "
            "results, so there is no real environment state to compare)."
        ),
    }
    if excluded:
        info["db_check"] = (
            f"not evaluated in simulation: {', '.join(excluded)} would require replaying "
            "the trajectory into a real tau2 environment, which sim cannot provide. "
            "Headline reward excludes them; not comparable to a real run."
        )
    if not computed_any:
        # Entire reward_basis is DB/ENV — nothing valid to score in sim.
        reward = 0.0
        info["headline"] = (
            "reward_basis has no sim-computable component (DB/ENV only); "
            "headline reward is not meaningful — see the per-check rows."
        )

    return RewardInfo(
        reward=reward,
        db_check=None,
        env_assertions=None,
        action_checks=action_ri.action_checks,
        communicate_checks=comm_ri.communicate_checks,
        nl_assertions=nl_assertions,
        reward_basis=task.evaluation_criteria.reward_basis,
        reward_breakdown=breakdown or None,
        info=info,
    )


def _unrun_simulation(task, error: str):
    """A ``SimulationRun`` for a task that was never run (its sim seed did not land): unscored,
    with the reason recorded as ``grading_error`` so it shows wherever a grading failure does."""
    from tau2.data_model.simulation import SimulationRun, TerminationReason
    from tau2.utils.utils import get_now

    now = get_now()
    return SimulationRun(
        id=f"unrun-{task.id}", task_id=task.id, start_time=now, end_time=now, duration=0.0,
        termination_reason=TerminationReason.INFRASTRUCTURE_ERROR, messages=[],
        reward_info=None, info={"grading_error": error},
    )


def run_sim(
    domain: str = "airline",
    *,
    name: Optional[str] = None,
    model: str = DEFAULT_MODEL,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    num_tasks: Optional[int] = 1,
    task_ids: Optional[list[str]] = None,
    task_split: Optional[str] = None,
    num_trials: int = 1,
    temperature: float = 0.0,
    seed: int = 300,
    max_steps: int = 100,
    save_dir: Optional[Path] = None,
    show: Optional[bool] = None,
    log_level: str = "WARNING",
    skill: Optional[str] = None,
):
    """Run tau-bench through our MCP layer against the simulation harness.

    Airline/retail: UNSCORED by design: the harness LLM-*fabricates* tool results, so tau-bench's
    reward is not valid (``meta.json`` marks ``scored=false``). Telecom is scored (see below;
    ``meta.json`` ``scored=true``). Use ``run_real`` to
    score. Requires the harness running with the simulation activated, and
    ``SIM_MCP_URL`` set (e.g. ``http://localhost:8086/mcp/sse``); see SIMULATION.md.

    Mirrors ``run_real``'s **sequential per-(task, trial)** loop (NOT tau2's batch
    runner) so multi-trial trajectory attribution is unambiguous: we read+clear the
    task_id-keyed registry every iteration and key the surfaced trajectory by
    ``(task_id, trial)``. The agent's inner MCP loop is surfaced into
    ``results.json`` (``sim.messages``) so the saved transcript faithfully shows the
    tool turns — same as ``run_real`` — instead of the agent appearing to state
    tool-derived facts with no visible call. Airline/retail: unlike ``run_real`` we do NOT
    re-evaluate DB/ENV: the harness fabricates tool results, so reward stays **UNSCORED**
    (``meta.json`` ``scored=false`` + the ``sim/`` folder mark validity, not the
    presence/absence of tool calls in the transcript).

    Between trials we ``POST /api/v1/simulation/reset`` (best-effort) so each trial
    starts from the seeded ``db.json`` instead of inheriting the previous trial's
    writes. Trials vary only when the LLM ``temperature > 0``.

    Per task we also capture ``calls.json`` + ``state.json`` (the harness's world, read before
    the next reset wipes it) for comparison against a ``run_real`` capture — see
    ``eval/agreement_capture.py``. The sim's state is already in skill shape, so no transform
    is needed on this side.

    **Telecom** is SCORED: the customer's real phone is coupled to the sim. Per task the real env
    is built with the task's init actions, its agent DB is PUT to the harness as the seed (checked;
    this replaces the reset), and tau2's orchestrator runs the sim-aware env (domain
    ``telecom_sim``, ``telecom/sim_env.py``) whose sync mirrors the sim into the agent DB before
    the stock phone sync. At the end that live env is graded with tau2's env assertions (x ACTION)
    — see ``_evaluate_sim_checks``. ``skill`` picks the real<->sim mapping and the harness name
    the seed PUT is guarded by (default ``tau2-telecom``). A failed seed or a transport failure
    leaves the task unscored (``grading_error``); an unusable sim state scores it 0.
    """
    import os
    import sys

    sim_url = os.environ.get("SIM_MCP_URL")
    if not sim_url:
        raise ValueError(
            "SIM_MCP_URL is not set — run-sim needs the harness MCP endpoint "
            "(e.g. http://localhost:8086/mcp/sse). See simulation/SIMULATION.md."
        )

    load_keys()
    set_judge_model(judge_model)
    os.environ["SIM_MCP_BACKEND"] = "sim"

    from loguru import logger

    from simulation_evaluation.tau2_kit.benchmark.transcript import (
        normalize_tool_result_json,
        task_conversation,
    )
    from simulation_evaluation.tau2_kit.mcp.mcp_agent import (
        clear_discovery,
        clear_trajectory,
        get_discovery,
        get_trajectory,
        register,
    )
    from tau2.data_model.simulation import Results
    from tau2.runner import run_single_task
    from tau2.runner.helpers import get_info

    logger.remove()
    logger.add(sys.stderr, level=log_level)

    register()
    config = make_config(
        domain,
        agent="mcp_client_agent",
        model=model,
        num_tasks=num_tasks,
        task_ids=task_ids,
        task_split=task_split,
        num_trials=num_trials,
        temperature=temperature,
        seed=seed,
        max_steps=max_steps,
        log_level=log_level,
    )
    tasks = _load_tasks(config)
    if not tasks:
        raise ValueError(f"No tasks found for domain {domain!r}")

    run_name = name or default_run_name(
        domain, config.llm_agent, task_ids=[t.id for t in tasks],
        num_trials=num_trials, mode="sim",
    )
    out_dir = _run_dir(save_dir, domain, "sim", run_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_path = out_dir / "results.json"

    telecom = config.domain == "telecom"
    run_config = config
    if telecom:
        from simulation_evaluation.tau2_kit.eval.fidelity import _telecom_expected_sim
        from simulation_evaluation.tau2_kit.telecom import sim_env
        from simulation_evaluation.tau2_kit.telecom.replay import SeedFailed
        from simulation_evaluation.tau2_kit.telecom.replay import seed as seed_task

        skill = skill or TELECOM_DEFAULT_SKILL
        expected_sim = _telecom_expected_sim(skill)
        mapping = _telecom_mapping(skill)
        # The orchestrator builds the sim-aware env; everything else (task loading, results
        # info, the evaluator's tool labels) keeps the plain `telecom` config.
        run_config = config.model_copy(update={"domain": sim_env.DOMAIN})
        # Fail fast, before any spend or write: the URL must serve this skill's harness.
        _telecom_sim_backend(sim_url, None, run_name, expected_sim).verify_target()

    print(
        f"run-sim: {len(tasks)} task(s) × {num_trials} trial(s) "
        f"[ids={', '.join(str(t.id) for t in tasks)}, domain={domain}, backend=sim → {sim_url}, "
        f"model={config.llm_agent}, temp={temperature}, seed={seed}, max_steps={max_steps}]"
    )
    if telecom:
        print(f"  (telecom: phone coupled to the sim [skill={skill}]; per-task seed PUT; graded with "
              "env assertions on the live sim-aware env × ACTION.)")
    else:
        print("  (ACTION/COMMUNICATE/NL scored on the surfaced trajectory; DB/ENV not "
              "evaluated in sim — headline reward is not comparable to a real run.)")
    print(f"Saving to: {save_path}")

    # Per-task capture (calls + final world) so a run is comparable against a real run —
    # see eval/agreement_capture.py. State is PERISHABLE: the harness is reset at the top of
    # the next iteration, so a task's final world exists only between its end and that reset.
    # Missing the window loses it irrecoverably; recovering it costs a full re-run.
    from simulation_evaluation.tau2_kit.eval import agreement_capture as cap

    # Reset BEFORE the first task, not just between tasks. The harness holds one long-lived
    # world per simulation, so without this the first task of every run inherits whatever the
    # PREVIOUS run's agent wrote — caught by the paired smoke on 2026-09-01, where S0 came
    # back carrying an order left in "exchange requested" by an earlier run. The old
    # `if not first` guard reset between trials only, which is why a single-task run looked
    # clean while silently starting from a dirty world.
    _reset_harness(sim_url)
    if telecom:
        # Every telecom task is seeded with its own world (per-task PUT below), so the reset world
        # is no task's S0: each task's is saved beside its state instead (tasks/<id>-trial<N>/S0.json).
        print("  S0: per task (telecom: each task's own seed, tasks/<id>-trial<N>/S0.json)")
    else:
        s0 = cap.fetch_sim_state(sim_url)
        print(f"  S0: {cap.save_s0(out_dir, s0)}")

    sims = []
    trajectories: dict = {}   # (task_id, trial) -> recorded agent messages (inner MCP loop)
    discovery: dict = {}      # task_id -> MCP discovery info (for pipeline.json)
    # Identify THIS eval run to the harness, so its traces carry the same id as the output
    # folder and two runs of the same tasks never merge in its trace UI. `run_name` is
    # already unique and chronologically sortable (see default_run_name) — no second scheme.
    #
    # Env vars are safe ONLY because this loop is sequential (the same assumption the
    # task_id-keyed registries below already make). If run_sim is ever made concurrent,
    # SIM_TRIAL becomes a race and the trial must be threaded through build_agent instead.
    # run_batch is concurrent but is the baseline path — no MCP, no harness — so it needs
    # neither var.
    os.environ["SIM_RUN_ID"] = run_name
    from simulation_evaluation.tau2_kit.eval import cost_meter as cm

    costs: dict = {}          # (task_id, trial) -> what that task cost (tokens, time, money)
    for task in tasks:
        for trial in range(num_trials):
            # Every task starts from the seed. (S0 above was captured right after the same
            # reset, so it is the world this task actually begins in.)
            # Telecom: the task's own S0 is PUT instead (which also resets the harness thread),
            # and the sim-aware env for this task is activated.
            seed_error = live_ctor = None
            if telecom:
                try:
                    backend = _telecom_sim_backend(sim_url, task.id, run_name, expected_sim)
                    _, task_s0, sim0 = seed_task(task, backend, mapping)
                    # This task's S0 as the sim holds it right after the seed PUT (sim shape, read
                    # like state.json below), before any call.
                    print(f"  task {task.id} trial {trial}: S0 {cap.save_task_s0(out_dir, task.id, trial, sim0)}")
                    live_ctor = sim_env.make_constructor(backend, mapping, task_s0)
                    sim_env.activate(live_ctor)
                except SeedFailed as exc:
                    seed_error = str(exc)
                except Exception as exc:  # noqa: BLE001 — transport: unscored, the run goes on
                    seed_error = f"{type(exc).__name__}: {exc}"
            else:
                _reset_harness(sim_url)
            # Trial number for the harness's trace grouping (see the run-real loop).
            os.environ["SIM_TRIAL"] = str(trial)
            # A sim-side task has TWO bills: our agent's (recovered from the trajectory below)
            # and the simulator's (the harness's own LLM, readable only as a counter delta).
            # Zeroing first means the closing read alone is this task's bill even if the opening
            # read fails. Note `_reset_harness` above resets the WORLD, not the counters — the
            # harness deliberately keeps spend across a session reset.
            cm.reset_harness_usage(sim_url)
            usage_before = cm.harness_usage(sim_url)
            cost: dict = {}
            task_watch = cm.Stopwatch.started()
            if seed_error:
                # No conversation on a world that is not the task's S0: unscored, no spend.
                print(f"  ⚠️  task {task.id} trial {trial}: seed failed ({seed_error[:160]}) — not run")
                sim = _unrun_simulation(task, f"pipeline_error: seed failed: {seed_error}")
            else:
                sim = run_single_task(
                    run_config, task, seed=seed + trial,
                    evaluation_type=_in_run_evaluation(config.domain),
                )
            # Read the simulator's counter BEFORE the state snapshot below, so harness traffic
            # from capture (a /state read costs no tokens, but a future capture might) can never
            # land inside this task's token bill.
            cost.update(cm.priced_usage(cm.usage_delta(usage_before, cm.harness_usage(sim_url))))
            # Snapshot BEFORE anything else touches the harness: the next iteration's
            # _reset_harness would wipe the world this task produced.
            state_verdict = cap.save_state(
                out_dir, task.id, trial, cap.fetch_sim_state(sim_url))
            sim.trial = trial
            traj = get_trajectory(task.id)
            if traj:
                # Surface the agent's inner MCP loop into the saved transcript so the
                # conversation faithfully shows the tool turns (call → result → relay)
                # — same as run_real — instead of the agent appearing to state
                # tool-derived facts with no visible call.
                normalize_tool_result_json(traj)  # consistent indent=2 in tau2 view
                # Merged with tau2's orchestrator view so the customer's own tool calls (telecom
                # phone actions) stay in the transcript and ACTION sees them; a merge failure is
                # recorded as `grading_error` (reward=None) and the checks below are skipped.
                surfaced = _surface_sim(sim, traj)
                # Re-score the env-independent checks (ACTION/COMMUNICATE/NL) on the
                # surfaced trajectory: run_single_task scored a content-only message
                # (no visible tool calls) so its ACTION checks are falsely 0. DB/ENV
                # stay unevaluated in sim — see _evaluate_sim_checks. The headline
                # reward is still not real-run-comparable, so meta.json scored=false.
                # Telecom is the exception: graded with env assertions on the live sim-aware
                # env (scored=true), comparable to the real run's tau2 grade.
                # Guarded for the same reason as run_real's evaluate_simulation call: the ACTION
                # checks read the task's gold actions, and a gold trajectory that raises would
                # otherwise abort a multi-hour run mid-way. The reward is not comparable to a real
                # run anyway (DB/ENV excluded), and `agreement` never reads it — so losing it for one
                # task costs nothing, while losing the run costs hours.
                try:
                    if surfaced and telecom:
                        live_env = _coupled_live_env(live_ctor)
                        sim.reward_info = _evaluate_sim_checks(sim, task, config.domain, live_env=live_env)
                        invalid = (sim.reward_info.info or {}).get("sim_state_invalid")
                        if invalid:
                            sim.info = {**(sim.info or {}), "sim_state_invalid": invalid}
                    elif surfaced:
                        sim.reward_info = _evaluate_sim_checks(sim, task, config.domain)
                except SimPipelineError as exc:
                    _record_grading_error(sim, f"pipeline_error: {exc}")
                except Exception as exc:  # noqa: BLE001 — never abort a paid run over scoring
                    if telecom:  # a stale in-run reward would be wrong: unscored, with the reason
                        _record_grading_error(sim, f"scoring failed: {type(exc).__name__}: {exc}")
                    else:
                        print(f"  ⚠️  task {task.id} trial {trial}: sim check scoring failed "
                              f"({type(exc).__name__}: {str(exc)[:120]}) — capture is unaffected")
                trajectories[(task.id, trial)] = traj   # also feeds the readable companions
            else:
                print(f"  ⚠️  task {task.id} trial {trial}: no trajectory recorded")
                if telecom and not seed_error:
                    _record_grading_error(sim, "no agent trajectory recorded")
            discovery[task.id] = get_discovery(task.id)
            clear_trajectory(task.id)
            clear_discovery(task.id)
            n_tc = sum(1 for m in (traj or []) if getattr(m, "tool_calls", None))
            ri = sim.reward_info
            ac = ri.action_checks if ri else None
            ac_str = (
                f", action {sum(1 for a in ac if a.action_match)}/{len(ac)}" if ac else ""
            )
            n_calls = cap.save_calls(out_dir, task.id, trial, traj)
            # The agent's own spend, from the SURFACED trajectory rather than from
            # `sim.agent_cost`: tau2 computed that before we replaced sim.messages above, so it
            # omits every turn of the inner MCP loop — on a tool-heavy task, most of the bill.
            cost.update(cm.trajectory_usage(traj))
            # The judge scored THIS task inside this iteration (the loop is sequential), so the
            # drain attributes its tokens exactly. Kept under `judge_*`: it is scoring spend, not
            # simulation spend, and pooling the two would make the number incomparable to fidelity.
            cost.update(cm.drain_judge_usage())
            task_watch.stop()
            cost["task_s"] = task_watch.seconds
            # tau2's own view of the same task, kept beside ours: the gap between them is the
            # capture + scoring overhead this loop adds on top of the conversation.
            cost["tau2_duration_s"] = getattr(sim, "duration", None)
            costs[(task.id, trial)] = cost
            cap.save_cost(out_dir, task.id, trial, cost)
            # Per task, not only at the end: a killed run must keep its transcripts too.
            conv_verdict = cap.save_conversation(out_dir, task.id, trial,
                                                 task_conversation(sim, task))
            label = f"task {task.id}" + (f" trial {trial + 1}/{num_trials}" if num_trials > 1 else "")
            grading_error = (sim.info or {}).get("grading_error")
            if telecom:
                ea = ri.env_assertions if ri else None
                ea_str = f", env assertions {sum(1 for c in ea if c.met)}/{len(ea)}" if ea else ""
                invalid = (sim.info or {}).get("sim_state_invalid")
                print(f"  {label}: reward={ri.reward if ri else None} tool-call turns={n_tc}{ac_str}{ea_str}"
                      + (f" — sim_state_invalid: {invalid[:160]}" if invalid else "")
                      + (f" — grading_error: {grading_error[:160]}" if grading_error else ""))
            else:
                print(f"  {label}: tool-call turns={n_tc}{ac_str} (DB/ENV not scored in sim)"
                      + (f" — grading_error: {grading_error[:160]}" if grading_error else ""))
            print(f"    captured: {n_calls} call(s), state {state_verdict}")
            if conv_verdict != "saved":
                print(f"    conversation {conv_verdict}")
            money = cm.format_cost(cost)
            if money:
                print(f"    cost: {money}")
            sims.append(sim)

    results = Results(info=get_info(config), tasks=tasks, simulations=sims)
    results.save(save_path, format="json")
    from simulation_evaluation.tau2_kit.benchmark import transcript
    transcript.write_run_artifacts(out_dir, results, mode="sim", run_name=run_name,
                                   discovery=discovery, trajectories=trajectories, costs=costs)
    totals = cm.summarize_cost(list(costs.values()))
    if (totals.get("task_s") or {}).get("total") is not None:
        print(f"\nCost: {totals['task_s']['total'] / 60:.1f} min wall"
              + (f" · sim {totals['sim_total_tokens']['total']:,} tok"
                 if (totals.get("sim_total_tokens") or {}).get("total") is not None else "")
              + (f" · agent {totals['agent_total_tokens']['total']:,} tok"
                 if (totals.get("agent_total_tokens") or {}).get("total") else "")
              + (f" · ${(totals['sim_cost_usd']['total'] or 0) + (totals['agent_cost_usd']['total'] or 0):.4f}"
                 if (totals.get("sim_cost_usd") or {}).get("total") is not None
                 or (totals.get("agent_cost_usd") or {}).get("total") is not None else ""))
    # Per-seed spread over the ACTION/COMMUNICATE/NL re-score. The headline sim reward is not
    # comparable to a real run (DB/ENV unevaluated), so read this as trial-to-trial agreement of
    # the harness's fabrications, not as a benchmark score.
    # (Telecom: the full grade — env assertions on the live sim-aware env × ACTION.)
    seed_line = per_seed_line(sims, base_seed=seed)
    if seed_line:
        note = "[env assertions × ACTION]" if telecom else "[env-independent checks only]"
        print(f"\n{seed_line.strip()}  {note}")
    print(f"\nSaved:    {save_path}")
    print(f"Readable: {out_dir}/  → conversation.md · trajectory.json · meta.json · pipeline.json")
    print(f"View:     tau2 view {save_path}")

    # Terminal view (sim.messages already carries the inner MCP loop from the save step).
    do_show = show if show is not None else (len(sims) <= 3)
    if do_show:
        task_by_id = {t.id: t for t in tasks}
        for sim in sims:
            print()
            transcript.print_simulation(sim, task=task_by_id.get(sim.task_id))
    return sims


def run_agreement(
    domain: str = "retail",
    *,
    skill: str,
    name: Optional[str] = None,
    model: str = DEFAULT_MODEL,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    num_tasks: Optional[int] = 1,
    task_ids: Optional[list[str]] = None,
    task_split: Optional[str] = None,
    num_trials: int = 1,
    temperature: float = 0.0,
    seed: int = 300,
    max_steps: int = 100,
    save_dir: Optional[Path] = None,
    show: Optional[bool] = None,
    log_level: str = "WARNING",
    real_run: Optional[Path] = None,
    resume: Optional[Path] = None,
) -> dict[str, Path]:
    """Run ONE `agreement` cell: the same tasks against the SIM and against the REAL env.

    The pairing IS the experiment, so both sides are launched from one call on one resolved task
    list — they cannot drift apart in tasks, seed, or model, which a gap between two separate
    invocations could. Each side lands in the agreement layout::

        artifacts/taubench/<skill>/evals/agreement/<condition>/<stamp>/   # sim
        artifacts/taubench/<skill>/evals/agreement/real/<stamp>/          # real

    ``condition`` is read off the LIVE harness (never authored), so a mislabelled cell cannot be
    produced. The real side goes under a ``real`` pseudo-condition because ``run_real`` is
    in-process and condition-independent — one real run legitimately pairs against every rung.

    ``real_run`` reuses an existing real run instead of paying for another; its ``config.used.json``
    must match on skill, task ids, seed and model, or it is refused (comparing against a real run
    of a different task set is not a result). Returns ``{"sim": ..., "real": ...}``.

    Per task, both sides write ``tasks/<id>-trial<N>/{calls,state}.json`` — see
    ``eval/agreement_capture.py`` for why state is captured at run time and comparison is not.
    """
    import json
    import os

    from simulation_evaluation.tau2_kit.eval import agreement_capture as cap

    sim_url = os.environ.get("SIM_MCP_URL")
    if not sim_url:
        raise ValueError(
            "SIM_MCP_URL is not set — the agreement sim side needs the harness MCP endpoint "
            "(e.g. http://localhost:8086/mcp/sse). Use `just agree` / scripts/agreement.sh, which "
            "resolves it from the condition."
        )

    # Resolve the task list ONCE, here, so both sides provably run the same tasks. `num_tasks`
    # samples after filtering, so letting each side resolve its own could silently pair different
    # samples — a gap between different task sets is not a result.
    load_keys()
    from simulation_evaluation.tau2_kit.mcp.mcp_agent import register

    register()
    probe = make_config(domain, agent="mcp_client_agent", model=model,
                        num_tasks=num_tasks, task_ids=task_ids, task_split=task_split,
                        num_trials=num_trials, temperature=temperature, seed=seed, max_steps=max_steps,
                        log_level=log_level)
    resolved_ids = [str(t.id) for t in _load_tasks(probe)]
    if not resolved_ids:
        raise ValueError(f"No tasks found for domain {domain!r}")

    condition = cap.live_condition(sim_url)
    cond_name = condition.get("condition") or "unknown"
    if cond_name == "unknown":
        print("  ⚠️  harness did not report its components — filing under 'unknown' rather than "
              "guessing a condition (a mislabeled cell is worse than an unlabeled one)")
    # The harness must be serving the skill this run claims — otherwise the cell is filed under the
    # wrong simulator. A ladder condition legitimately serves a SUFFIXED variant of it
    # (`minimal_skill` serves `<skill>-minskill`), which is the same simulator family and is exactly
    # what the condition means, so a suffix of the labeled skill is accepted while an unrelated skill
    # is refused.
    # Checked against the CLOSED set of ablation suffixes rather than any `<skill>-*` prefix: a
    # loose prefix match also accepts names that are not variants at all — including a generation
    # directory leaking through as `tau2-retail@2026-...` — and would then file the run under the
    # parent as if it were a legitimate rung.
    from simulation_evaluation.tau2_kit.eval.fidelity import SKILL_VARIANT_CONDITIONS

    active = condition.get("active_skill")
    is_variant = any(active == f"{skill}{sfx}" for sfx in SKILL_VARIANT_CONDITIONS) if active else False
    if active and active != skill and not is_variant:
        raise ValueError(
            f"harness is serving skill {active!r} but this run is labeled {skill!r} — refusing "
            f"(the run would be filed under the wrong simulator). Fix: just use {skill}"
        )
    # File the cell under the PARENT skill so every rung of one ladder lands in one tree; the served
    # variant is recorded in config.used.json (`active_skill`) so the row stays self-describing.
    served_skill = active or skill
    # Which skill generation, harness commit and eval commit produced this cell — recorded in
    # config.used.json so a row can be traced to the exact code that made it (a bare skill name
    # resolves to whichever generation is newest).
    provenance = {"sim": cap.live_provenance(sim_url), **cap.eval_provenance()}
    if not provenance["sim"].get("skill_generation"):
        print("  ⚠️  harness did not report its skill generation — provenance will be incomplete")

    # RESUME. The LLM gateway intermittently hangs on a single /chat/completions call and never
    # returns (fidelity.py:836 documents 17-95 minute stalls with nothing in the chain timing out),
    # so a long run has to be killable and restartable. Without this, a 52-task cell that stalls at
    # task 40 loses every task already paid for.
    #
    # `resume` points at an existing cell: tasks that already have BOTH calls.json and state.json are
    # complete (both are written after the task finishes) and are dropped from this run's task list.
    # A task killed mid-flight has neither, or only one, and is correctly re-run rather than
    # half-trusted.
    if resume:
        sim_dir = Path(resume)
        # A cell KILLED mid-run never reached its flatten or its config write, so its captures are
        # still at <cell>/<domain>/runs/sim/<stamp>/. Lift them now: the whole point of resume is that
        # an interrupted run keeps what it paid for, and a killed run is the common case — the gateway
        # hang that motivates resume is resolved by killing the process.
        _flatten_into(sim_dir, domain, "sim", sim_dir.name)
        prev = (json.loads((sim_dir / "config.used.json").read_text())
                if (sim_dir / "config.used.json").exists() else {})
        # Resuming into a cell captured for a different selection would silently mix two samples.
        # Only checked against keys the cell actually recorded: a killed cell has no config at all,
        # and refusing it would defeat resume for exactly the case it exists for.
        for key, want in (("skill", skill), ("task_ids", resolved_ids), ("seed", seed),
                          ("model", model), ("condition", cond_name)):
            if key in prev and prev.get(key) != want:
                raise ValueError(
                    f"--resume {sim_dir.name}: {key} differs (cell has {prev.get(key)!r}, this run "
                    f"wants {want!r}). Resuming would mix two samples."
                )
        conflict = cap.provenance_conflict(prev.get("provenance") or {}, provenance)
        if conflict:
            raise ValueError(f"--resume {sim_dir.name}: {conflict}. Resuming would pool tasks from "
                             "two simulators into one sample — start a new cell instead.")
        stamp = prev.get("stamp") or sim_dir.name
        done = {d.name.rsplit("-trial", 1)[0]
                for d in (sim_dir / "tasks").glob("*")
                if (d / "calls.json").exists() and (d / "state.json").exists()}
        todo = [t for t in resolved_ids if t not in done]
        if not todo:
            print(f"  resume: all {len(resolved_ids)} task(s) already captured — nothing to run")
        else:
            print(f"  resume: {len(done)} done, {len(todo)} to go")
    else:
        stamp = datetime.now().strftime("%Y-%m-%d-%H%M%S")
        root = Path(save_dir) if save_dir else None
        sim_dir = cap.run_dir(skill, cond_name, root=root, stamp=stamp, model=model)
        todo = list(resolved_ids)

    shared = dict(model=model, judge_model=judge_model, task_ids=resolved_ids, num_tasks=None, task_split=task_split,
                  num_trials=num_trials, temperature=temperature, seed=seed, max_steps=max_steps,
                  log_level=log_level, show=False)

    print(f"=== agreement: {skill} / {cond_name} — {len(resolved_ids)} task(s) "
          f"× {num_trials} trial(s) ===")
    print(f"  sim  → {sim_dir}")

    # Provenance is written BEFORE the run, not after. A cell killed mid-run (the expected way to
    # end a gateway hang) would otherwise have no config at all, so nothing could tell whether its
    # captures belong to this entry — and a later resume could inherit tasks measured at a different
    # temperature or trial count. Rewritten verbatim after the run; the values do not change.
    sim_cfg = {
        "side": "sim", "skill": skill, "active_skill": served_skill,
        "domain": domain, "task_split": task_split, "condition": cond_name,
        "ablation": condition, "task_ids": resolved_ids, "num_trials": num_trials,
        "model": model, "temperature": temperature, "seed": seed, "max_steps": max_steps,
        "seed_check": os.environ.get("AGREEMENT_SEED_CHECK", "not checked"),
        "stamp": stamp, "provenance": provenance,
    }
    cap.write_config_used(sim_dir, sim_cfg)

    # --- sim side ---------------------------------------------------------------------------
    # Both runners always build <save_dir>/<domain>/runs/<mode>/<name>/ (see _run_dir), so we hand
    # them the cell dir as their root and lift the files afterwards.
    # Telecom: run_sim seeds and mirrors through the SERVED skill's mapping and checks the harness
    # identity against it (as run_fidelity does with the skill it resolved from the harness) -- on
    # an ablation rung the parent skill would be refused (409) or mapped with the wrong overlay.
    # Airline/retail run_sim takes no skill.
    sim_skill = {"skill": served_skill} if domain == "telecom" else {}
    if todo:
        run_sim(domain, name=stamp, save_dir=sim_dir, **{**shared, "task_ids": todo}, **sim_skill)
        _flatten_into(sim_dir, domain, "sim", stamp)
    cap.write_config_used(sim_dir, sim_cfg)

    # --- real side --------------------------------------------------------------------------
    if real_run:
        real_dir = Path(real_run)
        used = json.loads((real_dir / "config.used.json").read_text())
        mismatch = {k: (used.get(k), v) for k, v in
                    (("skill", skill), ("task_ids", resolved_ids), ("seed", seed), ("model", model))
                    if used.get(k) != v}
        if mismatch:
            raise ValueError(
                f"--real-run {real_dir} does not match this cell: "
                + "; ".join(f"{k}: run has {a!r}, cell needs {b!r}" for k, (a, b) in mismatch.items())
                + (". A real run is shared across CONDITIONS (run_real never touches the harness) "
                   "but NOT across models or task sets — a different agent makes different calls, so "
                   "there is nothing to compare against.")
            )
        print(f"  real → reusing {real_dir}")
    else:
        # The real side gets the model axis too: it is condition-independent but NOT
        # model-independent — a different agent makes different calls, so a real run cannot be
        # shared across models the way it is shared across ladder rungs.
        real_dir = cap.run_dir(skill, cap.REAL_SIDE, root=(Path(save_dir) if save_dir else None),
                               stamp=stamp, model=model)
        # Same resume logic as the sim side: the real half is ~1/3 of the cost but still ~1 h at 52
        # tasks, and it hits the same gateway.
        real_done = {d.name.rsplit("-trial", 1)[0]
                     for d in (real_dir / "tasks").glob("*")
                     if (d / "calls.json").exists() and (d / "state.json").exists()}
        real_todo = [t for t in resolved_ids if t not in real_done]
        if real_done:
            print(f"  real → {real_dir}  (resume: {len(real_done)} done, {len(real_todo)} to go)")
        else:
            print(f"  real → {real_dir}")
        if real_todo:
            run_real(domain, name=stamp, save_dir=real_dir, skill=skill,
                     **{**shared, "task_ids": real_todo})
            _flatten_into(real_dir, domain, "real", stamp)
        cap.write_config_used(real_dir, {
            "side": "real", "skill": skill, "domain": domain, "task_split": task_split,
            "condition": cap.REAL_SIDE,
            "task_ids": resolved_ids, "num_trials": num_trials, "model": model,
            "temperature": temperature, "seed": seed, "max_steps": max_steps, "stamp": stamp,
            "provenance": cap.eval_provenance(),
        })

    # Report what actually landed, not what was asked for — a cell short of its task list is the
    # signature of a killed run, and it must be visible here rather than discovered at compare time.
    n_sim = len(list((sim_dir / "tasks").glob("*"))) if (sim_dir / "tasks").is_dir() else 0
    n_real = len(list((real_dir / "tasks").glob("*"))) if (real_dir / "tasks").is_dir() else 0
    print(f"\n=== agreement cell complete ===\n  sim:  {sim_dir}  ({n_sim}/{len(resolved_ids)} tasks)"
          f"\n  real: {real_dir}  ({n_real}/{len(resolved_ids)} tasks)")
    if n_sim < len(resolved_ids) or n_real < len(resolved_ids):
        print(f"  ⚠️  INCOMPLETE — resume with:  just agree {skill} <entry> {cond_name} "
              f"--resume {sim_dir}")
    print(f"  compare: just agree-cmp {skill} {cond_name}")
    return {"sim": sim_dir, "real": real_dir}


def _flatten_into(target: Path, domain: str, mode: str, name: str) -> None:
    """Lift ``<target>/<domain>/runs/<mode>/<name>/*`` up into ``<target>/``.

    ``run_real``/``run_sim`` always build their own ``<domain>/runs/<mode>/<name>/`` path beneath the
    ``save_dir`` they are given (``_run_dir``) — right for standalone runs, wrong for an agreement
    cell where the condition is already a path level. Rather than thread an "exact output dir" flag
    through both runners and every caller, we let them write beneath the cell and lift the files.
    No-op if the nested path is absent, so a future runner that writes flat needs no change here.
    """
    nested = target / domain / "runs" / mode / name
    if not nested.is_dir():
        return
    for item in nested.iterdir():
        dest = target / item.name
        # On RESUME, `tasks/` already exists at the target holding the earlier run's captures, and
        # rename() onto a non-empty directory raises ENOTDIR/ENOTEMPTY. Merge per child instead of
        # replacing: the resumed cell's whole value is the tasks it already paid for. (This cost a
        # 52-task run its flatten on 2026-09-01 — every task had completed.)
        if dest.is_dir() and item.is_dir():
            for child in item.iterdir():
                target_child = dest / child.name
                if target_child.exists():
                    continue  # already captured — the earlier run's copy is authoritative
                child.rename(target_child)
            item.rmdir() if not any(item.iterdir()) else None
            continue
        if dest.exists() and dest.is_file():
            dest.unlink()  # a fresher results.json/meta.json supersedes the resumed run's
        item.rename(dest)
    # Remove the emptied scaffolding, deepest first. Stop at the first non-empty directory rather
    # than forcing: something unexpected in there is worth preserving, not deleting.
    d: Optional[Path] = nested
    while d and d != target:
        try:
            d.rmdir()
        except OSError:
            break
        d = d.parent
