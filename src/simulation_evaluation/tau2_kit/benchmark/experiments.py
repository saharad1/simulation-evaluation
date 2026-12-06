"""
Experiment registry + launcher — run NAMED experiments from a YAML file.

A registry file is a dict ``{exp_id: {entry}}``. Each entry fully specifies one run,
discriminated by ``mode``:

    real | sim | baseline   → a RunSpec, dispatched to run_real / run_sim / run_batch
                              (benchmark runs of the agent → configs/runs/*.yaml)
    fidelity                → an EvalConfig, dispatched to run_fidelity (same as `eval`)
                              (evaluates the SIMULATION, not the agent → configs/fidelity/*.yaml)

This is deliberately a *selection + dispatch* layer over the existing runner functions
— it adds NO run logic. Run with::

    python -m simulation_evaluation.tau2_kit launch --config configs/runs/real.yaml --ids smoke,full
    python -m simulation_evaluation.tau2_kit launch --config configs/runs/real.yaml --dry-run

The mode is taken from the file *stem* when the stem names one (real.yaml → "real"), and it then
also acts as a guard: an entry in that file declaring a different mode is rejected. Files whose
stem is not a mode — configs/fidelity/<domain>.yaml, where the stem is the domain — carry their
mode in ``defaults:`` instead. Either way a run is reproducible by (file, id).
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Optional, Union

# DEFAULT_MODEL / DEFAULT_JUDGE_MODEL import cleanly without pulling in tau2's heavy
# registry (same reason the CLI imports them at top — see cli.py).
from simulation_evaluation.tau2_kit.benchmark.runner import DEFAULT_JUDGE_MODEL, DEFAULT_MODEL
from simulation_evaluation.tau2_kit.eval.config import EvalConfig, _parse

AGENT_MODES = ("real", "sim", "baseline", "agreement")  # → RunSpec
ALL_MODES = AGENT_MODES + ("fidelity",)  # fidelity → EvalConfig
# Modes that talk to the sim harness and therefore need SIM_MCP_URL up front. `agreement`
# runs BOTH sides, and its sim half needs the harness, so it belongs here.
SIM_MODES = ("sim", "fidelity", "agreement")
# RunSpec fields only meaningful for baseline (run_batch); ignored by run_real/run_sim.
# A non-baseline entry that sets one is almost certainly a mistake → we reject it.
BASELINE_ONLY = ("agent", "max_concurrency", "config")
# Modes for which `port` (which harness to reach) is meaningful. The real backend is
# in-process and baseline runs tools in-env, so a `port` there is a silent no-op → reject.
PORT_MODES = ("sim", "agreement")
SIM_ONLY = ("port",)  # kept as the field list; PORT_MODES is which modes may set it


def _port_to_url(port: int) -> str:
    """Effective SIM_MCP_URL for a per-entry `port` (the harness SSE endpoint)."""
    return f"http://localhost:{port}/mcp/sse"


@contextmanager
def _harness_url(port: Optional[int]):
    """Pin SIM_MCP_URL to this entry's `port` for the duration, then restore it.

    SIM_MCP_URL is the one channel every sim/fidelity reader uses (run_sim's preflight,
    run_fidelity, and the agent factory). Restoring afterward means a later port-less
    entry in the same launch falls back to the ambient default, not this entry's port.
    No-op when `port` is None.
    """
    if port is None:
        yield
        return
    prev = os.environ.get("SIM_MCP_URL")
    os.environ["SIM_MCP_URL"] = _port_to_url(port)
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("SIM_MCP_URL", None)
        else:
            os.environ["SIM_MCP_URL"] = prev


@dataclass
class RunSpec:
    """One real / sim / baseline / agreement run. Fields map 1:1 onto the runner kwargs."""

    mode: str  # "real" | "sim" | "baseline" | "agreement"
    # The SKILL is the axis an agreement run varies; `domain` follows from it via
    # eval-skills/<skill>/meta.json (see resolve()). Authoring both would create a way for them
    # to disagree, and a run pointed at the wrong gold task pool looks like a normal run.
    skill: Optional[str] = None
    domain: str = "retail"
    model: str = DEFAULT_MODEL
    judge_model: str = DEFAULT_JUDGE_MODEL
    task_ids: Optional[list[str]] = None  # takes precedence over num_tasks
    num_tasks: Optional[int] = None
    task_split: Optional[str] = None  # tau2 task split (telecom: base); None → whole task set
    num_trials: int = 1
    temperature: float = 0.0
    max_steps: int = 100
    seed: int = 300
    name: Optional[str] = None  # None → runner auto-timestamps the folder
    notes: str = ""
    # sim-only: pin which harness this entry reaches (→ http://localhost:{port}/mcp/sse).
    # Overrides the ambient SIM_MCP_URL for this entry; None → use SIM_MCP_URL.
    port: Optional[int] = None
    # baseline-only (run_batch); leave at default for real/sim:
    agent: str = "llm_agent"
    max_concurrency: int = 3
    config: Optional[dict] = None


Spec = Union[RunSpec, EvalConfig]


# ── loading + validation ──────────────────────────────────────────────────


def _expected_mode_from_path(path: str | Path) -> Optional[str]:
    """The mode a file is *expected* to hold, from its stem (real.yaml → "real").

    Returns None for an unrecognized stem (then the entry's own ``mode`` rules)."""
    stem = Path(path).stem.lower()
    return stem if stem in ALL_MODES else None


def _build_spec(exp_id: str, entry: dict[str, Any], expected_mode: Optional[str]) -> Spec:
    """Validate one registry entry and build the right config object.

    Raises ValueError (tagged with ``exp_id``) on: non-dict entry, missing/unknown
    ``mode``, file/entry mode mismatch, unknown keys, or baseline-only keys on a
    non-baseline entry.
    """
    if not isinstance(entry, dict):
        raise ValueError(f"[{exp_id}] entry must be a mapping, got {type(entry).__name__}")

    mode = entry.get("mode", expected_mode)
    if mode is None:
        raise ValueError(f"[{exp_id}] missing 'mode' (one of {ALL_MODES})")
    if mode not in ALL_MODES:
        raise ValueError(f"[{exp_id}] unknown mode {mode!r}; allowed: {ALL_MODES}")
    if expected_mode is not None and mode != expected_mode:
        raise ValueError(
            f"[{exp_id}] mode {mode!r} does not match file mode {expected_mode!r} " f"(move it to a {mode}.yaml file, or fix 'mode')"
        )

    if mode == "fidelity":
        # Reuse the exact object `eval --config` uses; drop our discriminator first.
        body = {k: v for k, v in entry.items() if k != "mode"}
        known = {f.name for f in fields(EvalConfig)}
        unknown = set(body) - known
        if unknown:
            raise ValueError(f"[{exp_id}] unknown keys {sorted(unknown)}; allowed: {sorted(known)}")
        return EvalConfig(**body)

    # real / sim / baseline → RunSpec
    known = {f.name for f in fields(RunSpec)}
    unknown = set(entry) - known
    if unknown:
        raise ValueError(f"[{exp_id}] unknown keys {sorted(unknown)}; allowed: {sorted(known)}")
    misplaced = [k for k in BASELINE_ONLY if k in entry and mode != "baseline"]
    if misplaced:
        raise ValueError(
            f"[{exp_id}] {misplaced} only apply to mode 'baseline', but mode is {mode!r} "
            f"(run_real/run_sim ignore them — remove to avoid a silent no-op)"
        )
    sim_misplaced = [k for k in SIM_ONLY if k in entry and mode not in PORT_MODES]
    if sim_misplaced:
        raise ValueError(
            f"[{exp_id}] {sim_misplaced} only apply to modes {PORT_MODES}, but mode is {mode!r} "
            f"(real is in-process and baseline runs tools in-env — remove to avoid a silent no-op)"
        )
    return RunSpec(**entry)


def load_registry(path: str | Path) -> dict[str, Spec]:
    """Load ``{exp_id: entry}`` into validated config objects. Errors loudly per entry.

    A reserved top-level ``defaults:`` key holds values shared by every entry in the file
    (mode, model, skill, ...); each entry is merged over it, so the entry always wins. That
    keeps an entry down to what makes it *different* — the size of its task set — instead of
    repeating the file's whole preamble. Validation runs on the MERGED dict, so a typo in
    ``defaults`` still errors, tagged with each entry that inherited it.
    """
    raw = _parse(Path(path).read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: top level must be a mapping of exp_id → entry")
    defaults = raw.pop("defaults", None) or {}
    if not isinstance(defaults, dict):
        raise ValueError(f"{path}: 'defaults' must be a mapping, got {type(defaults).__name__}")
    expected = _expected_mode_from_path(path)
    return {
        exp_id: _build_spec(exp_id, {**defaults, **entry} if isinstance(entry, dict) else entry, expected)
        for exp_id, entry in raw.items()
    }


def select(registry: dict[str, Spec], ids: Optional[list[str]]) -> dict[str, Spec]:
    """Pick entries by id (preserving the requested order), or all if ``ids`` is None."""
    if not ids:
        return registry
    missing = [i for i in ids if i not in registry]
    if missing:
        raise ValueError(f"unknown id(s) {missing}; available: {sorted(registry)}")
    return {i: registry[i] for i in ids}


# ── resolution (mirrors the CLI's flag precedence) ──────────────────────────


def mode_of(spec: Spec) -> str:
    """The run mode for a loaded spec (RunSpec carries it; EvalConfig is fidelity)."""
    return spec.mode if isinstance(spec, RunSpec) else "fidelity"


def resolve(exp_id: str, spec: Spec) -> tuple[str, dict[str, Any], list[str]]:
    """Return ``(target_fn_name, kwargs, warnings)`` exactly as the runner will see them.

    Replicates the CLI's task_ids/num_tasks precedence (cli.py): task_ids wins; else
    real/sim default num_tasks to 1; baseline passes num_tasks through untouched.
    Pure — makes no calls — so ``--dry-run`` shows the real thing.
    """
    warnings: list[str] = []
    mode = mode_of(spec)

    if mode == "fidelity":
        return "run_fidelity", {"cfg": spec}, warnings  # same path as the `eval` CLI command

    s: RunSpec = spec  # type: ignore[assignment]
    # task_ids takes precedence over num_tasks; real/sim/agreement default to 1 task.
    if s.task_ids:
        num_tasks: Optional[int] = None
    elif s.num_tasks is None and mode in ("real", "sim", "agreement"):
        num_tasks = 1
    else:
        num_tasks = s.num_tasks

    # Skill-first: the domain is DERIVED from the skill, so a config never authors both.
    # Reuses state_transform.domain_of (the reader fidelity uses) rather than a second copy.
    domain = s.domain
    if s.skill:
        from simulation_evaluation.tau2_kit.eval.state_transform import domain_of

        derived = domain_of(s.skill)  # raises with a fix-it message if meta.json is missing
        if s.domain and s.domain != "retail" and s.domain != derived:
            # An explicit domain that contradicts the skill is refused, not silently overridden:
            # one of the two is wrong, and running the wrong gold task pool produces a
            # normal-looking result.
            raise ValueError(
                f"[{exp_id}] domain {s.domain!r} contradicts skill {s.skill!r}, whose "
                f"eval-skills/{s.skill}/meta.json says {derived!r}. Drop `domain` — it is derived."
            )
        domain = derived

    if s.num_trials > 1 and s.temperature == 0.0:
        warnings.append(
            f"[{exp_id}] num_trials={s.num_trials} but temperature=0.0 → pass^k trials " "won't vary (set temperature>0, e.g. 0.7)"
        )
    if s.name is not None:
        warnings.append(
            f"[{exp_id}] 'name' is set ({s.name!r}); re-running RESUMES that folder. " "Omit 'name' for a fresh auto-timestamped run."
        )

    common = dict(
        domain=domain,
        name=s.name,
        model=s.model,
        judge_model=s.judge_model,
        num_tasks=num_tasks,
        task_ids=s.task_ids,
        num_trials=s.num_trials,
        temperature=s.temperature,
        seed=s.seed,
        max_steps=s.max_steps,
    )
    if s.task_split is not None:  # only when set: keeps airline/retail kwargs unchanged
        common["task_split"] = s.task_split
    if mode == "baseline":
        kwargs = dict(
            common,
            mode="baseline",
            agent=s.agent,
            max_concurrency=s.max_concurrency,
            config=s.config,
        )
        return "run_batch", kwargs, warnings
    if mode == "agreement":
        # BOTH sides, same tasks/seed/model — that pairing is the experiment, so it is built
        # here once rather than left to two invocations that could drift apart.
        if not s.skill:
            raise ValueError(
                f"[{exp_id}] mode 'agreement' needs a `skill` (it selects the simulator, and the "
                f"domain + state transform are derived from it)"
            )
        return "run_agreement", dict(common, skill=s.skill), warnings
    # real / sim share run_real/run_sim's signature
    # run_sim takes a skill only when one is set (telecom: picks the real<->sim mapping), so an
    # airline/retail sim entry's kwargs stay as they were.
    kwargs = dict(common, skill=s.skill) if mode == "real" or (mode == "sim" and s.skill) else common
    return ("run_real" if mode == "real" else "run_sim"), kwargs, warnings


# ── dispatch ────────────────────────────────────────────────────────────────


def _fmt_kwargs(kwargs: dict[str, Any]) -> str:
    parts = []
    for k, v in kwargs.items():
        if k == "cfg":
            parts.append(f"cfg={v.to_dict()}")
        else:
            parts.append(f"{k}={v!r}")
    return ", ".join(parts)


def dispatch(exp_id: str, spec: Spec, kwargs: dict[str, Any], *, dry_run: bool) -> None:
    """Call the runner for one resolved spec (lazy imports keep tau2 out of --dry-run)."""
    target, _, _ = resolve(exp_id, spec)  # target name only; kwargs already resolved
    if dry_run:
        print(f"    {target}({_fmt_kwargs(kwargs)})")
        return

    if target == "run_real":
        from simulation_evaluation.tau2_kit.benchmark.runner import run_real

        run_real(**kwargs)
    elif target == "run_sim":
        from simulation_evaluation.tau2_kit.benchmark.runner import run_sim
        from simulation_evaluation.tau2_kit.mcp.mcp_agent import register

        # A per-entry `port` pins this run's harness via SIM_MCP_URL (see _harness_url).
        with _harness_url(getattr(spec, "port", None)):
            register()  # register the MCP-client agent before the sim run (mirrors cli.py)
            run_sim(**kwargs)
    elif target == "run_agreement":
        from simulation_evaluation.tau2_kit.benchmark.runner import run_agreement
        from simulation_evaluation.tau2_kit.mcp.mcp_agent import register

        with _harness_url(getattr(spec, "port", None)):
            register()  # the MCP-client agent serves both sides
            run_agreement(**kwargs)
    elif target == "run_batch":
        from simulation_evaluation.tau2_kit.benchmark.runner import run_batch

        run_batch(kwargs.pop("domain"), **kwargs)
    elif target == "run_fidelity":
        from simulation_evaluation.tau2_kit.eval.fidelity import run_fidelity

        # fidelity reaches the harness over SIM_MCP_URL too; honor a per-entry `port`.
        with _harness_url(getattr(spec, "port", None)):
            run_fidelity(kwargs["cfg"])
    else:  # pragma: no cover - resolve() controls the set
        raise ValueError(f"[{exp_id}] no dispatch target for {target!r}")


# ── orchestration ────────────────────────────────────────────────────────────


def launch(
    config: str | Path,
    *,
    ids: Optional[list[str]] = None,
    dry_run: bool = False,
    keep_going: bool = False,
    overrides: Optional[dict[str, Any]] = None,
) -> int:
    """Load a registry, select entries, and run them sequentially.

    Two-phase: resolve + precondition-check EVERY selected entry before running ANY,
    so a typo'd key or a missing SIM_MCP_URL fails before a paid run starts. Returns a
    process exit code (0 = all ok). ``dry_run`` prints resolved calls and stops.

    ``overrides`` are CLI-supplied kwargs applied after resolution — for values that belong to an
    invocation rather than to a task set (``real_run``, which real cell to reuse). Applied only to
    the targets that accept them, so a stray override cannot silently no-op on the others.
    """
    registry = load_registry(config)
    selected = select(registry, ids)
    if not selected:
        print(f"⚠️  no experiments in {config}")
        return 1

    # Phase 1: resolve all (collect every warning; resolve() itself never raises here).
    resolved: list[tuple[str, Spec, str, dict[str, Any]]] = []
    warnings: list[str] = []
    #: override → the only target that accepts it. An override aimed at anything else is a user
    #: error worth reporting, not a silent no-op.
    OVERRIDE_TARGETS = {"real_run": "run_agreement", "resume": "run_agreement"}
    for exp_id, spec in selected.items():
        target, kwargs, warns = resolve(exp_id, spec)
        for key, value in (overrides or {}).items():
            want = OVERRIDE_TARGETS.get(key)
            if want and target != want:
                raise ValueError(
                    f"--{key.replace('_', '-')} applies only to mode 'agreement', but [{exp_id}] "
                    f"is {mode_of(spec)!r}"
                )
            kwargs[key] = value
        resolved.append((exp_id, spec, target, kwargs))
        warnings.extend(warns)

    # Precondition: sim + fidelity reach the harness over SIM_MCP_URL. A sim entry
    # may carry its own `port` (→ its own URL), which satisfies the precondition on its
    # own; otherwise it falls back to the ambient SIM_MCP_URL.
    ambient = os.environ.get("SIM_MCP_URL")

    def _effective_url(sp: Spec) -> Optional[str]:
        port = getattr(sp, "port", None)
        return _port_to_url(port) if port is not None else ambient

    sim_entries = [(eid, sp) for eid, sp, *_ in resolved if mode_of(sp) in SIM_MODES]
    unsatisfied = [eid for eid, sp in sim_entries if not _effective_url(sp)]
    needs_sim = bool(unsatisfied)

    # Report plan up front.
    print(f"launch: {len(resolved)} experiment(s) from {config}" + (" [DRY RUN]" if dry_run else ""))
    for w in warnings:
        print(f"  ⚠️  {w}")
    for eid, sp in sim_entries:
        print(f"  {mode_of(sp)} {eid} → harness {_effective_url(sp) or '<unset>'}")

    if needs_sim:
        msg = (
            f"no SIM_MCP_URL and no per-entry `port` for {unsatisfied} — they need the sim harness "
            "(set `port:` on the entry, or export SIM_MCP_URL=http://localhost:8086/mcp/sse; start `just harness`)"
        )
        if dry_run:
            print(f"  ⚠️  {msg}")  # dry-run reports but does not abort
        else:
            print(f"❌ {msg}")
            return 1

    # Phase 2: run (or print) each in the requested order.
    failures: list[str] = []
    for i, (exp_id, spec, target, kwargs) in enumerate(resolved, 1):
        print(f"\n[{i}/{len(resolved)}] {mode_of(spec)}  id={exp_id}" + (f"  — {spec.notes}" if getattr(spec, "notes", "") else ""))
        try:
            dispatch(exp_id, spec, kwargs, dry_run=dry_run)
        except Exception as e:  # noqa: BLE001 — surface, then honor keep_going
            failures.append(exp_id)
            print(f"❌ [{exp_id}] failed: {e}")
            if not keep_going:
                print("   aborting (use --keep-going to continue past failures)")
                return 1

    if failures:
        print(f"\nDone with {len(failures)} failure(s): {failures}")
        return 1
    print(f"\n✅ {'validated' if dry_run else 'completed'} {len(resolved)} experiment(s)")
    return 0
