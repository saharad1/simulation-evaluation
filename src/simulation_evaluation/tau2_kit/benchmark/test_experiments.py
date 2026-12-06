"""Checks for the two things that decide whether a run is what it claims to be:
the `defaults:` merge (which config a run actually gets) and the per-seed breakdown
(whether a pooled mean is hiding disagreement between seeds).

    python -m simulation_evaluation.tau2_kit.benchmark.test_experiments
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from types import SimpleNamespace

from simulation_evaluation.tau2_kit.benchmark.experiments import load_registry
from simulation_evaluation.tau2_kit.benchmark.runner import per_seed_line


def _write(text: str, stem: str = "real") -> Path:
    d = Path(tempfile.mkdtemp())
    p = d / f"{stem}.yaml"
    p.write_text(text)
    return p


def test_defaults_merge():
    reg = load_registry(_write("""
defaults:
  mode: real
  model: m-default
  temperature: 0.7
a:
  domain: airline
b:
  domain: retail
  temperature: 0.0
"""))
    assert set(reg) == {"a", "b"}, f"defaults leaked in as an entry: {sorted(reg)}"
    assert reg["a"].model == "m-default"           # inherited
    assert reg["a"].temperature == 0.7
    assert reg["b"].temperature == 0.0             # entry overrides defaults
    assert reg["b"].model == "m-default"


def test_defaults_typo_still_errors():
    """Validation runs on the MERGED dict, so a bad key in defaults cannot slip through."""
    try:
        load_registry(_write("defaults:\n  mode: real\n  modle: typo\na:\n  domain: airline\n"))
    except ValueError as e:
        assert "modle" in str(e) and "[a]" in str(e), f"unhelpful error: {e}"
    else:
        raise AssertionError("a typo in defaults was accepted")


def test_fidelity_defaults_merge():
    """The fidelity files carry skill/writes_only in defaults; entries only pick a task set."""
    reg = load_registry(_write("""
defaults:
  mode: fidelity
  skill: tau2-retail
  writes_only: true
ten:
  num_tasks: 10
all_tasks:
  writes_only: false
  num_tasks: 114
""", stem="fidelity"))
    assert reg["ten"].skill == "tau2-retail"
    assert reg["ten"].writes_only is True
    assert reg["all_tasks"].writes_only is False   # entry wins
    assert reg["all_tasks"].skill == "tau2-retail"


def test_no_defaults_is_unchanged():
    reg = load_registry(_write("a:\n  mode: real\n  domain: airline\n"))
    assert reg["a"].domain == "airline"


def _sims(*by_trial: list[float]):
    return [
        SimpleNamespace(trial=t, reward_info=SimpleNamespace(reward=r))
        for t, rewards in enumerate(by_trial)
        for r in rewards
    ]


def test_per_seed_single_trial_is_silent():
    assert per_seed_line(_sims([1.0, 0.0]), base_seed=300) is None


def test_per_seed_reports_seeds_and_spread():
    line = per_seed_line(_sims([1.0, 1.0], [1.0, 0.0], [0.0, 0.0]), base_seed=300)
    assert line is not None
    # Seeds are base+trial, and each seed shows its own mean + pass count.
    assert "300→1.000 (2/2)" in line
    assert "301→0.500 (1/2)" in line
    assert "302→0.000 (0/2)" in line
    # mean of per-seed means = 0.5; population sd over (1.0, 0.5, 0.0) = 0.408
    assert "mean 0.500 ± 0.408" in line


def test_per_seed_spread_zero_when_seeds_agree():
    """The whole point: identical seeds must be visibly distinguishable from noisy ones."""
    line = per_seed_line(_sims([0.7, 0.7], [0.7, 0.7]), base_seed=300)
    assert "± 0.000" in line


def test_per_seed_skips_unscored_sims():
    sims = _sims([1.0], [0.0]) + [SimpleNamespace(trial=0, reward_info=None)]
    line = per_seed_line(sims, base_seed=42)
    assert "42→1.000 (1/1)" in line and "43→0.000 (0/1)" in line


# ── LLM request timeout: must reach every agent and user-simulator call ─────


def test_llm_timeout_reaches_agent_and_user_args(monkeypatch=None):
    import os

    from simulation_evaluation.tau2_kit.benchmark.runner import make_config

    old = os.environ.pop("TAU2_LLM_TIMEOUT_S", None)
    try:
        os.environ["TAU2_LLM_TIMEOUT_S"] = "90"
        cfg = make_config("retail", model="m", temperature=0.0)
        assert cfg.llm_args_agent["timeout"] == 90.0, cfg.llm_args_agent
        assert cfg.llm_args_user["timeout"] == 90.0, cfg.llm_args_user
        assert cfg.llm_args_agent["temperature"] == 0.0
    finally:
        os.environ.pop("TAU2_LLM_TIMEOUT_S", None)
        if old is not None:
            os.environ["TAU2_LLM_TIMEOUT_S"] = old


def test_llm_timeout_unset_leaves_args_unchanged():
    import os

    from simulation_evaluation.tau2_kit.benchmark.runner import make_config

    old = os.environ.pop("TAU2_LLM_TIMEOUT_S", None)
    try:
        cfg = make_config("retail", model="m", temperature=0.0)
        assert cfg.llm_args_agent == {"temperature": 0.0}, cfg.llm_args_agent
        assert cfg.llm_args_user == {"temperature": 0.0}, cfg.llm_args_user
    finally:
        if old is not None:
            os.environ["TAU2_LLM_TIMEOUT_S"] = old


def test_llm_timeout_rejects_nonsense():
    import os

    from simulation_evaluation.tau2_kit.benchmark.runner import make_config

    old = os.environ.pop("TAU2_LLM_TIMEOUT_S", None)
    try:
        for bad in ("0", "-5", "ninety"):
            os.environ["TAU2_LLM_TIMEOUT_S"] = bad
            try:
                make_config("retail", model="m")
            except ValueError:
                continue
            raise AssertionError(f"TAU2_LLM_TIMEOUT_S={bad!r} was accepted")
    finally:
        os.environ.pop("TAU2_LLM_TIMEOUT_S", None)
        if old is not None:
            os.environ["TAU2_LLM_TIMEOUT_S"] = old


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
    print("\nall checks passed")


def test_sim_passes_skill_only_when_set():
    """A telecom sim entry may name its skill (the real<->sim mapping); airline/retail sim kwargs
    are unchanged (run_sim gets no `skill` key)."""
    from simulation_evaluation.tau2_kit.benchmark.experiments import resolve

    reg = load_registry(_write("""
defaults:
  mode: sim
plain:
  domain: airline
  task_ids: ["3"]
tel:
  skill: tau2-telecom
  task_split: base
  task_ids: ["x"]
""", stem="sim"))
    target, kwargs, _ = resolve("plain", reg["plain"])
    assert target == "run_sim" and "skill" not in kwargs
    target, kwargs, _ = resolve("tel", reg["tel"])
    assert target == "run_sim" and kwargs["skill"] == "tau2-telecom" and kwargs["domain"] == "telecom"
