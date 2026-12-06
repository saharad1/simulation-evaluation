"""task_split plumbing: EvalConfig / RunSpec / gold_actions / runner, default None unchanged."""

from simulation_evaluation.tau2_kit.benchmark import experiments
from simulation_evaluation.tau2_kit.benchmark.runner import make_config
from simulation_evaluation.tau2_kit.eval.config import EvalConfig
from simulation_evaluation.tau2_kit.eval.fidelity import _select, gold_actions


def test_split_none_unchanged_for_retail():
    ids = ["0", "3"]
    a = gold_actions("retail", ids)
    b = gold_actions("retail", ids, task_split=None)
    assert a == b and [t[0] for t in a] == ids


def test_telecom_base_split_selected():
    from simulation_evaluation.tau2_kit.telecom.tasks import base_tasks

    got = gold_actions("telecom", None, 3, task_split="base")
    assert [t[0] for t in got] == [t.id for t in base_tasks()[:3]]


def test_evalconfig_and_runspec_carry_task_split():
    assert EvalConfig().task_split is None
    assert EvalConfig(task_split="base").task_split == "base"
    assert experiments.RunSpec(mode="real").task_split is None
    assert make_config("telecom", task_split="base").task_split_name == "base"
    assert make_config("retail").task_split_name is None


def test_select_unaffected_by_split():
    assert _select(EvalConfig(task_split="base", ids=["a"])) == (["a"], None)


def test_resolve_passes_task_split_only_when_set():
    _, kw, _ = experiments.resolve("x", experiments.RunSpec(mode="real", domain="telecom", task_split="base", task_ids=["a"]))
    assert kw["task_split"] == "base"
    _, kw, _ = experiments.resolve("x", experiments.RunSpec(mode="real", domain="retail"))
    assert "task_split" not in kw


def test_run_functions_accept_task_split():
    import inspect

    from simulation_evaluation.tau2_kit.benchmark import runner

    for fn in (runner.run_batch, runner.run_real, runner.run_sim, runner.run_agreement):
        assert "task_split" in inspect.signature(fn).parameters, fn.__name__


def test_telecom_configs_pin_smoke_p2():
    from pathlib import Path

    from simulation_evaluation.tau2_kit.telecom.tasks import SMOKE_P2

    root = Path(__file__).resolve().parents[4] / "configs"
    for mode in ("real", "sim"):
        spec = experiments.load_registry(root / "runs" / f"{mode}.yaml")["telecom_smoke"]
        assert (spec.domain, spec.task_split, spec.task_ids) == ("telecom", "base", SMOKE_P2)
    assert experiments.load_registry(root / "runs" / "sim.yaml")["telecom_smoke"].port == 8096
    fid = experiments.load_registry(root / "fidelity" / "telecom.yaml")
    assert fid["smoke"].ids == SMOKE_P2[:3] and fid["smoke_pay"].ids == SMOKE_P2[3:]
    assert all(c.task_split == "base" for c in fid.values())
