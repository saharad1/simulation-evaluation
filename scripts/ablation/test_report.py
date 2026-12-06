"""report.base_skill: every skill-variant suffix harness_grid.sh attaches maps back to the parent."""

import importlib.util
import pathlib
import subprocess

HERE = pathlib.Path(__file__).parent
_spec = importlib.util.spec_from_file_location("ablation_report", HERE / "report.py")
report = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(report)


def _grid_suffixes() -> list[str]:
    grid = HERE.parent / "harness_grid.sh"
    conds = subprocess.run(["bash", str(grid), "conditions"], capture_output=True, text=True,
                           check=True).stdout.split()
    out = [subprocess.run(["bash", str(grid), "suffix", c], capture_output=True, text=True,
                          check=True).stdout.strip() for c in conds]
    return [s for s in out if s]


def test_every_grid_suffix_strips_to_the_parent():
    for sfx in _grid_suffixes():
        assert report.base_skill(f"tau2-telecom{sfx}") == "tau2-telecom", sfx


def test_parent_and_unrelated_names_unchanged():
    assert report.base_skill("tau2-telecom") == "tau2-telecom"
    assert report.base_skill("tau2-retail-w5mini") == "tau2-retail-w5mini"
    assert report.base_skill(None) is None
