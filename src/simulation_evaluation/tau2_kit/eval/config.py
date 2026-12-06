"""
Eval config — just the named parameters for one evaluation run, in a file.

This is deliberately small: a flat dataclass + a YAML/JSON loader. It is NOT a
plugin system — it only describes *what to run* (which domain, which tasks, where to
save) so a run is repeatable and reviewable. Save one file per evaluation you care
about under ``configs/``; run it with ``eval --config <file>``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict, fields
from pathlib import Path
from typing import Any, Optional


@dataclass
class EvalConfig:
    skill: Optional[str] = None              # eval-skills/<skill>/ folder = harness skill name (e.g. tau2-airline)
    domain: Optional[str] = None             # tau2 real domain; derived from the skill's meta.json if omitted
    ids: Optional[list[str]] = None          # specific task ids; None → use num_tasks or default
    num_tasks: Optional[int] = None          # first N tasks (front); ignored if ids is set
    task_split: Optional[str] = None         # tau2 task split (e.g. telecom: base); None → the whole task set
    writes_only: bool = False                # keep only tasks whose gold actions call a WRITE tool
    condition: Optional[str] = None          # expected harness configuration: full | minimal_skill | bare_skill | spec_only
    # `condition` and `temperature` are PRECONDITIONS, not labels: run_fidelity verifies each
    # against what the live harness reports and refuses to run on a mismatch. A config that merely
    # named its condition would let a `spec_only` file produce a `full` run under that name — the
    # one class of error that corrupts a comparison instead of failing it.
    temperature: Optional[float] = None      # expected harness sampling temperature; a PRECONDITION like `condition`
    trial: Optional[int] = None              # which repeat of an identical config this is (variance studies)
    diff: bool = True                        # transform real→sim and diff; False → capture only
    sim_model: Optional[str] = None          # informational (the harness sets its own model)
    port: Optional[int] = None               # reach the harness on :port (→ SIM_MCP_URL); None → ambient
    out: Optional[str] = None                # output dir; None → timestamped default
    notes: str = ""                          # free text, copied into results for context

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(path: str | Path) -> EvalConfig:
    """Load a flat YAML (or JSON) config into an ``EvalConfig``. Unknown keys error."""
    text = Path(path).read_text()
    raw = _parse(text)
    known = {f.name for f in fields(EvalConfig)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"unknown config keys {sorted(unknown)}; allowed: {sorted(known)}")
    return EvalConfig(**raw)


def _parse(text: str) -> dict[str, Any]:
    """Parse YAML if pyyaml is available, else JSON — so configs work either way."""
    try:
        import yaml
        data = yaml.safe_load(text)
    except ImportError:
        import json
        data = json.loads(text)
    return data or {}
