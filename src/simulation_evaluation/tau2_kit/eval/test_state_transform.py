"""
test_state_transform — the real→sim reshape, validated against each skill's *live* schema.

We deliberately do NOT pin skill-specific output values (stores/fields). Those change from skill
to skill and version to version, so hardcoded assertions rot (an earlier version asserted an
airline `certificates` store / `flight_key` field that the schema no longer has). Instead we run
each domain's transform on its REAL tau2 DB and assert the result validates against that skill's
*current* `schema.json` — a guard that stays correct as skills evolve — plus two domain-agnostic
guards on the transform-loading machinery.

Runnable without pytest:  python -m simulation_evaluation.tau2_kit.eval.test_state_transform
"""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import jsonschema

from .state_transform import (
    PROJECT_ROOT,
    available_skills,
    domain_of,
    has_transform,
    reverse_real_state,
    skill_dir,
    transform_real_state,
)

_TAU2_DOMAINS = PROJECT_ROOT / "vendor" / "tau2-bench" / "data" / "tau2" / "domains"


def _load_real_db(domain: str) -> dict:
    """Load the real tau2 source DB for a domain (db.json, or db.toml for telecom)."""
    base = _TAU2_DOMAINS / domain
    for name in ("db.json", "db.toml"):
        p = base / name
        if p.exists():
            if p.suffix == ".toml":
                with p.open("rb") as fh:
                    return tomllib.load(fh)
            return json.loads(p.read_text())
    raise FileNotFoundError(f"no real tau2 DB (db.json/db.toml) for '{domain}' under {base}")


# --- skill-agnostic guards (do not rot) ---

def test_has_transform():
    skills = available_skills()
    assert skills, "no eval-skills found"
    assert has_transform(skills[0]) is True
    assert has_transform("no_such_skill") is False


def test_unknown_skill_raises():
    try:
        transform_real_state("no_such_skill", {})
    except NotImplementedError:
        return
    raise AssertionError("expected NotImplementedError for an unknown skill")


# --- the real guard: every skill's transform output validates against its current schema ---

def test_transform_output_validates_against_schema():
    for skill in available_skills():
        real_db = _load_real_db(domain_of(skill))
        out = transform_real_state(skill, real_db)
        schema = json.loads((skill_dir(skill) / "schema.json").read_text())
        try:
            jsonschema.validate(instance=out, schema=schema)
        except jsonschema.ValidationError as e:
            loc = "/".join(str(p) for p in e.absolute_path)
            raise AssertionError(f"[{skill}] transform output fails schema at '{loc}': {e.message}")


def test_reverse_real_state_roundtrips_telecom():
    from tau2.domains.telecom.data_model import TelecomDB
    from tau2.domains.telecom.utils import TELECOM_DB_PATH

    base = TelecomDB.load(TELECOM_DB_PATH).model_dump(mode="json")
    sim = transform_real_state("tau2-telecom", base)
    assert reverse_real_state("tau2-telecom", sim, base) == base


def test_reverse_real_state_needs_reverse_db():
    retail = next(s for s in available_skills() if domain_of(s) == "retail")
    try:
        reverse_real_state(retail, {}, {})
    except NotImplementedError:
        return
    raise AssertionError("expected NotImplementedError for a skill without reverse_db")


if __name__ == "__main__":  # runnable without pytest (not installed in the env)
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  ok  {name}")


def test_ablation_resolves_inside_the_newest_generation(tmp_path, monkeypatch):
    """Two draws of one skill, each with its own ablation: the bare ablation name must resolve to
    the newest draw's copy, as the bare skill name does — else the eval scores the new draw's
    harness through the old draw's schema."""
    from . import state_transform

    for stamp in ("261021-141038", "261022-073958"):
        d = tmp_path / f"tau2-telecom_{stamp}" / "ablations" / "tau2-telecom-minskill"
        d.mkdir(parents=True)
        (d / "transform.py").write_text("")
        (d.parent.parent / "transform.py").write_text("")
    monkeypatch.setattr(state_transform, "EVAL_SKILLS", tmp_path)
    got = state_transform.skill_dir("tau2-telecom-minskill")
    assert got == tmp_path / "tau2-telecom_261022-073958" / "ablations" / "tau2-telecom-minskill"
