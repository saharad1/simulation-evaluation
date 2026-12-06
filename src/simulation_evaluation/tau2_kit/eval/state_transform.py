"""
state_transform — reshape a REAL tau2 state into the SIM (skill schema.json) shape.

The fidelity comparison needs both states in one shape. The real env dumps its native
``FlightDB`` (3 stores, flights keyed by flight_number with nested ``dates``); the sim
follows the skill's ``schema.json`` (5 stores, flights flattened by ``flight_key``, plus
derived ``airports``/``certificates``). We bridge real → sim because that direction is
lossy-forward and well-defined; sim → real would require inventing structure the sim
flattened away.

We do NOT reimplement the mapping: each skill ships its own ``transform.py``
(authored against that skill's schema), loaded by path so there is a single source of
truth. Skills are discovered by folder under ``eval-skills/`` and keyed by name (which
equals the harness skill name); ``transform_db`` in each file does the work.
"""

from __future__ import annotations

import importlib.util
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[4]

#: Eval owns its per-skill overlay: transform.py + eval_volatile.json (eval-authored)
#: and a pinned copy of the harness's schema.json (contract). Kept local so eval
#: depends on nothing from the harness's filesystem — see eval-skills/README.md.
EVAL_SKILLS = PROJECT_ROOT / "eval-skills"

#: Skills are discovered by folder: any ``eval-skills/<skill>/`` with a ``transform.py`` is a
#: usable skill (its name = the harness skill name it corresponds to). Each folder also carries a
#: ``meta.json`` — ``{"domain": "<tau2-domain>"}`` — naming the tau2 real domain it evaluates
#: against (many skills can share one real domain, e.g. tau2-airline / tau2-airline-v2 → airline).


#: Separator between a skill name and its generation stamp (`tau2-retail_260906-095804`). Mirrors
#: the harness's ``GENERATION_SEP``: the skill-name sanitizer guarantees `_` cannot occur in a name.
_GEN_SEP = "_"
_ABLATIONS = "ablations"

#: Match the STAMP SHAPE, not merely the separator — `_archive/` contains `_` and is not a
#: generation, and neither is a hand-placed directory whose name happens to carry one.
_GEN_SUFFIX_RE = re.compile(rf"{re.escape(_GEN_SEP)}\d{{6}}-\d{{6}}$")


def _is_generation(dirname: str) -> bool:
    """True for a ``<name>_<yymmdd>-<HHMMSS>`` generation directory."""
    return _GEN_SUFFIX_RE.search(dirname) is not None


def _split_generation(dirname: str) -> tuple[str, Optional[str]]:
    """``tau2-retail_260906-095804`` -> ``("tau2-retail", "260906-095804")``; else ``(name, None)``."""
    m = _GEN_SUFFIX_RE.search(dirname)
    if m is None:
        return dirname, None
    return dirname[: m.start()], dirname[m.start() + len(_GEN_SEP) :]


def _newest_generation(skill: str) -> Optional[Path]:
    """The newest ``eval-skills/<skill>_<stamp>/``, or None when the name has no generations.

    Fixed-width stamp, so the lexical maximum is the chronological one.
    """
    gens = sorted(
        (d for d in EVAL_SKILLS.glob(f"{skill}{_GEN_SEP}*") if d.is_dir() and _is_generation(d.name)),
        key=lambda d: d.name,
    )
    return gens[-1] if gens else None


def skill_dir(skill: str) -> Optional[Path]:
    """Path to a skill's eval overlay, or None if it has none.

    The overlay tree MIRRORS the harness ``skills-store``: a stamped generation directory per
    draw, with that draw's ablations nested inside it. Resolution therefore matches the harness
    resolver -- newest generation for a bare name, an explicit ``<name>_<stamp>`` pins a draw,
    and an ablation is found inside its parent's newest generation.

    Kept in step deliberately: the overlay supplies the ``db.json`` seeded into the harness skill
    and the ``schema.json`` the state diff is computed through, so an overlay from a different
    draw than the running skill would score one world against another's contract.
    """
    if _is_generation(skill):                   # an explicit generation
        d = EVAL_SKILLS / skill
        return d if (d / "transform.py").exists() else None

    gen = _newest_generation(skill)
    if gen is not None and (gen / "transform.py").exists():
        return gen
    flat = EVAL_SKILLS / skill                  # unstamped overlay (pre-generations)
    if (flat / "transform.py").exists():
        return flat
    # An ablation lives inside its parent's newest generation: newest first, so a second draw's
    # copy wins over the first's (fixed-width stamps sort chronologically within a skill name).
    for parent in sorted((p for p in EVAL_SKILLS.iterdir() if _is_generation(p.name)), reverse=True):
        nested = parent / _ABLATIONS / skill
        if (nested / "transform.py").exists():
            return nested
    return None


def available_skills() -> list[str]:
    """All skill NAMES with an eval overlay, stamps stripped, ablations included."""
    if not EVAL_SKILLS.is_dir():
        return []
    names: list[str] = []
    for d in EVAL_SKILLS.iterdir():
        if not d.is_dir() or d.name.startswith((".", "_")):
            continue
        if (d / "transform.py").exists():
            names.append(_split_generation(d.name)[0])
        ablations = d / _ABLATIONS
        if ablations.is_dir():
            names.extend(
                a.name for a in ablations.iterdir() if (a / "transform.py").exists()
            )
    return sorted(set(names))


def artifact_subpath(skill: str) -> Path:
    """Where ``skill``'s runs are filed under ``artifacts/taubench/``.

    Mirrors the skills-store and eval-skills trees exactly: a stamped generation directory, with
    that draw's ablations NESTED inside it rather than beside it.

        tau2-retail_260906-095804/                            the parent's own runs
        tau2-retail_260906-095804/ablations/tau2-retail-minskill/   a variant cut from that draw

    Ablations nest because a variant is a filter of ONE parent draw, not an independent skill — the
    same reason the store nests them. Side-by-side siblings made a ladder's cells look like
    unrelated skills, and forced every reader to glob across the tree to reassemble one experiment.

    A skill with no generation returns the bare name, so pre-generation artifact trees keep
    resolving unchanged.
    """
    d = skill_dir(skill)
    if d is None:
        return Path(skill)

    _, own = _split_generation(d.name)
    if own is not None:                      # a parent generation
        # The resolved dir name, not `skill` + stamp: `skill` may already BE a pinned generation
        # (`tau2-retail_261001-103225`), and appending the stamp again doubled it.
        return Path(d.name)

    _, parent = _split_generation(d.parent.parent.name)
    if parent is not None:                   # an ablation: file it inside its parent's generation
        parent_name, _ = _split_generation(d.parent.parent.name)
        return Path(f"{parent_name}{_GEN_SEP}{parent}") / _ABLATIONS / skill
    return Path(skill)


def assert_generations_match(skill: str, harness_skill_dir: Path) -> None:
    """Refuse unless this overlay and the harness skill are the SAME generation.

    The overlay owns the ``db.json`` seeded into the simulator and the ``schema.json`` the state
    diff is computed through. If it came from a different draw than the running skill, the run
    scores one world against another's contract -- and it does so silently, producing a number
    that looks fine. Two directory trees kept in step by hand drift; this makes the drift a
    hard failure at the start of a run instead of a wrong result at the end.

    Raises:
        RuntimeError: when the stamps differ, or when one side is stamped and the other is not.
    """
    overlay = skill_dir(skill)
    if overlay is None:
        raise RuntimeError(
            f"no eval overlay for {skill!r} under {EVAL_SKILLS}/ -- a skill must exist as the "
            f"SAME folder on both sides (harness skills-store and eval-skills)."
        )

    def stamp_of(path: Path) -> Optional[str]:
        # An ablation carries no stamp of its own; its generation is the parent it nests in.
        for part in (path.name, path.parent.parent.name):
            _, stamp = _split_generation(part)
            if stamp is not None:
                return stamp
        return None

    ours, theirs = stamp_of(overlay), stamp_of(harness_skill_dir)
    if ours != theirs:
        raise RuntimeError(
            f"generation mismatch for {skill!r}: eval overlay is "
            f"{ours or 'unstamped'!r} but the harness skill is {theirs or 'unstamped'!r}. "
            f"The overlay seeds the simulator's DB and defines the diff schema, so these must be "
            f"the same draw.\n"
            f"  overlay: {overlay}\n  harness: {harness_skill_dir}\n"
            f"Fix: rebuild the overlay from the running generation "
            f"(scripts/skills/regen_retail_family.sh), or point the harness at the matching draw."
        )


def domain_of(skill: str) -> str:
    """The REAL tau2 environment a skill's fidelity is scored against, from
    ``eval-skills/<skill>/meta.json``'s ``real_tau2_domain`` field.

    This is the tau2 domain (airline/retail/telecom/…) whose gold tasks + real DB the eval replays
    for the "real" half of the comparison. Several skills may share one (e.g. airline variants).
    """
    # Through skill_dir, not a plain join: the overlay lives in a stamped generation directory
    # (and an ablation nests inside one), so `EVAL_SKILLS / skill` would not exist.
    d = skill_dir(skill)
    meta = (d or EVAL_SKILLS / skill) / "meta.json"
    if not meta.exists():
        raise FileNotFoundError(
            f"{meta} missing — add {{\"real_tau2_domain\": \"<airline|retail|telecom|...>\"}} so eval "
            f"knows which real tau2 env skill '{skill}' is scored against."
        )
    data = json.loads(meta.read_text())
    dom = data.get("real_tau2_domain") or data.get("domain")  # 'domain' kept as a legacy alias
    if not dom:
        raise ValueError(f"{meta} needs a 'real_tau2_domain' field")
    return dom


def _load_transform(skill: str) -> Optional[Callable[[dict], dict]]:
    """Load ``transform_db`` from the skill's ``transform.py`` (cached).

    Returns None if the skill has no overlay folder / transform — callers then skip the diff
    and fall back to capture-only.
    """
    module = _load_overlay_module(skill)
    return getattr(module, "transform_db", None) if module is not None else None


@lru_cache(maxsize=None)
def _load_overlay_module(skill: str):
    """The skill's ``transform.py`` as a module (cached), or None without an overlay."""
    folder = skill_dir(skill)
    if folder is None:
        return None
    path = folder / "transform.py"
    if not path.exists():
        return None
    spec = importlib.util.spec_from_file_location(f"_skill_transform_{skill}", path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # transform.py imports stdlib at module level — safe to exec
    return module


def has_transform(skill: str) -> bool:
    """True if we can reshape a real state into skill ``skill``'s sim schema shape."""
    return _load_transform(skill) is not None


def transform_real_state(skill: str, state: dict[str, Any]) -> dict[str, Any]:
    """Reshape one captured real state (``FlightDB.model_dump()``) into skill ``skill``'s sim shape.

    ``state`` must be the real source form: top-level ``users``/``reservations``/``flights``
    as ID-keyed dicts (flights with nested ``dates``) — exactly what ``replay_real`` snapshots.
    Raises ``NotImplementedError`` if the skill has no transform.
    """
    fn = _load_transform(skill)
    if fn is None:
        raise NotImplementedError(f"no real→sim transform for skill '{skill}'")
    return fn(state)


def reverse_real_state(skill: str, sim_state: dict[str, Any], base: dict[str, Any]) -> dict[str, Any]:
    """Map a sim state back to the skill's real tau2 DB shape, via the overlay's ``reverse_db``.

    ``base`` is the real state the sim was seeded from: fields the sim does not model keep its
    values. Only overlays that define ``reverse_db`` support this (telecom's mirror); the overlay
    raises ``KeyError``/``ValueError``/pydantic ``ValidationError`` on a sim state it cannot map.
    Raises ``NotImplementedError`` if the skill has no ``reverse_db``.
    """
    module = _load_overlay_module(skill)
    fn = getattr(module, "reverse_db", None) if module is not None else None
    if fn is None:
        raise NotImplementedError(f"no sim→real reverse transform for skill '{skill}'")
    return fn(sim_state, base=base)


if __name__ == "__main__":  # resolver for shell callers, so one definition serves both
    import sys

    args = [a for a in sys.argv[1:] if a != "--list"]
    if "--list" in sys.argv:
        print("\n".join(available_skills()))
    else:
        for n in args:
            d = skill_dir(n)
            if d is None:
                print(f"no eval overlay for {n!r}", file=sys.stderr)
                raise SystemExit(1)
            print(d)
