#!/usr/bin/env python3
"""Resolve a harness skill NAME to its directory in the skills-store.

Ablations live inside the parent they were cut from — ``<parent>/ablations/<parent>-<level>/`` —
because an ablation is a mechanical filter of one specific parent GENERATION, not an independent
skill (see ``make_min_skill.py``). Flat siblings could not express that: a regenerated parent left
stale ablations beside it as equal peers and nothing on disk said they no longer descended from it.

The leaf keeps the FULL skill name, so a name is still a flat identifier everywhere else — configs'
``skill:`` fields, ``artifacts/taubench/<skill>/``, ``eval-skills/<skill>/``. Only the store's
internal layout nests, and only this function knows about it.

EVERY directory in the store is a generation, named for the draw that produced it::

    tau2-retail_260906-095804/                   the newest — what `tau2-retail` resolves to
    tau2-retail_260831-104036/                   the previous one, left in place

A NAME resolves to the NEWEST generation (the stamp is fixed-width, so lexical max is chronological
max), and each generation carries the ablations cut from it. Pass ``<name>_<stamp>`` to pin an older
draw. Only the store speaks in stamps: config ``skill:`` fields, ``artifacts/taubench/<skill>/`` and
``eval-skills/<skill>/`` all keep using the flat name, and so does the harness API's ``name``.

Mirrors ``SkillRegistry.skill_dir`` in the harness. Two implementations because the eval repo reads
the store directly from scripts and does not import the harness package.

    python3 scripts/skills/store.py --self-check
"""

from __future__ import annotations

import os
import re
from pathlib import Path

#: Name of the per-parent directory holding variants ablated from it.
ABLATIONS_DIR = "ablations"

#: Separator between a skill name and its generation stamp (`tau2-retail_260906-095804`).
#: Mirrors ``GENERATION_SEP`` in the harness's ``skills/generation/naming.py``, where the skill-name
#: sanitizer guarantees `_` can never appear in a name.
GENERATION_SEP = "_"

#: A generation suffix: the separator, then `<yymmdd>-<HHMMSS>`, then end of string. Matching the
#: STAMP SHAPE rather than just the separator, because the store also holds bookkeeping dirs that
#: legitimately contain `_` (`_archive/`), which a bare separator test would call a generation.
_GEN_SUFFIX_RE = re.compile(rf"{re.escape(GENERATION_SEP)}\d{{6}}-\d{{6}}$")


def is_generation_dirname(dirname: str) -> bool:
    """True for a ``<name>_<yymmdd>-<HHMMSS>`` generation directory, never for a skill name."""
    return _GEN_SUFFIX_RE.search(dirname) is not None


def split_generation_dirname(dirname: str) -> tuple[str, str | None]:
    """``tau2-retail_260906-095804`` -> ``("tau2-retail", "260906-095804")``; else ``(name, None)``."""
    m = _GEN_SUFFIX_RE.search(dirname)
    return (dirname, None) if m is None else (dirname[: m.start()], dirname[m.start() + len(GENERATION_SEP) :])


def store_root(repo_root: Path | None = None) -> Path:
    """The harness ``skills-store``. ``HARNESS_REPO`` wins, else a sibling checkout."""
    env = (os.getenv("HARNESS_REPO") or "").strip()
    if env:
        return Path(env) / "skills-store"
    root = repo_root or Path(__file__).resolve().parents[2]
    return root.parent / "simulation-harness" / "skills-store"


def generations(name: str, store: Path | None = None) -> list[Path]:
    """Every ``<name>_<stamp>`` directory, oldest first (fixed-width stamp → lexical == chrono)."""
    store = store or store_root()
    if not store.is_dir():
        return []
    return sorted((d for d in store.glob(f"{name}{GENERATION_SEP}*") if d.is_dir()),
                  key=lambda d: d.name)


def newest_generation(name: str, store: Path | None = None) -> Path | None:
    """The most recent generation of ``name``, or None when it has none."""
    gens = generations(name, store)
    return gens[-1] if gens else None


def _newest_per_skill(store: Path) -> list[Path]:
    """One directory per skill name: its newest generation, else its plain directory."""
    newest: dict[str, Path] = {}
    for d in sorted(store.iterdir()):
        if not d.is_dir() or d.name.startswith("."):
            continue
        base, _ = split_generation_dirname(d.name)
        if is_generation_dirname(d.name) or base not in newest:
            newest[base] = d
    return list(newest.values())


def skill_dir(name: str, store: Path | None = None) -> Path:
    """Directory holding ``name``'s bundle.

    An explicit ``<name>_<stamp>`` is returned as-is. Otherwise the NEWEST generation of ``name``
    wins; then a plain ``<store>/<name>/`` (a restored bundle, or a store predating generations);
    then ``name`` as an ablation nested in some parent's newest generation. Falls back to the
    top-level path when absent, so error messages name the canonical location rather than a
    speculative nested one.
    """
    store = store or store_root()
    top = store / name
    if is_generation_dirname(name):
        return top
    newest = newest_generation(name, store)
    if newest is not None:
        return newest
    if top.is_dir():
        return top
    # Skill names are flat identifiers; a name with a separator is not searched for as an ablation
    # (`<parent>/ablations/../..` would escape the store) and falls through to the plain join.
    if not store.is_dir() or "/" in name or "\\" in name or name in (".", ".."):
        return top
    # Ablations are reached through their parent's NEWEST generation only. Every generation keeps
    # its own `ablations/`, and resolving into a stale one would score an old variant against a
    # fresh parent — the exact confound nesting exists to prevent.
    for parent in _newest_per_skill(store):
        nested = parent / ABLATIONS_DIR / name
        if nested.is_dir():
            return nested
    return top


def generation_of(path: Path) -> Path:
    """The concrete generation directory behind ``path``.

    Now that `skill_dir` resolves straight to a generation this is a near-identity, kept so callers
    that recorded provenance through it keep working (and for a legacy symlink, if one survives in
    an old checkout).
    """
    if path.is_symlink():
        target = os.readlink(path)
        return path.parent / target if not os.path.isabs(target) else Path(target)
    return path


def generation_stamp_of(path: Path) -> str | None:
    """The ``<stamp>`` of the generation behind ``path``, or None if it is unstamped.

    None means a plain ``<name>/`` directory — a restored bundle, a hand-placed one, or a store
    written before generations existed. Not an error: such a store is one unstamped generation.
    """
    name = generation_of(path).name
    return split_generation_dirname(name)[1]


def _self_check() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        store = Path(td)
        (store / "tau2-retail").mkdir()
        (store / "tau2-retail" / ABLATIONS_DIR / "tau2-retail-minskill").mkdir(parents=True)
        (store / "_archive").mkdir()

        # A parent resolves to the top level, an ablation to its nest under that parent.
        assert skill_dir("tau2-retail", store) == store / "tau2-retail"
        got = skill_dir("tau2-retail-minskill", store)
        assert got == store / "tau2-retail" / ABLATIONS_DIR / "tau2-retail-minskill", got

        # An absent name falls back to the canonical top-level path, never a guessed nest.
        assert skill_dir("nope", store) == store / "nope"

        # A top-level dir WINS over a nested one of the same name, so the pre-nesting layout keeps
        # resolving unchanged during a partial migration.
        (store / "tau2-retail-minskill").mkdir()
        assert skill_dir("tau2-retail-minskill", store) == store / "tau2-retail-minskill"

        # A separator is never used to descend into the store.
        assert skill_dir("../../etc", store) == store / "../../etc"
        print("ok  parent, ablation, absent, top-level-wins, no traversal")

    # --- generations: a name resolves to the NEWEST draw ----------------------------------------
    with tempfile.TemporaryDirectory() as td:
        store = Path(td)
        cur = store / f"acme{GENERATION_SEP}260906-095804"
        old = store / f"acme{GENERATION_SEP}260831-104036"
        for g in (cur, old):
            (g / ABLATIONS_DIR / "acme-min").mkdir(parents=True)

        # The bare name means the newest draw; an explicit stamp pins an older one.
        assert skill_dir("acme", store) == cur, skill_dir("acme", store)
        assert skill_dir(f"acme{GENERATION_SEP}260831-104036", store) == old
        assert newest_generation("acme", store) == cur
        assert [g.name for g in generations("acme", store)] == [old.name, cur.name]
        assert generation_stamp_of(cur) == "260906-095804"

        # An ablation resolves inside the NEWEST parent. Both generations here contain `acme-min`;
        # picking the historical one would score a stale variant against a fresh parent.
        got = skill_dir("acme-min", store)
        assert got == cur / ABLATIONS_DIR / "acme-min", got

        # One entry per skill name, however many generations sit on disk.
        assert [d.name for d in _newest_per_skill(store)] == [cur.name], _newest_per_skill(store)
        print("ok  name->newest generation, explicit stamp pins, ablation via newest parent")

    # An unstamped plain directory is one generation, not an error.
    with tempfile.TemporaryDirectory() as td:
        store = Path(td)
        (store / "acme").mkdir()
        assert skill_dir("acme", store) == store / "acme"
        assert newest_generation("acme", store) is None
        assert generation_stamp_of(store / "acme") is None
        print("ok  unstamped plain directory reads as one generation")

    print("self-check passed")


if __name__ == "__main__":
    import sys

    if "--self-check" in sys.argv:
        _self_check()
    elif "--root" in sys.argv:
        # For shell callers (the justfile), so HARNESS_REPO resolution has ONE definition
        # instead of an inline `${HARNESS_REPO:-../simulation-harness}` per recipe.
        print(store_root())
    else:
        for n in sys.argv[1:]:
            print(f"{n}\t{skill_dir(n)}")
