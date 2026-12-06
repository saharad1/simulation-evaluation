#!/usr/bin/env python3
"""Is a skill ready to run the `agreement` pipeline? Check BEFORE paying for a run.

    scripts/agreement/preflight.py                      # every skill with an eval overlay
    scripts/agreement/preflight.py tau2-retail-v3       # one skill
    scripts/agreement/preflight.py tau2-airline --condition full   # also check the live harness
    scripts/agreement/preflight.py --self-check

**Why this exists.** The simulation skill is still being iterated, so the pipeline's job is to be
ready the moment a good one lands — not to produce results now. Every check here corresponds to a
failure that would otherwise surface HOURS into a paid run, or worse, produce a normal-looking
number that is wrong:

  * a missing/wrong ``real_tau2_domain`` runs the wrong gold task pool — looks like a normal run;
  * a transform that does not reproduce the seed means every state number measures the TRANSFORM
    rather than the simulator (the single most expensive silent failure in this pipeline);
  * a missing ``x-primary-key`` makes ``diff_states`` fall back to ``id`` and mismatch every entity,
    scoring a perfect simulator as a total failure;
  * a skill absent from the harness store fails at attach time, ~1 minute in — cheap, but only if
  the message says which half is missing.

Exit code 0 = every checked skill is READY. Non-zero = at least one is not, so this is usable as a
gate in a script before launching an overnight queue.

Read-only. No LLM, no writes, and the harness checks are skipped unless ``--condition`` is passed.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Optional

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

OK, WARN, BAD = "ok", "warn", "BAD"
MARK = {OK: "✓", WARN: "!", BAD: "✗"}


class Report:
    """Collects per-check results for one skill. WARN never fails the gate; BAD always does."""

    def __init__(self, skill: str) -> None:
        self.skill = skill
        self.rows: list[tuple[str, str, str]] = []

    def add(self, level: str, name: str, detail: str = "") -> None:
        self.rows.append((level, name, detail))

    @property
    def ready(self) -> bool:
        return not any(lvl == BAD for lvl, _, _ in self.rows)

    def print(self) -> None:
        verdict = "READY" if self.ready else "NOT READY"
        print(f"\n{self.skill}  —  {verdict}")
        for lvl, name, detail in self.rows:
            print(f"  {MARK[lvl]} {name}" + (f"  {detail}" if detail else ""))


def _fix(msg: str) -> str:
    return f"\n      fix: {msg}"


#: Shape of a generation stamp (`_260906-095804`), used only by the reporting fallback below.
_STAMP_RE = re.compile(r"_\d{6}-\d{6}$")


def _overlay_dir(skill: str) -> Optional[Path]:
    """Resolve a skill's overlay directory the way the rest of the repo resolves it.

    The overlay tree is STAMPED (`tau2-retail_260906-095804/`, ablations nested inside their
    parent), so the directory is never a plain `eval-skills/<skill>` join -- see
    eval/state_transform.py:skill_dir. That resolver returns only a directory that already holds
    `transform.py`; preflight must also report on one that exists but is INCOMPLETE (that is the
    whole point of a preflight), so when the resolver declines we fall back to the newest stamped
    generation, else the flat pre-generations folder. The fallback exists for diagnostics only --
    every real read goes through skill_dir.
    """
    from simulation_evaluation.tau2_kit.eval.state_transform import skill_dir

    resolved = skill_dir(skill)
    if resolved is not None:
        return resolved
    gens = sorted(
        p for p in (REPO / "eval-skills").glob(f"{skill}_*")
        if p.is_dir() and _STAMP_RE.search(p.name)
    )
    if gens:
        return gens[-1]                      # fixed-width stamp => lexical max is chronological
    flat = REPO / "eval-skills" / skill
    return flat if flat.is_dir() else None


def check_overlay(rep: Report, skill: str) -> Optional[dict[str, Any]]:
    """The eval overlay: seed DB, schema, transform, meta, volatile sidecar."""
    d = _overlay_dir(skill)
    if d is None or not d.is_dir():
        rep.add(BAD, "eval overlay", f"no overlay for {skill} under eval-skills/" + _fix(
            f"create the overlay (see scripts/notes/eval_skill.sh)"))
        return None

    for f, why, fix in (
        ("db.json", "the seed the harness is loaded with", f"just regen-db {skill}"),
        ("schema.json", "primary keys + store shape", "copy from the baked skill"),
        ("transform.py", "maps real state into sim shape — without it the two sides are not "
                         "comparable at all", "author it (see eval-skills/tau2-retail/transform.py)"),
        ("meta.json", "which real tau2 domain scores this skill", 'add {"real_tau2_domain": "..."}'),
    ):
        if (d / f).exists():
            rep.add(OK, f, why)
        else:
            rep.add(BAD, f, f"missing — {why}" + _fix(fix))

    # eval_volatile.json is OPTIONAL, but its absence changes what the numbers mean: server-assigned
    # fields (created_at and friends) are unreproducible by any simulator, and scoring them counts a
    # correct simulator as wrong. A warning, not a failure — retail genuinely has none.
    if (d / "eval_volatile.json").exists():
        raw = json.loads((d / "eval_volatile.json").read_text())
        vol = {k: v for k, v in raw.items() if not k.startswith("_")}
        rep.add(OK, "eval_volatile.json",
                f"{sum(len(v) for v in vol.values())} volatile field(s) excluded from scoring")
    else:
        rep.add(WARN, "eval_volatile.json",
                "absent — any server-assigned field (e.g. created_at) will be scored as a "
                "divergence the simulator cannot avoid")
    return {"dir": d}


def check_domain(rep: Report, skill: str) -> Optional[str]:
    """``real_tau2_domain`` must resolve AND name a domain tau2 actually has."""
    try:
        from simulation_evaluation.tau2_kit.eval.state_transform import domain_of

        domain = domain_of(skill)
    except Exception as exc:  # noqa: BLE001
        rep.add(BAD, "domain resolves", f"{type(exc).__name__}: {exc}")
        return None

    src = REPO / "vendor" / "tau2-bench" / "data" / "tau2" / "domains" / domain
    if not src.is_dir():
        rep.add(BAD, "domain exists in tau2", f"{domain!r} not under vendor/tau2-bench/…/domains/"
                + _fix("fix real_tau2_domain — a wrong domain runs the wrong gold task pool, "
                       "which looks like a normal run"))
        return None
    rep.add(OK, "domain", f"{domain} (derived from meta.json, never authored twice)")
    return domain


def check_transform(rep: Report, skill: str, domain: str) -> None:
    """THE load-bearing check: transform(real seed) must equal the sim seed, exactly.

    Both sides of an agreement cell start from a world that must be IDENTICAL in sim space. If it is
    not, every state number measures the difference in starting points rather than the simulator, and
    nothing downstream can detect it — the per-cell S0 check would compare two consistently-wrong
    worlds and pass.
    """
    real_db = REPO / "vendor" / "tau2-bench" / "data" / "tau2" / "domains" / domain / "db.json"
    ov = _overlay_dir(skill)
    overlay = (ov / "db.json") if ov is not None else None
    if not real_db.exists() or overlay is None or not overlay.exists():
        rep.add(BAD, "transform reproduces the seed", "source or overlay db.json missing")
        return
    try:
        from simulation_evaluation.tau2_kit.eval.state_transform import transform_real_state

        got = transform_real_state(skill, json.loads(real_db.read_text()))
        want = json.loads(overlay.read_text())
    except Exception as exc:  # noqa: BLE001
        rep.add(BAD, "transform runs", f"{type(exc).__name__}: {exc}"
                + _fix("the transform raised on the real seed — fix it before any run"))
        return

    if set(got) != set(want):
        rep.add(BAD, "transform store names",
                f"transformed real has {sorted(got)}, overlay has {sorted(want)}"
                + _fix("the transform and the overlay disagree on the store set; regenerate the "
                       f"overlay (just regen-db {skill}) or fix transform.py"))
        return
    bad_counts = [f"{s}: {len(got[s])} vs {len(want[s])}"
                  for s in sorted(want) if len(got[s]) != len(want[s])]
    if bad_counts:
        rep.add(BAD, "transform row counts", "; ".join(bad_counts)
                + _fix(f"just regen-db {skill} — the overlay is stale w.r.t. transform.py"))
        return
    if got != want:
        rep.add(BAD, "transform equals the seed",
                "same stores and row counts but DIFFERENT VALUES"
                + _fix("every state number would measure the transform, not the simulator. Diff "
                       f"transform_real_state({skill!r}, real_db) against eval-skills/{skill}/db.json"))
        return
    rows = sum(len(v) for v in want.values() if isinstance(v, list))
    rep.add(OK, "transform equals the seed",
            f"{len(want)} stores / {rows} rows — both sides provably start from one world")


def check_schema(rep: Report, skill: str) -> None:
    """Primary keys, and the derived-store declaration diff_states needs."""
    try:
        from simulation_evaluation.tau2_kit.eval.fidelity import derived_stores_for, pk_map_for

        pk = pk_map_for(skill)
        derived = derived_stores_for(skill)
    except Exception as exc:  # noqa: BLE001
        rep.add(BAD, "schema readable", f"{type(exc).__name__}: {exc}")
        return

    ov = _overlay_dir(skill)
    overlay = (ov / "db.json") if ov is not None else None
    stores = set(json.loads(overlay.read_text())) if overlay is not None and overlay.exists() else set()
    missing = sorted(stores - set(pk) - derived)
    if missing:
        # Without x-primary-key, diff_states falls back to `id`. Retail entities key on order_id /
        # user_id, so every entity would fail to match and a perfect simulator would score ~0.
        rep.add(BAD, "primary keys", f"no x-primary-key for {missing}"
                + _fix("add x-primary-key to those entities in schema.json — diff_states falls back "
                       "to 'id' and would mismatch every entity, scoring a perfect sim as a failure"))
    else:
        rep.add(OK, "primary keys", ", ".join(f"{s}={k}" for s, k in sorted(pk.items())) or "none needed")
    if derived:
        rep.add(OK, "derived stores", f"{sorted(derived)} excluded (projections of other stores)")


def check_harness(rep: Report, skill: str, condition: str) -> None:
    """Live-harness checks. Only run when --condition is given, since they need a running grid."""
    import subprocess
    import urllib.request

    grid = REPO / "scripts" / "harness_grid.sh"
    try:
        port = subprocess.run([str(grid), "port", condition], capture_output=True, text=True,
                              timeout=20).stdout.strip()
        suffix = subprocess.run([str(grid), "suffix", condition], capture_output=True, text=True,
                                timeout=20).stdout.strip()
    except Exception as exc:  # noqa: BLE001
        rep.add(BAD, "condition resolves", f"{type(exc).__name__}: {exc}")
        return
    if not port:
        rep.add(BAD, "condition resolves", f"unknown condition {condition!r}")
        return

    attach = f"{skill}{suffix}"
    base = f"http://localhost:{port}"
    try:
        with urllib.request.urlopen(f"{base}/health", timeout=5):  # noqa: S310 (local)
            pass
    except Exception:  # noqa: BLE001
        rep.add(WARN, f"harness :{port}", f"not running — start with: just harness-grid up {condition}")
        return

    try:
        with urllib.request.urlopen(f"{base}/api/v1/simulation", timeout=10) as r:  # noqa: S310
            live = json.loads(r.read().decode())
    except Exception as exc:  # noqa: BLE001
        rep.add(WARN, f"harness :{port}", f"unreadable: {type(exc).__name__}")
        return

    active, status = live.get("name"), live.get("status")
    if active == attach and status == "ready":
        rep.add(OK, f"harness :{port}", f"serving {attach} ({condition})")
    else:
        # Not fatal — `just agree` attaches the right skill itself. Reported so the cost is known.
        rep.add(WARN, f"harness :{port}", f"serving {active}/{status}, not {attach} — "
                f"`just agree` will attach and reseed it (adds ~1 min)")

    # The variant overlay must exist too: a ladder rung serves <skill><suffix>, and its overlay is
    # what the seed gate and the transform are read from.
    attach_dir = _overlay_dir(attach)
    if suffix and (attach_dir is None or not (attach_dir / "db.json").exists()):
        rep.add(BAD, f"variant overlay {attach}", "missing"
                + _fix(f"python3 scripts/skills/make_min.py $HARNESS_REPO/skills-store/{skill}"))


def preflight(skill: str, condition: Optional[str] = None) -> Report:
    rep = Report(skill)
    if check_overlay(rep, skill) is None:
        return rep
    domain = check_domain(rep, skill)
    if domain:
        check_transform(rep, skill, domain)
    check_schema(rep, skill)
    if condition:
        check_harness(rep, skill, condition)
    return rep


def _self_check() -> None:
    """A known-good skill must pass, and a nonexistent one must fail with a fix-it message."""
    good = preflight("tau2-retail")
    assert good.ready, f"tau2-retail should be READY: {good.rows}"
    assert any("transform equals the seed" in n and lvl == OK for lvl, n, _ in good.rows), \
        "the load-bearing transform check must have run"

    bad = preflight("definitely-not-a-skill")
    assert not bad.ready
    assert any("fix:" in d for _, _, d in bad.rows), "a failure must say how to fix it"
    print("self-check OK: known-good skill READY, unknown skill NOT READY with a fix-it message")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("skills", nargs="*", help="skills to check (default: every eval overlay)")
    ap.add_argument("--condition", default=None,
                    help="also check the LIVE harness for this condition (e.g. full)")
    ap.add_argument("--self-check", action="store_true")
    args = ap.parse_args()

    if args.self_check:
        _self_check()
        return 0

    skills = args.skills
    if not skills:
        from simulation_evaluation.tau2_kit.eval.state_transform import available_skills

        skills = available_skills()
        if not skills:
            print("no eval overlays under eval-skills/ — nothing to check")
            return 1

    reps = [preflight(s, args.condition) for s in skills]
    for rep in reps:
        rep.print()

    ready = [r.skill for r in reps if r.ready]
    not_ready = [r.skill for r in reps if not r.ready]
    print(f"\n{len(ready)}/{len(reps)} ready" + (f" · NOT READY: {', '.join(not_ready)}" if not_ready else ""))
    if ready:
        print(f"\nrun one:  just agree {ready[0]} smoke        # 1 task, both sides, ~5 min")
        print(f"          just agree {ready[0]} half         # 52 tasks, ~4 h")
    return 1 if not_ready else 0


if __name__ == "__main__":
    raise SystemExit(main())
