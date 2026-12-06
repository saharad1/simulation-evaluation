#!/usr/bin/env python3
"""Generate the `minimal_skill` ablation variant of a baked simulation skill.

    python3 scripts/skills/make_min.py <skills-store>/tau2-retail            # → tau2-retail-minskill
    python3 scripts/skills/make_min.py <skills-store>/tau2-retail --check    # report, write nothing
    python3 scripts/skills/make_min.py --self-check                          # asserts, no I/O

The ablation removes the compiled BEHAVIOURAL contract and keeps the SHAPE description: the variant
still says what each operation is, what it takes, and what its response looks like, but not how to
derive values, when to error, what idempotency means, or what a realistic value range is.

WHY THIS IS GENERATED AND NOT HAND-WRITTEN
The whole point of the ablation is that the gap is attributable to the removed sections. A
hand-authored "simpler skill" confounds that with authorship — a reviewer could fairly say the
baseline lost because someone wrote it worse. So: SKILL.md is filtered mechanically by section name,
and every other file is copied byte-for-byte. `--check` prints exactly which sections went and which
stayed, per operation, so the cut is auditable rather than asserted.

WHAT IS NOT TOUCHED
schema.json, db.json, api.json, scenarios.json, manifest.json — identical bytes. The store, the seed
data and the response schemas are NOT part of this ablation; only the contract prose is.
"""

from __future__ import annotations

import argparse
import filecmp
import hashlib
import os
import re
import shutil
import sys
from pathlib import Path

# --- what counts as BEHAVIOUR (removed) vs SHAPE (kept) -------------------------------------------
# Matched case-insensitively against the normalized section label, so "Idempotency" and
# "Idempotency behavior" both hit the same rule and a new domain's phrasing variant does not
# silently survive the cut. Anything NOT listed in either set is reported by --check as UNCLASSIFIED
# and kept — an unknown section is left in rather than dropped, so a wording change degrades the
# ablation's strength (visibly, via --check) instead of quietly deleting content we did not mean to.
# Behavioural sections — removed at EVERY level. One contract idea often has several names across
# domains (airline says `Write behavior` where retail says `Behavior`); all phrasings must be cut or
# one domain's ablation is weaker than another's.
_BEHAVIOUR = {
    # error contracts
    "errors",
    "error handling",
    "error conditions",
    # idempotency contracts
    "idempotency",
    "idempotency behavior",
    # what to return when nothing matches
    "empty-result contract",
    # how to compute a value rather than what shape it has
    "derived fields",
    "update rules",
    # per-operation behavioural rules
    "behavior",
    "create behavior",
    "write behavior",
    "read/write behavior",
    "matching behavior",
    "selection rules",
    "request handling",
    "store interactions",
    # Labels the generator emits only in the PLAIN form (`- X:`). Found once the plain form was
    # matched at all — before that they passed through silently, which is how a variant advertised as
    # contract-free kept its validation rules, its state-transition list and its response recipe.
    # These are the highest-value contract content in the file, so missing them defeated the ablation.
    "request validation and business rules",
    "request handling rules",
    "state changes",
    "response construction rules",
    "update behavior",
    "store interaction",
    "store usage",
    "selection and ordering",
    "read/validation flow",
    "success behavior",
    # Labels of the 2026-10 retail generations (tau2-retail_261001-103225, _261020-165700). Each
    # carries contract content: preconditions, validation, the fields and values to write, and the
    # recipe for the response. `store writes` is behaviour rather than routing because it spells out
    # field values, not just which collection is touched (`store access` stays the routing).
    "behavior / when-clauses",
    "input validation / when-clauses",
    "input validation and when-clauses",
    "preconditions from stored data",
    "caller expectations",
    "state-change rules",
    "state changes / writes",
    "store writes",
    "store writes / state changes",
    "apply the modification",
    "price difference handling",
    "response assembly",
    "when",
    "not idempotent.",
    "not a list-style operation.",
    # Labels of the telecom generation 261022-073958: a state-transition list, record-matching
    # rules, and a response recipe that computes fields the store does not hold.
    "behavior / state changes",
    "selection / matching rules",
    "response construction",
}

# Shape sections — the request/response description. Kept by `minskill`, cut by `bareskill`.
_SHAPE = {
    "inputs",
    "response",
    "response shape",
    # A filled-in instance of the response schema. Every phrasing the generator has produced is
    # listed so none falls through to unclassified.
    "concrete success example",
    "concrete response example",
    "concrete json example",
    "concrete 200 example",
    "concrete success response example",   # telecom generation 261021-141038
    "exact response shape",                # telecom generation 261022-073958
    "success response",
    # 2026-10 retail phrasings of the request description.
    "required inputs",
    "optional inputs",
    "required",
    "optional",
}

# What each operation keeps at minimum: the one-line purpose, plus which collection it touches.
_ROUTING = {"purpose", "store access",
            # 2026-10 retail phrasings of store access: which collection is read, by which key,
            # and the Read:/Write: sub-labels inside `store access` itself.
            "store reads", "store reads/writes", "read", "write"}

# --- the two ablation levels ----------------------------------------------------------------------
# TWO variants, because they answer different questions and the weaker one alone would overstate.
#
# `minskill`  — REDUCED. Removes the behavioural contract, keeps the shape description. The operation
#               still states its inputs, its writes, and its exact response fields.
#               Claim: "removing derivation rules, error contracts and idempotency guidance costs X."
#
# `bareskill` — MINIMAL. Additionally removes the shape description, because the agent can already
#               read `api.json` (full OpenAPI) and `schema.json` (full JSON Schema) from the skill
#               directory — `skill_backend.build_skill_sources` copies the whole dir, excluding only
#               `.skills` and `manifest.json`. So request/response shapes are NOT unique to the
#               skill, and keeping them made `minskill` a mild ablation of a rich contract rather
#               than a floor. What remains is only what the spec cannot supply: the operation →
#               collection routing and a one-line purpose.
#               Claim: "the compiled contract, beyond what the spec already gives, is worth Y."
#
# `Store access` survives in both, and that is a known imprecision at the `bareskill` level: it names
# the collection (routing, not inferable) but its sub-bullets also list what to write (behaviour).
# Cutting inside a section rather than at its boundary would mean pattern-matching prose, which is
# how a mechanical filter turns into an authored one — so the boundary is kept and the imprecision
# documented. `ponytail: section-level cut; go sub-bullet only if the write-list proves load-bearing.`
# `nullskill`  — the FLOOR. Not a section filter at all: the body is discarded and replaced by one
#                sentence. Front matter is kept (the harness resolves and bakes a skill by `name`)
#                and the `schema.json` pointer is kept, so the schema stays as reachable as it is in
#                every other condition — otherwise a low score could not be told apart from "never
#                looked", which is a retrieval confound rather than a result.
#                Claim: "is ANY compiled skill content worth anything beyond the schema + the store?"
#
#                It NAMES the collections and points at schema.json, because neither is in the system
#                prompt: that documents the six state_* TOOLS and the query DSL but never says which
#                stores exist. Omitting them (an earlier version did) left the agent to discover the
#                stores by deliberately failing a call — recoverable, since `UnknownStoreError` lists
#                them all, but the exploration cost ~4x LLM latency per call and is not the variable
#                under test. So the world's INVENTORY is given; only the per-operation contract goes.
#
#                What it does NOT remove is the point: `use_skill` stays True, so the skills
#                middleware, the read-only filesystem and the multi-step agent graph are identical to
#                `full`. This is the only rung that holds the skill MECHANISM constant while taking
#                its CONTENT to ~zero — `spec_only` cannot, because `use_skill=False` also drops the
#                middleware, the filesystem and the loop (harness `agent/deep_agent.py`).
LEVELS = {
    "minskill": {"remove": _BEHAVIOUR, "keep": _SHAPE | _ROUTING},
    "bareskill": {"remove": _BEHAVIOUR | _SHAPE, "keep": _ROUTING},
    # The body names the collections and points at the schema. Neither is in the system prompt: it
    # documents the six `state_*` TOOLS and the query DSL, but never says which stores exist or that
    # `schema.json` describes them. Without the names the agent has to discover them — recoverable
    # (a bad `store` argument returns `UnknownStoreError` listing all of them) but only through a
    # deliberate failed call, and the exploration that costs shows up as ~4x LLM latency per call.
    # That exploration is NOT the variable under test, so it is removed: `nullskill` should differ
    # from `bareskill` by the per-operation contract alone, not by knowing what the world contains.
    # `{collections}` is filled from the parent skill (or schema.json) per domain.
    "nullskill": {"body": "Simulate this API. State lives in these collections: {collections}. "
                          "Their shapes are defined in `schema.json`.\n"},
    # `nullskill` MINUS the schema pointer. Its harness runs with
    # HARNESS_ABLATION_WITHHOLD_SCHEMA=1, so the sentence would name a file the agent cannot
    # read — a contract that lies is a different variable than a contract that is absent. Asks
    # what remains when structure has to be discovered by querying the world.
    "noschema": {"body": "Simulate this API. State lives in these collections: {collections}.\n"},
    # BYTE-IDENTICAL to the parent apart from the front-matter `name:` — the ablation is entirely
    # harness-side (WITHHOLD_SCHEMA=1). It is the fourth cell of the 2x2 (contract full/minimal x
    # schema readable/withheld): if it holds near `full` while `noschema` collapses, the contract
    # SUBSTITUTES for the schema; if it collapses too, the two are complementary.
    #
    # Empty remove/keep sets rather than a `body`: `strip_skill` only rewrites sections it is told
    # to remove, so this passes the parent through and `_retitle` supplies the one difference.
    "fullnoschema": {"remove": frozenset(), "keep": frozenset()},
}

# Top-level `## ` sections removed wholesale (with their subsections).
REMOVE_TOP = {
    "realism guidelines",     # numeric ranges, derivation rules, on-demand generation
    "error handling",
    "example scenarios",      # worked stories = behavioural guidance
}

# An indent-0 section bullet, in EITHER form the generator emits: `- **Purpose**` (bold) or
# `- Purpose:` (plain). Both appear in every domain, and the plain form is the MAJORITY (retail 95 v
# 46, telecom 77 v 39). Matching only the bold form silently passed every plain-form section through
# untouched — i.e. most operations kept their full behavioural contract while the variant claimed to
# have none. The plain alternative is deliberately tight (leading capital, no `*`/`:` inside, ≤40
# chars, nothing after the colon) so it cannot swallow an ordinary prose bullet.
_BULLET = re.compile(r"^- (?:\*\*(.+?)\*\*|([A-Z][^*:\n]{2,40}):?[ \t]*$)")
_SUBHEAD = re.compile(r"^(#{4,6})\s+(.*\S)")   # `#### Derived fields`
_HEAD = re.compile(r"^(#{1,3})\s+(.*\S)")      # `## Section`, `### /op POST`


def _norm(label: str) -> str:
    """Section label → match key. Strips trailing punctuation and collapses whitespace."""
    return re.sub(r"\s+", " ", label.strip().rstrip(":").strip()).lower()


def strip_skill(text: str, level: str = "minskill",
                schema_path: Path | None = None) -> tuple[str, dict[str, list[str]]]:
    """Filter SKILL.md down to ``level`` (see ``LEVELS``). Returns ``(new_text, {"removed": [...],
    "kept": [...], "unclassified": [...]})``.

    Line-oriented on purpose: a markdown parse would re-render the file and make the diff against
    the parent skill unreadable, and an unreadable diff cannot be audited.
    """
    if level not in LEVELS:
        raise ValueError(f"unknown level {level!r}; expected one of {sorted(LEVELS)}")
    # A body-replacing level (`nullskill`) is not a filter: keeping the H1 and dropping everything
    # after it is the whole transform, so it short-circuits before the section machinery. Reported as
    # one removal ("<body>") rather than a section list, since no section survived to classify.
    if "body" in LEVELS[level]:
        fm = re.match(r"\A---\n.*?\n---\n", text, re.S)
        h1 = re.search(r"^# .*$", text, re.M)
        out = (fm.group(0) if fm else "") + "\n" + ((h1.group(0) + "\n\n") if h1 else "")
        body = LEVELS[level]["body"]
        if "{collections}" in body:
            # Lift the collection list off the parent's `Collections: a, b, c.` line, or off
            # schema.json's top-level keys if the parent has no such line. Derived, never
            # hand-written per domain, so the list cannot drift from the skill this ablates.
            m = re.search(r"^Collections:\s*(.+?)\.?\s*$", text, re.M)
            names = m.group(1).strip() if m else ""
            if not names and schema_path is not None and schema_path.is_file():
                try:
                    import json
                    sch = json.loads(schema_path.read_text())
                    keys = list((sch.get("properties") or sch).keys())
                    names = ", ".join(k for k in keys if not k.startswith("$"))
                except Exception:  # noqa: BLE001 — fall through to the no-list sentence
                    names = ""
            # No list available: drop the CLAUSE and fix the pronoun, or the body reads
            # "Simulate this API. Their shapes are defined in schema.json." with no antecedent.
            body = (body.replace("{collections}", names) if names else
                    "Simulate this API. Collection shapes are defined in `schema.json`.\n")
        return out + body, {"removed": ["<body>"], "kept": ["<front matter>", "<title>", "<collections>"],
                            "unclassified": []}
    REMOVE, KEEP = LEVELS[level]["remove"], LEVELS[level]["keep"]
    out: list[str] = []
    seen = {"removed": [], "kept": [], "unclassified": []}
    # `skip` is the state machine: which construct we are dropping, so we know what ends it.
    skip: str | None = None   # None | "bullet" | "sub" | "top"
    skip_depth = 0

    for line in text.splitlines(keepends=True):
        head = _HEAD.match(line)
        sub = _SUBHEAD.match(line)
        bullet = _BULLET.match(line)

        # A `#`-`###` heading normally ends every skip: it opens a new operation or top-level
        # section. The exception is a heading DEEPER than a removed top-level section — e.g.
        # `### Derivation Rules` under `## Realism Guidelines` — which is part of what we removed
        # and must stay skipped. Only a heading at the same or shallower level ends a `top` skip.
        if head:
            level, label = len(head.group(1)), _norm(head.group(2))
            if skip == "top" and level > skip_depth:
                seen["removed"].append(head.group(2).strip())
                continue
            if level == 2 and label in REMOVE_TOP:
                seen["removed"].append(head.group(2).strip())
                skip, skip_depth = "top", 2
                continue
            skip, skip_depth = None, 0
            out.append(line)
            continue

        # A `####`+ subheading ends a bullet skip, and ends a `top` skip only at a shallower depth.
        if sub:
            level, label = len(sub.group(1)), _norm(sub.group(2))
            if skip == "top" and level > skip_depth:
                continue                      # subsection of a removed top-level section
            if label in REMOVE:
                seen["removed"].append(sub.group(2).strip())
                skip, skip_depth = "sub", level
                continue
            if label in KEEP:
                seen["kept"].append(sub.group(2).strip())
            else:
                seen["unclassified"].append(sub.group(2).strip())
            skip, skip_depth = None, 0
            out.append(line)
            continue

        if skip == "top":
            continue

        # An indent-0 section bullet (bold or plain) opens a new section and so ends any prior skip.
        if bullet:
            raw = (bullet.group(1) or bullet.group(2)).strip()   # group 1 = bold, 2 = plain
            label = _norm(raw)
            if label in REMOVE:
                seen["removed"].append(raw)
                skip, skip_depth = "bullet", 0
                continue
            if label in KEEP:
                seen["kept"].append(raw)
            else:
                seen["unclassified"].append(raw)
            skip, skip_depth = None, 0
            out.append(line)
            continue

        if skip in ("bullet", "sub"):
            continue
        out.append(line)

    # Collapse the 3+ blank runs the cuts leave behind. Cosmetic, but the variant is read by hand
    # when auditing, and a file that is half whitespace does not get read.
    return re.sub(r"\n{3,}", "\n\n", "".join(out)), seen


# Ablations live INSIDE the parent they were cut from: `<parent>/ablations/<parent>-<level>/`.
# They are not independent skills — each is a mechanical filter of one specific parent GENERATION,
# and comparable only to siblings from that same draw. Flat siblings could not express that: a
# regenerated parent left stale ablations beside it as equal peers, and nothing on disk said they
# no longer descended from it. Nesting makes the descent structural.
#
# The leaf keeps the FULL skill name rather than just the level, so name↔directory identity holds
# and every `skill:` config field, `artifacts/taubench/<skill>/` path and `eval-skills/<skill>/`
# overlay keeps working unchanged. The harness resolves it via `SkillRegistry.skill_dir`.
#
# The parent is addressed by its GENERATION directory (`tau2-retail_260906-095804/`), not
# through the `tau2-retail` symlink that names the active one. Two reasons:
#
#   1. The written path must be pinned. Writing through the symlink lands in whichever generation is
#      active at write time; repoint it afterwards (a rollback, another regeneration) and the
#      ablations are stranded in a generation nothing resolves to, while the name now means a
#      different draw. The ablation claim is "same parent, thinner contract" — it is void if which
#      parent is a function of when you looked.
#   2. The reported path must NAME the generation, so a run's provenance says which draw it scored.
_ABLATIONS_DIR = "ablations"

#: Mirrors ``GENERATION_SEP`` in the harness's ``skills/generation/naming.py``.
_GENERATION_SEP = "_"
#: Match the STAMP SHAPE, not just the separator: `_archive/` contains `_` and is not a generation.
_GEN_SUFFIX_RE = re.compile(rf"{re.escape(_GENERATION_SEP)}\d{{6}}-\d{{6}}$")


def _generation_of(path: Path) -> Path:
    """The concrete generation directory behind ``path``, collapsing one symlink level.

    Kept local rather than imported from ``store.py`` so this script stays runnable standalone
    (it is invoked by path from the harness repo and from shell scripts); the two are one line
    each and asserted equivalent in ``store.py``'s self-check.
    """
    if path.is_symlink():
        target = os.readlink(path)
        return path.parent / target if not os.path.isabs(target) else Path(target)
    return path


def skill_name_of(parent: Path) -> str:
    """The flat SKILL NAME of a parent directory, with any generation stamp removed.

    ``tau2-retail_260906-095804`` → ``tau2-retail``. The variant's name is built from this, not
    from the directory name: a leaf of ``tau2-retail_260906-095804-minskill`` would be an
    invalid Agent Skills name (the sanitizer forbids ``@``), would not match any `skill:` config
    field, `eval-skills/` overlay or `artifacts/taubench/` path, and would change on every
    regeneration — so every condition's identity would move with its parent's timestamp.
    """
    m = _GEN_SUFFIX_RE.search(parent.name)
    return parent.name[: m.start()] if m else parent.name


def ablation_dir(parent: Path, level: str) -> Path:
    """Where ``level``'s variant of ``parent`` is written: INSIDE the parent's generation.

    ``tau2-retail_<stamp>/ablations/tau2-retail-minskill/``. An ablation is a mechanical filter of
    one specific parent draw, not an independently generated skill -- nesting it inside that draw
    is what says so on disk. Regenerate the parent and its ablations are visibly inside the thing
    that changed; they never sit beside a fresh parent as equal peers.

    The leaf keeps the FLAT skill name, so every config `skill:` field, `eval-skills/<name>/` and
    `artifacts/taubench/<name>/` keeps working -- only the enclosing generation carries a stamp.
    """
    return parent / _ABLATIONS_DIR / f"{skill_name_of(parent)}-{level}"


# The parent's front-matter `name:` must be rewritten or the harness bakes the variant under the
# parent's name and the two conditions silently become one.
def _retitle(text: str, new_name: str) -> str:
    return re.sub(
        r"^(---\nname:\s*)(\S+)",
        lambda m: m.group(1) + new_name,
        text,
        count=1,
        flags=re.MULTILINE,
    )


def build(src: Path, *, check: bool, level: str = "minskill") -> int:
    if not (src / "SKILL.md").is_file():
        print(f"error: no SKILL.md in {src}", file=sys.stderr)
        return 1
    # Collapse the active-generation symlink to the generation it points at, so the variant is
    # written INTO that generation and the printed path names it. Passing `skills-store/tau2-retail`
    # (the alias) is the normal, convenient thing to do; this makes it mean the same as passing the
    # stamped directory, rather than silently depending on when it was run.
    src = _generation_of(src)
    dst = ablation_dir(src, level)
    original = (src / "SKILL.md").read_text()
    stripped, seen = strip_skill(original, level, schema_path=src / "schema.json")
    # The FLAT name, never `dst.name`: the directory carries a generation stamp and `@` is not a
    # valid Agent Skills name (nor does it match any config `skill:` field or eval overlay).
    stripped = _retitle(stripped, skill_name_of(dst))

    def _tally(key: str) -> str:
        from collections import Counter
        c = Counter(seen[key])
        return ", ".join(f"{k} x{v}" if v > 1 else k for k, v in sorted(c.items())) or "(none)"

    # Report the GENERATION the variant was cut from, not just the skill name: regenerate the parent
    # and the same command produces a different bundle, so "tau2-retail → tau2-retail-minskill"
    # alone cannot tell two runs apart. `src.name` is the stamped directory once the symlink is
    # collapsed; it degrades to the plain name for an unstamped store.
    print(f"{skill_name_of(src)} → {dst.name}   (from generation: {src.name})")
    print(f"  SKILL.md  {len(original):>7,} → {len(stripped):>7,} bytes "
          f"({100 * (1 - len(stripped) / len(original)):.0f}% removed)")
    print(f"  REMOVED   {_tally('removed')}")
    print(f"  KEPT      {_tally('kept')}")
    if seen["unclassified"]:
        print(f"  ⚠️  UNCLASSIFIED (kept — classify in REMOVE/KEEP if behavioural): {_tally('unclassified')}")

    others = sorted(p for p in src.iterdir() if p.is_file() and p.name != "SKILL.md")
    if check:
        print(f"  would copy verbatim: {', '.join(p.name for p in others)}")
        return 0

    dst.mkdir(parents=True, exist_ok=True)
    (dst / "SKILL.md").write_text(stripped)
    for p in others:
        shutil.copy2(p, dst / p.name)

    # Verify the copy rather than trust shutil: if schema.json or db.json differ by even a byte, the
    # two conditions are not running the same world and the comparison is void.
    bad = [p.name for p in others if not filecmp.cmp(p, dst / p.name, shallow=False)]
    if bad:
        print(f"  ❌ copy mismatch: {bad}", file=sys.stderr)
        return 1
    digest = hashlib.sha256((dst / "SKILL.md").read_bytes()).hexdigest()[:12]
    print(f"  wrote {dst}  ({len(others)} files copied verbatim, SKILL.md sha256:{digest})")
    return 0


# --- self-check ------------------------------------------------------------------------------------

SAMPLE = """---
name: tau2-demo
description: demo
---

# Demo API Simulation

## Core Principles

- Impersonate the API.

## Session State Management

Collections: users, orders.

## Realism Guidelines

Preserve IDs once created.

### Numeric Ranges and Ordering
- `Item.price`: 5 to 2000.

### Derivation Rules
- `Order.diff` = sum(a) - sum(b).

## API Operation Simulation

### /get_order POST

- **Purpose**
  - Read one `Order`.

- **Inputs**
  - **Required**
    - `order_id` (`string`)

- **Store access**
  - Read from collection: `orders`

- **Response shape**
  - Return `returns` object with:
    - `order_id`

- **Errors**
  - **When** `order_id` is missing
    - Return an error.

- **Idempotency**
  - Read-only operation.

#### Derived fields
- `returns.cancel_reason` — use store value else `null`.

### /calculate POST

- **Purpose**
  - Evaluate an expression.

- **Novel Section**
  - something a future domain adds.

### /modify_order POST

- Purpose:
  - Modify an `Order`.

- Inputs
  - Required:
    - `order_id`

- Store access
  - Write:
    - `orders` by `order_id`

- Request validation and business rules
  - when `order_id` is unknown, return an error

- State changes
  - set `status` to `"modified"`

- Response construction rules
  - echo the updated order
"""


def self_check() -> None:
    new, seen = strip_skill(SAMPLE)

    # Behavioural sections and their bodies are gone.
    for gone in ("**Errors**", "**Idempotency**", "#### Derived fields",
                 "Realism Guidelines", "Derivation Rules", "Numeric Ranges",
                 "order_id` is missing", "Read-only operation", "sum(a) - sum(b)",
                 "cancel_reason", "Preserve IDs"):
        assert gone not in new, f"not removed: {gone!r}"

    # Shape sections and their bodies survive.
    for kept in ("**Purpose**", "**Inputs**", "**Store access**", "**Response shape**",
                 "`order_id` (`string`)", "Read from collection", "Read one `Order`",
                 "## Core Principles", "## API Operation Simulation"):
        assert kept in new, f"wrongly removed: {kept!r}"

    # Headings the 2026-10 retail generations emit (tau2-retail_261001-103225, _261020-165700).
    # Unlisted, they were all KEPT as unclassified — so both ablations still carried the write
    # rules, validation and response recipe they claim to remove (minskill cut 46%, not 58%).
    gen10 = SAMPLE.split("## API Operation Simulation")[0] + """## API Operation Simulation

### /exchange POST

- **Purpose**
  - Request an exchange.

- **Required inputs**
  - `order_id`

- **Optional inputs**
  - none

- **Store reads**
  - Read `orders` by `order_id`.

- **Caller expectations**
  - explain the exchange first

- **Input validation / when-clauses**
  - `item_ids` and `new_item_ids` must have the same length.

- **Preconditions from stored data**
  - the order must be delivered

- **Behavior / when-clauses**
  - When the order is `pending`, update `orders.address`.

- **State-change rules**
  - set `status` to `"exchange requested"`

- **Store writes**
  - `exchange_items` = request `item_ids`

- **Price difference handling**
  - `new_total` - `old_total`

- **Response assembly**
  - join `items` by `item_id`
"""
    behaviour_10 = ("must have the same length", "the order must be delivered",
                    "update `orders.address`", '"exchange requested"', "= request `item_ids`",
                    "`new_total` - `old_total`", "join `items` by `item_id`", "explain the exchange")
    for lvl in ("minskill", "bareskill"):
        out, seen10 = strip_skill(gen10, lvl)
        left = [u for u in seen10["unclassified"] if u in gen10.split("### /exchange")[1]]
        assert not left, (lvl, left)
        for gone in behaviour_10:
            assert gone not in out, f"{lvl} kept behaviour: {gone!r}"
        assert "Read `orders` by `order_id`." in out, f"{lvl} cut the routing"
        assert ("**Required inputs**" in out) == (lvl == "minskill"), f"{lvl}: inputs are shape"
    print("ok  the 2026-10 generation headings are classified: behaviour cut, shape and routing kept")

    # The telecom generation (tau2-telecom_261021-141038) phrases one response instance as
    # `Concrete success response example`. Unlisted, it was kept as unclassified — so bareskill,
    # which claims to cut all shape, still carried a filled-in response.
    tel = SAMPLE.split("## API Operation Simulation")[0] + """## API Operation Simulation

### /get_line GET

- **Purpose**
  - Read one line.

- **Store access**
  - Read `lines` by `line_id`.

- **Concrete success response example**
  - `{"line_id": "L1001", "status": "Active"}`
"""
    for lvl in ("minskill", "bareskill"):
        out, seen_t = strip_skill(tel, lvl)
        assert "Concrete success response example" not in seen_t["unclassified"], (lvl, seen_t)
        assert ('"L1001"' in out) == (lvl == "minskill"), f"{lvl}: a response example is shape"
    print("ok  the telecom response-example heading is classified as shape")

    # Operation headings all survive — the ablation removes contract detail, not operations.
    assert new.count("### /") == 3, f"lost an operation heading: {new.count(chr(35)*3)}"
    assert "/calculate POST" in new and "Evaluate an expression" in new

    # An unrecognized section is KEPT and reported, never silently dropped.
    assert "**Novel Section**" in new, "unclassified section was dropped"
    assert "Novel Section" in seen["unclassified"], seen["unclassified"]

    # A removed `#### sub` must not swallow the operation that follows it.
    assert new.index("### /calculate") > new.index("### /get_order")

    # Front matter is rewritten, or the harness bakes the variant over the parent.
    assert "name: tau2-demo-minskill" in _retitle(new, "tau2-demo-minskill")

    # Every declared label is classified exactly once, so remove/keep cannot both claim one.
    for lvl, sets in LEVELS.items():
        if "body" in sets:      # a body-replacing level classifies no sections
            continue
        assert not (sets["remove"] & sets["keep"]), (lvl, sets["remove"] & sets["keep"])

    assert len(new) < len(SAMPLE), "nothing was removed at all"
    print("ok  strip_skill removes behaviour, keeps shape, preserves operations")
    print("ok  unclassified sections are kept and reported")
    print("ok  front matter is retitled")

    # --- bareskill: strictly more removed than minskill, but the routing survives -----------------
    bare, bseen = strip_skill(SAMPLE, "bareskill")
    assert len(bare) < len(new), "bareskill removed no more than minskill"
    # Shape goes: the agent reads api.json / schema.json for that, so it is not skill-unique.
    assert "**Inputs**" not in bare and "**Response shape**" not in bare, "shape survived bareskill"
    # Routing stays, or the variant cannot map a call to a collection at all — which would make it
    # `spec_only` with a store, not a one-variable ablation of the contract.
    assert "**Purpose**" in bare and "**Store access**" in bare, "routing was cut from bareskill"
    assert bare.count("### /") == 3, f"bareskill lost an operation: {bare.count(chr(35)*3)}"
    assert "Inputs" in bseen["removed"] and "Response shape" in bseen["removed"], bseen["removed"]
    # Behaviour removed at BOTH levels — bareskill is a superset of minskill's cut, never a
    # different cut, so the two rows of the table are nested rather than merely adjacent.
    assert set(seen["removed"]) <= set(bseen["removed"]), (
        f"not nested: minskill cut {set(seen['removed']) - set(bseen['removed'])} that bareskill kept")
    print("ok  bareskill cuts shape too, keeps routing, and nests minskill's cut")

    # --- the PLAIN bullet form (`- X:`, no bold) ----------------------------------------------------
    # The generator emits both forms, and the plain one is the MAJORITY in every domain. Matching only
    # bold let every plain-form section through untouched: `/modify_order` below kept its validation
    # rules, state transitions and response recipe while the variant claimed to have no contract. The
    # self-check passed throughout, because SAMPLE was all-bold — so the sample now carries both.
    for lvl in ("minskill", "bareskill"):
        got, s = strip_skill(SAMPLE, lvl)
        blk = got[got.index("### /modify_order"):]
        for gone in ("Request validation and business rules", "State changes",
                     "Response construction rules"):
            assert gone not in blk, f"{lvl}: plain-form behaviour survived: {gone!r}"
        assert "when `order_id` is unknown" not in blk, f"{lvl}: plain-form rule BODY survived"
        assert 'set `status`' not in blk, f"{lvl}: plain-form state change survived"
        # Routing survives in both, in plain form as in bold.
        assert "Purpose" in blk and "Store access" in blk, f"{lvl}: plain-form routing was cut"
        # Every plain-form section label in /modify_order is classified. Scoped to that operation:
        # `Impersonate the API.` under `## Core Principles` is ordinary prose that the plain pattern
        # also matches, and reporting it as unclassified-but-kept is the correct conservative
        # behaviour — an unknown bullet is never dropped.
        for lbl in ("Request validation and business rules", "State changes",
                    "Response construction rules", "Store access", "Purpose"):
            assert lbl not in s["unclassified"], f"{lvl}: {lbl!r} fell through unclassified"
    # And the shape section is cut at bareskill in the plain form too.
    bare_plain = strip_skill(SAMPLE, "bareskill")[0]
    assert "- Inputs" not in bare_plain, "bareskill kept plain-form Inputs"
    print("ok  plain-form sections (`- X:`) are classified, not passed through")

    # --- nullskill: the floor ----------------------------------------------------------------------
    nul, nseen = strip_skill(SAMPLE, "nullskill")
    assert nul.startswith("---\nname: tau2-demo"), "front matter lost — the harness bakes by name"
    assert "# Demo API Simulation" in nul, "H1 lost"
    assert "schema.json" in nul, "schema pointer lost — that would add a retrieval confound"
    # The collection list must survive: the system prompt documents the state_* tools but never says
    # which stores exist, so without it the agent has to discover them by deliberately failing a call.
    # That exploration is not the variable under test.
    assert "orders" in nul and "users" in nul, f"collection list lost from nullskill: {nul!r}"
    # Fallback: a parent with no `Collections:` line must still yield a grammatical body — an earlier
    # version dropped the clause and left "Simulate this API. Their shapes are..." with no antecedent.
    no_list = strip_skill(SAMPLE.replace("Collections: users, orders.", ""), "nullskill")[0]
    assert "Their shapes" not in no_list, f"dangling pronoun in the no-list fallback: {no_list!r}"
    assert "schema.json" in no_list, "fallback lost the schema pointer"
    # Every operation and every contract section is gone; only front matter + title + one line remain.
    assert "### /" not in nul, "an operation survived nullskill"
    for gone in ("Purpose", "Store access", "Inputs", "Response shape", "Core Principles"):
        assert gone not in nul, f"nullskill kept {gone!r}"
    assert len(nul) < len(bare) // 2, f"nullskill ({len(nul)}) not much smaller than bareskill ({len(bare)})"
    assert nseen["removed"] == ["<body>"], nseen
    print("ok  nullskill keeps front matter + title + schema pointer, drops every operation")

    # --- layout: ablations nest under the parent, leaf keeps the full skill name ------------------
    # The leaf name IS the skill name: the harness resolves a flat name to this dir, and the eval
    # side keys `eval-skills/<skill>/` and `artifacts/taubench/<skill>/` off the same string. A leaf
    # of just `minskill` would break all three.
    p = Path("/store/tau2-retail")
    for lvl in LEVELS:
        d = ablation_dir(p, lvl)
        assert d.name == f"tau2-retail-{lvl}", d
        assert d.parent.name == _ABLATIONS_DIR, d
        assert d.parent.parent == p, d
    # Never a sibling of the parent — that was the old flat layout this replaces.
    assert ablation_dir(p, "minskill").parent.parent == p, "ablation escaped its parent"
    print("ok  ablations nest under the parent, leaf keeps the full skill name")

    # --- a STAMPED parent: the leaf name comes from the skill, never the directory ----------------
    # The harness publishes generations as `<name>_<stamp>/`. Deriving the leaf from `parent.name`
    # produced `tau2-retail_260906-095804-minskill`: an invalid Agent Skills name (`@` cannot
    # survive the sanitizer), matching no `skill:` config field or eval overlay, and DIFFERENT after
    # every regeneration — so each condition's identity would drift with its parent's timestamp.
    gen = Path("/store/tau2-retail_260906-095804")
    assert skill_name_of(gen) == "tau2-retail", skill_name_of(gen)
    assert skill_name_of(Path("/store/tau2-retail")) == "tau2-retail"
    for lvl in LEVELS:
        d = ablation_dir(gen, lvl)
        assert d.name == f"tau2-retail-{lvl}", d
        assert "@" not in d.name, f"generation stamp leaked into the skill name: {d.name}"
        # Inside THAT generation, so the variant is pinned to the parent it was cut from.
        assert d.parent.parent == gen, d
    print("ok  a stamped parent yields an unstamped variant name, pinned to that generation")

    # --- writing resolves the active-generation symlink -------------------------------------------
    # Passing the `<name>` alias must mean the same as passing the stamped dir. Writing THROUGH the
    # symlink would land in whichever generation happened to be active, and a later repoint would
    # strand the ablations in a generation nothing resolves to.
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        store = Path(td)
        g = store / "acme_260906-095804"
        g.mkdir()
        (g / "SKILL.md").write_text(SAMPLE)
        (g / "schema.json").write_text('{"properties": {"users": {}, "orders": {}}}')
        os.symlink(g.name, store / "acme")

        assert _generation_of(store / "acme") == g
        assert _generation_of(g) == g, "a plain generation dir must be returned unchanged"

        rc = build(store / "acme", check=False, level="nullskill")   # via the ALIAS
        assert rc == 0, rc
        written = g / _ABLATIONS_DIR / "acme-nullskill"
        assert written.is_dir(), f"not written into the generation: {sorted(store.rglob('*'))}"
        assert not (store / "acme" / "..").joinpath("acme-nullskill").exists(), "wrote a flat sibling"
        # The variant's own front matter carries the unstamped name, which is what the harness
        # resolves and validates against the directory leaf.
        assert "name: acme-nullskill" in (written / "SKILL.md").read_text()
    print("ok  building via the <name> alias writes into the generation it points at")

    print("\nself-check passed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("skill_dir", nargs="?", help="baked skill dir, e.g. ../simulation-harness/skills-store/tau2-retail")
    ap.add_argument("--level", default="minskill", choices=sorted(LEVELS),
                    help="minskill = drop behaviour, keep shape; bareskill = also drop shape "
                         "(the agent reads api.json/schema.json for that). Default: minskill")
    ap.add_argument("--check", action="store_true", help="report the cut, write nothing")
    ap.add_argument("--self-check", action="store_true", help="run assertions, touch no files")
    a = ap.parse_args()
    if a.self_check:
        self_check()
    elif a.skill_dir:
        sys.exit(build(Path(a.skill_dir), check=a.check, level=a.level))
    else:
        ap.error("pass a skill dir, or --self-check")
