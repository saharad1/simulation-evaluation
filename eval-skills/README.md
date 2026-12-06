# eval-skills — evaluation overlay, one folder per skill

The **evaluation-side** companion to each simulation skill. This repo evaluates
a running simulation harness (reached only via `SIM_MCP_URL`); the harness owns
the *simulation* bundle (`SKILL.md`, `api.json`, `db.json`, `scenarios.json`).
The files here are everything the **fidelity evaluation** needs, kept local so
eval depends on nothing from the harness's filesystem.

**One folder per skill**, and the folder name **is the harness skill name** — that's how the two
correspond (`eval-skills/tau2-airline/` ↔ harness skill `tau2-airline`). Skills are discovered by
folder (any dir with a `transform.py`), so you can keep as many as you like side by side —
`tau2-airline`, `tau2-airline-v2`, … — without touching any code. There is no hardcoded skill list.

> **Ablations are flat here, nested there.** In the harness store an ablated variant lives *inside*
> the parent it was cut from (`skills-store/tau2-retail/ablations/tau2-retail-minskill/`), because it
> is a mechanical filter of one parent *generation* and only comparable to siblings from that same
> draw. Its directory leaf is still the full skill name, so **names stay flat identifiers** and this
> overlay stays one flat folder per skill (`eval-skills/tau2-retail-minskill/`). Only the store's
> internal layout nests — `scripts/skill_store.py:skill_dir` resolves a name to its directory.

## What each file is — and who owns it

| File | Owner | Edit here? |
|------|-------|-----------|
| `transform.py` | **eval** — maps a real tau2 state into the sim `schema.json` shape (`transform_db`) | ✅ yes |
| `eval_volatile.json` | **eval** — volatile fields + `_derived_stores` the diff ignores | ✅ yes |
| `db.json` | **eval** — the sim seed, **produced** by `transform.py` from the real tau2 DB (committed) | ⚙️ don't hand-edit — rebuild via `just regen-db` |
| `schema.json` | **harness** — the shared contract; this is a **pinned copy** | ❌ no — see below |
| `meta.json` | **eval** — `{"real_tau2_domain": "<airline\|retail\|…>"}`: which real tau2 env this skill is scored against | ✅ yes (one line) |

`meta.json` is what lets many skills share one real domain — `tau2-airline` and `tau2-airline-v2`
both set `{"real_tau2_domain": "airline"}`, so eval knows to replay the real **airline** env for either.

Two artifacts cross the eval↔harness boundary, in opposite directions:
`schema.json` is **harness→eval** (harness generates it, eval pins a copy), and
`db.json` is **eval→harness** (eval produces it, the harness is seeded from it).

## The `schema.json` rule

`schema.json` is generated and owned by the harness. The copy here is a
**pinned snapshot** so eval can read `x-primary-key` without depending on the
harness's files. **Do not hand-edit it.** Refresh it from a running harness
(the named domain's skill must be the active/ready sim):

```bash
just pull-schema airline    # GET /simulation/schema → eval-skills/tau2-airline/schema.json
```

This deliberate manual refresh is the accepted trade-off (see
`docs/plans/15-eval-harness-service-boundary.md`).

## The `db.json` rule

`db.json` is the **sim seed** — the real tau2 domain DB reshaped into the sim
schema by *this skill's* `transform.py` (it even *derives* stores the raw DB
lacks, e.g. airline's `airports`/`passengers`/`payments`). It is **eval-produced
and committed** alongside `transform.py`, so a fresh clone has it and `push-db`
works with no build step. It's reproducible from `transform.py` + the tau2-bench
data, so **`regen-db` is maintenance-only** — run it (and commit the result) when
you change `transform.py`:

```bash
just regen-db airline      # rebuild eval-skills/tau2-airline/db.json after editing transform.py
just push-db  airline      # PUT it to the running harness (/simulation/database), schema-validated
```

The harness skill stays **independent** — it keeps its own (toy) DB. `push-db`
loads eval's committed seed into the *running* sim at experiment time, so the
harness serves the data your `transform.py` targets, and eval never touches the
harness's files.

## Adding a new skill (authoring flow)

The existing skills already ship their overlay — you only do this for a **new** skill. There's **no
code to edit** (skills are discovered by folder). Authoring `transform.py` is **manual** for now: the
automated `gen-eval-skill` path is **paused** (its drafts weren't reliable — schema-valid ≠
semantically correct). The paused generator is kept at `archive/paused-transform-gen/` for later.

Say the harness skill is named `tau2-airline-v2` (a variant of the real **airline** domain):

1. **Harness**: create + start the skill so `tau2-airline-v2` is the active/ready sim.
2. **Eval**: `just pull-schema tau2-airline-v2` → creates `eval-skills/tau2-airline-v2/` with the
   harness's `schema.json` (the contract).
3. Add `eval-skills/tau2-airline-v2/meta.json` = `{"real_tau2_domain": "airline"}` (which real env to score against).
4. **Author `transform.py` by hand** against that `schema.json` + the real tau2 DB
   (`vendor/tau2-bench/data/tau2/domains/airline/db.{json,toml}`). The Claude Code / chat UI works
   well — hand it the schema + the real DB and let it explore and write the transform.
5. `just regen-db tau2-airline-v2` → runs your transform on the real DB → `db.json`. **Check the
   store counts are sane** (no un-collapsed blow-ups). Add `eval_volatile.json` by hand if needed.
6. `just push-db tau2-airline-v2` → load `db.json` into the running harness (with `tau2-airline-v2` active).
7. Add a `fidelity_<name>` entry in `configs/evals/` with `skill: tau2-airline-v2`, then `just exp …`.

So: **pull-schema → meta.json → hand-author transform.py → regen-db → push-db → run.** The recipes and
configs all key by the **skill (folder) name**; `meta.json` supplies the real tau2 domain.

> The eval refuses to run if the harness's *active* skill name doesn't match the skill you're
> evaluating — so a wrong/stale active skill fails loudly instead of producing `nan`.
