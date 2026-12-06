# simulation-evaluation

Measure how faithfully an **LLM-driven simulation** reproduces a **real** environment: replay
[τ²-bench](https://github.com/sierra-research/tau2-bench) gold actions into both, then diff the final
states (**fidelity**).

This is the **evaluation** half. The **simulation harness** is a separate service
(`github.ibm.com/kaegis/simulation-harness`, IBM-internal); eval talks to it only via **`SIM_MCP_URL`**.

## Prerequisites

- `uv` and `just` (`brew install uv just`), plus `git`.
- An **LLM gateway** (LiteLLM-compatible) — set in `.env` (see step 1):
  `LLM_API_KEY`, `LLM_API_BASE`.
- Access to the **harness repo** — every run needs a running harness.

## Setup

```bash
git clone <this-repo> && cd simulation-evaluation
cp .env.example .env      # set LLM_API_KEY / LLM_API_BASE
just setup                # fetches tau2-bench submodule + builds the uv env
```

## Run a fidelity eval

A fidelity eval replays a skill's τ² gold actions into the **real** env (tau2-bench, in-process) and
the **sim** (harness), reshapes the real end-state into the sim's shape with the skill's
`transform.py`, then diffs them. Each skill has an **eval overlay** in `eval-skills/<skill>/` — the
folder name is the harness skill name (e.g. `tau2-airline`), so the two correspond by name:

- `transform.py` — reshapes a real tau2 state → the sim's `schema.json` shape (what the diff compares)
- `schema.json` — the sim contract (a pinned copy of the harness's)
- `db.json` — the sim seed (produced by `transform.py`; also copied into the harness in step 1)
- `meta.json` — `{"real_tau2_domain": "<airline|retail|…>"}`: which real tau2 env this skill is scored against
- `eval_volatile.json` — optional: fields/stores the diff should ignore

Overlays **ship for the tau2 skills** — nothing to do for those. Skills are discovered by folder (keep
as many as you like); to add one, see [Adding a new skill](#adding-a-new-skill).

### 1. Harness — provision the skill, then start it *(in the harness repo)*

A skill lives in `skills-store/tau2-<domain>/` and needs four files:

| file | comes from |
|------|-----------|
| `SKILL.md`, `api.json` | the **harness** (generated there / from the team) |
| `schema.json`, `db.json` | **this repo** — `eval-skills/tau2-<domain>/` |

```bash
# in the harness repo (airline example):
mkdir -p skills-store/tau2-airline
cp /path/to/simulation-evaluation/eval-skills/tau2-airline/{schema.json,db.json} skills-store/tau2-airline/
# ...also put SKILL.md + api.json there (from the harness/team), then:

make dev-install && make start                          # serves http://localhost:8086
curl -sS -X POST http://localhost:8086/api/v1/simulation/start \
     -H 'content-type: application/json' -d '{"name":"tau2-airline"}'
curl -sS http://localhost:8086/api/v1/simulation        # wait for "status":"ready"
```

### 2. Eval — point at it and run *(in this repo)*

```bash
just harness-grid                # once: one harness per ablation condition (:8086-:8089)
just fid airline one             # replay into real + sim, then diff
```

Results land in `artifacts/taubench/tau2-airline/evals/fidelity/full/<timestamp>/`. Retail/telecom:
swap the domain.

## Two things get measured

They are different measurements, and each has its own configs:

| what | scored? | configs | command |
|---|---|---|---|
| the **agent** | yes, tau2 reward | `configs/runs/*.yaml` | `just exp runs/real <entry>` |
| the **simulation** | fidelity vs real | `configs/fidelity/<domain>.yaml` | `just fid <domain> <entry> [condition]` |

A fidelity run is picked by three things: **domain** (which file), **size** (which entry), and
**condition** (which harness port — `full` by default, or `minimal_skill` / `bare_skill` /
`spec_only`). The condition is not in any config file: the harness fixes it at startup, so each
condition gets its own long-lived process and switching condition is switching URL. See
[docs/references/fidelity-conditions.md](docs/references/fidelity-conditions.md).

## More commands

```bash
just configs                     # list every runnable experiment
just pick                        # fuzzy-pick one (needs fzf)
just harness-grid status         # which conditions are up, and what each is serving
just fid retail ten minimal_skill # one ablation condition
just fid-grid retail ten         # all four conditions, sequentially
just abl-report tau2-retail      # compare them
just exp runs/real smoke         # a real-env benchmark run
just push-db tau2-airline        # (re)load eval's db.json onto the running sim (e.g. after regen-db)
just regen-db tau2-airline       # rebuild db.json from tau2-bench after editing transform.py
just py inspect -d airline       # inspect a tau2 domain (no LLM)
just view_sim airline            # browse SIM runs in τ²'s TUI
```

Run `just` (no args) to list everything. (`push-db`/`regen-db`/`pull-schema` take a **skill** name =
the `eval-skills/` folder = the harness skill name.)

## Adding a new skill

Skills are discovered by folder — one `eval-skills/<skill>/` per harness skill, corresponding by
name, with a `meta.json` naming its real tau2 domain. Keep as many as you like side by side. No code
to edit. Full authoring steps in [`eval-skills/README.md`](eval-skills/README.md).

For the **end-to-end, copy-pasteable sequence** — export the OpenAPI spec, stand up a harness on
another port, generate the skill, build the overlay, and run the eval (worked example: tau2-retail) —
see the **[runbook](docs/runbook/README.md)**.

## Layout

```
src/simulation_evaluation/   # eval + experiment code (tau2_kit)
eval-skills/                 # per-skill overlay (folder = harness skill name): transform.py, schema.json, db.json, meta.json
vendor/tau2-bench/           # submodule — τ²-bench (code + real domain data)
configs/runs/                # AGENT benchmark registries (real.yaml, sim.yaml)
configs/fidelity/            # SIMULATION fidelity registries — one file per domain
docs/                        # plans, snapshots, notes
```

See [CLAUDE.md](CLAUDE.md) for the research-to-implementation workflow.
