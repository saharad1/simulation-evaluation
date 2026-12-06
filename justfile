# justfile for tau2_kit — https://just.systems
#
# TWO things get measured here, and they are different measurements:
#
#   the AGENT       scored against tau2 reward       configs/runs/*.yaml    → just exp
#   the SIMULATION  gold-action replay, real vs sim  configs/fidelity/*.yaml → just fid
#
#   just exp runs/real airline_full        # agent benchmark (entry in configs/runs/real.yaml)
#   just exp runs/real                     # every entry in that file
#   just exp runs/real smoke --dry-run     # flags (--dry-run/--keep-going) pass through to launch
#
#   just harness-grid                      # ONCE: the harness processes the conditions need
#   just fid retail fixed                  # simulation fidelity, the method
#   just fid retail fixed minimal_skill    # THE ablation — contract stripped, store kept
#   just fid-grid retail fixed             # every condition, sequentially
#
#   just configs                           # every experiment that exists, as runnable lines
#   just pick                              # fuzzy-pick one when you don't recall the id (needs fzf)
#
# A config file holds a shared `defaults:` block plus one entry per experiment; an entry is merged
# over the defaults and only says what makes it different. You type the stem — the recipe owns the
# path and the .yaml. You never type configs/…/….yaml by hand.
#
# The simulation harness is a SEPARATE service (its own repo). `just harness-grid` starts one
# process per condition there; eval reaches them only over HTTP. See docs/plans/15 and
# docs/references/fidelity-conditions.md.
#
# Commands run in the repo's uv env (.venv); `just setup` bootstraps it. `just py <subcommand> …`
# is the escape hatch.

set shell := ["bash", "-c"]

py := "uv run --extra explore python -m simulation_evaluation.tau2_kit"
# Resolve a skill NAME to its eval overlay dir. The overlay tree mirrors skills-store: a stamped
# generation dir per draw, ablations nested inside it. Never join `eval-skills/<name>` by hand.
overlay := "uv run --extra explore python -m simulation_evaluation.tau2_kit.eval.state_transform"

# Default sim-harness endpoint for sim/fidelity runs; override by setting it in your shell.
export SIM_MCP_URL := env_var_or_default("SIM_MCP_URL", "http://localhost:8086/mcp/sse")

# List recipes
default:
    @just --list --unsorted

# The simulation harness is a SEPARATE service — run it from its own repo and point
# SIM_MCP_URL at it. One-time bootstrap for a fresh clone: fetch the tau2-bench
# submodule + sync this repo's uv env. Prereqs: just, uv, git.
setup:
    #!/usr/bin/env bash
    set -euo pipefail
    for t in uv git; do command -v "$t" >/dev/null || { echo "[setup] missing prerequisite: $t — see README.md"; exit 1; }; done
    [ -f .env ] || echo "[setup] ⚠ no .env yet — 'cp .env.example .env' and set LLM_API_KEY/LLM_API_BASE."
    echo "[setup] submodule (vendor/tau2-bench)…"
    git submodule update --init --recursive
    echo "[setup] repo uv env (.venv, incl. explore extra + editable tau2)…"
    uv sync --extra explore
    echo "[setup] done. Start the simulation harness from its own repo, set SIM_MCP_URL, then run 'just exp …'."

# Run experiment(s): just exp runs/real smoke  (omit id → whole file; flags like --dry-run pass through)
exp name *args:
    #!/usr/bin/env bash
    set -euo pipefail
    set -- {{args}}
    # First positional is the experiment id, but only if it isn't a flag (so `just exp runs/real --dry-run` works).
    ids=""
    if [ $# -gt 0 ] && [ "${1#-}" = "$1" ]; then ids="$1"; shift; fi
    if [ -n "$ids" ]; then
        {{py}} launch --config "configs/{{name}}.yaml" --ids "$ids" "$@"
    else
        {{py}} launch --config "configs/{{name}}.yaml" "$@"
    fi

# Fuzzy-pick an experiment (across runs/ + fidelity/) and run it; flags pass through. Needs fzf.
pick *args:
    #!/usr/bin/env bash
    set -euo pipefail
    sel=$(grep -rHnE '^[A-Za-z0-9_]+:[[:space:]]*$' configs/runs configs/fidelity 2>/dev/null \
        | grep -v ':defaults:' \
        | sed -E 's|^(configs/(.+)\.yaml):[0-9]+:([A-Za-z0-9_]+):.*$|\2 \3\t\1\t\3|' \
        | fzf --with-nth=1 -d "\t" --prompt="experiment> ")
    [ -n "$sel" ] || exit 0
    IFS=$'\t' read -r _disp cfg id <<<"$sel"
    echo "[pick] launch --config $cfg --ids $id {{args}}"
    {{py}} launch --config "$cfg" --ids "$id" {{args}}

# List every experiment as a ready-to-run line. Fidelity rows print as `just fid` (the condition is
# an argument there, so `just exp` would silently run them against whatever harness is ambient).
configs:
    #!/usr/bin/env bash
    set -uo pipefail
    echo "# AGENT benchmark — scored, seeds/trials apply"
    grep -rHnE '^[A-Za-z0-9_]+:[[:space:]]*$' configs/runs 2>/dev/null | grep -v ':defaults:' \
        | sed -E 's|^configs/(.+)\.yaml:[0-9]+:([A-Za-z0-9_]+):.*$|\1\t\2|' \
        | awk -F'\t' '{printf "  just exp %-14s %s\n", $1, $2}'
    echo
    echo "# SIMULATION fidelity — add a condition: $(scripts/harness_grid.sh conditions | paste -sd'|' - | sed 's/|/ | /g') (default: full)"
    grep -rHnE '^[A-Za-z0-9_]+:[[:space:]]*$' configs/fidelity 2>/dev/null | grep -v ':defaults:' \
        | sed -E 's|^configs/fidelity/(.+)\.yaml:[0-9]+:([A-Za-z0-9_]+):.*$|\1\t\2|' \
        | awk -F'\t' '{printf "  just fid %-10s %s\n", $1, $2}'

# MAINTENANCE: rebuild the committed seed db.json for <skill> (or all) after you change its transform.py.
# db.json is eval-produced (real tau2 DB → sim-schema via transform.py) and committed in eval-skills/;
# rebuild only when transform.py changes, then commit. The real tau2 domain comes from the skill's meta.json.
regen-db skill="all":
    #!/usr/bin/env bash
    set -euo pipefail
    gen() {
        local s="$1"
        local ov; ov=$({{overlay}} "$s")
        local dom; dom=$(python3 -c "import json;d=json.load(open('$ov/meta.json'));print(d.get('real_tau2_domain') or d['domain'])")
        local src="vendor/tau2-bench/data/tau2/domains/$dom/db.json"
        [ -f "$src" ] || src="vendor/tau2-bench/data/tau2/domains/$dom/db.toml"
        [ -f "$src" ] || { echo "[regen-db] no source DB for domain '$dom' (skill '$s')"; exit 1; }
        # Overlays disagree on the source flag: airline's transform takes --in, retail's and
        # telecom's take --db. Try --in, fall back to --db, so a new overlay works whichever
        # sibling it was copied from. Only the flag differs; both mean "the real tau2 source db".
        # --schema is passed explicitly: every transform defaults it to a bare "schema.json",
        # which only resolves when run from inside the overlay folder, not from the repo root.
        local t="$ov/transform.py" out="$ov/db.json" sch="$ov/schema.json"
        uv run python "$t" full --in "$src" --schema "$sch" --out "$out" 2>/dev/null \
            || uv run python "$t" full --db "$src" --schema "$sch" --out "$out"
        echo "[regen-db] $s (real domain $dom) → $out"
    }
    if [ "{{skill}}" = "all" ]; then
        for s in $({{overlay}} --list); do gen "$s"; done
    else gen "{{skill}}"; fi

# Attach an ALREADY-ESTABLISHED skill to the running harness and seed it — the steady-state domain
# swap for sequential fidelity on a SINGLE harness (no second port/process). HTTP-only via SIM_MCP_URL;
# NEVER generates (skill creation is a separate pipeline that runs on the harness). Requires the skill
# on BOTH sides — baked in the harness skills-store (POST /simulation/start → 404 if not) AND present as
# an eval overlay here (eval-skills/<skill>/) — and refuses otherwise.
# `just fid` already attaches the right domain for you — reach for `use` only for a harness you
# started yourself, or to pre-attach before running via `just exp fidelity/<domain>`.
#   just use tau2-airline && just exp fidelity/airline ten
# Attach & seed an ESTABLISHED <skill> on the running harness (usually unnecessary — see `just fid`)
use skill="tau2-airline":
    #!/usr/bin/env bash
    set -euo pipefail
    base="${SIM_MCP_URL%/mcp/sse}"
    # Precondition A — eval overlay present locally (fidelity + push-db need db.json/schema.json).
    ov=$({{overlay}} {{skill}}) || { echo "[use] no eval overlay for {{skill}} — a skill must exist as the SAME folder in skills-store and eval-skills"; exit 1; }
    [ -f "$ov/db.json" ] || { echo "[use] no db.json in $ov — run 'just regen-db {{skill}}'"; exit 1; }
    echo "[use] DELETE active sim (if any) → $base/api/v1/simulation"
    curl -sS -o /dev/null -X DELETE "$base/api/v1/simulation" || true
    # Precondition B — skill baked in the harness skills-store. /start is baked-only (no OpenAPI, no
    # generation); the harness returns 404 when no complete artifacts exist for the name.
    echo "[use] POST /simulation/start {{skill}} (baked artifacts only — no generation)…"
    code=$(curl -sS -o /tmp/use_start.json -w '%{http_code}' -X POST "$base/api/v1/simulation/start" \
        -H 'content-type: application/json' -d '{"name":"{{skill}}"}')
    case "$code" in
        202|200) ;;
        404) echo "[use] {{skill}} is NOT established in the harness skills-store (404). Generate it on the harness first (creation pipeline); 'use' never generates."; exit 1;;
        409) echo "[use] a sim is still running (409) — DELETE did not clear it; retry"; exit 1;;
        *)   echo "[use] start failed HTTP $code — $(cat /tmp/use_start.json)"; exit 1;;
    esac
    echo "[use] polling status…"
    ready=""
    for _ in $(seq 1 120); do
        st=$(curl -sS "$base/api/v1/simulation" | python3 -c "import json,sys;print(json.load(sys.stdin).get('status',''))" 2>/dev/null || true)
        case "$st" in
            ready)  ready=1; break;;
            failed) echo "[use] start FAILED:"; curl -sS "$base/api/v1/simulation"; echo; exit 1;;
        esac
        sleep 1
    done
    [ -n "$ready" ] || { echo "[use] timed out waiting for ready"; exit 1; }
    echo "[use] {{skill}} ready — seeding DB"
    just push-db {{skill}}
    echo "[use] done. Next:  just exp fidelity/<domain> <entry>   (or just 'just fid <domain> <entry>')"

# Sends eval-skills/<skill>/db.json to the harness's PUT /simulation/database (schema-validated, resets
# the sim). Uses SIM_MCP_URL. <skill> is the eval-skills folder = the harness skill name.
# Load eval's real experiment DB into the running harness (so the sim starts from real-comparable data).
push-db skill="tau2-airline":
    #!/usr/bin/env bash
    set -euo pipefail
    db="$({{overlay}} {{skill}})/db.json"
    [ -f "$db" ] || { echo "[push-db] missing $db — run 'just regen-db {{skill}}' first"; exit 1; }
    base="${SIM_MCP_URL%/mcp/sse}"
    echo "[push-db] PUT $db → $base/api/v1/simulation/database"
    code=$(curl -sS -o /tmp/push_db_resp.json -w '%{http_code}' -X PUT \
        "$base/api/v1/simulation/database" -H 'content-type: application/json' --data-binary @"$db")
    echo "[push-db] HTTP $code — $(cat /tmp/push_db_resp.json)"
    [ "$code" = "200" ] || { echo "[push-db] FAILED (422=schema mismatch, 404=no sim, 503=not ready, 409=busy)"; exit 1; }

# Reads the ACTIVE skill's schema from the running harness (GET /simulation/schema) → writes
# eval-skills/<skill>/schema.json. That skill must be the active/ready sim on the harness. Uses SIM_MCP_URL.
# Fetch the harness's schema.json (the contract) into eval-skills to author transform.py against.
pull-schema skill="tau2-airline":
    #!/usr/bin/env bash
    set -euo pipefail
    base="${SIM_MCP_URL%/mcp/sse}"; dir="$({{overlay}} {{skill}})"; out="$dir/schema.json"
    mkdir -p "$dir"
    echo "[pull-schema] GET $base/api/v1/simulation/schema → $out"
    code=$(curl -sS -o /tmp/pull_schema.json -w '%{http_code}' "$base/api/v1/simulation/schema")
    [ "$code" = "200" ] || { echo "[pull-schema] HTTP $code — $(cat /tmp/pull_schema.json) (is {{skill}} the active/ready sim?)"; exit 1; }
    uv run python -c "import json; json.dump(json.load(open('/tmp/pull_schema.json')), open('$out','w'), indent=2, ensure_ascii=False, sort_keys=False)"
    echo "[pull-schema] wrote $out"

# NOTE: automated transform.py authoring (`gen-eval-skill`) is PAUSED — its draft wasn't reliable
# (schema-valid ≠ semantically correct: it failed to collapse/dedup). transform.py is authored
# MANUALLY for now. The paused generator is recoverable from git:
#   git show 4250f88^:src/simulation_evaluation/tau2_kit/eval/gen_transform.py
# New-domain flow:
# `just pull-schema <d>` → hand-author transform.py (schema + real tau2 db) → `just regen-db <d>`.

# # Run the REAL tau MCP server over HTTP/SSE for <domain>. URL: http://localhost:<port>/mcp/sse
# serve domain="airline" port="8087":
#     {{py}} serve -d {{domain}} --transport sse --port {{port}}

# NOTE: launching/seeding/generating the harness moved out with it (separate repo).
# The old `harness`, `sim`, `sync-skills`, and `gen-sim` recipes are gone — start the
# harness from its own repo and set SIM_MCP_URL. See docs/plans/15.

# --- FIDELITY + ABLATIONS ---------------------------------------------------------------------
# Fidelity measures the SIMULATION (replay gold actions into real + sim, diff final states); the
# ablations are the same measurement on a harness missing a component. Three things pick a run:
#
#   just fid <domain> <size> [condition]
#          │        │       └─ full (default) | minimal_skill | bare_skill | spec_only
#          │        └───────── smoke | ten | twentyfive | writes | fixed   → configs/fidelity/
#          └────────────────── airline | retail | telecom                  → which file
#
#   just harness-grid                        # ONCE: the harness processes the conditions need
#   just fid retail fixed                    # the method
#   just fid retail fixed minimal_skill      # THE ablation — contract stripped, store kept
#   just fid retail fixed bare_skill         # the next rung — shape stripped too
#   just fid retail fixed spec_only          # baseline — the prior-art floor
#   just fid-grid retail fixed               # all four, sequentially
#   just abl-report tau2-retail              # compare them
#
# THE FOUR CONDITIONS — see docs/plans/20-ablation-redesign.md for why these and not others.
#   full           store on,  full compiled skill   the method
#   minimal_skill  store on,  shapes only           ablation — isolates the CONTRACT
#   bare_skill     store on,  routing only          ablation — the next rung down
#   spec_only      store off, raw OpenAPI           baseline — the obvious alternative
#
# The two middle conditions are SKILL SWAPS, not toggles: they attach `<skill>-minskill` /
# `<skill>-bareskill`, generated from the real skill by scripts/skills/make_min.py with
# schema.json/db.json copied byte-for-byte. `minskill` strips the behavioural sections (Errors,
# Idempotency, Derived fields, Derivation Rules, Empty-result contract, Realism Guidelines…);
# `bareskill` additionally strips the response-shape description, since the agent can read shapes
# from api.json anyway. Mechanical on purpose — a hand-written "simpler skill" would confound the
# measured gap with authorship. The two cuts NEST (bare ⊃ min), so the rows read as a ladder.
#
# ONE PROCESS PER CONDITION — :8086 full · :8087 minimal_skill · :8088 bare_skill · :8089 spec_only.
# The first three run identical toggles and differ only by attached skill, but still get separate
# processes because a harness holds at most one simulation: sharing a port would serialize them and
# pay a DELETE+start+reseed on every alternation. `spec_only` needs its own regardless, since the
# harness reads HARNESS_ABLATION_* into process-global config at startup.
#
# `fid` NEVER launches a harness. It verifies the one on the condition's port (GET /simulation
# `components`) and REFUSES to run on a mismatch — a mislabeled run corrupts every comparison built
# on it, so refusing beats guessing. The eval re-checks independently and labels the output from
# what actually served it. DOMAIN is swappable over HTTP, so `fid` attaches it in place (idempotent
# — skipped when the right skill is already ready).
#
# WHAT EACH CONDITION CAN BE SCORED ON. State fidelity needs a store: a storeless condition has no
# final state at all, so `spec_only` is response-only (reporting its state numbers would be a
# strawman). `minimal_skill` and `bare_skill` keep the store and are the conditions comparable on
# BOTH metrics — which is exactly why they carry the argument.
#
# COST: spec_only inlines the whole API spec into every call (~4x the tokens of the skill-on
# conditions). Smoke first, then `fixed`; spend `writes` once, for the paper. Hold the SIZE fixed
# across conditions — a gap between different task counts is not an ablation result. Prefer `fixed`
# (pinned ids) over `ten` for cross-condition work, since `num_tasks` samples after write-filtering.

# Long-lived harness processes: just harness-grid [up|down|status|verify] [condition|all]
harness-grid cmd="up" cond="all":
    scripts/harness_grid.sh {{cmd}} {{cond}}

# Run ONE fidelity experiment: just fid retail fixed [condition]  (sizes: configs/fidelity/<domain>.yaml)
fid domain entry="ten" condition="full":
    scripts/fidelity/run.sh {{domain}} {{entry}} {{condition}}

# Is a skill READY to run agreement? Checks the eval overlay, that real_tau2_domain resolves, that
# transform(real seed) == the sim seed EXACTLY, and that every store has an x-primary-key. Add
# `--condition full` to also check the live harness. Exit 1 if anything is not ready, so it works as
# a gate before an overnight queue. Read-only, no LLM.
#   just agree-check                       # every skill with an eval overlay
#   just agree-check tau2-retail-v3        # one skill, e.g. a freshly generated one
agree-check *args:
    uv run --extra explore python scripts/agreement/preflight.py {{args}}

# Run ONE agreement cell — a LIVE AGENT (no gold actions) against the sim AND the real env, saving
# per-task tool calls + final DB state on both sides. `fid` measures the simulator's field accuracy
# on a fixed gold sequence; `agree` measures whether the sim is a usable stand-in FOR AN AGENT.
# Addressed by SKILL (the axis you switch); domain/tasks/seed/transform all derive from it.
#   just agree tau2-retail smoke                 # 1 task, pipeline check
#   just agree tau2-retail fixed minimal_skill   # another ladder rung, same tasks
# Sizes: configs/agreement/<skill>.yaml. See docs/plans/22-agreement-experiment.md.
agree skill="tau2-retail" entry="fixed" condition="full" *args:
    scripts/agreement/run.sh {{skill}} {{entry}} {{condition}} {{args}}

# Browse an agreement cell in tau2's TUI. `tau2 view --dir` is NON-recursive, so this points at one
# condition dir (not the agreement/ parent) — pass `real` to view the real side.
view_agree skill="tau2-retail" condition="full":
    uv run --extra explore tau2 view --dir artifacts/taubench/{{skill}}/evals/agreement/{{condition}}

# Compare an agreement cell's sim side against its real side: per-task tool calls + final DB state.
# FREE — no LLM, no harness; reads only saved artifacts, so re-run it as often as you like.
#   just agree-cmp tau2-retail full          # newest cell of that condition
#   just agree-cmp tau2-retail no_schema
# Writes compare.json into the sim cell. Refuses if the two sides are not a pair (different task
# set / seed / model), since such a number looks normal and means nothing.
agree-cmp skill="tau2-retail" condition="full" *args:
    uv run --extra explore python scripts/agreement/compare.py --skill {{skill}} --condition {{condition}} {{args}}

# Cross-condition agreement report — the `abl-report` counterpart. Tabulates conditions against each
# other on BOTH axes (call agreement, state agreement) plus where the states diverge by field.
# Reads each cell's compare.json, so run `just agree-cmp` first. Free, no LLM.
#   just agree-report tau2-retail            # newest cell per condition
#   just agree-report tau2-retail --tasks    # + the per-task table
agree-report skill="tau2-retail" *args:
    uv run --extra explore python scripts/agreement/report.py {{skill}} {{args}}

# List agreement cells per condition, newest first — the "what have I actually run" view.
agree-list skill="tau2-retail":
    #!/usr/bin/env bash
    set -euo pipefail
    root="artifacts/taubench/{{skill}}/evals/agreement"
    [ -d "$root" ] || { echo "[agree-list] no agreement runs for {{skill}}"; exit 0; }
    for cond in "$root"/*/; do
        [ -d "$cond" ] || continue
        echo "$(basename "$cond"):"
        for run in $(ls -1r "$cond" 2>/dev/null); do
            d="$cond$run"
            n=$(ls -1 "$d/tasks" 2>/dev/null | wc -l | tr -d ' ')
            # A cell with no tasks/ never captured anything — marked, not counted, so an aborted
            # run cannot be mistaken for a thin one.
            [ "$n" = 0 ] && echo "    $run  (no tasks captured — incomplete)" \
                         || echo "    $run  $n task(s)"
        done
    done

# Build BOTH ablation variants (-minskill and -bareskill) of a baked skill, or of all three skills.
# Re-run after the parent skill is regenerated, or the ablation compares against a stale contract.
min-skill skill="all":
    #!/usr/bin/env bash
    set -euo pipefail
    # scripts/skills/store.py owns HARNESS_REPO resolution; the inline default here was
    # `../simulation-harness`, which only agreed with it when cwd was the repo root.
    store="$(python3 scripts/skills/store.py --root)"
    if [ "{{skill}}" = all ]; then skills=(tau2-retail tau2-airline tau2-telecom)
    else skills=({{skill}}); fi
    for s in "${skills[@]}"; do
        [ -d "$store/$s" ] || continue
        # Both levels, every time: the two variants must come from the SAME parent, or the ladder
        # compares a fresh bare cut against a stale minimal one.
        for lvl in minskill bareskill; do
            python3 scripts/skills/make_min.py "$store/$s" --level "$lvl"
        done
    done
    echo "[min-skill] now bake the variant(s) on the harness — 'just use' never generates."

# Every condition for one domain+size, sequentially. Each is independent: one failing condition
# does not abort the rest (you re-run that one), and a partial grid is reported as partial.
# The condition list comes from harness_grid.sh, so adding a condition there does not silently
# leave it out of the grid run.
fid-grid domain entry="fixed":
    #!/usr/bin/env bash
    set -uo pipefail
    conds=$(scripts/harness_grid.sh conditions)
    failed=()
    for c in $conds; do
        echo; echo "=== $c ==="
        scripts/fidelity/run.sh {{domain}} {{entry}} "$c" || failed+=("$c")
    done
    echo
    [ ${#failed[@]} -eq 0 ] && echo "[fid-grid] all $(echo $conds | wc -w | tr -d ' ') conditions done — just abl-report <skill>" \
        || echo "[fid-grid] failed: ${failed[*]} — re-run individually with 'just fid {{domain}} {{entry}} <cond>'"

# DEPRECATED alias for the old two-arg form (skill entry) → use `just fid <domain> <size> <cond>`.
abl skill entry:
    @echo "[abl] deprecated — the condition is now an argument, not part of the entry name."
    @echo "      try: just fid <domain> <size> <condition>   e.g. just fid retail fixed minimal_skill"
    @exit 1

# One page comparing every condition of a domain, task by task and tool by tool — the "where do they
# differ" view that the aggregate table cannot give. Conditions run on a different task set are
# excluded by default (a rate over 75 calls must not sit beside rates over 516); --all overrides.
# Skill ablation dashboard → artifacts/taubench/ablation-<domain>.html
abl-dash domain="retail" *args:
    uv run python scripts/ablation/dashboard.py {{domain}} {{args}}

# `--all` spans every run; `--latex` emits the paper table (blocked while the grid is incomplete).
# Comparison table across conditions, newest run of each
abl-report skill="tau2-airline" *args:
    uv run python scripts/ablation/report.py {{skill}} {{args}}

# Inner-simulator trace page: every simulated API call of a run, with the tool calls the
# simulating agent made to answer it — skill reads, every state_* query with args and full
# result, per-call timing, and the JSON returned. FREE (reads the JSONL the harness already
# writes; no LLM, no harness needed).
#   just trace                       # every condition that has records
#   just trace full                  # one condition
#   just trace full 2026-09-03-114926   # pin one run (recommended once you have several)
# Opens with `open trace.html`. Requires the harness to have run with HARNESS_TRACE_DIR set,
# which scripts/harness_grid.sh now does by default (TRACE_DIR, default /tmp/harness-traj).
trace cond="*" run="":
    #!/usr/bin/env bash
    set -euo pipefail
    dir="${TRACE_DIR:-/tmp/harness-traj}"
    # shellcheck disable=SC2086 — cond may be a glob and must stay unquoted to expand.
    paths=$(echo "$dir"/{{cond}})
    [ -n "$paths" ] || { echo "[trace] nothing under $dir — was the harness started with the dump on?"; exit 1; }
    uv run python scripts/trace/page.py $paths {{ if run != "" { "--run " + run } else { "" } }} -o trace.html

# List each condition's runs, newest first (unfinished runs are marked, not counted)
abl-list skill="tau2-airline":
    #!/usr/bin/env bash
    set -euo pipefail
    root="artifacts/taubench/{{skill}}/evals/fidelity"
    [ -d "$root" ] || { echo "[abl-list] no runs for {{skill}}"; exit 0; }
    # Legacy runs sit directly under fidelity/ as bare timestamps, from before conditions were a
    # path level. They are un-labeled `full` runs; counted separately rather than silently folded
    # in, since an unlabeled run cannot be proven to be the method.
    legacy=$(cd "$root" && shopt -s nullglob && for d in 2*/; do [ -f "$d/results.json" ] && printf '%s ' "${d%/}"; done || true)
    for cond in $(scripts/harness_grid.sh conditions); do
        # A skill-swap condition files its runs under the VARIANT skill (`<skill>-minskill`), so the
        # grid for one domain is spread across sibling artifact dirs. Glob them rather than hardcode
        # the suffixes — same reason ablation_report.py does.
        shopt -s nullglob
        cdirs=(artifacts/taubench/{{skill}}*/evals/fidelity/"$cond"/)
        [ ${#cdirs[@]} -gt 0 ] || { printf "  %-14s  --\n" "$cond"; continue; }
        # A run counts as finished only if it produced results.json; a bare directory is a run
        # still going or one that died. `nullglob` so an empty dir does not print a literal `*`.
        runs=""
        for c in "${cdirs[@]}"; do
            for d in "$c"*/; do
                b=$(basename "$d")
                [ -f "$d/results.json" ] && runs+="$b\n" || runs+="$b(unfinished)\n"
            done
        done
        # Newest first: stamps sort lexicographically, so reverse-sort is chronological.
        runs=$(printf "$runs" | sort -r | tr '\n' ' ')
        printf "  %-14s  %s\n" "$cond" "${runs:-<none>}"
    done
    [ -z "$legacy" ] || printf "  %-14s  %s\n" "(untagged)" "$legacy"

# Browse REAL-env runs in tau2's TUI → artifacts/taubench/<domain>/runs/real/
view_real domain="airline":
    uv run --extra explore tau2 view --dir artifacts/taubench/{{domain}}/runs/real

# Browse SIM runs in tau2's TUI → artifacts/taubench/<domain>/runs/sim/
view_sim domain="airline":
    uv run --extra explore tau2 view --dir artifacts/taubench/{{domain}}/runs/sim

# STOCK tau2 — the benchmark's OWN runner, with no code of ours in the loop. Use this to see a
# domain as its authors built it: agent + user simulator + BOTH tool surfaces in-process, scored
# by the domain's own reward basis. `just exp runs/real …` is a different thing — our MCP agent
# against our mcp_real_env_server wrapper, which serializes every tool return through JSON text
# (and so can trip tau2's strict tool-message comparison on types, e.g. 4.0 vs "4.0").
#
# All it adds over calling `tau2` yourself is the env translation: our .env holds the gateway as
# LLM_API_KEY / LLM_API_BASE, but litellm's `litellm_proxy/` provider reads LITELLM_PROXY_API_KEY /
# LITELLM_PROXY_API_BASE. `just exp` gets that from runner.py's load_keys(); a bare `tau2` call
# does NOT, and fails with AuthenticationError on every task. Same mapping as runner.py:87-93.
#
#   just tau2-run -d telecom --num-tasks 4                       # 4 tasks, defaults elsewhere
#   just tau2-run -d telecom --task-ids '[mobile_data_issue]data_usage_exceeded[PERSONA:Easy]'
#   just tau2-run -d telecom --num-tasks 20 --max-concurrency 1  # serial: readable interleaving
# Flags pass straight through to tau2 — see `just tau2-run --help`. Model defaults to the same
# haiku the configs/runs entries use; override with --agent-llm / --user-llm.
# Results land in tau2's own store (data/simulations/<save-to>/), NOT artifacts/ — read them with
# `uv run --extra explore tau2 view`, not `just view_real` (that reads artifacts/<domain>/runs/real).
# Run STOCK tau2 (its own runner, no wrapper of ours): just tau2-run -d telecom --num-tasks 4
tau2-run *args:
    #!/usr/bin/env bash
    set -euo pipefail
    [ -f .env ] || { echo "[tau2-run] no .env — cp .env.example .env and set LLM_API_KEY/LLM_API_BASE"; exit 1; }
    set -a; source .env; set +a
    # Map our canonical pair onto the vars litellm actually reads (no-op if already set).
    export LITELLM_PROXY_API_KEY="${LITELLM_PROXY_API_KEY:-${LLM_API_KEY:-}}"
    export LITELLM_PROXY_API_BASE="${LITELLM_PROXY_API_BASE:-${LLM_API_BASE%/}}"
    [ -n "$LITELLM_PROXY_API_KEY" ] || { echo "[tau2-run] LLM_API_KEY empty in .env"; exit 1; }
    m="litellm_proxy/claude-haiku-4-5-20251001"
    # Only inject the default model when the caller did not name one.
    case " {{args}} " in *" --agent-llm "*) a="";; *) a="--agent-llm $m";; esac
    case " {{args}} " in *" --user-llm "*)  u="";; *) u="--user-llm $m";;  esac
    uv run --extra explore tau2 run $a $u {{args}}

# Any tau2_kit CLI subcommand (escape hatch): just py inspect -d retail | just py export-openapi -d airline
py *args:
    {{py}} {{args}}
