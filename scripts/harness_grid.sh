#!/usr/bin/env bash
# Launch one long-lived harness per ABLATION CONDITION, each on its own port.
#
#   scripts/harness_grid.sh up              # one process per condition (:8086-:8089)
#   scripts/harness_grid.sh up full         # just the method (the everyday case)
#   scripts/harness_grid.sh status
#   scripts/harness_grid.sh down
#
# AGENT TRACING IS ON BY DEFAULT, as a JSONL dump per condition ($TRACE_DIR, default
# /tmp/harness-traj/<condition>). One record per simulated API call: every message with
# untruncated tool payloads, per-call wall-clock, and the eval task/run it belongs to.
# That file is the input to the reports:
#
#   just trace [condition] [run]   → one page: every call, its tool calls, args, results
#   (and `just fid` copies each run's own records into its results dir and renders
#    trace.html there automatically — the /tmp file is rolling, that copy is the record)
#
# Turn the dump off with an explicitly empty HARNESS_TRACE_DIR=.
#
# MLFLOW IS OPT-IN. It was briefly the default; the JSONL reports replaced it for anything
# post-hoc (they live beside the results, need no server, and support the two-condition
# provenance view). MLflow is still the only way to WATCH a run live, so it is kept — export
# MLFLOW_TRACKING_URI to re-enable, after `make trace-ui` in the harness repo:
#
#   MLFLOW_TRACKING_URI=http://localhost:5050 scripts/harness_grid.sh up
#
# Its cost is why it is not the default: ~311KB per API call (measured over 364 traces), so a
# 104-task run is ~160MB and a six-condition grid ~0.9GB in mlflow.db.
#
# BOTH are per-PROCESS, fixed at harness startup like the ablation toggles. A harness started
# before either was enabled captures nothing until it is restarted.
#
# The harness reads its two ablation booleans from HARNESS_ABLATION_* into process-global config at
# startup, so a running harness serves one toggle setting for its whole life and no HTTP call can
# change it. One process per condition means nothing ever restarts.
#
# ONE PROCESS PER CONDITION:
#
#   port  toggles              skill attached      condition
#   8086  skill=on  state=on   <skill>             full           the method
#   8087  skill=on  state=on   <skill>-minskill    minimal_skill  ablation — behaviour cut, shape kept
#   8088  skill=on  state=on   <skill>-bareskill   bare_skill     ablation — shape cut too (routing only)
#   8089  skill=off state=off  <skill>             spec_only      reference — NO WORLD, see below
#   8090  skill=on  state=on   <skill>-nullskill   null_skill     ablation — contract gone entirely
#   8091  skill=off state=on   <skill>             no_skill       baseline — the prior-art comparison
#
# `spec_only` (state=off) CANNOT SCORE ON FIDELITY. With no store there is nothing to write to, so
# every gold write is dropped: its 2026-08-23 run scored 0/104 with field_recall 0.000, 0 fields
# touched, 170 dropped writes, and the eval's own seed gate reported seed_ok=false. That 0 measures
# the wiring, not the baseline. Keep it only as a "no world at all" reference and never quote it as a
# fidelity number.
#
# `no_skill` (state=ON) is the baseline that can actually score: the spec rendered into the prompt
# (~126KB vs ~7KB for the skill-on conditions), a seeded store to read and write, no compiled skill.
# So `full` vs `no_skill` is an interpretable comparison of contract-as-skill against contract-as-raw-
# spec. It was retired for changing two variables at once (contract AND response-shape description) —
# fair as an *ablation*, but as a BASELINE that is the point: it is prior art, not a one-variable cut.
# fidelity.py's CONDITIONS map already names (False, True) `no_skill`, so archived runs read back
# under the same name.
#
# :8086-:8088 run IDENTICAL toggles — the skill-variant conditions are not toggle differences. They
# differ only in which skill is attached, each carrying byte-identical schema.json/db.json and a
# progressively thinner SKILL.md (scripts/skills/make_min.py). One variable, which is what makes them
# ablations. `bare_skill` cuts the shape description too, since the agent can still read schema.json
# from the skill dir — so shape is not skill-unique. Its cut is a strict superset of
# `minimal_skill`'s, so the two read as a ladder. See docs/plans/20-ablation-redesign.md.
#
# The agent CANNOT read api.json: the methodology is that the spec is consumed once, at generation
# time, and is not available at run time. Otherwise a thin SKILL.md is no ablation at all — the agent
# just reads the source docstrings off disk and every condition converges. The harness enforces this
# by withholding api.json (and scenarios.json) from the staged skill directory; see
# simulation-harness/src/simulation_harness/agent/skill_backend.py::_NOT_STAGED.
#
# So why a separate process for the same toggles? A harness holds AT MOST ONE simulation. Sharing a
# port would mean `full` and `minimal_skill` can never run concurrently, and every alternation pays
# a DELETE + start + poll-ready + reseed cycle. With its own port each condition keeps its skill
# attached for good: `fid` skips the attach on repeat runs, and the four conditions can run in
# parallel. The extra cost is one idle process.
#
# Ports are BASE+offset (HARNESS_BASE_PORT, default 8086), assigned by the offset field of
# CONDITIONS below — that list is the only place the map is defined.
set -euo pipefail

CMD="${1:-status}"
WANT="${2:-all}"

BASE_PORT="${HARNESS_BASE_PORT:-8086}"
# MLflow endpoint, used only when you opt in by exporting MLFLOW_TRACKING_URI (see header).
# Kept as a documented constant so the port stays in one place: 5050 rather than MLflow's
# usual 5000, because macOS's AirPlay Receiver squats on 5000 and answers 403 to everything,
# which reads as a reachable-but-broken tracking server. In sync with TRACE_PORT in the
# harness Makefile.
TRACE_URI="${TRACE_URI:-http://localhost:5050}"
# Where each condition's trajectory.jsonl goes (one subdir per condition). This is the input
# to scripts/trace/trajectory_html.py / trajectory_report.py — the provenance reports. On by
# default; `HARNESS_TRACE_DIR= scripts/harness_grid.sh up` turns the dump off.
#
# A grid on a non-default base port (e.g. telecom on HARNESS_BASE_PORT=8096) gets its own default
# log and trace dirs (`/tmp/harness-grid-8096`, `/tmp/harness-traj-8096`), so two grids running at
# once never share a condition's log or trajectory file. The default grid (8086) keeps the plain names.
_GRID_SFX=""
[ "$BASE_PORT" = 8086 ] || _GRID_SFX="-$BASE_PORT"
TRACE_DIR="${TRACE_DIR:-/tmp/harness-traj$_GRID_SFX}"
# The harness clone sits beside this repo's MAIN checkout. Resolved through git's common dir so it
# is found from a worktree too (a worktree's ../../ is not the projects dir); only `up` needs it to exist.
_default_harness_repo() {
    local here common
    here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
    common=$(git -C "$here" rev-parse --path-format=absolute --git-common-dir 2>/dev/null) || common=""
    if [ -n "$common" ]; then
        echo "$(dirname "$(dirname "$common")")/simulation-harness"
    else
        echo "$(dirname "$here")/simulation-harness"
    fi
}
HARNESS_REPO="${HARNESS_REPO:-$(_default_harness_repo)}"
LOG_DIR="${HARNESS_LOG_DIR:-/tmp/harness-grid$_GRID_SFX}"

# condition:skill-toggle:state-toggle:port-offset:skill-suffix — one process per row. A plain list,
# not an associative array: macOS ships bash 3.2, which has none.
#
# The suffix is what `fid` appends to the skill named in the config, so `minimal_skill` + tau2-retail
# → tau2-retail-minskill. Empty means the skill is used as configured.
CONDITIONS=(
    "full:true:true:0:"
    "minimal_skill:true:true:1:-minskill"
    "bare_skill:true:true:2:-bareskill"
    "spec_only:false:false:3:"
    "null_skill:true:true:4:-nullskill"
    "no_skill:false:true:5:"
    # Diagnostic, not a ladder rung: `null_skill` minus the agent-readable schema.json
    # (its harness must run with HARNESS_ABLATION_WITHHOLD_SCHEMA=1). schema.json names all
    # nine Order mutation fields, describes each, and enumerates the status values, so a
    # 281-byte contract pointing at it still conveys what changes and to what. This asks
    # what remains when structure has to be discovered by querying the world. Its skill
    # drops the "shapes are defined in schema.json" pointer, so the contract is not left
    # referencing a file the agent cannot read.
    "no_schema:true:true:6:-noschema"
    # The fourth cell of the 2x2 (contract full/minimal x schema readable/withheld). Its
    # SKILL.md body is byte-identical to `full`'s — only the front-matter name differs — and
    # `full` is self-contained on structure (23 mentions of exchange_items, 35 of
    # payment_history), so withholding the schema does not leave it referencing what it needs.
    # Also runs with HARNESS_ABLATION_WITHHOLD_SCHEMA=1. Reads as the interaction test: if this
    # holds near `full` while `no_schema` collapses, the contract SUBSTITUTES for the schema and
    # is merely redundant when both are present; if it collapses too, the two are complementary
    # and no single source suffices.
    "full_no_schema:true:true:7:-fullnoschema"
    # Behaviour-only contract: operation.md instructs the generator NOT to restate inputs,
    # response field names/types, or full JSON examples — schema.json and the tool call already
    # carry those. 70,048 B -> 32,264 B. The point is NON-REDUNDANCY: with structure owned solely
    # by schema.json, ablating either artifact must show an effect, which the volume ladder could
    # not (contract and schema were substitutes). Same toggles as `full`.
    "behaviour_only:true:true:8:-behav"
)

#: Field extractor for the row of `cond` — keeps every lookup reading the same list.
_field_of() {
    local want="$1" idx="$2" spec parts
    for spec in "${CONDITIONS[@]}"; do
        [ "${spec%%:*}" = "$want" ] || continue
        IFS=: read -r -a parts <<<"$spec"
        echo "${parts[$idx]:-}"
        return 0
    done
    return 1
}

port_of() {
    local off
    off=$(_field_of "$1" 3) || return 1
    echo $((BASE_PORT + off))
}

suffix_of() { _field_of "$1" 4; }

# `port_of`/`suffix_of` are the single source of truth for the map; `fid` shells out to this same
# script rather than duplicating it, so the two can never disagree.
if [ "$CMD" = "port" ]; then
    port_of "$WANT" || { echo "unknown condition '$WANT'" >&2; exit 1; }
    exit 0
fi
if [ "$CMD" = "suffix" ]; then
    port_of "$WANT" >/dev/null || { echo "unknown condition '$WANT'" >&2; exit 1; }
    suffix_of "$WANT"
    exit 0
fi
# The trajectory ROOT this grid's harnesses dump under (one subdir per condition); `fid` passes it
# to the eval so the run's trace.html is built from this grid's files, not another grid's.
if [ "$CMD" = "trace-dir" ]; then
    echo "${HARNESS_TRACE_DIR-$TRACE_DIR}"
    exit 0
fi
if [ "$CMD" = "conditions" ]; then
    for spec in "${CONDITIONS[@]}"; do echo "${spec%%:*}"; done
    exit 0
fi

is_up() { curl -sS -o /dev/null -f "http://localhost:$1/health" 2>/dev/null; }

start_one() {
    local cond="$1" skill="$2" state="$3" port="$4"
    if is_up "$port"; then
        echo "[grid] $cond already up on :$port"
        return 0
    fi
    mkdir -p "$LOG_DIR"
    local log="$LOG_DIR/$cond.log"
    # Per-condition trajectory dir. Honours an explicit HARNESS_TRACE_DIR (including an empty
    # one, which turns the dump off) and otherwise defaults to $TRACE_DIR/<condition>.
    local base="${HARNESS_TRACE_DIR-$TRACE_DIR}"
    local trace_dir=""
    [ -n "$base" ] && trace_dir="$base/$cond"
    # Withhold schema.json from the agent-readable staging tree for the two schema-ablation
    # conditions. Set here rather than inline in the env list below: a `case` inside $( ) has
    # its pattern-closing `)` swallowed by the command substitution, which silently yields an
    # empty value — i.e. the ablation quietly does not happen. Assign first, interpolate later.
    local withhold_schema=0
    case "$cond" in
        no_schema | full_no_schema) withhold_schema=1 ;;
    esac
    echo "[grid] starting $cond on :$port (skill=$skill state=$state withhold_schema=$withhold_schema) → $log"
    (
        cd "$HARNESS_REPO"
        # HARNESS_TRACE_STATE passes through so a condition can be brought up with the state_* call
        # trace on (`HARNESS_TRACE_STATE=1 just harness-grid up null_skill`). It answers "what did the
        # simulator actually read?", which the harness logs otherwise cannot: they record the outer
        # MCP calls only, not the agent's internal store queries. Off unless set — it emits a line per
        # state call, thousands over a 104-task run.
        # HARNESS_TRACE_DIR dumps the agent's FULL message trajectory per simulated call —
        # tool calls with args and untruncated results, plus whether SKILL.md was ever opened,
        # plus per-call wall-clock and the eval task/run it belongs to.
        # HARNESS_TRACE_STATE (above) only summarises the state layer and cannot show payloads.
        # Per-condition subdir so the conditions never append to one file.
        #
        # DEFAULTS ON at $TRACE_DIR. It was opt-in before, which meant scripts/trace/trajectory_html.py
        # — the side-by-side provenance report (DEMO/SKILL/EMIT) this project actually reasons
        # with — had no input unless you remembered a flag, and a finished run could not be
        # explained after the fact. A few MB per run buys that; `HARNESS_TRACE_DIR=` opts out.
        # MLFLOW_TRACKING_URI: OPT-IN (empty unless you export it), for watching a run live.
        # The JSONL above covers everything post-hoc, so this is off by default — see the
        # header. When you do set it, the harness probes the server at startup and disables
        # itself if unreachable (~0.7s) rather than blocking calls, and a server dying
        # mid-run costs nothing; both measured (see agent/tracing.py). ONE experiment for the
        # whole grid, since the point is comparing conditions and the `variant` tag separates
        # them.
        HARNESS_ABLATION_SKILL="$skill" HARNESS_ABLATION_STATE="$state" \
        HARNESS_SERVER_PORT="$port" \
        HARNESS_ABLATION_WITHHOLD_SCHEMA="$withhold_schema" \
        HARNESS_TRACE_STATE="${HARNESS_TRACE_STATE:-}" \
        HARNESS_TRACE_DIR="$trace_dir" \
        MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI-}" \
        MLFLOW_EXPERIMENT_NAME="${MLFLOW_EXPERIMENT_NAME:-sim-harness}" \
        HARNESS_RUN_LABEL="${HARNESS_RUN_LABEL:-$cond}" \
        nohup uv run python -m simulation_harness >"$log" 2>&1 &
    )
    for _ in $(seq 1 60); do
        is_up "$port" && { echo "[grid] $cond ready on :$port"; return 0; }
        sleep 1
    done
    echo "[grid] $cond did NOT come up on :$port — see $log" >&2
    return 1
}

# The toggles a port is ACTUALLY serving, as `skill:state`, read from the harness itself.
#
# `components` lives inside the SimulationResponse, so GET /simulation 404s while the harness is
# idle and there is nothing to read. That is not a mislabel — it is "not yet knowable". Returns
# `idle` in that case, distinct from `?:?` (reachable but unparseable).
live_toggles() {
    curl -sS "http://localhost:$1/api/v1/simulation" 2>/dev/null \
        | python3 -c 'import json,sys
try: d = json.load(sys.stdin)
except Exception: print("?:?"); raise SystemExit
c = d.get("components")
if not isinstance(c, dict) or "skill" not in c:
    # 404 body ({"detail": ...}) or a harness too old to report components.
    print("idle" if "detail" in d else "?:?")
else:
    print(f'"'"'{str(c["skill"]).lower()}:{str(c["state"]).lower()}'"'"')' 2>/dev/null || echo "?:?"
}

# Verify a process serves the toggles we asked for, rather than trusting the env var we passed.
# A mismatch means the grid is mislabeled, which would silently corrupt every comparison built on
# it — so it fails. An IDLE harness passes: it cannot be wrong yet, and `fid` attaches a skill and
# then re-verifies before the eval runs. The eval checks a third time against what actually served
# it, so an idle-pass here cannot let a mislabeled RUN through.
verify_one() {
    local cond="$1" skill="$2" state="$3" port="$4" got
    got=$(live_toggles "$port")
    [ "$got" = "$skill:$state" ] && return 0
    if [ "$got" = idle ]; then
        echo "[grid] $cond on :$port is up but idle — toggles unverifiable until a skill is attached" >&2
        return 0
    fi
    echo "[grid] ⚠️  :$port serves skill:state=$got, expected $skill:$state (mislabeled — restart it)" >&2
    return 1
}

case "$CMD" in
up)
    [ -d "$HARNESS_REPO" ] || { echo "[grid] no harness repo at $HARNESS_REPO (set HARNESS_REPO)" >&2; exit 1; }
    started=0
    for spec in "${CONDITIONS[@]}"; do
        IFS=: read -r cond skill state _ _ <<<"$spec"
        [ "$WANT" = all ] || [ "$WANT" = "$cond" ] || continue
        start_one "$cond" "$skill" "$state" "$(port_of "$cond")"
        started=$((started + 1))
    done
    [ "$started" -gt 0 ] || { echo "[grid] unknown condition '$WANT' (have: $(for s in "${CONDITIONS[@]}"; do printf '%s ' "${s%%:*}"; done)| all)" >&2; exit 1; }
    echo
    exec "${BASH_SOURCE[0]}" status
    ;;
status)
    printf "  %-10s %-6s %-7s %-9s %s\n" condition port health toggles attached
    for spec in "${CONDITIONS[@]}"; do
        IFS=: read -r cond skill state _ _ <<<"$spec"
        port=$(port_of "$cond")
        if ! is_up "$port"; then
            printf "  %-10s %-6s %-7s %-9s %s\n" "$cond" ":$port" down -- --
            continue
        fi
        # `live_toggles` is what it actually serves (or `idle`); name/status is the attached skill.
        got=$(live_toggles "$port")
        read -r name st <<<"$(curl -sS "http://localhost:$port/api/v1/simulation" 2>/dev/null \
            | python3 -c 'import json,sys
try: d = json.load(sys.stdin)
except Exception: d = {}
print(d.get("name") or "-", d.get("status") or "-")' 2>/dev/null || echo "- -")"
        case "$got" in
            "$skill:$state") ok=up ;;
            idle)            ok=idle ;;   # up, nothing attached — toggles not yet knowable
            *)               ok=MISLABELED ;;
        esac
        printf "  %-10s %-6s %-7s %-9s %s\n" "$cond" ":$port" "$ok" "$got" "$name ($st)"
    done
    ;;
verify)
    rc=0
    for spec in "${CONDITIONS[@]}"; do
        IFS=: read -r cond skill state _ _ <<<"$spec"
        [ "$WANT" = all ] || [ "$WANT" = "$cond" ] || continue
        port=$(port_of "$cond")
        is_up "$port" || { echo "[grid] $cond is down on :$port" >&2; rc=1; continue; }
        verify_one "$cond" "$skill" "$state" "$port" || rc=1
    done
    exit $rc
    ;;
down)
    # Match on the port so we only kill grid members, not an unrelated harness someone
    # started by hand on another port.
    for spec in "${CONDITIONS[@]}"; do
        IFS=: read -r cond _ _ _ _ <<<"$spec"
        [ "$WANT" = all ] || [ "$WANT" = "$cond" ] || continue
        port=$(port_of "$cond")
        pkill -f "HARNESS_SERVER_PORT=$port" 2>/dev/null || true
        pid=$(lsof -tiTCP:"$port" -sTCP:LISTEN 2>/dev/null || true)
        [ -n "$pid" ] && { echo "[grid] stopping $cond (:$port, pid $pid)"; kill $pid 2>/dev/null || true; }
    done
    sleep 1
    exec "${BASH_SOURCE[0]}" status
    ;;
*)
    echo "usage: harness_grid.sh {up|down|status|verify|port|suffix|trace-dir|conditions} [condition|all]" >&2
    exit 1
    ;;
esac
