#!/usr/bin/env bash
# The telecom smoke sheet: every experiment we run on airline/retail, run once on telecom at smoke
# size (≤ 4 tasks each), in order, against the telecom harness grid on base port 8096.
#
#   scripts/telecom/smoke_all.sh                       # whole sheet; state in artifacts/telecom-smoke/<stamp>
#   scripts/telecom/smoke_all.sh --state <dir>         # pin the state dir (resume into it)
#   scripts/telecom/smoke_all.sh --state <dir> --from runs_sim   # re-run from one step on
#   scripts/telecom/smoke_all.sh --state <dir> --from abl_report --to abl_report   # one step
#   scripts/telecom/smoke_all.sh --list                # step names, in order
#
# Stops at the first failing step and prints the pass/fail table with each step's out-dir. Pass
# criteria live in scripts/telecom/smoke_check.py (unit-tested); this script only runs commands,
# finds the out-dir each one created, and asks the checker.
#
# ORDER MATTERS. `abl-report <skill>` tabulates the NEWEST run per condition, so the 1-task
# smoke_pay run goes BEFORE the 3-task full smoke — otherwise the report's `full` row would be the
# payment task. The checker then confirms each report row is this sheet's run.
#
# THE INVARIANTS: this script never starts, stops or restarts a harness (bring the grid up with
# `scripts/harness_grid.sh up <cond>`, HARNESS_BASE_PORT=8096), and refuses outright if any
# condition resolves into 8086–8094 (the retail grid). Before any step it checks every condition's
# harness is up and serving the expected simulation (GET /api/v1/simulation).
#
# LONG RUNS: the LLM gateway can stall silently. Launch detached (nohup … &) and watch per-step
# progress, not the log: `<state>/<step>.log`, and new `tasks/*` under the step's out-dir. To
# recover from a stall, kill that step's process and re-run with `--state <same> --from <step>`.
set -uo pipefail

EVAL_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$EVAL_REPO"
GRID="$EVAL_REPO/scripts/harness_grid.sh"
CHECK=(uv run --extra explore python scripts/telecom/smoke_check.py)
SKILL=tau2-telecom
ART=artifacts/taubench

STEPS=(fid_pay fid_full fid_minimal_skill fid_bare_skill fid_null_skill abl_report runs_sim runs_real agree)
CONDS=(full minimal_skill bare_skill null_skill)

STATE="" FROM="" TO=""
while [ $# -gt 0 ]; do
    case "$1" in
        --state) STATE="$2"; shift 2;;
        --from)  FROM="$2"; shift 2;;
        --to)    TO="$2"; shift 2;;
        --list)  printf '%s\n' "${STEPS[@]}"; exit 0;;
        -h|--help) sed -n '2,27p' "$0"; exit 0;;
        *) echo "[smoke] unknown argument $1"; exit 2;;
    esac
done
STATE="${STATE:-artifacts/telecom-smoke/$(date +%Y-%m-%d-%H%M%S)}"
mkdir -p "$STATE"
for s in "$FROM" "$TO"; do
    if [ -n "$s" ] && ! printf '%s\n' "${STEPS[@]}" | grep -qx "$s"; then
        echo "[smoke] unknown step '$s' (have: ${STEPS[*]})"; exit 2
    fi
done

# --- grid: telecom base, never the retail range --------------------------------------------------
if [ -n "${HARNESS_BASE_PORT:-}" ] && [ "$HARNESS_BASE_PORT" != 8096 ]; then
    echo "[smoke] HARNESS_BASE_PORT=$HARNESS_BASE_PORT — the telecom grid is 8096; refusing."; exit 1
fi
export HARNESS_BASE_PORT=8096
export HARNESS_TRACE_DIR="${HARNESS_TRACE_DIR:-/tmp/harness-traj-telecom}"
export TAU2_LLM_TIMEOUT_S="${TAU2_LLM_TIMEOUT_S:-180}"

in_retail() { [ "$1" -ge 8086 ] && [ "$1" -le 8094 ]; }

preflight() {
    local cond port want got bad=0
    for cond in "${CONDS[@]}"; do
        port=$("$GRID" port "$cond") || { echo "[smoke] no port for $cond"; return 1; }
        if in_retail "$port"; then
            echo "[smoke] $cond resolved to :$port, inside the retail grid 8086–8094 — refusing."; return 1
        fi
        want="$SKILL$("$GRID" suffix "$cond")"
        got=$(curl -sS -m 10 "http://localhost:$port/api/v1/simulation" 2>/dev/null | python3 -c '
import json,sys
try: d=json.load(sys.stdin)
except Exception: d={}
print(d.get("name") or "-", d.get("status") or "-")' 2>/dev/null || echo "- -")
        if [ "$got" = "$want ready" ]; then
            echo "[smoke] :$port $cond serves $want (ready)"
        else
            echo "[smoke] :$port $cond expected '$want ready', got '$got' — start/attach it yourself"
            bad=1
        fi
    done
    return $bad
}

# The single directory matching $glob that did not exist in $before (a newline list).
new_dir() {
    local before="$1" glob="$2" d found=()
    shopt -s nullglob
    # shellcheck disable=SC2206 — the glob must expand here.
    local all=($glob)
    shopt -u nullglob
    for d in "${all[@]}"; do
        grep -qxF "$d" <<<"$before" || found+=("$d")
    done
    [ ${#found[@]} -eq 1 ] || { echo "[smoke] expected 1 new dir for $glob, found ${#found[@]}: ${found[*]}" >&2; return 1; }
    echo "${found[0]}"
}
snap() { shopt -s nullglob; local a=($1); shopt -u nullglob; printf '%s\n' "${a[@]}"; }

record() {  # step status dir detail
    printf '%s' "$3" > "$STATE/$1.dir"; printf '%s' "$2" > "$STATE/$1.status"; printf '%s' "$4" > "$STATE/$1.detail"
}

# run_and_find <step> <glob> <cmd...> — runs cmd (log to state), prints the new out-dir.
run_and_find() {
    local step="$1" glob="$2"; shift 2
    local before rc
    before=$(snap "$glob")
    echo "[smoke] $step: $*  (log $STATE/$step.log)" >&2
    "$@" > "$STATE/$step.log" 2>&1
    rc=$?
    [ $rc -eq 0 ] || { echo "[smoke] $step: command exited $rc" >&2; }
    new_dir "$before" "$glob" || return 1
    return $rc
}

fid_glob() {
    if [ "$1" = full ]; then echo "$ART/$SKILL*/evals/fidelity/full/2*"
    else echo "$ART/$SKILL*/ablations/*/evals/fidelity/$1/2*"; fi
}

check() {  # step dir checker-args...
    local step="$1" dir="$2" out rc; shift 2
    out=$("${CHECK[@]}" "$@" 2>>"$STATE/$step.log" | tail -1); rc=$?
    echo "[smoke] $step: $out"
    if [ $rc -eq 0 ] && [ "${out%% *}" = PASS ]; then record "$step" PASS "$dir" "${out#PASS }"; return 0; fi
    record "$step" FAIL "$dir" "${out#FAIL }"; return 1
}

fail_cmd() { record "$1" FAIL "${2:-}" "${3:-command failed — see $STATE/$1.log}"; return 1; }

step_fid_pay() {
    local d; d=$(run_and_find fid_pay "$(fid_glob full)" just fid telecom smoke_pay) || { fail_cmd fid_pay "$d"; return 1; }
    check fid_pay "$d" fid_pay "$d"
}
step_fid_full() {
    local d; d=$(run_and_find fid_full "$(fid_glob full)" just fid telecom smoke) || { fail_cmd fid_full "$d"; return 1; }
    check fid_full "$d" fid "$d" --n 3 --solve-real 3
}
step_fid_cond() {
    local cond="$1" step="fid_$1" d
    d=$(run_and_find "$step" "$(fid_glob "$cond")" just fid telecom smoke "$cond") || { fail_cmd "$step" "$d"; return 1; }
    check "$step" "$d" fid "$d" --n 3
}
step_abl_report() {
    local exp=() c
    for c in "${CONDS[@]}"; do
        local f="$STATE/fid_$c.dir"; [ "$c" = full ] && f="$STATE/fid_full.dir"
        [ -s "$f" ] || { fail_cmd abl_report "" "no recorded out-dir for $c — run its step first"; return 1; }
        exp+=("$c=$(cat "$f")")
    done
    echo "[smoke] abl_report: just abl-report $SKILL  (log $STATE/abl_report.log)"
    just abl-report "$SKILL" > "$STATE/abl_report.log" 2>&1 || { fail_cmd abl_report; return 1; }
    check abl_report "(report of the 4 runs above)" abl "$SKILL" "${exp[@]}"
}
step_runs() {
    local side="$1" step="runs_$1" d
    d=$(run_and_find "$step" "$ART/telecom/runs/$side/*" \
        env SIM_MCP_URL=http://localhost:8096/mcp/sse just exp "runs/$side" telecom_smoke) \
        || { fail_cmd "$step" "$d"; return 1; }
    check "$step" "$d" run "$d" --n 4
}
step_agree() {
    local before_s before_r sim real gs="$ART/$SKILL*/evals/agreement/full/2*" gr="$ART/$SKILL*/evals/agreement/real/2*"
    before_s=$(snap "$gs"); before_r=$(snap "$gr")
    echo "[smoke] agree: just agree $SKILL smoke  (log $STATE/agree.log)"
    just agree "$SKILL" smoke > "$STATE/agree.log" 2>&1 || { fail_cmd agree; return 1; }
    sim=$(new_dir "$before_s" "$gs") && real=$(new_dir "$before_r" "$gr") || { fail_cmd agree "" "no new agreement cells"; return 1; }
    {
        uv run --extra explore python scripts/agreement/compare.py "$sim" "$real" &&
        uv run --extra explore python scripts/agreement/behavior.py "$sim" "$real" &&
        just agree-report "$SKILL" &&
        uv run --extra explore python scripts/agreement/report_html.py "$sim"
    } >> "$STATE/agree.log" 2>&1 || { fail_cmd agree "$sim" "compare/behavior/report failed — see $STATE/agree.log"; return 1; }
    check agree "$sim" agree "$sim" "$real" --n 4
}

run_step() {
    case "$1" in
        fid_pay) step_fid_pay;;
        fid_full) step_fid_full;;
        fid_minimal_skill|fid_bare_skill|fid_null_skill) step_fid_cond "${1#fid_}";;
        abl_report) step_abl_report;;
        runs_sim) step_runs sim;;
        runs_real) step_runs real;;
        agree) step_agree;;
    esac
}

table() {
    echo
    printf '%-18s %-5s %s\n' STEP RESULT "OUT-DIR — DETAIL"
    local s st
    for s in "${STEPS[@]}"; do
        st=$(cat "$STATE/$s.status" 2>/dev/null || echo "-")
        printf '%-18s %-5s %s — %s\n' "$s" "$st" "$(cat "$STATE/$s.dir" 2>/dev/null)" "$(cat "$STATE/$s.detail" 2>/dev/null)"
    done
    echo "state: $STATE"
}

echo "[smoke] state dir $STATE"
preflight || { echo "[smoke] preflight failed — nothing run."; exit 1; }

started=""
[ -z "$FROM" ] && started=1
rc=0
for s in "${STEPS[@]}"; do
    [ "$s" = "$FROM" ] && started=1
    [ -n "$started" ] || continue
    rm -f "$STATE/$s".{status,dir,detail}
    t0=$(date +%s)
    run_step "$s" || { rc=1; echo "[smoke] $s FAILED after $(( ($(date +%s)-t0)/60 )) min — stopping."; break; }
    echo "[smoke] $s passed in $(( ($(date +%s)-t0)/60 )) min"
    [ "$s" = "$TO" ] && break
done
table
exit $rc
