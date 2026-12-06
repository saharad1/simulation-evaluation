#!/usr/bin/env bash
# Overnight agreement queue. Runs a sequence of cells, compares each as it lands, and writes one
# summary at the end. Designed to be started and left alone.
#
#   caffeinate -dimsu scripts/agreement/overnight.sh          # ALWAYS run under caffeinate
#   scripts/agreement/overnight.sh --dry-run                  # print the plan and cost, run nothing
#
# WHY caffeinate: these are multi-hour runs. If the Mac sleeps, in-flight HTTP calls to the gateway
# die and the harness sessions go stale. `-dimsu` = keep display/idle/disk/system awake and assert
# even on battery. The script REFUSES to start without it rather than losing a night's work —
# checked, not assumed, because "I thought I ran it under caffeinate" is exactly the failure that
# costs 8 hours.
#
# EVERY cell here is resumable: if the gateway hangs (documented 17-95 min stalls with nothing timing
# out — fidelity.py:836), kill the queue, and re-running this script skips whatever already
# completed. That is why each step passes --resume against a discovered cell rather than always
# starting fresh.
#
# ORDER MATTERS AND IS NOT ARBITRARY:
#   1. the 52-task ladder rungs come first — they are the result; the shared real side is paid once
#   2. the variance study last — it is diagnostic, and the cheapest thing to lose if the night is cut
set -uo pipefail          # NOT -e: one failed cell must not abandon the rest of the queue

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
SKILL="${SKILL:-tau2-retail}"
DRY=""
[ "${1:-}" = "--dry-run" ] && DRY=1

# --- caffeinate guard ---------------------------------------------------------------------------
# Detect an ancestor caffeinate rather than a flag, so it cannot be satisfied by claiming it.
if [ -z "$DRY" ] && [ -z "${AGREEMENT_NO_CAFFEINATE:-}" ]; then
    if ! ps -o command= -p "$(ps -o ppid= -p $$ | tr -d ' ')" 2>/dev/null | grep -q caffeinate \
       && ! pgrep -qx caffeinate; then
        echo "REFUSING: no caffeinate detected. A multi-hour run dies if the Mac sleeps."
        echo "  start with:  caffeinate -dimsu scripts/agreement/overnight.sh"
        echo "  (override with AGREEMENT_NO_CAFFEINATE=1 if you know the machine stays awake)"
        exit 1
    fi
fi

# --- preflight gate ------------------------------------------------------------------------------
# A skill whose transform does not reproduce its seed produces state numbers that measure the
# TRANSFORM, not the simulator — and nothing downstream can detect it. Checked here, before hours of
# paid runs, rather than discovered afterwards. Read-only and instant.
if ! uv run --extra explore python scripts/agreement/preflight.py "$SKILL" >/tmp/agree-preflight.log 2>&1; then
    echo "REFUSING: $SKILL is not ready for the agreement pipeline —"
    sed 's/^/    /' /tmp/agree-preflight.log
    echo "    (re-check with: just agree-check $SKILL)"
    exit 1
fi
echo "[preflight] $SKILL ready"

LOG_DIR="${LOG_DIR:-/tmp/agree-overnight}"
mkdir -p "$LOG_DIR"
STARTED=$(date +%s)
echo "=== agreement overnight queue — $(date) ==="
echo "    skill=$SKILL  logs=$LOG_DIR"

# Newest COMPLETE real cell for a given task count — what later rungs reuse instead of paying again.
# Matched on task count AND config length so a partial cell or an older 10-task cell can never be
# picked up as the pair for a 52-task run.
find_real() {   # $1 = expected task count  $2 = num_trials  $3 = temperature
    # Task count AND trials AND temperature must ALL match. A partial cell, an older 10-task cell, or
    # a greedy real side paired against a sampled sim side would each yield a normal-looking number
    # that means nothing — the `vary` cell at t=0.7 must not reuse the t=0.0 real side, or the drift
    # it exists to measure gets attributed to the simulator.
    local want="$1" trials="$2" temp="$3" d ok
    for d in $(ls -1dr artifacts/taubench/"$SKILL"/evals/agreement/real/*/ 2>/dev/null); do
        [ -f "$d/config.used.json" ] || continue
        ok=$(REAL_DIR="$d" WANT="$want" TRIALS="$trials" TEMP="$temp" python3 -c '
import json, os, pathlib
d = pathlib.Path(os.environ["REAL_DIR"])
want, trials, temp = int(os.environ["WANT"]), int(os.environ["TRIALS"]), float(os.environ["TEMP"])
c = json.loads((d / "config.used.json").read_text())
n = len(list((d / "tasks").glob("*")))
print("yes" if (len(c.get("task_ids") or []) == want and n >= want * trials
                and int(c.get("num_trials") or 1) == trials
                and abs(float(c.get("temperature") or 0) - temp) < 1e-9) else "no")
' 2>/dev/null || echo no)
        [ "$ok" = yes ] && { echo "${d%/}"; return 0; }
    done
    return 1
}

# Newest cell of a condition, for --resume. An interrupted cell is continued; a finished one costs
# nothing to re-enter (resume detects every task done and makes zero LLM calls — verified).
find_cell() {   # $1 = condition
    ls -1dr artifacts/taubench/"$SKILL"/evals/agreement/"$1"/*/ 2>/dev/null | head -1 | sed 's:/$::'
}

run_cell() {    # $1 = entry  $2 = cond  $3 = task count  $4 = trials  $5 = temperature  $6.. = extra
    local entry="$1" cond="$2" want="$3" trials="$4" temp="$5"; shift 5
    local log="$LOG_DIR/$entry-$cond.log" cell real
    # Explicit empty init: macOS ships bash 3.2, where `set -u` treats "${arr[*]}" on an
    # unset-because-empty array as an unbound variable error.
    local args=(); [ $# -gt 0 ] && args=("$@")
    echo
    echo "--- [$(date +%H:%M)] $entry / $cond ---"

    cell=$(find_cell "$cond")
    if [ -n "$cell" ]; then
        # A cell with a config declares its own size; a KILLED cell has no config (it never reached
        # the write), so its size is unknown here and the runner's own resume check validates it.
        # Skipping configless cells would defeat resume for the case it exists for — a killed run.
        local cell_ids=""
        [ -f "$cell/config.used.json" ] && cell_ids=$(python3 -c "import json;print(len(json.load(open('$cell/config.used.json'))['task_ids']))" 2>/dev/null || echo "")
        # Captures live flat once flattened, or nested under <domain>/runs/sim/ if the run was killed
        # before its flatten. Count both so the log line reports what is actually recoverable.
        local have
        have=$(( $(ls "$cell/tasks" 2>/dev/null | wc -l | tr -d ' ') + $(ls "$cell"/*/runs/*/*/tasks 2>/dev/null | wc -l | tr -d ' ') ))
        # A configless (killed) cell only resumes when its captures could plausibly belong to THIS
        # entry: never more than it needs. Without this, `vary` (10 tasks) would resume into a
        # 52-task cell killed mid-run and inherit 11 tasks measured at a different temperature.
        [ -z "$cell_ids" ] && [ "$have" -gt "$(( want * trials ))" ] && cell_ids="mismatch"
        if [ -z "$cell_ids" ] || [ "$cell_ids" = "$want" ]; then
            args+=(--resume "$cell")
            echo "    resuming $(basename "$cell") ($have/$want captured$([ -z "$cell_ids" ] && echo ", killed mid-run"))"
        fi
    fi
    # Reuse a real side when one of the right size exists — saves ~1/3 of the cell's cost, and keeps
    # every rung compared against the SAME real run rather than against its own.
    if real=$(find_real "$want" "$trials" "$temp"); then
        args+=(--real-run "$real")
        echo "    reusing real side $(basename "$real")"
    fi

    if [ -n "$DRY" ]; then
        echo "    would run: just agree $SKILL $entry $cond ${args[*]:-}"
        return 0
    fi
    if just agree "$SKILL" "$entry" "$cond" "${args[@]:-}" >"$log" 2>&1; then
        echo "    [$(date +%H:%M)] cell done → $log"
    else
        echo "    [$(date +%H:%M)] FAILED (see $log) — continuing the queue"
        tail -3 "$log" | sed 's/^/      /'
        return 1
    fi
    # Compare immediately: it is free, and it means a crash later in the night still leaves every
    # earlier cell with its numbers and its HTML report on disk.
    uv run --extra explore python scripts/agreement/compare.py --skill "$SKILL" --condition "$cond" \
        >"$LOG_DIR/$entry-$cond-compare.log" 2>&1 \
        && grep -E "calls exact|write set|state identical|mean field" "$LOG_DIR/$entry-$cond-compare.log" \
           | sed 's/^/      /' \
        || echo "      compare failed — see $LOG_DIR/$entry-$cond-compare.log"
}

# --- the queue ----------------------------------------------------------------------------------
# 52-task ladder: the result. `full` first because it pays the shared real side the others reuse.
run_cell half full          52 1 0.0
run_cell half minimal_skill 52 1 0.0
run_cell half bare_skill    52 1 0.0
# Variance study last: diagnostic, and the cheapest thing to lose if the night is cut short. It
# quantifies how much of the observed divergence is user-simulator drift rather than simulator error
# — the confound limiting every number above. Its own real side (3 trials at t=0.7), so no reuse.
run_cell vary full          10 3 0.7

echo
echo "=== queue finished after $(( ($(date +%s) - STARTED) / 60 )) min — $(date) ==="
[ -n "$DRY" ] && exit 0
uv run --extra explore python scripts/agreement/report.py "$SKILL" 2>&1 | sed -n '/^# /,$p'
echo
echo "cells:"; ls -1d artifacts/taubench/"$SKILL"/evals/agreement/*/*/ 2>/dev/null | sed 's/^/  /'
echo "reports: compare.html in each cell · logs in $LOG_DIR"
