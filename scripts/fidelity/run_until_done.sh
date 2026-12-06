#!/usr/bin/env bash
# Run a fidelity eval to completion, restarting it whenever the LLM gateway stalls.
#
#   scripts/fidelity/run_until_done.sh <config.json> <out-dir> [stall-minutes]
#   scripts/fidelity/run_until_done.sh /tmp/bare.json artifacts/.../bare_skill/run-1
#
# WHY THIS EXISTS
# The gateway intermittently accepts a /chat/completions request and never answers. The harness log
# shows `Retrying request to /chat/completions` and then goes silent; observed gaps of 17-95 minutes,
# and one recovered on its own after 95. Nothing in the chain times out, so the eval blocks forever on
# one task. Two of the first three 104-task runs stalled this way.
#
# The eval now resumes (a task with `tasks/<id>/row.json` is already scored and is reused), so a
# restart is cheap: it re-runs only the stalled task and whatever is left. This script supplies the
# missing half — noticing the stall and doing the restart.
#
# STALL = no new scored task for `stall-minutes`. Progress is measured by counting `row.json` files,
# not log output: rows are the resume unit, so "no new row" is exactly "no forward progress".
#
# Default 15 minutes, from the FULL retail distribution over 128 scored tasks:
#
#   condition       median   p90    max
#   bare_skill        41s   104s   542s
#   minimal_skill     97s   272s   616s
#
# An earlier 4-minute default was set from the median of the first 11 tasks and killed legitimately
# running work: 240s is BELOW minimal_skill's p90, so roughly one task in ten was cut off mid-flight.
# The threshold has to clear the slow TAIL, not the median — a task's cost scales with its gold
# sequence length and its prompt size, so the spread is wide by construction.
#
# 15 min is ~1.5x the slowest observed task (616s) and still under the shortest observed stall
# (17 min). The asymmetry favours patience: a false kill throws away up to 10 minutes of real work,
# while waiting out a true stall only costs idle minutes that resume then recovers anyway.
# Raise it further for telecom, whose dialogues run longer than retail's CRUD sequences.
#
# `out` MUST be pinned (that is what makes the run resumable), so the run does NOT get a fresh
# timestamped directory. Pass a new dir per experiment.
set -uo pipefail

CFG="${1:?usage: fidelity_run.sh <config.json> <out-dir> [stall-minutes]}"
OUT="${2:?out dir — must be pinned so the run can resume into it}"
STALL_MIN="${3:-15}"
MAX_RESTARTS="${MAX_RESTARTS:-20}"

EVAL_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$EVAL_REPO"

[ -f "$CFG" ] || { echo "[run] no config at $CFG" >&2; exit 1; }
[ -n "${SIM_MCP_URL:-}" ] || { echo "[run] SIM_MCP_URL is not set — which harness?" >&2; exit 1; }

# `out` is injected rather than required in the config, so the same config can drive several runs.
CFG_PINNED=$(mktemp -t "fidrun.XXXXXX.json")
python3 - "$CFG" "$OUT" "$CFG_PINNED" <<'PY'
import json, sys, pathlib
src, out, dst = sys.argv[1:4]
c = json.loads(pathlib.Path(src).read_text())
c["out"] = out
pathlib.Path(dst).write_text(json.dumps(c, indent=2))
PY
trap 'rm -f "$CFG_PINNED"' EXIT

scored() { ls "$OUT"/tasks/*/row.json 2>/dev/null | wc -l | tr -d ' '; }

LOG="${FID_LOG:-/tmp/fidrun-$(basename "$OUT").log}"
echo "[run] config=$CFG  out=$OUT  harness=$SIM_MCP_URL"
echo "[run] stall threshold ${STALL_MIN}m, max $MAX_RESTARTS restarts, log $LOG"

for attempt in $(seq 1 "$MAX_RESTARTS"); do
    before=$(scored)
    echo "[run] attempt $attempt — $before task(s) already scored"
    uv run --extra explore python -m simulation_evaluation.tau2_kit eval --config "$CFG_PINNED" \
        >>"$LOG" 2>&1 &
    pid=$!

    # Watch for progress. Poll on the minute: a stall lasts many minutes, so a tighter loop only
    # burns CPU. `kill -0` is the liveness check — the eval exiting is the normal way out.
    last=$(scored); idle=0
    while kill -0 "$pid" 2>/dev/null; do
        sleep 60
        now=$(scored)
        if [ "$now" != "$last" ]; then
            last=$now; idle=0
        else
            idle=$((idle + 1))
            [ "$idle" -ge "$STALL_MIN" ] && {
                echo "[run] STALLED — no new task in ${STALL_MIN}m at $now/104; killing, will resume"
                kill "$pid" 2>/dev/null; sleep 3; kill -9 "$pid" 2>/dev/null
                break
            }
        fi
    done
    wait "$pid" 2>/dev/null; rc=$?

    if [ -f "$OUT/results.html" ]; then
        echo "[run] COMPLETE after $attempt attempt(s) — $(scored) tasks → $OUT"
        grep -E "MICRO|responses: FIELD|^ *LEAF|compared [0-9]+ tasks|db-hash|seed S0" "$LOG" | tail -8
        # A run can finish "successfully" while a slice of it never really ran: a task whose sim
        # side hit a transport failure is recorded with `response_error` and its calls are EXCLUDED
        # from the response grade — correctly (a connection error is not infidelity), but silently.
        # That is how a 17-minute gateway outage turned into a null_skill run graded on 488 calls
        # while every other condition was graded on 516, with a rate that looked better precisely
        # because the hardest write calls had dropped out of the denominator.
        #
        # So: say it, loudly, at the end. Not a failure — the artifacts are valid for the tasks that
        # ran — but a run whose denominator differs cannot go in a comparison table.
        python3 - "$OUT/results.json" <<'PY' || true
import json, sys
try:
    d = json.load(open(sys.argv[1]))
except Exception:
    sys.exit(0)
rows = d.get("rows") or []
bad = [r["task_id"] for r in rows if r.get("response_error")]
raw = sum(len(((r.get("responses") or {}).get("calls") or [])) for r in rows)
scored_calls = (d.get("response_summary") or {}).get("total_calls") or 0
if not bad:
    print(f"[run] integrity OK — {len(rows)} tasks, all {raw} calls scored")
    sys.exit(0)
pct = 100.0 * len(bad) / max(len(rows), 1)
print(f"[run] ⚠️  NOT COMPARABLE — {len(bad)}/{len(rows)} task(s) ({pct:.0f}%) hit a transport error, "
      f"so {raw - scored_calls} of {raw} calls were EXCLUDED from the grade "
      f"({scored_calls} scored).")
print(f"[run]     failed tasks: {', '.join(map(str, bad[:15]))}{' …' if len(bad) > 15 else ''}")
print(f"[run]     the rates are computed over a SMALLER denominator than a clean run's — re-run "
      f"these tasks before putting this beside another condition.")
PY
        exit 0
    fi

    # No results.html and the process is gone: either we killed it (stall) or it died.
    #
    # Zero progress on an attempt is NOT a reason to stop. The gateway stalls on whichever task is
    # in flight, so hitting the same task twice in a row is expected — and that is precisely when
    # retrying is right, since a stall is a property of the request, not of the task. Bailing out
    # here (an earlier version did) turned a recoverable stall into a lost run.
    #
    # The real runaway guard is MAX_RESTARTS. What zero progress earns is a louder line, so a
    # genuinely stuck task is visible in the log rather than buried in identical restarts.
    after=$(scored)
    if [ "$after" = "$before" ]; then
        stuck=$((${stuck:-0} + 1))
        echo "[run] attempt $attempt made NO progress (still $after) — restart $stuck with no gain" >&2
        [ "$stuck" -ge 5 ] && {
            echo "[run] 5 attempts with no progress at $after task(s) — stopping, this is not a" >&2
            echo "      transient stall. Check $LOG and the harness log." >&2
            exit 1
        }
    else
        stuck=0
    fi
    echo "[run] attempt $attempt ended rc=$rc at $after task(s) — restarting"
done

echo "[run] gave up after $MAX_RESTARTS attempts at $(scored) task(s). Check $LOG" >&2
exit 1
