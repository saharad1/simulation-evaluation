#!/usr/bin/env bash
# Live progress for the retail fidelity conditions. Read-only; Ctrl-C to leave.
#
#   scripts/fidelity/watch.sh          # refresh every 15s
#   scripts/fidelity/watch.sh once     # print one snapshot and exit (for a quick check)
#
# Counts per-task directories under the NEWEST run dir of each condition, so it follows whatever is
# running without being told. `errored` is the column that matters: a throttled LLM call surfaces as
# verdict="errored", never as bad fidelity, so a non-zero count there means re-run that condition.
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

ROWS=(
  "full:tau2-retail" "minimal_skill:tau2-retail-minskill" "bare_skill:tau2-retail-bareskill"
  "null_skill:tau2-retail-nullskill" "spec_only:tau2-retail"
)
TOTAL="${FID_TOTAL:-104}"
# Runs at or after this stamp were produced by a harness that withholds api.json from the agent
# (skill_backend.py::_NOT_STAGED). Anything older measured a different system and is NOT comparable —
# shown as `stale` so a pre-fix baseline can never be mistaken for a fresh result. Pre-fix runs are
# also named `PREFIX-<stamp>-n<tasks>`, so the marker survives any future cutoff change.
CUTOFF="${FID_CUTOFF:-2026-08-20}"

snapshot() {
    echo "retail fidelity — $(date '+%F %H:%M:%S')   ($TOTAL tasks per condition)"
    echo
    for row in "${ROWS[@]}"; do
        cond="${row%%:*}"; skill="${row##*:}"
        # Newest run dir for this condition, whatever its stamp.
        dir=$(ls -dt "artifacts/taubench/$skill/evals/fidelity/$cond"/"$CUTOFF"*/ 2>/dev/null | head -1)
        [ -z "$dir" ] && dir=$(ls -dt "artifacts/taubench/$skill/evals/fidelity/$cond"/*/ 2>/dev/null | head -1)
        dir="${dir%/}"
        if [ -n "$dir" ] && [ -f "$dir/results.json" ]; then
            # state=off conditions hold no world, so tasks_faithful is structurally 0 — the wiring,
            # not fidelity. Report the response axis for them (valid in every condition) instead of a
            # 0 that reads as catastrophic failure. Mirrors `just abl-report`'s "n/a (no state)".
            read -r f e st <<<"$(python3 -c "
import json
d=json.load(open('$dir/results.json')); s=d['summary']
state_on=(d.get('config',{}).get('ablation') or {}).get('state', True)
if state_on:
    print(s['tasks_faithful'], s.get('tasks_response_error',0), 'on')
else:
    sc=(d.get('response_summary') or {}).get('score') or {}
    print(f\"respF1={sc.get('f1',0):.3f}\", s.get('tasks_response_error',0), 'off')" 2>/dev/null || echo '? ? on')"
            stamp=$(basename "$dir")
            if [[ "$stamp" == PREFIX-* ]] || [[ "$stamp" < "$CUTOFF" ]]; then
                printf "  %-14s stale  faithful=%s/%s  (pre-fix: %s) — awaiting re-run\n" "$cond" "$f" "$TOTAL" "$stamp"
            else
                if [ "$st" = off ]; then
                    printf "  %-14s DONE   n/a (no state) %s  errored=%s   %s\n" "$cond" "$f" "$e" "$stamp"
                else
                    printf "  %-14s DONE   faithful=%s/%s  errored=%s   %s\n" "$cond" "$f" "$TOTAL" "$e" "$stamp"
                fi
            fi
            continue
        fi
        if grep -qa '^\[fid\] eval FAILED' "/tmp/fid-retail-$cond.log" 2>/dev/null; then
            printf "  %-14s FAILED  → tail /tmp/fid-retail-%s.log\n" "$cond" "$cond"; continue
        fi
        n=0; [ -n "$dir" ] && n=$(ls "$dir/tasks" 2>/dev/null | wc -l | tr -d ' ')
        if [ -n "$dir" ] && [ "$n" -gt 0 ]; then
            pct=$(( n * 100 / TOTAL ))
            printf "  %-14s %-25s %3d/%s %3d%%\n" "$cond" "$(printf '%*s' $((pct/4)) '' | tr ' ' '#')" "$n" "$TOTAL" "$pct"
        else
            printf "  %-14s queued\n" "$cond"
        fi
    done
    echo
    for L in A B; do
        printf "  lane %s: %s\n" "$L" "$(tail -1 "/tmp/fid-lane$L.log" 2>/dev/null | cut -c1-70)"
    done
}

[ "${1:-}" = once ] && { snapshot; exit 0; }
while :; do printf '\033[H\033[2J'; snapshot; sleep 15; done
