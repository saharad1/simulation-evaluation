#!/usr/bin/env bash
# Follow ONE condition as tasks land.
#
#   scripts/fidelity/tail.sh full
#   scripts/fidelity/tail.sh minimal_skill
#
# Why not `tail -f` the eval log: the eval prints a line per task, but Python block-buffers stdout
# when it is redirected to a file, so the log sits frozen at the startup banner for ~an hour and then
# dumps everything at once. Per-task directories appear on disk immediately, so this watches those.
#
# Tasks already finished when you attach are reported as ONE catch-up line, not replayed with fake
# timestamps — their real completion times are not recoverable, and printing them as 00:00 makes a
# healthy run look broken.
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

cond="${1:?usage: fid_tail.sh <condition>   (full|minimal_skill|bare_skill|null_skill|spec_only)}"
case "$cond" in
    minimal_skill) skill=tau2-retail-minskill ;;
    bare_skill)    skill=tau2-retail-bareskill ;;
    null_skill)    skill=tau2-retail-nullskill ;;
    full|spec_only) skill=tau2-retail ;;
    *) echo "unknown condition '$cond'"; exit 1 ;;
esac
TOTAL="${FID_TOTAL:-104}"

dir=$(ls -dt "artifacts/taubench/$skill/evals/fidelity/$cond"/[0-9]*/ 2>/dev/null | head -1); dir="${dir%/}"
[ -n "$dir" ] || { echo "no run dir yet for '$cond' — still queued behind another condition."; exit 1; }

count_done() { ls "$dir/tasks" 2>/dev/null | wc -l | tr -d ' '; }

summarise() {
    python3 -c "
import json;s=json.load(open('$dir/results.json'))['summary']
print(f\"faithful={s['tasks_faithful']}/{s['n_tasks']}  errored={s.get('tasks_response_error',0)}  diverged={s['tasks_diverged_verdict']}\")"
}

n0=$(count_done)
# The run started when its first task dir was written — gives an honest rate from the whole run,
# not just from the moment you attached.
first=$(ls -tr "$dir/tasks" 2>/dev/null | head -1)
t0=$([ -n "$first" ] && stat -f '%m' "$dir/tasks/$first" || date +%s)

echo "following $cond  →  $(basename "$dir")"
printf "  %s/%s already done when attached" "$n0" "$TOTAL"
[ "$n0" -gt 0 ] && printf " (run started %s)" "$(date -r "$t0" '+%H:%M:%S')"
echo; echo "  new tasks appear below — Ctrl-C to leave (read-only, the run is unaffected)"; echo

prev=$n0
while :; do
    if [ -f "$dir/results.json" ]; then
        echo; echo "  DONE — $(summarise)"; echo "  report: open $dir/results.html"; exit 0
    fi
    n=$(count_done)
    if [ "$n" -gt "$prev" ]; then
        now=$(date +%s); el=$(( now - t0 ))
        # Rate over the whole run so far; ETA from the remaining count.
        rate=$(( el / (n>0?n:1) ))
        left=$(( (TOTAL - n) * rate ))
        newest=$(ls -t "$dir/tasks" | head -1)
        printf "  [%3d/%s] task %-5s  %ds/task  eta %02d:%02d  (%s)\n" \
            "$n" "$TOTAL" "$newest" "$rate" $((left/3600)) $(((left%3600)/60)) "$(date '+%H:%M:%S')"
        prev=$n
    fi
    sleep 10
done
