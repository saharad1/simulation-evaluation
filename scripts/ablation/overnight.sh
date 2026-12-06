#!/usr/bin/env bash
# The full retail ablation, unattended. Launch under caffeinate; read the log in the morning.
#
#   caffeinate -dimsu nohup scripts/ablation/overnight.sh > /tmp/overnight_retail.log 2>&1 &
#
# PORT SERIALISATION IS THE WHOLE DESIGN. A condition is a PROCESS on a port, and two runs on one
# port would fight over which skill is attached — fidelity.sh attaches on demand, so the loser
# would score the wrong skill and still look like a normal run. So: everything touching :8086
# (full, and both tau2-retail-fix runs, which are skill swaps hosted by the full process) runs
# SEQUENTIALLY in one lane; the other conditions have their own ports and run in parallel lanes.
#
# Nothing here restarts a harness — fidelity.sh refuses a wrong-condition port rather than fixing
# it, and a refusal is the correct outcome for an unattended run.
set -uo pipefail          # NOT -e: one failed run must not abandon the remaining lanes
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
LOGS=/tmp/overnight-retail; mkdir -p $LOGS
say() { echo "[$(date '+%H:%M:%S')] $*"; }

run() {  # run <tag> <entry> <condition>
    local tag=$1 entry=$2 cond=$3
    say "START  $tag  (entry=$entry cond=$cond)"
    if just fid retail "$entry" "$cond" > "$LOGS/$tag.log" 2>&1; then
        say "OK     $tag"
    else
        say "FAILED $tag  — see $LOGS/$tag.log (tail below)"
        tail -12 "$LOGS/$tag.log" | sed 's/^/         /'
    fi
}

say "=== preflight"
for c in full minimal_skill bare_skill null_skill no_skill; do
    p=$(scripts/harness_grid.sh port "$c")
    if curl -sS -o /dev/null -f "http://localhost:$p/health" 2>/dev/null; then
        printf "  %-14s :%s up\n" "$c" "$p"
    else
        printf "  %-14s :%s DOWN — its runs will refuse\n" "$c" "$p"
    fi
done
# A run started while Run A still holds :8086 would collide. Wait it out rather than racing.
while pgrep -f "fidelity.sh retail cancel18 full" >/dev/null; do say "waiting: cancel18 still on :8086"; sleep 60; done

say "=== lane 1: :8086 serialised (full x2, then the two -fix runs)"
(
    run full-writes-r1  writes       full
    run full-writes-r2  writes       full      # the repeat: run-to-run spread, so the table can
                                               # say whether a 5-point gap is real
    run fix-writes      writes_fix   full      # 6th column: full + the append-refund edit
    run fix-cancel18    cancel18_fix full      # the isolating control on the 18 cancel tasks
) > "$LOGS/lane1.trace" 2>&1 &
L1=$!

say "=== lane 2+3: :8087 and :8088 in parallel"
run min-writes  writes minimal_skill &
L2=$!
run bare-writes writes bare_skill &
L3=$!
wait $L2 $L3; say "lanes 2+3 done"

say "=== lane 4+5: :8090 and :8091 in parallel"
run null-writes writes null_skill &
L4=$!
run noskill-writes writes no_skill &
L5=$!
wait $L4 $L5; say "lanes 4+5 done"

wait $L1; cat "$LOGS/lane1.trace"; say "lane 1 done"

say "=== reports"
{
    echo "########## abl-report (text)"; just abl-report tau2-retail 2>&1
    echo; echo "########## paired bootstrap"; python3 scripts/ablation/paired_bootstrap.py tau2-retail 2>&1
    echo; echo "########## divergence decomposition"; python3 scripts/ablation/divergence_decompose.py tau2-retail 2>&1
    echo; echo "########## contract split (cancellation vs rest)"; python3 scripts/ablation/contract_split.py tau2-retail 2>&1
    echo; echo "########## seed ceiling (full r1)"
    d=$(ls -td artifacts/taubench/tau2-retail/evals/fidelity/full/*/ | head -1)
    python3 scripts/fidelity/seed_ceiling.py "$d" 2>&1
} > "$LOGS/reports.txt" 2>&1
say "reports -> $LOGS/reports.txt"

say "=== errored-task gate (a condition with errors must be re-run, not reported)"
python3 - <<'PY'
import json, pathlib
root = pathlib.Path("artifacts/taubench")
for res in sorted(root.glob("tau2-retail*/evals/fidelity/*/*/results.json")):
    d = json.loads(res.read_text())
    abl = (d.get("config") or {}).get("ablation") or {}
    rows = d.get("rows") or []
    err = sum(1 for r in rows if r.get("real_error") or r.get("sim_error") or r.get("response_error"))
    if rows:
        print(f"  {abl.get('condition','?'):<14} {d['config'].get('skill',''):<22} "
              f"n={len(rows):<4} errored={err:<4} {'OK' if err == 0 else 'RE-RUN'}  {res.parent.name}")
PY
say "=== DONE"
