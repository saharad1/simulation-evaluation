#!/usr/bin/env bash
# The retail ablation grid on the PROMOTED family (parent carries the verified cancel-refund
# contract; all three variants rebuilt from it by make_min_skill.py).
#
#   caffeinate -dimsu nohup scripts/ablation/grid.sh > /tmp/grid_retail.log 2>&1 &
#
# WHAT CHANGED SINCE THE 2026-08-23 EVENING ATTEMPT
#   * fidelity.sh now VERIFIES the served world against the seed before running (Precondition 3).
#     The previous attempt scored two conditions against a 3-user stub because the "already
#     attached" path skipped seeding and checked only that something was attached.
#   * cancel18 runs FIRST and gates the grid: if the promoted contract did not take effect there is
#     no point paying for 5x104.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
LOGS=/tmp/grid-retail; mkdir -p $LOGS
say() { echo "[$(date '+%H:%M:%S')] $*"; }
run() { local tag=$1 entry=$2 cond=$3
    say "START  $tag"
    if just fid retail "$entry" "$cond" > "$LOGS/$tag.log" 2>&1; then
        grep -E "served world|re-seeded" "$LOGS/$tag.log" | sed 's/^/         /'
        say "OK     $tag"; return 0
    else
        say "FAILED $tag"; tail -12 "$LOGS/$tag.log" | sed 's/^/         /'; return 1
    fi
}

say "=== gate: cancel18 on the promoted parent (was 0/18 on both prior drafts)"
run gate-cancel18 cancel18 full
GATE=$(uv run python - <<'PY'
import json, pathlib
base = pathlib.Path("artifacts/taubench/tau2-retail/evals/fidelity/full")
runs = [d for d in base.iterdir() if d.name[:4].isdigit() and (d / "results.json").exists()]
best = None
for d in sorted(runs, key=lambda p: p.name, reverse=True):
    s = json.loads((d / "results.json").read_text())["summary"]
    if s.get("n_tasks") == 18:
        best = s; break
print(best.get("tasks_faithful", 0) if best else 0)
PY
)
say "gate: $GATE/18 cancellation tasks faithful"
if [ "${GATE:-0}" -lt 10 ]; then
    say "GATE FAILED (<10/18) — the promoted contract did not take effect."
    say "Stopping before the grid. Diagnose with: python3 scripts/ablation/sideeffect_audit.py tau2-retail --verbose"
    exit 1
fi
say "gate passed — running the grid"

say "=== lanes: one condition per port, all five concurrent (each has its own process)"
run full-r1  writes full          & P1=$!
run min      writes minimal_skill & P2=$!
run bare     writes bare_skill    & P3=$!
run null     writes null_skill    & P4=$!
run noskill  writes no_skill      & P5=$!
wait $P1 $P2 $P3 $P4 $P5; say "grid done"

say "=== repeat run of full, for run-to-run spread"
run full-r2 writes full

say "=== reports"
{
    echo "########## abl-report"; just abl-report tau2-retail 2>&1
    echo; echo "########## paired bootstrap"; python3 scripts/ablation/paired_bootstrap.py tau2-retail 2>&1
    echo; echo "########## divergence decomposition"; python3 scripts/ablation/divergence_decompose.py 2>&1
    echo; echo "########## contract split"; python3 scripts/ablation/contract_split.py 2>&1
    echo; echo "########## dropped vs silent side effects"; python3 scripts/ablation/sideeffect_audit.py tau2-retail 2>&1
} > "$LOGS/reports.txt" 2>&1
say "reports -> $LOGS/reports.txt"

say "=== integrity gate"
uv run python - <<'PY'
import json, pathlib
for res in sorted(pathlib.Path("artifacts/taubench").glob("tau2-retail*/evals/fidelity/*/2026-*/results.json")):
    d = json.loads(res.read_text()); rows = d.get("rows") or []
    if not rows: continue
    abl = (d.get("config") or {}).get("ablation") or {}
    err = sum(1 for r in rows if r.get("real_error") or r.get("sim_error") or r.get("response_error"))
    miss = sum(len([c for c in (call.get("cells") or []) if c.get("cat") == "missing"])
               for r in rows for call in ((r.get("responses") or {}).get("calls") or []))
    corr = sum(len([c for c in (call.get("cells") or []) if c.get("cat") == "correct"])
               for r in rows for call in ((r.get("responses") or {}).get("calls") or []))
    stub = miss > corr           # the stub-world signature: missing dominates correct
    print(f"  {abl.get('condition','?'):<14} n={len(rows):<4} err={err:<3} "
          f"missing/correct={miss}/{corr} {'STUB-WORLD?' if stub else 'world ok':<12} "
          f"{'OK' if err == 0 and not stub else 'RE-RUN'}  {res.parent.name}")
PY
say "=== DONE"
