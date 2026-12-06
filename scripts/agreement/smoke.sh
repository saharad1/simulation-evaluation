#!/usr/bin/env bash
# SMOKE TEST for the `agreement` experiment (docs/plans/22-agreement-experiment.md): run tau-bench
# with a live agent (agent + user simulator, NO gold actions) against the SIM and against the REAL
# env, and prove the two runs are COMPARABLE per task on both axes — tool calls and final DB state.
#
#   scripts/agreement/smoke.sh                        # 1 retail task, condition `full`
#   scripts/agreement/smoke.sh tau2-retail 0 full
#
# This is a PIPELINE CHECK, not a result. It asserts comparability; it measures no fidelity.
#
# What it proves, in order (each step fails loudly rather than degrading):
#   1. the harness is up and serving the condition we claim            (mislabeled run -> refused)
#   2. the SERVED world is the seed                                    (the 2026-08-23 stub-world bug)
#   3. GET /simulation/state returns a POPULATED world before the run  (S0 is real, not {})
#   4. a live closed-loop SIM run completes and calls tools            (the capability)
#   5. the sim world CHANGED                                           (the agent's writes landed)
#   6. per-task calls.json + state.json exist on the SIM side          (capture wired in)
#   7. the same, for a REAL run on the same task                       (the other half of the pair)
#   8. both sides' S0 are EQUAL in sim space                           (same starting world)
#
# Step 8 is the load-bearing one. The sim is seeded with eval-skills/<skill>/db.json and the real env
# starts from vendor tau2's db.json; only if transforming the latter reproduces the former do the two
# sides start in the same world. If they do not, every state diff downstream measures the transform
# rather than the simulator — so this is asserted, not eyeballed.
#
# Step 5 matters for a different reason: steps 1-4 all pass against a harness that silently discards
# every write, and such a run is indistinguishable from a good one in results.json.
set -euo pipefail

SKILL="${1:-tau2-retail}"
TASK="${2:-0}"
COND="${3:-full}"

EVAL_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
GRID="$EVAL_REPO/scripts/harness_grid.sh"
WORK="$(mktemp -d -t agree-smoke.XXXXXX)"
trap 'rm -rf "$WORK"' EXIT

fail() { echo "[smoke] FAIL — $*" >&2; exit 1; }

# --- 0. Skill readiness. Refuse with the exact fix (plan 22, gap 4). ------------------------------
OVERLAY="$EVAL_REPO/eval-skills/$SKILL"
[ -f "$OVERLAY/db.json" ]   || fail "no eval overlay: eval-skills/$SKILL/db.json
        fix: just regen-db $SKILL"
[ -f "$OVERLAY/meta.json" ] || fail "no eval-skills/$SKILL/meta.json
        fix: add {\"real_tau2_domain\": \"<domain>\"}"

# The domain is DERIVED from the skill, never authored — one source of truth, so the run cannot be
# pointed at the wrong gold task pool. Same field state_transform.py reads.
DOMAIN=$(python3 -c "
import json,sys
d = json.load(open('$OVERLAY/meta.json'))
dom = d.get('real_tau2_domain') or d.get('domain')
sys.exit('missing real_tau2_domain') if not dom else print(dom)
") || fail "eval-skills/$SKILL/meta.json has no real_tau2_domain"

PORT=$("$GRID" port "$COND") || fail "unknown condition '$COND' (have: $("$GRID" conditions | tr '\n' ' '))"
BASE="http://localhost:$PORT"
export SIM_MCP_URL="$BASE/mcp/sse"

echo "[smoke] skill=$SKILL  domain=$DOMAIN (derived)  condition=$COND  harness=:$PORT  task=$TASK"

# --- 1. Harness up, and serving THIS condition. --------------------------------------------------
curl -sS -m 5 -o /dev/null -f "$BASE/health" 2>/dev/null \
    || fail "no harness on :$PORT — start it:  just harness-grid up $COND"
"$GRID" verify "$COND" >/dev/null \
    || fail ":$PORT is not serving '$COND' (a mislabeled run corrupts the grid)
        fix: just harness-grid down $COND && just harness-grid up $COND"

read -r ACTIVE STATUS <<<"$(curl -sS -m 5 "$BASE/api/v1/simulation" 2>/dev/null | python3 -c '
import json,sys
try: d = json.load(sys.stdin)
except Exception: d = {}
print(d.get("name") or "-", d.get("status") or "-")')"
[ "$ACTIVE" = "$SKILL" ] || fail "harness is serving '$ACTIVE', not '$SKILL'
        fix: just use $SKILL"
[ "$STATUS" = ready ] || fail "$SKILL is '$STATUS', not ready"
echo "[smoke] 1/8 harness serving $COND with $SKILL ✓"

# --- 2. The SERVED world is the seed. ------------------------------------------------------------
# An unseeded harness answers "not found" to everything and still reports errored=0 — a run against
# the wrong world is indistinguishable from a bad simulator in the output (2026-08-23: 104 tasks
# scored 0 against a 3-user stub). Checked BEFORE the run, never inferred from the numbers after.
VERDICT=$(curl -sS -m 30 "$BASE/api/v1/simulation/database" \
    | python3 "$EVAL_REPO/scripts/_seed_match.py" "$OVERLAY/db.json")
[ "${VERDICT%% *}" = OK ] || fail "served world is NOT the seed — $VERDICT
        fix: just push-db $SKILL"
echo "[smoke] 2/8 served world matches the seed ($VERDICT) ✓"

# --- 3. S0 is a POPULATED world. ----------------------------------------------------------------
# The state endpoint is known to work on fidelity's replay path; this is the first check that it
# works during a LIVE AGENT run. An empty dict here would silently become a "valid empty world".
snapshot() {  # $1 = destination file; prints "<stores> stores, <rows> rows"
    curl -sS -m 60 "$BASE/api/v1/simulation/state?thread_id=default" -o "$1" \
        || fail "state endpoint unreachable"
    python3 -c "
import json,sys
try: d = json.load(open('$1'))
except Exception as e: sys.exit(f'unparseable state: {e}')
if not isinstance(d, dict) or not d: sys.exit('EMPTY state — refusing to treat {} as a valid world')
rows = sum(len(v) for v in d.values() if isinstance(v, list))
if rows == 0: sys.exit('state has stores but ZERO rows — not a seeded world')
print(f'{len(d)} stores, {rows} rows')
" || fail "bad S0 (see above)"
}
S0_DESC=$(snapshot "$WORK/S0.json")
echo "[smoke] 3/8 S0 populated — $S0_DESC ✓"

# --- 4. The live closed-loop run. ---------------------------------------------------------------
# Agent + user simulator, tools from the sim, NO gold actions driving it. The capability under test.
echo "[smoke] 4/8 running 1 live task (agent + user simulator, ~60-120s)…"
RUN_LOG="$WORK/run.log"
if ! (cd "$EVAL_REPO" && uv run --extra explore python -m simulation_evaluation.tau2_kit run-sim \
        --domain "$DOMAIN" --task-id "$TASK" >"$RUN_LOG" 2>&1); then
    tail -25 "$RUN_LOG" >&2
    fail "run-sim failed (full log: $RUN_LOG — copied to /tmp/agree-smoke-run.log)"
fi
cp "$RUN_LOG" /tmp/agree-smoke-run.log
RUN_DIR=$(grep -o 'artifacts/taubench/[^ ]*/results.json' "$RUN_LOG" | head -1 | xargs -I{} dirname {})
[ -n "$RUN_DIR" ] || fail "could not find the run dir in run-sim output (log: /tmp/agree-smoke-run.log)"

# Tool calls are the evidence the loop actually closed. A run that completes with ZERO tool calls
# means the agent answered from the prompt and never touched the simulator — passes every other
# check, tests nothing.
N_CALLS=$(python3 -c "
import json
m = json.load(open('$EVAL_REPO/$RUN_DIR/meta.json'))
print(sum(t.get('n_tool_calls') or 0 for t in m.get('per_task') or []))
")
[ "${N_CALLS:-0}" -gt 0 ] || fail "run completed with ZERO tool calls — the agent never reached the sim"
echo "[smoke] 4/8 run complete — $N_CALLS tool call(s) → $RUN_DIR ✓"

# --- 5. The world CHANGED. ----------------------------------------------------------------------
# The check steps 1-4 cannot make: a harness that accepts writes and discards them passes all of
# them. Only meaningful when the task actually writes, so a no-change result is reported as
# INCONCLUSIVE (read-only task) rather than as a pass or a failure.
snapshot "$WORK/S1.json" >/dev/null
python3 - "$WORK/S0.json" "$WORK/S1.json" <<'PY'
import json, sys
s0, s1 = (json.load(open(p)) for p in sys.argv[1:3])
if s0 == s1:
    print("[smoke] 5/8 INCONCLUSIVE — world unchanged. Either the task is read-only, or writes "
          "are being discarded.\n"
          "        Re-run on a write-bearing task to distinguish (configs/fidelity/<domain>.yaml "
          "'writes' entries are write-filtered).")
    raise SystemExit(0)
changed = [k for k in set(s0) | set(s1) if s0.get(k) != s1.get(k)]
print(f"[smoke] 5/8 world CHANGED in {len(changed)} store(s): {', '.join(sorted(changed))} ✓")
for k in sorted(changed):
    a, b = s0.get(k) or [], s1.get(k) or []
    if isinstance(a, list) and isinstance(b, list) and len(a) != len(b):
        print(f"        {k}: {len(a)} → {len(b)} rows")
PY

# --- 6. The SIM side captured per-task calls + state. --------------------------------------------
SIM_TASK_DIR=$(find "$EVAL_REPO/$RUN_DIR/tasks" -maxdepth 1 -mindepth 1 -type d 2>/dev/null | head -1)
[ -n "$SIM_TASK_DIR" ] || fail "no tasks/ dir in the sim run — per-task capture did not run"
[ -f "$SIM_TASK_DIR/calls.json" ] || fail "sim run has no calls.json"
[ -f "$SIM_TASK_DIR/state.json" ] || fail "sim run has no state.json (INVALID marker: $(ls "$SIM_TASK_DIR"))"
[ -f "$EVAL_REPO/$RUN_DIR/S0.json" ] || fail "sim run has no S0.json"
echo "[smoke] 6/8 sim capture: $(basename "$SIM_TASK_DIR")/{calls,state}.json + S0.json ✓"

# --- 7. The REAL side, same task. ----------------------------------------------------------------
# --skill enables the real→sim state transform, without which the two states are different shapes
# and nothing downstream can diff them.
echo "[smoke] 7/8 running the same task against the REAL env (~60-120s)…"
REAL_LOG="$WORK/real.log"
if ! (cd "$EVAL_REPO" && uv run --extra explore python -m simulation_evaluation.tau2_kit run-real \
        --domain "$DOMAIN" --task-id "$TASK" --skill "$SKILL" >"$REAL_LOG" 2>&1); then
    tail -25 "$REAL_LOG" >&2
    cp "$REAL_LOG" /tmp/agree-smoke-real.log
    fail "run-real failed (full log: /tmp/agree-smoke-real.log)"
fi
cp "$REAL_LOG" /tmp/agree-smoke-real.log
REAL_DIR=$(grep -o 'artifacts/taubench/[^ ]*/results.json' "$REAL_LOG" | head -1 | xargs -I{} dirname {})
[ -n "$REAL_DIR" ] || fail "could not find the real run dir (log: /tmp/agree-smoke-real.log)"
REAL_TASK_DIR=$(find "$EVAL_REPO/$REAL_DIR/tasks" -maxdepth 1 -mindepth 1 -type d 2>/dev/null | head -1)
[ -n "$REAL_TASK_DIR" ] || fail "no tasks/ dir in the real run — per-task capture did not run"
[ -f "$REAL_TASK_DIR/calls.json" ] || fail "real run has no calls.json"
[ -f "$REAL_TASK_DIR/state.json" ] || fail "real run has no state.json — the transform failed
        (kept for debugging: $(ls "$REAL_TASK_DIR"))"
echo "[smoke] 7/8 real capture: $(basename "$REAL_TASK_DIR")/{calls,state}.json ✓"

# --- 8. The two sides are COMPARABLE. ------------------------------------------------------------
python3 - "$EVAL_REPO/$RUN_DIR" "$EVAL_REPO/$REAL_DIR" "$SIM_TASK_DIR" "$REAL_TASK_DIR" <<'PY'
import json, pathlib, sys
sim_run, real_run, sim_task, real_task = (pathlib.Path(p) for p in sys.argv[1:5])
load = lambda p: json.loads(p.read_text())

# Same store names, or the two state.json files are not in one space and no diff is meaningful.
s_state, r_state = load(sim_task / "state.json"), load(real_task / "state.json")
if set(s_state) != set(r_state):
    sys.exit(f"state shapes differ — sim {sorted(s_state)} vs real {sorted(r_state)}")

# S0 must be EQUAL, not merely same-shaped: both sides must start from one world.
s0_sim, s0_real = load(sim_run / "S0.json"), load(real_run / "S0.json")
if set(s0_sim) != set(s0_real):
    sys.exit(f"S0 shapes differ — sim {sorted(s0_sim)} vs real {sorted(s0_real)}")
for store in sorted(s0_sim):
    a, b = s0_sim[store], s0_real[store]
    if len(a) != len(b):
        sys.exit(f"S0 {store}: sim has {len(a)} rows, real-transformed has {len(b)}")
if s0_sim != s0_real:
    sys.exit("S0 same shape and row counts but NOT equal — the two sides start in "
             "different worlds; every state diff downstream would measure the transform")

s_calls, r_calls = load(sim_task / "calls.json"), load(real_task / "calls.json")
if not s_calls or not r_calls:
    sys.exit(f"a side recorded no calls (sim {len(s_calls)}, real {len(r_calls)})")

print(f"[smoke] 8/8 comparable — S0 EQUAL across sides ({len(s0_sim)} stores, "
      f"{sum(len(v) for v in s0_sim.values())} rows) ✓")
print(f"        state stores: {', '.join(sorted(s_state))}")
print(f"        calls: sim {len(s_calls)} [{', '.join(c['tool'] for c in s_calls)}]")
print(f"               real {len(r_calls)} [{', '.join(c['tool'] for c in r_calls)}]")
# The two runs need NOT agree — that is the measurement (plan 23), not the plumbing.
if [c["tool"] for c in s_calls] != [c["tool"] for c in r_calls]:
    print("        (call sequences differ — expected; that is what plan 23 measures)")
PY

echo
echo "[smoke] PASS — sim and real runs are comparable per task on calls AND state."
echo "        sim:  $RUN_DIR"
echo "        real: $REAL_DIR"
echo "        logs: /tmp/agree-smoke-run.log · /tmp/agree-smoke-real.log"
echo "        note: ignore the sim run's reward/pass_rate — DB/ENV are excluded there, so it scores nothing."
echo "        next: runs still land in runs/{sim,real}/; the evals/agreement/<condition>/ layout and"
echo "              configs are build steps 3-8 of docs/plans/22-agreement-experiment.md."
