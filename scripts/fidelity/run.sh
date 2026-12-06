#!/usr/bin/env bash
# Run ONE fidelity experiment: a task set from configs/fidelity/<domain>.yaml, against the
# harness serving a given CONDITION.
#
#   scripts/fidelity/run.sh retail ten              # condition defaults to `full` (the method)
#   scripts/fidelity/run.sh retail fixed minimal_skill
#   scripts/fidelity/run.sh airline writes spec_only
#
# THE INVARIANT: this script NEVER launches or restarts a harness. It verifies the one already
# listening on the condition's port and refuses to run if that harness is not serving what the run
# claims. A wrong-condition run therefore cannot be produced — only refused. Bring the grid up
# once with `just harness-grid`.
#
# What it does mutate: the attached DOMAIN. The harness holds at most one simulation, so if the
# target port is serving a different skill this attaches the right one (DELETE, POST /start, poll
# ready, seed the DB) — idempotent, and skipped entirely when the right domain is already up.
#
# Output: artifacts/taubench/<skill>/evals/fidelity/<condition>/<timestamp>/
# Then:   just abl-report <skill>
set -euo pipefail

DOMAIN="${1:?usage: fidelity.sh <domain> <entry> [condition]   (domains: configs/fidelity/*.yaml)}"
ENTRY="${2:?entry name from configs/fidelity/<domain>.yaml, e.g. ten}"
COND="${3:-full}"

EVAL_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
GRID="$EVAL_REPO/scripts/harness_grid.sh"
CONFIG_FILE="$EVAL_REPO/configs/fidelity/$DOMAIN.yaml"

[ -f "$CONFIG_FILE" ] || {
    echo "[fid] no config for domain '$DOMAIN' — have:"
    ls -1 "$EVAL_REPO"/configs/fidelity/*.yaml 2>/dev/null | xargs -n1 basename | sed 's/\.yaml$/  /;s/^/  /'
    exit 1
}

# The condition→port and condition→skill-suffix maps live in harness_grid.sh only; ask it rather
# than repeating them here. A condition is either a PROCESS (its own port + toggles) or a SKILL SWAP
# on another condition's process — `minimal_skill` is the latter, hosted by `full`, distinguished by
# attaching `<skill>-minskill` instead of `<skill>`.
#
# The telecom grid is based at 8096. The grid script defaults to 8086, the RETAIL grid — attaching
# or seeding telecom there would clobber someone else's harness, so telecom pins its own base (an
# explicit HARNESS_BASE_PORT still wins) and refuses to land in the retail range. Same rule as
# scripts/agreement/run.sh.
if [ "$DOMAIN" = telecom ]; then
    export HARNESS_BASE_PORT="${HARNESS_BASE_PORT:-8096}"
    echo "[fid] telecom grid base :$HARNESS_BASE_PORT"
fi
PORT=$("$GRID" port "$COND") || {
    echo "[fid] unknown condition '$COND' (have: $("$GRID" conditions | tr '\n' ' '))"; exit 1; }
if [ "$DOMAIN" = telecom ] && [ "$PORT" -ge 8086 ] && [ "$PORT" -le 8094 ]; then
    echo "[fid] telecom condition '$COND' resolved to :$PORT, inside the retail grid range — refusing."
    echo "      unset HARNESS_BASE_PORT (telecom uses 8096) or point it at the telecom grid."; exit 1
fi
SUFFIX=$("$GRID" suffix "$COND")
BASE="http://localhost:$PORT"
export SIM_MCP_URL="$BASE/mcp/sse"
# Where this grid's harnesses dump trajectories (per base port, see harness_grid.sh), so the eval's
# trace.html reads the grid it actually talked to. An explicit HARNESS_TRACE_DIR still wins.
export HARNESS_TRACE_DIR="${HARNESS_TRACE_DIR-$("$GRID" trace-dir)}"

# Resolve the entry (defaults: merged) to the flat config `eval --config` takes, and read back the
# skill it selected. One python call does both, so the file is parsed once and the skill we attach
# is by construction the skill the eval will run.
FLAT=$(mktemp -t "fid-$DOMAIN-$COND.XXXXXX.json")
trap 'rm -f "$FLAT"' EXIT
SKILL=$(cd "$EVAL_REPO" && uv run python - "$CONFIG_FILE" "$ENTRY" "$COND" "$SUFFIX" "$FLAT" <<'PY'
import json, sys, pathlib, yaml
cfg_file, entry, cond, suffix, out = sys.argv[1:6]
reg = yaml.safe_load(pathlib.Path(cfg_file).read_text()) or {}
defaults = reg.pop("defaults", None) or {}
if entry not in reg:
    sys.exit(f"no entry {entry!r} in {cfg_file}. Available: {', '.join(sorted(reg))}")
merged = {**defaults, **(reg[entry] or {})}
skill = merged.get("skill")
if not skill:
    sys.exit(f"{cfg_file}: entry {entry!r} has no 'skill' (set it in `defaults:`)")
# The condition's skill suffix must go into the CONFIG, not just into the shell variable we use to
# attach: run_fidelity aborts when the skill it was configured for is not the one the harness is
# serving. Applying it here keeps the attached skill and the evaluated skill the same value by
# construction, which is what that guardrail checks.
skill = f"{skill}{suffix}"
merged["skill"] = skill
# `condition` is injected, never authored: it is a precondition the eval re-checks against the live
# harness, so it must come from the invocation that chose the port — not from the task file.
merged["condition"] = cond
# `port` likewise belongs to the condition, not the task set: the caller already resolved it and
# exported SIM_MCP_URL. Drop any stale value so a leftover port cannot redirect the run.
merged.pop("port", None)
merged.pop("mode", None)          # `eval --config` takes an EvalConfig; mode is the launcher's
pathlib.Path(out).write_text(json.dumps(merged, indent=2))
print(skill)
PY
) || { echo "[fid] could not resolve entry '$ENTRY'"; exit 1; }

# The overlay tree mirrors skills-store (a stamped generation dir per draw, ablations nested), so
# the path is resolved rather than joined -- see eval/state_transform.py:skill_dir.
OVERLAY=$(cd "$EVAL_REPO" && uv run --extra explore python -m simulation_evaluation.tau2_kit.eval.state_transform "$SKILL" 2>/dev/null) || OVERLAY=""
[ -n "$OVERLAY" ] && [ -f "$OVERLAY/db.json" ] || {
    echo "[fid] no eval overlay for $SKILL — a skill must exist as the SAME folder in the harness skills-store and eval-skills"
    [ -n "$SUFFIX" ] \
        && echo "      build the variant: python3 scripts/skills/make_min.py \$HARNESS_REPO/skills-store/${SKILL%$SUFFIX}" \
        || echo "      run 'just regen-db $SKILL'"
    exit 1; }

echo "[fid] $DOMAIN/$ENTRY  condition=$COND  skill=$SKILL  harness=:$PORT"

# --- Precondition 1: the harness is up AND serving this condition. --------------------------
curl -sS -o /dev/null -f "$BASE/health" 2>/dev/null || {
    echo "[fid] no harness on :$PORT for condition '$COND'."
    echo "      start the grid:  just harness-grid          (or: just harness-grid up $COND)"
    exit 1; }
"$GRID" verify "$COND" || {
    echo "[fid] :$PORT is not serving '$COND' — refusing to run (a mislabeled run corrupts the grid)."
    echo "      restart it:  just harness-grid down $COND && just harness-grid up $COND"
    exit 1; }

# --- Precondition 2: the right DOMAIN is attached. This one we fix rather than refuse, since it
#     is swappable at runtime and swapping is the normal way to move between domains. ----------
read -r ACTIVE STATUS <<<"$(curl -sS "$BASE/api/v1/simulation" 2>/dev/null \
    | python3 -c 'import json,sys
try: d = json.load(sys.stdin)
except Exception: d = {}
print(d.get("name") or "-", d.get("status") or "-")' 2>/dev/null || echo "- -")"

if [ "$ACTIVE" = "$SKILL" ] && [ "$STATUS" = ready ]; then
    echo "[fid] $SKILL already attached and ready on :$PORT"
else
    echo "[fid] attaching $SKILL on :$PORT (was: $ACTIVE/$STATUS)"
    curl -sS -o /dev/null -X DELETE "$BASE/api/v1/simulation" 2>/dev/null || true
    code=$(curl -sS -o /tmp/fid_start.json -w '%{http_code}' -X POST "$BASE/api/v1/simulation/start" \
        -H 'content-type: application/json' -d "{\"name\":\"$SKILL\"}")
    case "$code" in
        200|202) ;;
        404) echo "[fid] $SKILL is not baked in the harness skills-store (404). Generate it on the harness first."; exit 1;;
        409) echo "[fid] a simulation is still running on :$PORT (409) — DELETE did not clear it; retry"; exit 1;;
        *)   echo "[fid] start failed HTTP $code — $(cat /tmp/fid_start.json)"; exit 1;;
    esac
    # Must reach `ready` BEFORE the eval starts: the eval reads the active skill off the harness,
    # and falling through on a timeout would score a harness with nothing attached — which silently
    # falls back to tau2-<domain> and yields a normal-looking run of the wrong thing.
    ready=""
    for _ in $(seq 1 120); do
        st=$(curl -sS "$BASE/api/v1/simulation" \
             | python3 -c 'import json,sys; print(json.load(sys.stdin).get("status",""))' 2>/dev/null || true)
        [ "$st" = ready ] && { ready=1; break; }
        [ "$st" = failed ] && { echo "[fid] start FAILED:"; curl -sS "$BASE/api/v1/simulation"; echo; exit 1; }
        sleep 1
    done
    [ -n "$ready" ] || { echo "[fid] timed out waiting for $SKILL to be ready on :$PORT"; exit 1; }

    # Seed the DB — but only where there is a store to seed. With state=off, PUT /database answers
    # 200 "Database replaced" while GET /state still returns {}, so calling it would print a
    # success line for a seed that was never loaded.
    #
    # Read state on/off off the LIVE harness rather than matching condition names: a hardcoded list
    # silently seeds any condition added later, and the harness already reports the truth.
    HAS_STATE=$(curl -sS "$BASE/api/v1/simulation" 2>/dev/null \
        | python3 -c 'import json,sys
try: c = json.load(sys.stdin).get("components") or {}
except Exception: c = {}
print(str(c.get("state")).lower())' 2>/dev/null || echo unknown)
    case "$HAS_STATE" in
        false) echo "[fid] state=off — no store to seed" ;;
        true)  echo "[fid] seeding DB"; (cd "$EVAL_REPO" && just push-db "$SKILL") ;;
        # Neither true nor false: a harness too old to report `components`. Seeding a store-less
        # harness is a no-op that prints a false success, and NOT seeding one that has a store
        # leaves the sim on its own seed — a wrong S0, which the eval's seed gate then flags.
        # Seed and say so: the gate catches the bad case, a silent skip would not.
        *) echo "[fid] ⚠️  harness does not report state on/off — seeding anyway (check the seed gate)"
           (cd "$EVAL_REPO" && just push-db "$SKILL") ;;
    esac
fi

# --- Precondition 3: the SERVED world is the seed. -------------------------------------------
# The attach branch above seeds; the "already attached" branch does not, and it verified only that
# a simulation was attached — never what was in it. On 2026-08-23 that let two harnesses run a
# whole 104-task grid against a 3-user stub world: the sim answered "Order not found" for nearly
# every call, scored 0/104, and reported errored=0, because an empty store is not an error. A run
# against the wrong S0 is indistinguishable from a bad simulator in the output, which is why this
# is checked before the eval rather than inferred from the numbers afterwards.
#
# Compare per-store ROW COUNTS against the overlay push-db would have loaded. Counts catch a stub
# or a stale domain for one request; a content hash would also fire on legitimate float drift from
# a previous run's writes.
STATE_ON=$(curl -sS "$BASE/api/v1/simulation" 2>/dev/null \
    | python3 -c 'import json,sys
try: c = json.load(sys.stdin).get("components") or {}
except Exception: c = {}
print(str(c.get("state")).lower())' 2>/dev/null || echo unknown)

check_seed() {
    curl -sS "$BASE/api/v1/simulation/database" 2>/dev/null \
        | python3 "$EVAL_REPO/scripts/_seed_match.py" "$OVERLAY/db.json"
}

# Telecom seeds EVERY TASK by its own PUT /database inside the eval (and verifies each seed there),
# so the served world between runs is just the last task's state. The static check still runs as a
# pre-flight (it catches a stub or a wrong domain), but a mismatch is not re-pushed: the per-task
# seeding replaces the store anyway, and a row-count drift left by the previous run is expected.
REAL_DOMAIN=$(python3 -c 'import json,sys
try: print(json.load(open(sys.argv[1])).get("real_tau2_domain") or "")
except Exception: print("")' "$OVERLAY/meta.json" 2>/dev/null || echo "")

if [ "$STATE_ON" = false ]; then
    echo "[fid] state=off — no world to verify"
elif [ "$REAL_DOMAIN" = telecom ]; then
    verdict=$(check_seed)
    if [ "${verdict%% *}" = OK ]; then
        echo "[fid] served world matches the static seed ($verdict)"
    else
        echo "[fid] served world differs from the static seed ($verdict) — not re-pushing:"
        echo "      telecom seeds each task by PUT inside the eval and verifies it per task"
    fi
else
    verdict=$(check_seed)
    if [ "${verdict%% *}" = OK ]; then
        echo "[fid] served world matches the seed ($verdict)"
    else
        echo "[fid] served world is NOT the seed — $verdict"
        echo "[fid] re-seeding before the run"
        (cd "$EVAL_REPO" && just push-db "$SKILL") || { echo "[fid] re-seed failed"; exit 1; }
        verdict=$(check_seed)
        if [ "${verdict%% *}" != OK ]; then
            echo "[fid] STILL not the seed after re-seeding — $verdict"
            echo "      refusing to run: the measurement would be against the wrong world."
            exit 1
        fi
        echo "[fid] re-seeded and verified ($verdict)"
    fi
fi

# The eval derives its own output path from the condition it reads off the harness and records that
# condition in results.json — so the run is labeled by what actually served it, not by what this
# script believed it asked for. Hence no `out` here.
echo "[fid] running $ENTRY"
(cd "$EVAL_REPO" && uv run --extra explore python -m simulation_evaluation.tau2_kit eval --config "$FLAT") || {
    echo "[fid] eval FAILED"; exit 1; }

echo
echo "[fid] done → artifacts/taubench/$SKILL/evals/fidelity/$COND/<timestamp>/"
echo "      report: just abl-report $SKILL"
