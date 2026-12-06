#!/usr/bin/env bash
# Run ONE `agreement` cell: a task set from configs/agreement/<skill>.yaml, with a LIVE AGENT,
# against the sim (on the condition's harness) AND against the real env.
#
#   scripts/agreement/run.sh tau2-retail smoke                  # condition defaults to `full`
#   scripts/agreement/run.sh tau2-retail fixed minimal_skill
#   scripts/agreement/run.sh tau2-retail fixed full --real-run artifacts/.../agreement/real/<stamp>
#
# SKILL-FIRST: the skill is the axis you switch. The domain, the gold task pool, the seed DB and the
# state transform all follow from it (eval-skills/<skill>/meta.json), so none of them is authored.
#
# THE INVARIANT (same as fidelity.sh): this script NEVER launches or restarts a harness. It verifies
# the one already listening on the condition's port and refuses if that harness is not serving what
# the run claims. A wrong-condition run cannot be produced — only refused. Bring the grid up once
# with `just harness-grid`.
#
# What it does mutate: the attached SKILL. The harness holds at most one simulation, so if the target
# port serves something else this attaches the right one (DELETE, POST /start, poll ready, seed) —
# idempotent, and skipped when the right skill is already up.
#
# Output: artifacts/taubench/<skill>/evals/agreement/{<condition>,real}/<timestamp>/
set -euo pipefail

SKILL="${1:?usage: agreement.sh <skill> <entry> [condition] [extra args]   (skills: configs/agreement/*.yaml)}"
ENTRY="${2:?entry name from configs/agreement/<skill>.yaml, e.g. fixed}"
COND="${3:-full}"
shift 3 2>/dev/null || shift $#          # anything left over goes to the launcher (e.g. --real-run)

EVAL_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
GRID="$EVAL_REPO/scripts/harness_grid.sh"
CONFIG_FILE="$EVAL_REPO/configs/agreement/$SKILL.yaml"

[ -f "$CONFIG_FILE" ] || {
    echo "[agree] no config for skill '$SKILL' — have:"
    ls -1 "$EVAL_REPO"/configs/agreement/*.yaml 2>/dev/null | xargs -n1 basename | sed 's/\.yaml$//;s/^/  /'
    echo "      a new skill needs only a config file — copy tau2-retail.yaml and set \`skill:\`."
    exit 1; }

# --- Precondition 0: the skill is runnable. Refuse with the exact fix. ---------------------------
# Both halves must exist: the eval overlay HERE (seed DB + transform) and a baked skill on the
# harness. Deliberately NOT auto-generating the overlay: `just regen-db` rewrites the seed DB, which
# changes what the run measures, so a run must never silently reseed itself.
# Resolve overlays through state_transform.skill_dir (stamped generations, nested ablations) — the
# same resolver the justfile's regen-db/push-db use. A flat eval-skills/<skill> join finds nothing
# since the tree adopted the generation layout.
overlay_of() {
    (cd "$EVAL_REPO" && uv run --extra explore python -m simulation_evaluation.tau2_kit.eval.state_transform "$1" 2>/dev/null) \
        || echo "$EVAL_REPO/eval-skills/$1"
}
OVERLAY="$(overlay_of "$SKILL")"
[ -f "$OVERLAY/db.json" ] || {
    echo "[agree] no eval overlay: eval-skills/$SKILL/db.json"
    echo "        fix: just regen-db $SKILL"; exit 1; }
[ -f "$OVERLAY/transform.py" ] || {
    echo "[agree] eval-skills/$SKILL/transform.py missing — without it the real side's state cannot"
    echo "        be mapped into sim shape, so the two sides are not comparable."; exit 1; }
DOMAIN=$(python3 -c "
import json,sys
d = json.load(open('$OVERLAY/meta.json'))
dom = d.get('real_tau2_domain') or d.get('domain')
sys.exit(1) if not dom else print(dom)
" 2>/dev/null) || {
    echo "[agree] eval-skills/$SKILL/meta.json missing or has no real_tau2_domain"
    echo '        fix: add {"real_tau2_domain": "<airline|retail|telecom>"}'; exit 1; }

# The telecom grid is based at 8096. The grid script defaults to 8086, the RETAIL grid — attaching
# or seeding a skill there would clobber someone else's harness, so telecom pins its own base
# (an explicit HARNESS_BASE_PORT still wins) and refuses to land in the retail range.
if [ "$DOMAIN" = telecom ]; then export HARNESS_BASE_PORT="${HARNESS_BASE_PORT:-8096}"; fi

PORT=$("$GRID" port "$COND") || {
    echo "[agree] unknown condition '$COND' (have: $("$GRID" conditions | tr '\n' ' '))"; exit 1; }
if [ "$DOMAIN" = telecom ] && [ "$PORT" -ge 8086 ] && [ "$PORT" -le 8094 ]; then
    echo "[agree] telecom condition '$COND' resolved to :$PORT, inside the retail grid range — refusing."
    echo "        unset HARNESS_BASE_PORT (telecom uses 8096) or point it at the telecom grid."; exit 1
fi
SUFFIX=$("$GRID" suffix "$COND")
BASE="http://localhost:$PORT"
export SIM_MCP_URL="$BASE/mcp/sse"

# A skill-variant condition serves <skill><suffix>: `minimal_skill` + tau2-retail → tau2-retail-minskill.
ATTACH="$SKILL$SUFFIX"
ATTACH_OVERLAY="$(overlay_of "$ATTACH")"
[ -f "$ATTACH_OVERLAY/db.json" ] || {
    echo "[agree] condition '$COND' needs eval overlay eval-skills/$ATTACH/db.json"
    [ -n "$SUFFIX" ] && echo "        fix: python3 scripts/skills/make_min.py \$HARNESS_REPO/skills-store/$SKILL"
    exit 1; }

echo "[agree] skill=$ATTACH  domain=$DOMAIN (derived)  entry=$ENTRY  condition=$COND  harness=:$PORT"

# --- Precondition 1: the harness is up AND serving this condition. -------------------------------
curl -sS -m 5 -o /dev/null -f "$BASE/health" 2>/dev/null || {
    echo "[agree] no harness on :$PORT for condition '$COND'."
    echo "        start it:  just harness-grid up $COND"; exit 1; }
"$GRID" verify "$COND" >/dev/null || {
    echo "[agree] :$PORT is not serving '$COND' — refusing (a mislabeled run corrupts the grid)."
    echo "        fix: just harness-grid down $COND && just harness-grid up $COND"; exit 1; }

# --- Precondition 2: the right SKILL is attached. Fixed rather than refused (swapping is normal). -
read -r ACTIVE STATUS <<<"$(curl -sS -m 5 "$BASE/api/v1/simulation" 2>/dev/null | python3 -c '
import json,sys
try: d = json.load(sys.stdin)
except Exception: d = {}
print(d.get("name") or "-", d.get("status") or "-")' 2>/dev/null || echo "- -")"

if [ "$ACTIVE" = "$ATTACH" ] && [ "$STATUS" = ready ]; then
    echo "[agree] $ATTACH already attached and ready on :$PORT"
else
    echo "[agree] attaching $ATTACH on :$PORT (was: $ACTIVE/$STATUS)"
    curl -sS -o /dev/null -X DELETE "$BASE/api/v1/simulation" 2>/dev/null || true
    code=$(curl -sS -o /tmp/agree_start.json -w '%{http_code}' -X POST "$BASE/api/v1/simulation/start" \
        -H 'content-type: application/json' -d "{\"name\":\"$ATTACH\"}")
    case "$code" in
        200|202) ;;
        404) echo "[agree] $ATTACH is not baked in the harness skills-store (404)."
             echo "        fix: generate it on the harness first — this repo never generates."; exit 1;;
        409) echo "[agree] a simulation is still running on :$PORT (409) — DELETE did not clear it; retry"; exit 1;;
        *)   echo "[agree] start failed HTTP $code — $(cat /tmp/agree_start.json)"; exit 1;;
    esac
    # Must reach `ready` BEFORE the run: falling through on a timeout would run against a harness
    # with nothing attached, which silently falls back to a default and looks like a normal run.
    ready=""
    for _ in $(seq 1 120); do
        st=$(curl -sS "$BASE/api/v1/simulation" \
             | python3 -c 'import json,sys; print(json.load(sys.stdin).get("status",""))' 2>/dev/null || true)
        [ "$st" = ready ] && { ready=1; break; }
        [ "$st" = failed ] && { echo "[agree] start FAILED:"; curl -sS "$BASE/api/v1/simulation"; echo; exit 1; }
        sleep 1
    done
    [ -n "$ready" ] || { echo "[agree] timed out waiting for $ATTACH on :$PORT"; exit 1; }
    echo "[agree] seeding DB"
    (cd "$EVAL_REPO" && just push-db "$ATTACH")
fi

# --- Precondition 3: the SERVED world is the seed. ----------------------------------------------
# An unseeded harness answers "not found" to everything and still reports errored=0, so a run against
# the wrong world is indistinguishable from a bad simulator in the output (2026-08-23: a 104-task grid
# scored 0 against a 3-user stub). Checked before the run, never inferred from the numbers after.
# Row counts, not a content hash: a hash would also fire on harmless float drift from earlier writes.
check_seed() {
    curl -sS -m 60 "$BASE/api/v1/simulation/database" 2>/dev/null \
        | python3 "$EVAL_REPO/scripts/_seed_match.py" "$ATTACH_OVERLAY/db.json"
}
VERDICT=$(check_seed)
if [ "${VERDICT%% *}" != OK ]; then
    echo "[agree] served world is NOT the seed — $VERDICT"
    echo "[agree] re-seeding before the run"
    (cd "$EVAL_REPO" && just push-db "$ATTACH") || { echo "[agree] re-seed failed"; exit 1; }
    VERDICT=$(check_seed)
    [ "${VERDICT%% *}" = OK ] || {
        echo "[agree] STILL not the seed — $VERDICT"
        echo "        refusing to run: the measurement would be against the wrong world."; exit 1; }
fi
echo "[agree] served world matches the seed ($VERDICT)"
# Recorded into config.used.json so a run carries its own evidence.
export AGREEMENT_SEED_CHECK="$VERDICT"

# --- Run both sides. -----------------------------------------------------------------------------
# The launcher validates the entry, resolves the task list once, and runs sim + real on the SAME
# tasks/seed/model — the pairing is the experiment, so it is built in one place.
echo "[agree] running $ENTRY"
(cd "$EVAL_REPO" && uv run --extra explore python -m simulation_evaluation.tau2_kit \
    launch --config "configs/agreement/$SKILL.yaml" --ids "$ENTRY" "$@") || {
    echo "[agree] run FAILED"; exit 1; }

echo
echo "[agree] done → artifacts/taubench/$SKILL/evals/agreement/{$COND,real}/<timestamp>/"
echo "        per task: tasks/<id>-trial<N>/{calls,state}.json  ·  S0.json"
echo "        view:     just view_agree $SKILL $COND"
