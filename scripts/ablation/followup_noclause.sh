#!/usr/bin/env bash
# The delete-only arm, queued behind the main grid. Both runs are SKILL SWAPS hosted by the `full`
# process on :8086, so this must not start until overnight_retail.sh has released that port.
#
#   caffeinate -dimsu nohup scripts/ablation/followup_noclause.sh > /tmp/followup_noclause.log 2>&1 &
#
# cancel18 runs FIRST: it is 18 tasks against 104 and it is the run that decides which generator fix
# to build, so there is no reason to wait 40 minutes for it.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
LOGS=/tmp/overnight-retail; mkdir -p $LOGS
say() { echo "[$(date '+%H:%M:%S')] $*"; }

while pgrep -f "overnight_retail.sh" >/dev/null; do say "waiting: main grid still running"; sleep 120; done
say "main grid released :8086"

for pair in "noclause-cancel18 cancel18_noclause" "noclause-writes writes_noclause"; do
    set -- $pair
    say "START  $1"
    if just fid retail "$2" full > "$LOGS/$1.log" 2>&1; then say "OK     $1"
    else say "FAILED $1 — see $LOGS/$1.log"; tail -12 "$LOGS/$1.log" | sed 's/^/         /'; fi
done

say "=== the fork this arm exists to resolve"
python3 - <<'PY'
import json, pathlib
root = pathlib.Path("artifacts/taubench")
def cancel_rate(skill):
    base = root / skill / "evals" / "fidelity" / "full"
    if not base.is_dir(): return None
    runs = [d for d in base.iterdir() if (d / "results.json").exists() and d.name[:4].isdigit()]
    for d in sorted(runs, key=lambda p: p.name, reverse=True):
        s = json.loads((d / "results.json").read_text())["summary"]
        if s.get("n_tasks") == 18:            # the pinned cancel set, not the writes grid
            return s.get("tasks_faithful"), s.get("n_tasks"), d.name
    return None
for label, skill in (("full (blanket clause)", "tau2-retail"),
                     ("delete-only", "tau2-retail-noclause"),
                     ("delete + rule", "tau2-retail-fix")):
    r = cancel_rate(skill)
    print(f"  {label:24} {'%d/%d  (%s)' % r if r else '(no cancel18 run)'}")
print("""
  READ IT LIKE THIS
    delete-only recovers      -> the clause was BLOCKING. Fix = stop emitting the conservative
                                 default in the generator. One change, every domain.
    only delete+rule recovers -> the rule was ABSENT. Fix = extract side effects from the operation
                                 description, which the write section currently ignores.
    neither recovers          -> the ceiling is not in the skill text at all; look at the seed and
                                 at whether the sim can express a list append.""")
PY
say "=== DONE"
