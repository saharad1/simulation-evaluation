#!/usr/bin/env bash
# Regenerate the tau2-retail skill FAMILY as one coherent generation, with the old one archived.
#
#   scripts/skills/regen_retail_family.sh --check     # inventory + what would happen, changes nothing
#   scripts/skills/regen_retail_family.sh             # do it
#
# WHY THIS IS A SCRIPT AND NOT A SEQUENCE OF COMMANDS
#
# A skill family is only comparable if every variant descends from ONE parent generation: the
# ablation claim is "same schema.json, same db.json, progressively thinner SKILL.md". Regenerating
# the parent by hand and forgetting to rebuild the variants leaves a NEW `full` beside STALE
# ablations — a table that looks fine and compares two different worlds. That failure is silent,
# which is exactly why it needs to be mechanical.
#
# WHAT IS PRESERVED
#
# Nothing is moved or deleted. The harness publishes each generation into its OWN directory and
# points the bare name at the current one:
#
#   tau2-retail -> tau2-retail@2026-09-06-095804     symlink, the ACTIVE generation
#   tau2-retail@2026-09-06-095804/                   this generation, with its own ablations/
#   tau2-retail@2026-08-31-104036/                   the previous one, left exactly where it was
#
# So the old family survives by construction — including its ablations, which live inside it — and
# rollback is repointing a symlink. The `_archive/` copy this script used to make is obsolete: it
# existed because regeneration overwrote `<name>/` in place. Worse, it is now actively wrong, since
# `mv $STORE/$PARENT` would move the SYMLINK and leave the bundle behind under its stamped name.
set -euo pipefail

HARNESS_REPO="${HARNESS_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../simulation-harness" && pwd)}"
STORE="$HARNESS_REPO/skills-store"
EVAL_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PARENT=tau2-retail
VARIANTS=(minskill bareskill nullskill)
CHECK=0; [ "${1:-}" = "--check" ] && CHECK=1

fam=("$PARENT")
for v in "${VARIANTS[@]}"; do fam+=("$PARENT-$v"); done

# Ablations live INSIDE the parent GENERATION: `<name>@<stamp>/ablations/<name>-<level>/`.
ABL=ablations

# The generation the name currently points at. Everything below addresses the parent through this,
# never through the bare name: a symlink can be repointed between two commands, and then "the
# ablations of tau2-retail" quietly means a different draw than it did a moment ago.
gen_dir() {   # gen_dir -> <store>/<name>@<stamp>, or <store>/<name> for an unstamped store
    local link="$STORE/$PARENT"
    if [ -L "$link" ]; then echo "$STORE/$(readlink "$link")"; else echo "$link"; fi
}

sdir() {   # sdir <skill-name> -> path, within the ACTIVE generation
    local g; g="$(gen_dir)"
    if [ "$1" = "$PARENT" ]; then echo "$g"; else echo "$g/$ABL/$1"; fi
}

# INVENTORY what is on disk, not what VARIANTS lists. The two diverge: `-behav`, `-noschema` and
# `-fullnoschema` all live in the store but are not produced by `make_min_skill.py`, so a hardcoded
# list reported a tidy 4-skill family while six variants sat in the store — and the one-generation
# check below only ever examined the four it knew about. Now the archive moves everything (one dir)
# and the report covers everything, so a variant cannot be silently out of family.
present=("$PARENT")
if [ -d "$(gen_dir)/$ABL" ]; then
    for d in "$(gen_dir)/$ABL"/*/; do [ -d "$d" ] && present+=("$(basename "$d")"); done
fi

echo "=== current family (generation: $(basename "$(gen_dir)"))"
for s in "${present[@]}"; do
    d="$(sdir "$s")"
    [ -d "$d" ] || { echo "  $s  (absent)"; continue; }
    gen=$(python3 -c "import json;print(json.load(open('$d/manifest.json'))['skill']['generatedAt'])" 2>/dev/null || echo '?')
    dig=$(python3 -c "import json;print(json.load(open('$d/manifest.json'))['source']['openapi']['canonicalDigest']['sha256'][:12])" 2>/dev/null || echo '?')
    printf "  %-26s SKILL.md=%-7s generated=%s  spec=%s\n" "$s" "$(wc -c <"$d/SKILL.md" | tr -d ' ')" "$gen" "$dig"
done

# One generation timestamp across the family is the invariant that makes it a family. Checked over
# what is PRESENT, so a separately-generated variant shows up as the inconsistency it is rather than
# being excluded from the check by not appearing in VARIANTS.
stamps=$(for s in "${present[@]}"; do
    m="$(sdir "$s")/manifest.json"
    [ -f "$m" ] && python3 -c "import json;print(json.load(open('$m'))['skill']['generatedAt'])" 2>/dev/null
done | sort -u | wc -l | tr -d ' ')
[ "$stamps" = 1 ] && echo "  ✅ one generation across the family" || echo "  ⚠️  $stamps different generation stamps — family is ALREADY inconsistent"

# Variants that will NOT be rebuilt: not `make_min` levels, so this script cannot reproduce them.
# Naming them is the point — the old flat layout left them in the store beside
# a new parent (looking current, silently stale); the single-dir archive now takes them along, which
# is safer but makes them absent afterwards unless they are rebuilt by whatever produced them.
orphans=()
for s in "${present[@]}"; do
    [ "$s" = "$PARENT" ] && continue
    known=0
    for v in "${VARIANTS[@]}"; do [ "$s" = "$PARENT-$v" ] && known=1; done
    [ $known -eq 0 ] && orphans+=("$s")
done
if [ ${#orphans[@]} -gt 0 ]; then
    echo "  ⚠️  NOT rebuilt by this script (not make_min levels): ${orphans[*]}"
    echo "      they descend from a different generation or prompt. They stay in the OLD generation"
    echo "      (nothing is deleted) but will be absent from the new one, so the grid cannot start"
    echo "      them until they are rebuilt by whatever produced them."
fi

BEFORE="$(gen_dir)"
echo
echo "=== plan"
echo "  1. regenerate $PARENT from its api.json (spec is REUSED, so the digest must not change)"
echo "     -> a NEW $PARENT@<stamp>/ directory; $(basename "$BEFORE") is left untouched"
echo "  2. rebuild ${VARIANTS[*]} INTO the new generation (make_min byte-verifies siblings)"
echo "  3. refresh eval-skills/ overlays for all four (just regen-db)"
echo "  4. print the new inventory for comparison"
echo "  (nothing is archived or deleted — rollback is repointing the $PARENT symlink)"
[ $CHECK -eq 1 ] && { echo; echo "(--check: nothing was changed)"; exit 0; }

# Read the spec from the CURRENT generation before regenerating.
SPEC=$(mktemp -t retail-api.XXXXXX.json); cp "$BEFORE/api.json" "$SPEC"

echo "[regen] generating $PARENT (this calls the LLM; a few minutes)"
cd "$HARNESS_REPO"
# setup_cli takes only (spec, --name, --regenerate, --config): the destination is config.skills.folder
# (./skills-store, relative to the harness repo we just cd'd into), NOT a flag. --regenerate forces a
# new generation rather than reusing the active one.
#
# No restore branch: the generator publishes into a fresh `<name>@<stamp>/` and only repoints the
# symlink on success, so a failure leaves the previous generation active and nothing to undo.
uv run python -m simulation_harness.setup_cli "$SPEC" --name "$PARENT" --regenerate \
  || { echo "[regen] GENERATION FAILED — the previous generation is still active:"
       echo "        $(basename "$BEFORE")  (with its $ABL/ intact)"
       exit 1; }

cd "$EVAL_REPO"
AFTER="$(gen_dir)"
if [ "$AFTER" = "$BEFORE" ]; then
    # The symlink still points where it did, so generation did not publish a new directory. Building
    # variants now would cut them from the OLD parent and report them as new — the precise confound
    # this script exists to prevent.
    echo "[regen] ❌ the active generation did not change ($(basename "$AFTER"))."
    echo "        Nothing was rebuilt. Check the generator output above."
    exit 1
fi
echo "[regen] new generation: $(basename "$AFTER")  (was $(basename "$BEFORE"))"

echo "[regen] rebuilding variants INTO $(basename "$AFTER")"
# Pass the RESOLVED generation, not the `$PARENT` symlink. make_min collapses the link itself, but
# naming the generation here means every variant in this loop is cut from the same directory even if
# something repoints the symlink while it runs.
for v in "${VARIANTS[@]}"; do python3 scripts/skills/make_min.py "$AFTER" --level "$v"; done

# `regen-db` transforms the real tau2 DB through eval-skills/<s>/schema.json — the overlay's OWN copy,
# not the harness skill's. Those two are identical today, and must stay so: a regenerated skill with a
# changed schema would otherwise be seeded from a db.json shaped to the OLD schema, and the seed gate
# would fail (or worse, pass on a subtly wrong world). Push the new schema into each overlay first.
echo "[regen] syncing schema.json into eval-skills overlays"
for s in "${fam[@]}"; do
    src="$(sdir "$s")/schema.json"; dst="$EVAL_REPO/eval-skills/$s/schema.json"
    [ -f "$src" ] && [ -d "$(dirname "$dst")" ] || { echo "  ⚠️  cannot sync schema for $s"; continue; }
    if cmp -s "$src" "$dst"; then echo "  $s schema unchanged"
    else cp "$src" "$dst"; echo "  $s schema UPDATED from the new skill"; fi
done

echo "[regen] rebuilding eval overlay db.json from the real tau2 source"
for s in "${fam[@]}"; do just regen-db "$s" >/dev/null 2>&1 || echo "  ⚠️  regen-db failed for $s"; done

# The ladder's premise is one shared world. Verify rather than assume.
echo "[regen] verifying all variants share one db.json"
shas=$(for s in "${fam[@]}"; do shasum -a256 "$EVAL_REPO/eval-skills/$s/db.json" 2>/dev/null | cut -d' ' -f1; done | sort -u | wc -l | tr -d ' ')
[ "$shas" = 1 ] && echo "  ✅ identical seed across the family" \
                || echo "  ❌ $shas DIFFERENT db.json — the ablation is not one-variable, do NOT run the grid"

echo
echo "=== new family"
for s in "${fam[@]}"; do
    d="$(sdir "$s")"; [ -d "$d" ] || { echo "  $s MISSING"; continue; }
    gen=$(python3 -c "import json;print(json.load(open('$d/manifest.json'))['skill']['generatedAt'])" 2>/dev/null || echo '?')
    printf "  %-26s SKILL.md=%-7s generated=%s\n" "$s" "$(wc -c <"$d/SKILL.md" | tr -d ' ')" "$gen"
done
echo
echo "=== the bug this regeneration is meant to clear"
for s in "${fam[@]}"; do
    hit=$(python3 - "$(sdir "$s")/SKILL.md" <<'PY'
import re, sys, pathlib
md = pathlib.Path(sys.argv[1]).read_text()
m = re.search(r'###\s*/cancel_pending_order.*?(?=\n###\s|\Z)', md, re.S)
sec = m.group(0) if m else ''
# Two ways the section can forbid the refund, and only the first is an ENUMERATION. The
# 2026-08-23 draw dropped the list but kept a blanket "Leave all other Order fields unchanged",
# which forbids the append just as effectively — the old regex called that clean. What actually
# matters is whether the section PERMITS appending to payment_history, so ask that.
enumerated = bool(re.search(r'(Preserve|Leave)[^#]{0,500}payment_history', sec, re.S | re.I))
blanket = bool(re.search(r'(Leave|Preserve)\s+all\s+other[^\n]{0,60}unchanged', sec, re.I))
appends = bool(re.search(r'append[^.\n]{0,120}payment_history|payment_history[^.\n]{0,120}append', sec, re.S | re.I))
print("YES" if (enumerated or blanket) and not appends else "no")
PY
)
    printf "  %-26s forbids writing payment_history: %s\n" "$s" "$hit"
done
echo
echo "next: restart the grid (harnesses cache nothing, but re-attach the new skills), then"
echo "      just fid retail writes <condition> for each condition."
