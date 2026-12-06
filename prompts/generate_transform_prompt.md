# Prompt — Generate `transform.py` + `eval_volatile.json` from a schema + source DB

Use this prompt whenever you have a **target JSON Schema** and a **real source
database** and need a script that reshapes the data to fit the schema, plus the
eval sidecar that tells the fidelity harness what to ignore. Paste the two files
in and give the model this instruction verbatim.

---

## Inputs

1. **`TARGET_SCHEMA`** — a JSON Schema (draft 2020-12) describing the desired
   `db.json` (the simulator-state shape). Top-level `properties` are the
   collections; `$defs` define the record types. `x-primary-key` marks each
   record type's identity field. `additionalProperties: false` is authoritative.
   **CRITICAL — schema provenance:** this MUST be the *exact* schema the target
   skill actually uses — the one the harness serves (`GET /simulation/schema`) and
   that is pinned at `eval-skills/<skill>/schema.json`. Do **not** use an older,
   newer, or "planned" variant. A transform built against the wrong schema will
   self-validate yet be rejected downstream (e.g. it invents a store the real
   schema forbids, or drops one it requires). If you're unsure the schema you were
   given is the skill's live one, stop and confirm before writing any code.
2. **`SOURCE_DB`** — the real tau-bench-style database (the ground-truth data).

## Outputs (produce all three)

1. **`transform.py`** — reshapes `SOURCE_DB` to validate against `TARGET_SCHEMA`
   with **zero errors**, preserving data.
2. **`eval_volatile.json`** — sidecar listing volatile fields and derived stores
   for the fidelity eval.
3. A short **report** (prose) of every non-trivial decision.

**Do not assume the data's shape — inspect it.** Every reshaping decision below
must be justified by what you actually observe in `SOURCE_DB`, not by memory of a
previous version.

---

## Step 1 — Inspect the source

Write throwaway inspection code first. Determine, per top-level collection:

- **Container shape**: id-keyed object (`{"id": {...}}`) vs JSON array (`[{...}]`).
  Support **both** downstream — never hardcode one.
- **Per-record field sets** (union across all records), and any **nested maps**
  that the schema flattens (e.g. `flights[fn].dates[date]` → one `FlightRecord`
  per `(fn, date)`).
- **Distinct values** for any field the schema constrains with an `enum`
  (statuses, membership, cabins) — confirm they all fall inside the enum.
- **Numeric types**: note `int` vs `float` for any field the schema types as
  `integer`, so you can plan a lossless cast (or flag a lossy one).
- **Primary keys**: for each `x-primary-key`, check whether the source carries
  that value or whether it must be synthesized.

## Step 2 — Build the collection mapping

For each schema top-level collection, classify its origin:

- **Passthrough** — records already conform; only container reshape
  (dict→list) is needed.
- **Flatten** — the schema record is a flattened view of a nested source map:
  emit one row per leaf, carrying the parent fields down.
- **Derive** — reconstruct from another store (e.g. `airports` from the set of
  flight `origin`/`destination` codes; a certificate list from users' payment
  methods).
- **Empty** — required by the schema but with no source data → emit `[]` and
  flag it for human confirmation.

Then classify **every schema field** of every record as: copied / renamed /
synthesized / defaulted / dropped.

## Step 3 — Resolve schema-conformance tensions (explicit rules)

- **`additionalProperties: false`** → drop source fields the schema doesn't
  model. **Count and report** them — this is the only data loss and must be
  surfaced (offer to extend the schema instead if the fields matter).
- **Required field absent on some records** → emit the schema-valid *empty*
  value, never a fabricated one: `{}` for a map type (e.g. `SeatMap`/`PriceMap`
  on non-bookable dates), `null` for a nullable field, `[]` for an array.
- **Required field with no source anywhere** → derive it if it is *factually*
  reconstructable (e.g. IATA→city is public fact, not invention); otherwise emit
  an empty collection and flag it.
- **`x-primary-key` MUST be unique across its collection — this decides flatten vs
  collapse.** If flattening a nested source map (e.g. `flights[fn].dates[date]`)
  would emit multiple rows sharing the same primary-key value — because the schema's
  key is a single field like `flight_number`, not a composite — you MUST **collapse**
  to one representative record per key (pick and document the representative, e.g. the
  earliest/first date), NOT one row per leaf. Only emit one row per leaf when the
  schema's `x-primary-key` genuinely distinguishes leaves (a composite key the schema
  declares). If the source lacks the key value, synthesize it deterministically to
  match what the schema's key implies (single-field key ⇒ one row per that field).
  **After building each collection, assert the primary key is unique.**
- **Type coercion** → cast only when provably lossless (verify, e.g., that every
  amount is a whole number before `float`→`int`). If lossy, do not cast — report.
- **Discriminated unions** (e.g. payment methods keyed by a `source` const) →
  keep each variant's own field set; match the branch by its `const`.
- **Required-ness changes between schema versions** (e.g. a field moving into
  `required`) → always emit the key, defaulting to its schema default.

## Step 4 — Field ordering (schema-driven)

Emit every object's keys in the schema's **declared property order** so a diff
against a schema-ordered reference is clean. Implement a single recursive
`reorder_to_schema(value, schema, root)` that:

- resolves local `$ref` pointers before reading `properties`;
- for objects with `properties`, orders keys by declaration order and appends any
  unmodeled extras last (never drops);
- for arbitrary-key maps, orders by `propertyNames.enum` when present (e.g. cabin
  order `business, economy, basic_economy`), else preserves key order;
- recurses through array `items` and `additionalProperties` value schemas;
- picks the matching `anyOf`/`oneOf` branch via `const` discriminators + required
  keys.

Reading order from the schema at runtime (not hardcoding it) keeps ordering
correct across future schema edits.

## Step 5 — `transform.py` structure & robustness

- **Library API**: one pure function per record type
  (`transform_<record>`, `flatten_<nested>`, `derive_<collection>`), plus a
  `transform_db(src, *, schema=None, report=False, <extra_stores>=None)`
  orchestrator that is *literally* those functions applied across all records
  (so single-entry and full-db paths can never diverge).
- **CLI**: a `full` mode (whole db.json) and an `entry` mode (one source record,
  `--kind ...`), both taking `--schema` for ordering. Emit to `--out` or stdout.
- **Shape-agnostic**: accept each collection as dict *or* list.
- **Idempotent-ish**: a record already in target shape passes through unchanged
  (e.g. a flight lacking the nested `dates` key is already a flat `FlightRecord`).
- **Self-validate — a HARD, ITERATIVE gate, not a courtesy.** After building, run
  `jsonschema.Draft202012Validator(TARGET_SCHEMA)` over the output. On ANY error (a
  field forbidden by `additionalProperties: false`, a missing `required` field, …),
  FIX the transform and RE-RUN — repeat until **zero** errors. Then also assert:
  (a) every `x-primary-key` is unique within its collection; (b) each output store's
  size is sane vs the source — flag any store that is a large multiple of its source
  rows (a tell that a nested map was flattened instead of collapsed). Do not present
  the transform until all three pass; never stop at the first draft.
- **Summarize** to stderr: per-collection counts, synthesized-key formula,
  dropped-field count, any empty required collections.

## Step 6 — Produce `eval_volatile.json` (the sidecar)

This file tells the fidelity eval what to ignore. It is **eval-only metadata,
NOT part of the harness schema**, and is kept as a sidecar (separate from
`schema.json`) so a schema/skill regeneration can't wipe it.

**Format**: `{"<store>": ["<field>", ...]}`. Keys starting with `_` are notes and
are ignored as volatile-field entries.

Populate two kinds of entry by reasoning from the data + schema semantics:

1. **Volatile fields** (per store) — fields the simulator **cannot reproduce
   deterministically** because they are assigned by the server/environment at
   creation time rather than derived from the scenario inputs. The canonical case
   is a real timestamp: the scenario stamps the scenario clock while the sim
   stamps wall-clock "now" (e.g. `reservations.created_at`). These are excluded
   from field scoring **and** from matching created entities by content. Read by
   `volatile_fields_for`.
   → For each store, list any field whose value originates at write time from the
   environment, not from inputs.

2. **`_derived_stores`** — stores that are **pure projections** of other stores
   and therefore carry no independent fidelity signal (scoring them double-counts
   divergences already scored elsewhere, and the transform rebuilds them from the
   real data while the sim carries its seed copy, so identical worlds still
   differ on these copies). Examples: `payments` = the ids already in
   `users.payment_methods`; `passengers` = the passengers already embedded in
   `users.saved_passengers` + `reservations.passengers`. Excluded from **both**
   the scored diff **and** the `db_hash`. Read by `derived_stores_for()`.
   → List them under the `"_derived_stores"` key.

Include a `"_note"` (and, if helpful, a `"_derived_stores_note"`) that explains
the file's purpose, the reader functions, and the `_`-prefix convention, so the
sidecar is self-documenting.

**How to decide, generally:**
- *Volatile* ⇔ "if I re-ran the sim from the same inputs, would this exact value
  come out?" If no (clock, server-assigned id, random token), it's volatile.
- *Derived store* ⇔ "does every record here duplicate data owned by another
  store, with no field of its own that isn't a copy?" If yes, it's a projection.

## Step 7 — Report

Close with a concise prose report covering: the collection mapping, the
synthesized-key formula, dropped fields with counts, derived/empty collections,
and the volatile fields + derived stores you chose **and why**. Explicitly flag
anything a human should confirm — most importantly any **required collection you
had to leave empty** because the source has no data for it.

---

## Output contract

Produce `transform.py` and `eval_volatile.json` as files. Before finishing, the
output MUST pass this **acceptance checklist** (fix and re-run until every box holds):

- [ ] **0 errors** from `jsonschema.Draft202012Validator(TARGET_SCHEMA)`.
- [ ] Every **`x-primary-key` is unique** within its collection.
- [ ] Every store the schema **requires is present**; **no store/field the schema forbids** is emitted (`additionalProperties: false`).
- [ ] **No store is a large multiple of its source rows** — nested maps are collapsed per key, not flattened one-row-per-leaf, unless a composite key genuinely demands it.

Then give the report. Prefer deriving behavior from the schema at runtime over
hardcoding, so the same artifacts keep working when the schema changes.
