# scripts/ — one folder per experiment family

Shared, at the top level because more than one family calls them:

| File | What |
|---|---|
| `harness_grid.sh` | brings the per-condition harness servers up/down; every family's runner calls it |
| `_seed_match.py`  | reads a live harness DB on stdin, asserts it matches an overlay's `db.json` |

Then one folder per family. Inside each, the `.sh` files run things and the
`.py` files analyse what was run.

```
agreement/    closed-loop agent, sim vs real, same task
  run.sh              one cell (skill × entry × condition)
  smoke.sh            1 task, fast, checks the wiring
  overnight.sh        the full sweep — always under `caffeinate -dimsu`
  preflight.py        refuses to start a sweep that would produce junk
  compare.py          real vs sim call sequences -> compare.json
  report.py           cross-condition table
  report_html.py      compare.json -> browsable compare.html

fidelity/     replay a gold call sequence, score the resulting state
  run.sh              one condition
  run_until_done.sh   restarts on gateway stalls (see its header for why)
  tail.sh / watch.sh  live progress of a running eval
  taxonomy.py         classify divergences by MECHANISM (M0..M9) — the source of truth
  drift.py            WHERE a twin first diverges, from captured step dumps
  seed_ceiling.py     how much of the gap is reachable at all
  mechanism_transfer.py   do the same mechanisms dominate across domains?
  response_state_gap.py   does it SAY right while WRITING wrong?

ablation/     skill-content ladder: full → minimal → bare → null
  grid.sh             the ladder + all analyses in one pass
  overnight.sh        longer variant
  followup_noclause.sh
  dashboard.py        the HTML dashboard
  report.py           cross-condition table
  paired_bootstrap.py CI over paired tasks only
  contract_split.py / divergence_decompose.py / sideeffect_audit.py
  excess_write_counterfactual.py / op_constant.py / provenance.py

trace/        read what the simulating agent actually did
  page.py             harness trace -> trace.html
  analyze.py          state_* call trace: broad queries, seed leakage
  trajectory_show.py  one simulated call as a readable walk (read these by hand first)
  trajectory_report.py / trajectory_html.py

skills/       build and check the eval skill variants
  make_min.py         generate an ablation variant from a real skill
  store.py            skill NAME -> directory (ablations nest under their parent)
  regen_retail_family.sh
  schema_gate.py / schema_pk_check.py

notes/        NOT scripts — `exit 1` on line 1. Command notebooks: select a line,
              Ctrl+Enter to run it.
```

## Conventions

- Python scripts find the repo with `Path(__file__).resolve().parents[2]`.
  Shell scripts with `$(dirname "${BASH_SOURCE[0]}")/../..`.
- Cross-family Python imports go through an explicit
  `sys.path.insert(0, .../ "skills")` — there is no package here on purpose.
- Anything with non-trivial logic answers `--self-check` and exits non-zero on
  failure. Run it before trusting a number it printed.

## Cost accounting (tokens · time · money)

Both experiments record what each task cost. One module owns the logic:
`src/simulation_evaluation/tau2_kit/eval/cost_meter.py`.

Where it lands:

| experiment | per task | run totals |
|---|---|---|
| fidelity (and every ablation condition) | `tasks/<id>/row.json` → `cost` (also in `results.json` `rows`) | `results.json` `summary.cost`, plus a **Per-task cost** table and tiles in `results.html`; per-condition cost rows in the ablation dashboard |
| agreement (sim + real sides) | `tasks/<id>-trial<N>/cost.json` | `meta.json` `cost` + per-task fields; `compare.json` `summary.cost` and per-task `cost`; cost columns in both agreement reports |
| baseline (`run_batch`) | `meta.json` `per_task` fields | `meta.json` `cost` |

Every path that spends tokens reports what it spent — `run_one` prints its cost rather than saving
it, since it saves nothing. The analysis scripts (`scripts/fidelity/*`, `scripts/ablation/*`) read
`results.json`, so they inherit the cost data without changes.

Field names, and what they actually measure:

- `task_s` — our wall-clock for the whole task (replay/run **plus** capture and scoring).
  `duration_s` / `tau2_duration_s` is tau2's own view of just the conversation; the gap
  between them is this harness's overhead, which is why both are kept.
- `sim_*` — the **simulator's** spend: the harness's own LLM fabricating tool returns.
  Fidelity runs no agent, so in fidelity these are the entire bill.
- `agent_*` / `user_*` — our tau2 agent and the user simulator (agreement only). Computed
  from the *surfaced* trajectory, not from `SimulationRun.agent_cost`, which tau2 fixes
  before the inner MCP loop is spliced in and so undercounts it.
- `judge_*` — the NL-assertion judge, a **third** LLM after the agent and the user simulator. tau2
  records its spend nowhere (`NLAssertionCheck` keeps only `met`/`justification`), so it is metered
  by wrapping the evaluator's `generate`. Kept under its own name because judging is *scoring*
  spend: folding it into `agent_cost_usd` would make "what this task cost" mean one thing in
  agreement (which judges) and another in fidelity (which does not). Per task on the sequential
  paths; run-level only (`cost.run_only`) on the concurrent baseline, where overlapping tasks make
  per-task attribution unknowable.
- `sim_vs_real_cost` (agreement) — sim-side dollars ÷ real-side dollars for the same task
  with the same agent: the multiple that simulating costs.
- **A `null` or a dash means NOT MEASURED, never zero.** An old harness with no usage
  endpoint, or a model with no known price, produces nulls on purpose — a zero would pool
  into a mean and read as free.

Requires the harness's `GET /api/v1/simulation/usage` (`DELETE` to zero it). Against an
older harness everything still runs; the `sim_*` fields are simply null.

Unknown model → no dollars. Add it to `configs/model_prices.json` (`aliases` to rename it
onto a model litellm knows, or `prices_usd_per_1m` for an explicit price), or point
`SIM_MODEL_PRICES` at another file. Tokens and seconds are recorded either way, so a run
can be priced after the fact.
