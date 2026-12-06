# CLAUDE.md

Run τ²-bench agents against a real env and an LLM-driven simulation harness, and measure
real-vs-sim fidelity.

## Paper writing

Before editing anything in `paper_kaegis/`, read `docs/paper-writing-instructions.md` and follow it.

> Optimize for scientific rigor, clear narrative, and human readability. Write like an excellent
> researcher explaining an important idea to another researcher, not like an LLM trying to sound
> academic. Every sentence should make the paper easier to understand, not merely more detailed.

## Environment

- **uv.** Bare `python`/`python3` misses dependencies — always `uv run` (`uv sync --extra explore`).
- `vendor/tau2-bench/` is a **pinned submodule — never edit it.**
- `just` is the command surface — read `justfile` before hand-rolling a pipeline. How-to docs
  live in `docs/runbook/`.
- Results are written up in `research-notes/experiment-log/` (LaTeX, gitignored — one `.tex`
  per experiment under `experiments/`, listed by hand in `experiments_log.tex`).

## Two repos, one URL

Work spans this repo and **simulation-harness** (separate clone), talking only over
`SIM_MCP_URL`. One harness process hosts exactly one simulation — the MCP URL *is* the
simulation identifier.

## Long runs

Claude's shell caps at 10 minutes, so launch multi-hour runs detached and poll. Progress is
`tasks/<id>/row.json` files, not log output — the LLM gateway can hang silently for over an
hour, so a quiet log is not progress. `scripts/fidelity/run_until_done.sh` detects stalls and
resumes.

## Commits

Ask before committing. Attribution:

    Assisted-By: Claude (Anthropic AI) <noreply@anthropic.com>

Never `Co-Authored-By` / `Co-authored-by` / `Made-with`.
