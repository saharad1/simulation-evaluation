"""REAL tau2 — drive the benchmark and read results.

runner     build a config, run one task / a batch, summarize rewards (real, scorable)
transcript pretty-print a SimulationRun or a saved results.json

(Domain inspection — policy/tools/db/tasks, no LLM — lives in the top-level
``simulation_evaluation.tau2_kit.inspect_domain`` module, not here: it's introspection,
not benchmarking.)
"""
