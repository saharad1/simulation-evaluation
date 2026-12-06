"""
Simulation evaluation — start simple.

Files:
  state_diff.py  — compare two world states (the fidelity metric); pure + tested.
  fidelity.py    — the whole fidelity experiment, top to bottom: load tasks,
                   replay the gold actions into the real env and the sim, diff the
                   final states, print + save.
  config.py      — EvalConfig: the named parameters for a run (just data, no plugins).

Saved eval configs live in the repo's configs/fidelity/<domain>.yaml (registries for `launch`).
Prefer `just fid <domain> <entry> [condition]`, which resolves the harness port for the condition
and verifies it before running. Direct:
Run:  python -m simulation_evaluation.tau2_kit eval --config <flat config>.json
  or: python -m simulation_evaluation.tau2_kit eval --domain airline --ids 0 3 5
"""
