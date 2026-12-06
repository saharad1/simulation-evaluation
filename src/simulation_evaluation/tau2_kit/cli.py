"""
Command-line entry for the tau2_kit helpers.

The two everyday runs go through our MCP layer:
    python -m simulation_evaluation.tau2_kit run-real --domain airline [-n N] [-k K] [-m M]
        MCP agent ↔ REAL env tools, SCORED (the main benchmark). Saved + viewable.
    python -m simulation_evaluation.tau2_kit run-sim  --domain airline [-n N]
        MCP agent ↔ the LLM-faked simulation-harness (set SIM_MCP_URL). UNSCORED.

Plus a baseline and utilities:
    python -m simulation_evaluation.tau2_kit run     --domain retail [-n N] [-k K]
        BASELINE: upstream tau-bench, tools in-env, NO MCP, scored. Reference for parity.
    python -m simulation_evaluation.tau2_kit inspect --domain retail [--num-tasks N]
    python -m simulation_evaluation.tau2_kit show    <results.json|dir> [--index I]
    python -m simulation_evaluation.tau2_kit serve   --domain retail [--transport stdio|sse] [--port 8087]
    python -m simulation_evaluation.tau2_kit export-openapi --domain airline [--out F] [--push URL]
    python -m simulation_evaluation.tau2_kit export-openapi-mcp --url http://localhost:8087/mcp/sse --domain airline
    python -m simulation_evaluation.tau2_kit export-mcp-specs   --url http://localhost:8087/mcp/sse --domain airline
    python -m simulation_evaluation.tau2_kit openapi-from-specs --specs airline   # offline; newest dump

`inspect`, `serve`, and the `export-*` / `openapi-from-specs` commands make no LLM
calls. `run`, `run-real`, `run-sim` do. `serve` exposes the domain's tools over MCP
(specs + execution). `export-openapi` writes a tau2 domain's tools as OpenAPI
(tau2-specific, richest returns).

GENERIC MCP→OpenAPI pipeline (works on ANY MCP server, two stages, raw specs are the
source of truth and the OpenAPI is a pure derivation of them). Each capture is ONE
folder `<domain>/specs/<stamp>-<title>/` holding `list_tools.json` + `openapi.json`:
    export-mcp-specs    STAGE 1: live server's `list_tools` → <capture>/list_tools.json
    openapi-from-specs  STAGE 2 (OFFLINE, no server): a saved list_tools.json → openapi.json beside it
    export-openapi-mcp  both stages in one shot (still derives the OpenAPI from the persisted dump)

Skill generation (Pipeline 1 — OpenAPI → harness skill files, via the harness generator):
    generate-skill      a domain's openapi.json → artifacts/taubench/<domain>/skills/<name>/
                        {SKILL.md, schema.json, api.json, db_toy.json}. 1 LLM call, no server.
                        (db_toy.json is the generator's TOY mock; the canonical db.json
                        slot is left for Pipeline 2's real seed.)
"""

from __future__ import annotations

import argparse
import sys

from simulation_evaluation.tau2_kit.benchmark.runner import DEFAULT_JUDGE_MODEL, DEFAULT_MODEL


def _add_run_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--domain", "-d", default="retail",
                   help="Domain (retail, airline, telecom, mock, ...). Default: retail")
    p.add_argument("--model", "-m", default=DEFAULT_MODEL,
                   help=f"litellm model for agent+user. Default: {DEFAULT_MODEL}")
    p.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL,
                   help="litellm model for the NL-assertion judge (tau2 hardwires "
                        "this to a non-proxy gpt-4.1; we route it through the proxy). "
                        f"Default: {DEFAULT_JUDGE_MODEL}")
    p.add_argument("--num-tasks", "-n", type=int, default=None,
                   help="How many tasks to run (from the front). Default: all in the set.")
    p.add_argument("--task-id", nargs="+", default=None, metavar="ID",
                   help="Run SPECIFIC task id(s), e.g. --task-id 23  or  --task-id 0 5 12. "
                        "Overrides --num-tasks. Default: the first --num-tasks tasks.")
    p.add_argument("--num-trials", "-k", type=int, default=1,
                   help="Trials per task (for pass^k). Default: 1.")
    p.add_argument("--temperature", "-t", type=float, default=0.0,
                   help="LLM sampling temperature for agent+user. Default: 0.0 "
                        "(near-deterministic). Use >0 (e.g. 0.7) so num-trials / pass^k "
                        "actually vary.")
    p.add_argument("--max-concurrency", type=int, default=3,
                   help="Concurrent simulations. Default: 3.")
    p.add_argument("--max-steps", type=int, default=100,
                   help="Max conversation turns per task. Default: 100.")
    p.add_argument("--seed", type=int, default=300, help="Seed. Default: 300.")
    p.add_argument("--name", default=None,
                   help="Output subdir under artifacts/taubench/<domain>/runs/<mode>/. Omit for "
                        "an auto timestamped name (logs each run separately). "
                        "Pass a fixed name only to RESUME/extend that run.")
    p.add_argument("--show", action="store_true",
                   help="Force-print the readable trajectory in the terminal after the run "
                        "(run-real already auto-prints for small runs).")
    p.add_argument("--verbose", "-v", action="store_true",
                   help="Show tau2's live step-by-step DEBUG stream during the run "
                        "(run-real is quiet by default).")
    p.add_argument("--skill", default=None,
                   help="Eval skill (e.g. tau2-retail) enabling per-task STATE capture for "
                        "real↔sim comparison: run-real maps its world into the skill's shape "
                        "via eval-skills/<skill>/transform.py. run-sim needs no transform "
                        "(its state is already in skill shape). Omit → calls.json only.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m simulation_evaluation.tau2_kit",
        description="Run and inspect tau2-bench from simulation_evaluation.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser("inspect", help="Show a domain's policy/tools/db/tasks (no LLM).")
    p_inspect.add_argument("--domain", "-d", default="retail")
    p_inspect.add_argument("--num-tasks", "-n", type=int, default=3)

    p_run = sub.add_parser("run", help="BASELINE: upstream tau-bench, tools in-env, NO MCP, scored.")
    _add_run_args(p_run)

    p_show = sub.add_parser("show", help="Pretty-print a saved results.json.")
    p_show.add_argument("path", help="Path to results.json or its directory.")
    p_show.add_argument("--index", "-i", type=int, default=0,
                        help="Which simulation to print. Default: 0.")

    p_serve = sub.add_parser("serve", help="Expose a domain's tools over MCP (no LLM).")
    p_serve.add_argument("--domain", "-d", default="retail",
                         help="Domain to expose (retail, airline, telecom, mock, ...). "
                              "Default: retail")
    p_serve.add_argument("--transport", default="stdio", choices=["stdio", "sse"],
                         help="MCP transport. 'stdio' (default): client launches the "
                              "process and drives it over the pipe. 'sse': standing HTTP "
                              "server on --host:--port (like the sim harness).")
    p_serve.add_argument("--host", default="127.0.0.1",
                         help="Host for --transport sse. Default: 127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8087,
                         help="Port for --transport sse. Default: 8087 (harness uses 8086).")

    p_runsim = sub.add_parser("run-sim",
                              help="Run tau-bench with the MCP-client agent against the simulation server "
                                   "(set SIM_MCP_URL). Tools run on the sim server; tau-bench reward is bypassed.")
    _add_run_args(p_runsim)

    p_real = sub.add_parser("run-real",
                            help="MAIN: MCP agent ↔ REAL env tools, SCORED (valid reward via "
                                 "trajectory replay). Saved + viewable.")
    _add_run_args(p_real)

    p_export = sub.add_parser("export-openapi",
                              help="Export a domain's tools as an OpenAPI spec + readable summary (no LLM).")
    p_export.add_argument("--domain", "-d", default="retail",
                          help="Domain to export. Default: retail")
    p_export.add_argument("--out", default=None,
                          help="Output .json path. Default: artifacts/taubench/<domain>/specs/<stamp>-tau2-<domain>/openapi.json "
                               "(a .md summary is written alongside).")
    p_export.add_argument("--push", default=None, metavar="URL",
                          help="Optional: POST the spec to a running harness at this base URL "
                               "(e.g. http://localhost:8000).")

    p_export_mcp = sub.add_parser("export-openapi-mcp",
                                  help="GENERIC: capture ANY MCP server's tools (live list_tools) → raw mcp_specs "
                                       "AND the OpenAPI derived from them, in one shot. No tau2 dependency.")
    p_export_mcp.add_argument("--url", required=True, metavar="URL",
                              help="MCP server endpoint, e.g. http://localhost:8087/mcp/sse")
    p_export_mcp.add_argument("--domain", "-d", default=None,
                              help="Domain folder to file the capture under (e.g. airline). The capture is "
                                   "artifacts/taubench/<domain>/specs/<stamp>-<title>/ (list_tools.json + openapi.json). "
                                   "Omit to use a generic artifacts/taubench/_misc/ bucket.")
    p_export_mcp.add_argument("--transport", default="sse", choices=["sse", "streamable_http"],
                              help="MCP transport of --url. Default: sse.")
    p_export_mcp.add_argument("--title", default=None,
                              help="Capture title (folder suffix + push name). Default: derived from --url host:port.")
    p_export_mcp.add_argument("--out", default=None,
                              help="Override the OpenAPI .json path. Default: <capture>/openapi.json "
                                   "(a .md summary is written alongside; the raw dump is <capture>/list_tools.json).")
    p_export_mcp.add_argument("--push", default=None, metavar="URL",
                              help="Optional: POST the spec to a running harness at this base URL.")

    p_mcp_specs = sub.add_parser("export-mcp-specs",
                                 help="STAGE 1: capture a live MCP server's list_tools → raw mcp_specs JSON only "
                                      "(no OpenAPI, no LLM). The source-of-truth dump.")
    p_mcp_specs.add_argument("--url", required=True, metavar="URL",
                             help="MCP server endpoint, e.g. http://localhost:8087/mcp/sse")
    p_mcp_specs.add_argument("--domain", "-d", default=None,
                             help="Domain bucket: artifacts/taubench/<domain>/specs/<stamp>-<title>/ (default: _misc).")
    p_mcp_specs.add_argument("--transport", default="sse", choices=["sse", "streamable_http"],
                             help="MCP transport of --url. Default: sse.")
    p_mcp_specs.add_argument("--title", default=None,
                             help="Capture title (folder suffix). Default: derived from --url host:port.")

    p_o2s = sub.add_parser("openapi-from-specs",
                           help="STAGE 2 (OFFLINE, no server, no LLM): build the OpenAPI from a saved capture's "
                                "list_tools.json → openapi.json beside it.")
    p_o2s.add_argument("--specs", required=True, metavar="PATH|DOMAIN",
                       help="Path to a capture's list_tools.json (or the capture folder), OR a domain name "
                            "(uses the newest capture under <domain>/specs/ that has a list_tools.json).")
    p_o2s.add_argument("--domain", "-d", default=None,
                       help="Domain (only used to resolve --specs when it's a bare domain name).")
    p_o2s.add_argument("--title", default=None,
                       help="Spec title (also the push name). Default: the title recorded in the dump.")
    p_o2s.add_argument("--out", default=None,
                       help="Override the OpenAPI .json path. Default: openapi.json inside the capture folder.")
    p_o2s.add_argument("--push", default=None, metavar="URL",
                       help="Optional: POST the spec to a running harness at this base URL.")

    p_gen = sub.add_parser("generate-skill",
                           help="PIPELINE 1: a domain's openapi.json → harness skill files "
                                "(SKILL.md + schema.json + api.json + db_toy.json mock) via the harness's "
                                "SkillGenerator. 1 LLM call, NO server. Writes to artifacts/taubench/<domain>/skills/.")
    p_gen.add_argument("--domain", "-d", required=True,
                       help="Domain — resolves the openapi.json and the output dir "
                            "artifacts/taubench/<domain>/skills/.")
    p_gen.add_argument("--name", required=True,
                       help="Skill folder name (must NOT be a curated skill, e.g. use 'airline-generated').")
    p_gen.add_argument("--specs", default=None, metavar="PATH|DOMAIN",
                       help="Override the OpenAPI source: a path to an openapi.json, a capture folder, or a "
                            "domain (default: the newest capture's openapi.json for --domain).")
    p_gen.add_argument("--model", default=None,
                       help="JSON-mode-capable model via the litellm proxy. Default: Azure/gpt-4.1.")
    p_gen.add_argument("--out", default=None,
                       help="Override the skills parent dir (default: artifacts/taubench/<domain>/skills).")

    p_eval = sub.add_parser("eval",
                            help="Replay gold actions into real + sim, dump every step's state "
                                 "for both, and (by default) transform real→sim + diff the final "
                                 "states. Use --no-diff for capture only.")
    p_eval.add_argument("--config", "-c", default=None, metavar="FILE",
                        help="FLAT eval config YAML/JSON (one run, not a registry). Registries "
                             "live in configs/fidelity/ — run those with `just fid` or `launch`. "
                             "Flags below override its values.")
    p_eval.add_argument("--domain", "-d", default=None, help="Domain (default: airline).")
    p_eval.add_argument("--ids", nargs="+", default=None, metavar="ID",
                        help="Specific task ids to evaluate. Overrides --num-tasks.")
    p_eval.add_argument("--num-tasks", "-n", type=int, default=None,
                        help="Evaluate the first N tasks (from the front). Ignored if --ids is "
                             "given. Default (neither set): a small built-in smoke set.")
    p_eval.add_argument("--out", default=None,
                        help="Output dir (default: artifacts/taubench/<domain>/evals/fidelity/<stamp>).")
    p_eval.add_argument("--no-diff", action="store_true",
                        help="Capture states only — skip the real→sim transform + diff. Use when "
                             "the harness/sim isn't available or you only want the raw states. "
                             "(Diff also auto-skips per task if a side is missing or the domain "
                             "has no transform.)")

    p_recompute = sub.add_parser("eval-recompute",
                                 help="Re-run ONLY the diff/scoring over an EXISTING run's dumped states "
                                      "(no replay, no harness, no LLM). Use after changing the diff logic "
                                      "to re-score a captured run in place.")
    p_recompute.add_argument("--run", "-r", required=True, metavar="DIR",
                             help="An existing fidelity run dir (contains config.used.json + tasks/). "
                                  "e.g. artifacts/taubench/airline/evals/fidelity/2026-06-25-142025")

    p_launch = sub.add_parser("launch",
                              help="Run NAMED experiments from a registry YAML (configs/<mode>.yaml). "
                                   "Each entry's `mode` dispatches to run-real/run-sim/run/eval.")
    p_launch.add_argument("--config", "-c", required=True, metavar="FILE",
                          help="Registry YAML, e.g. configs/runs/real.yaml (a dict of exp_id → entry).")
    p_launch.add_argument("--ids", default=None, metavar="A,B,C",
                          help="Comma-separated experiment ids to run (default: all entries).")
    p_launch.add_argument("--dry-run", action="store_true",
                          help="Resolve + validate every selected entry and print the exact runner "
                               "call, without running (no LLM calls).")
    p_launch.add_argument("--keep-going", action="store_true",
                          help="Continue to the next experiment if one fails (default: abort on first "
                               "failure — these are paid runs).")
    p_launch.add_argument("--real-run", default=None, metavar="DIR",
                          help="mode=agreement only: reuse an existing REAL cell instead of paying for "
                               "another. run_real is in-process and condition-independent, so one real "
                               "run pairs against every ladder rung. Refused unless its skill, task "
                               "ids, seed and model match the cell being run.")
    p_launch.add_argument("--resume", default=None, metavar="DIR",
                          help="mode=agreement only: continue an interrupted cell. Tasks that already "
                               "have both calls.json and state.json are skipped; a task killed "
                               "mid-flight is re-run. The gateway can hang for tens of minutes with "
                               "nothing timing out, so a long run must be killable and restartable.")

    args = parser.parse_args(argv)

    if args.command == "inspect":
        from simulation_evaluation.tau2_kit.utils import inspect_domain as ti
        ti.inspect_domain(args.domain, num_tasks=args.num_tasks)
        return 0

    if args.command == "run":
        from simulation_evaluation.tau2_kit.benchmark.runner import run_batch
        results = run_batch(
            args.domain,
            name=args.name,
            mode="baseline",
            model=args.model,
            judge_model=args.judge_model,
            num_tasks=None if args.task_id else args.num_tasks,
            task_ids=args.task_id,
            num_trials=args.num_trials,
            temperature=args.temperature,
            max_concurrency=args.max_concurrency,
            max_steps=args.max_steps,
            seed=args.seed,
        )
        if args.show:
            from simulation_evaluation.tau2_kit.benchmark import transcript
            transcript.print_simulation(
                results.simulations[0],
                task=results.tasks[0] if getattr(results, "tasks", None) else None,
            )
        return 0

    if args.command == "show":
        from simulation_evaluation.tau2_kit.benchmark import transcript
        transcript.show_results_file(args.path, index=args.index)
        return 0

    if args.command == "serve":
        from simulation_evaluation.tau2_kit.mcp.mcp_real_env_server import serve
        serve(args.domain, transport=args.transport, host=args.host, port=args.port)
        return 0

    if args.command == "run-sim":
        import os
        from simulation_evaluation.tau2_kit.mcp.mcp_agent import register
        if not os.environ.get("SIM_MCP_URL"):
            print("⚠️  SIM_MCP_URL is not set — the agent has no simulation server to reach.")
            print("    e.g. export SIM_MCP_URL=http://localhost:8086/mcp/sse")
            return 1
        register()  # register the MCP-client agent with tau-bench's registry
        from simulation_evaluation.tau2_kit.benchmark.runner import run_sim
        run_sim(
            args.domain,
            name=args.name,
            model=args.model,
            judge_model=args.judge_model,
            num_tasks=None if args.task_id else (args.num_tasks if args.num_tasks is not None else 1),
            task_ids=args.task_id,
            num_trials=args.num_trials,
            temperature=args.temperature,
            seed=args.seed,
            max_steps=args.max_steps,
            show=True if args.show else None,
            log_level="DEBUG" if args.verbose else "WARNING",
        )
        return 0

    if args.command == "run-real":
        from simulation_evaluation.tau2_kit.benchmark.runner import run_real
        run_real(
            args.domain,
            name=args.name,
            model=args.model,
            judge_model=args.judge_model,
            num_tasks=None if args.task_id else (args.num_tasks if args.num_tasks is not None else 1),
            task_ids=args.task_id,
            num_trials=args.num_trials,
            temperature=args.temperature,
            seed=args.seed,
            max_steps=args.max_steps,
            show=True if args.show else None,
            log_level="DEBUG" if args.verbose else "WARNING",
            skill=args.skill,
        )
        return 0

    if args.command == "export-openapi":
        from simulation_evaluation.tau2_kit.simulation.native_openapi_export import export_cli
        return export_cli(args.domain, out=args.out, push_url=args.push)

    if args.command == "export-openapi-mcp":
        from simulation_evaluation.tau2_kit.simulation.mcp_openapi_export import export_cli_mcp
        return export_cli_mcp(
            args.url, transport=args.transport, out=args.out,
            title=args.title, push_url=args.push, domain=args.domain,
        )

    if args.command == "export-mcp-specs":
        from simulation_evaluation.tau2_kit.simulation.mcp_openapi_export import extract_specs_cli
        return extract_specs_cli(
            args.url, transport=args.transport, domain=args.domain, title=args.title,
        )

    if args.command == "openapi-from-specs":
        from simulation_evaluation.tau2_kit.simulation.mcp_openapi_export import openapi_from_specs_cli
        return openapi_from_specs_cli(
            args.specs, domain=args.domain, title=args.title,
            out=args.out, push_url=args.push,
        )

    if args.command == "generate-skill":
        from simulation_evaluation.tau2_kit.simulation.skill_generate import (
            DEFAULT_GEN_MODEL, generate_skill_cli,
        )
        return generate_skill_cli(
            args.domain, args.name, specs=args.specs,
            model=args.model or DEFAULT_GEN_MODEL, out=args.out,
        )

    if args.command == "eval":
        from simulation_evaluation.tau2_kit.eval.config import EvalConfig, load_config
        from simulation_evaluation.tau2_kit.eval.fidelity import run_fidelity
        cfg = load_config(args.config) if args.config else EvalConfig()
        if args.domain:
            cfg.domain = args.domain
        if args.ids:
            cfg.ids = args.ids
        if args.num_tasks is not None:
            cfg.num_tasks = args.num_tasks
        if args.out:
            cfg.out = args.out
        if args.no_diff:
            cfg.diff = False
        run_fidelity(cfg)
        return 0

    if args.command == "eval-recompute":
        from simulation_evaluation.tau2_kit.eval.fidelity import recompute_fidelity
        try:
            recompute_fidelity(args.run)
        except (FileNotFoundError, RuntimeError) as e:
            print(f"❌ {e}")
            return 1
        return 0

    if args.command == "launch":
        from simulation_evaluation.tau2_kit.benchmark.experiments import launch
        ids = [s.strip() for s in args.ids.split(",") if s.strip()] if args.ids else None
        try:
            return launch(
                args.config, ids=ids, dry_run=args.dry_run, keep_going=args.keep_going,
                overrides={k: v for k, v in
                           (("real_run", args.real_run), ("resume", args.resume)) if v} or None,
            )
        except (ValueError, FileNotFoundError) as e:
            # Config/selection problems are user errors — show the message, not a traceback.
            print(f"❌ {e}")
            return 1

    return 1


if __name__ == "__main__":
    sys.exit(main())
