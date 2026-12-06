"""Tests for how cost accounting is WIRED into the two experiments' outputs.

cost_meter's own arithmetic is covered in test_cost_meter.py. What matters here is the contract
the artifacts carry: a task's cost lands beside its other captures, a run with no cost measured
keeps exactly the shape it had before, and a recompute never zeroes a measurement it cannot redo.
"""

from __future__ import annotations

import json
from pathlib import Path

from simulation_evaluation.tau2_kit.benchmark import transcript
from simulation_evaluation.tau2_kit.eval import agreement_capture as cap
from simulation_evaluation.tau2_kit.eval import fidelity

_COST = {
    "task_s": 33.9,
    "agent_total_tokens": 4210,
    "agent_cost_usd": 0.012,
    "sim_total_tokens": 86430,
    "sim_calls": 7,
    "sim_cost_usd": 0.0421,
    "sim_model": "gpt-4o",
}


# ------------------------------------------------------- agreement: cost.json
def test_save_cost_writes_beside_the_other_per_task_captures(tmp_path: Path):
    assert cap.save_cost(tmp_path, "5", 0, _COST) == "saved"
    written = json.loads((cap.task_dir(tmp_path, "5", 0) / "cost.json").read_text())
    assert written["sim_total_tokens"] == 86430
    # Same directory as calls.json / state.json, so one task is one folder.
    cap.save_calls(tmp_path, "5", 0, [])
    names = {p.name for p in cap.task_dir(tmp_path, "5", 0).iterdir()}
    assert {"cost.json", "calls.json"} <= names


def test_save_cost_of_nothing_writes_no_file(tmp_path: Path):
    # A harness with no usage endpoint measures nothing; an empty cost.json would read as a
    # free task rather than an unmeasured one.
    assert "skipped" in cap.save_cost(tmp_path, "5", 0, {})
    assert not (tmp_path / "tasks" / "5-trial0" / "cost.json").exists()


def test_save_cost_never_raises(tmp_path: Path):
    # Accounting must not abort a run that already spent money. A path that cannot be written
    # (a FILE where the task dir must go) has to come back as a verdict, not an exception.
    (tmp_path / "tasks").write_text("not a directory")
    assert cap.save_cost(tmp_path, "5", 0, _COST).startswith("FAILED")


def test_punctuated_task_ids_keep_their_cost_in_one_segment(tmp_path: Path):
    cap.save_cost(tmp_path, "telecom/[PERSONA:x]", 1, _COST)
    dirs = [p.name for p in (tmp_path / "tasks").iterdir()]
    assert dirs == ["telecom_[PERSONA:x]-trial1"]


# ----------------------------------------------------------- agreement: meta
def _sim_data(task_id="5", trial=0, duration=31.4):
    return {
        "info": {},
        "tasks": [],
        "simulations": [{"task_id": task_id, "trial": trial, "duration": duration,
                         "reward_info": None, "termination_reason": "ok", "messages": []}],
    }


def test_meta_carries_cost_per_task_and_a_rollup():
    meta = transcript.build_meta(_sim_data(), mode="sim", run_name="r",
                                 costs={("5", 0): _COST})
    row = meta["per_task"][0]
    assert row["sim_total_tokens"] == 86430
    assert row["agent_cost_usd"] == 0.012
    assert meta["cost"]["task_s"]["total"] == 33.9
    assert meta["cost"]["sim_cost_usd"]["total"] == 0.0421


def test_tau2_duration_and_our_task_s_are_both_kept():
    # They measure different spans (conversation vs conversation + capture + rescoring); one
    # standing in for the other would hide the harness/capture overhead.
    meta = transcript.build_meta(_sim_data(duration=31.4), mode="sim", run_name="r",
                                 costs={("5", 0): _COST})
    row = meta["per_task"][0]
    assert row["duration_s"] == 31.4 and row["task_s"] == 33.9


def test_a_run_with_no_costs_keeps_its_previous_shape():
    meta = transcript.build_meta(_sim_data(), mode="sim", run_name="r")
    assert "task_s" not in meta["per_task"][0]        # no dangling nulls per task
    assert meta["cost"]["n_tasks"] == 0               # the key exists, and says "nothing"


def test_cost_is_matched_per_trial_not_per_task():
    data = _sim_data(trial=1)
    # A cost recorded for trial 0 must NOT attach to trial 1 — the k repeats are separate bills.
    meta = transcript.build_meta(data, mode="sim", run_name="r", costs={("5", 0): _COST})
    assert "sim_total_tokens" not in meta["per_task"][0]


# ------------------------------------------------------------- fidelity rows
def test_fidelity_summary_totals_cost_over_every_row_including_errored():
    # An errored replay still spent its tokens: excluding it from the cost total (the way the
    # fidelity aggregate rightly excludes it) would understate what the run charged.
    rows = [
        {"task_id": "1", "diff": None, "cost": {"task_s": 10.0, "sim_total_tokens": 1000}},
        {"task_id": "2", "diff": None, "sim_error": "boom",
         "cost": {"task_s": 5.0, "sim_total_tokens": 400}},
    ]
    summary = fidelity._summarize(rows)
    assert summary["cost"]["sim_total_tokens"]["total"] == 1400
    assert summary["tasks_incomplete"] == 1


def test_recompute_carries_a_prior_runs_cost_forward(tmp_path: Path):
    task_dir = tmp_path / "tasks" / "7"
    task_dir.mkdir(parents=True)
    (task_dir / "row.json").write_text(json.dumps({"task_id": "7", "cost": _COST}))
    assert fidelity._prior_cost(task_dir)["sim_total_tokens"] == 86430


def test_prior_cost_of_a_run_captured_before_accounting_is_empty(tmp_path: Path):
    task_dir = tmp_path / "tasks" / "7"
    task_dir.mkdir(parents=True)
    (task_dir / "row.json").write_text(json.dumps({"task_id": "7"}))
    assert fidelity._prior_cost(task_dir) == {}
    assert fidelity._prior_cost(tmp_path / "tasks" / "absent") == {}


# ----------------------------------------------------------------- the report
def test_cost_table_is_omitted_when_nothing_was_measured():
    rows = [{"task_id": "1", "cost": {}}, {"task_id": "2"}]
    assert fidelity._cost_table_html(rows, {"cost": {}}) == ""


def test_cost_table_renders_a_dash_for_an_unmeasured_field():
    rows = [{"task_id": "1", "cost": {"task_s": 10.0}}]        # tokens never measured
    html = fidelity._cost_table_html(rows, {"cost": {}})
    assert "Per-task cost" in html
    assert "&mdash;" in html          # a dash, never a 0 that would pool into a mean
    assert "TOTAL" in html
