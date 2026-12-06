"""
Unit tests for agreement_capture — pure + seed files on disk; no LLM, no harness, no tau2.

Run:  python -m simulation_evaluation.tau2_kit.eval.test_agreement_capture

The load-bearing one is ``test_s0_real_transformed_equals_sim_overlay``: it asserts the two
sides start from the SAME world in sim space. If that fails, every state comparison
downstream measures the transform rather than the simulator — worth catching on seed files
rather than after a paid run.
"""

from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path

from . import agreement_capture as cap
from .agreement_capture import (
    describe_state,
    extract_calls,
    load_conversations,
    save_calls,
    save_conversation,
    save_state,
    save_task_s0,
)

REPO = Path(__file__).resolve().parents[4]


def _tmp() -> Path:
    return Path(tempfile.mkdtemp(prefix="agree-capture-test."))


# ── the state contract: a bad state is a failure, not an empty world ─────────


def test_describe_state_accepts_a_seeded_world():
    ok, desc = describe_state({"users": [1, 2, 3], "orders": [1]})
    assert ok, desc
    assert "2 stores" in desc and "4 rows" in desc, desc


def test_describe_state_rejects_empty():
    for bad in ({}, None, [], "nope"):
        ok, _ = describe_state(bad)
        assert not ok, f"{bad!r} must not be accepted as a world"


def test_describe_state_rejects_stores_with_no_rows():
    # The 2026-08-23 shape: stores present, nothing in them. Reads as a clean zero
    # downstream, which is exactly why it must be rejected here.
    ok, desc = describe_state({"users": [], "orders": []})
    assert not ok and "zero rows" in desc, desc


def test_rejected_state_is_not_written_as_state_json():
    d = _tmp()
    verdict = save_state(d, "0", 0, {"users": []})
    assert verdict.startswith("INVALID"), verdict
    t = d / "tasks" / "0-trial0"
    assert not (t / "state.json").exists(), "a rejected state must never look like data"
    assert (t / "state.INVALID.json").exists(), "...but is kept for debugging"


def test_capture_failure_never_raises():
    # Transform against a skill with no overlay: must return a verdict, not explode — a
    # snapshot problem cannot abort a run that already cost tokens.
    verdict = save_state(_tmp(), "0", 0, {"users": [1]}, skill="no-such-skill", transform=True)
    assert verdict.startswith(("INVALID", "FAILED")), verdict


def test_task_s0_is_saved_beside_the_tasks_state():
    """Telecom: each task's own S0, in the task dir; a re-run task overwrites it (seed re-applied)."""
    d = _tmp()
    assert "1 stores" in save_task_s0(d, "a/b", 0, {"bills": [1]})
    t = next((d / "tasks").iterdir())
    assert json.loads((t / "S0.json").read_text()) == {"bills": [1]}
    save_task_s0(d, "a/b", 0, {"bills": [2]})
    assert json.loads((t / "S0.json").read_text()) == {"bills": [2]}
    assert not (d / "S0.json").exists()  # never the run-level file
    assert save_task_s0(d, "x", 0, {"bills": []}).startswith("INVALID")
    assert not (d / "tasks" / "x-trial0" / "S0.json").exists()
    assert (d / "tasks" / "x-trial0" / "S0.INVALID.json").exists()


def test_task_s0_transform_keeps_the_real_shape():
    d = _tmp()
    verdict = save_task_s0(d, "t", 0, {"users": [1]}, skill="no-such-skill", transform=True)
    assert verdict.startswith(("INVALID", "FAILED")), verdict  # never raises
    assert (d / "tasks" / "t-trial0" / "S0.real-shape.json").exists()


# ── traces: one shape on both sides ─────────────────────────────────────────


def test_extract_calls_reads_the_shape_both_runners_write():
    # Verbatim from artifacts/.../runs/sim/260901-094210-… and runs/real/260615-154016-…
    msgs = [
        {"role": "assistant", "content": "hi"},
        {"role": "assistant", "tool_calls": [
            {"tool": "find_user_id_by_name_zip",
             "arguments": {"first_name": "Yusuf", "last_name": "Rossi", "zip": "19122"}}]},
        {"role": "tool", "content": "yusuf_rossi_9620"},
        {"role": "assistant", "tool_calls": [
            {"tool": "get_order_details", "arguments": {"order_id": "#W2378156"}}]},
    ]
    assert extract_calls(msgs) == [
        {"tool": "find_user_id_by_name_zip",
         "arguments": {"first_name": "Yusuf", "last_name": "Rossi", "zip": "19122"}},
        {"tool": "get_order_details", "arguments": {"order_id": "#W2378156"}},
    ]


def test_extract_calls_preserves_order_and_multi_call_turns():
    # The retail smoke emitted two get_product_details calls in ONE assistant turn; order is
    # the join key for divergence-onset analysis, so it must survive.
    msgs = [
        {"role": "assistant", "tool_calls": [
            {"tool": "a", "arguments": {"i": 1}},
            {"tool": "b", "arguments": {"i": 2}}]},
        {"role": "assistant", "tool_calls": [{"tool": "c", "arguments": {}}]},
    ]
    assert [c["tool"] for c in extract_calls(msgs)] == ["a", "b", "c"]


def test_extract_calls_tolerates_args_alias_and_skips_nameless():
    msgs = [{"tool_calls": [
        {"tool": "a", "args": {"x": 1}},   # `args` instead of `arguments`
        {"arguments": {"x": 2}},            # no tool name → skipped, not emitted as a null tool
    ]}]
    assert extract_calls(msgs) == [{"tool": "a", "arguments": {"x": 1}}]


def test_extract_calls_on_a_transcript_with_no_calls():
    assert extract_calls([{"role": "assistant", "content": "hello"}]) == []
    assert extract_calls(None) == []


def test_save_calls_writes_a_readable_projection():
    d = _tmp()
    n = save_calls(d, "0", 0, [{"tool_calls": [{"tool": "a", "arguments": {}}]}])
    assert n == 1
    written = json.loads((d / "tasks" / "0-trial0" / "calls.json").read_text())
    assert written == [{"tool": "a", "arguments": {}}]


def test_task_dir_keeps_punctuated_task_ids_in_one_segment():
    # telecom ids look like `[mobile_data_issue]data_usage_exceeded[PERSONA:Easy]`.
    d = _tmp()
    save_calls(d, "a/b c", 0, [])
    assert (d / "tasks" / "a_b_c-trial0" / "calls.json").exists()


# ── per-task conversation: survives a killed run ────────────────────────────


def _conv(task_id: str, trial: int, termination: str = "TerminationReason.USER_STOP") -> dict:
    return {"task_id": task_id, "trial": trial, "reward": 1.0, "termination": termination,
            "user_goal": "g", "messages": [{"role": "user", "content": "hi"}]}


def test_save_conversation_writes_beside_calls():
    d = _tmp()
    assert save_conversation(d, "3", 0, _conv("3", 0)) == "saved"
    written = json.loads((d / "tasks" / "3-trial0" / "conversation.json").read_text())
    assert written["termination"] == "TerminationReason.USER_STOP"
    assert written["messages"] == [{"role": "user", "content": "hi"}]


def test_save_conversation_never_raises():
    # An unserializable object must cost the conversation, not the paid run.
    class Boom:
        def __str__(self):
            raise RuntimeError("no")
    verdict = save_conversation(_tmp(), "0", 0, {"x": Boom()})
    assert verdict.startswith("FAILED"), verdict


def test_load_conversations_rebuilds_a_killed_runs_trajectory():
    # The point of saving per task: a run killed before its end-of-run write still has every
    # finished task's conversation, in task order, in the shape trajectory.json carries.
    d = _tmp()
    for tid in ("10", "2", "0"):
        save_conversation(d, tid, 0, _conv(tid, 0))
    save_calls(d, "11", 0, [])                       # task killed mid-flight: no conversation
    got = load_conversations(d)
    assert [c["task_id"] for c in got] == ["0", "2", "10"], got
    assert all(c["termination"] == "TerminationReason.USER_STOP" for c in got)


def test_load_conversations_on_a_run_without_any():
    assert load_conversations(_tmp()) == []


# ── the design check: both sides start from the same world ──────────────────


def test_s0_real_transformed_equals_sim_overlay(skill: str = "tau2-retail"):
    """real db --transform--> == the overlay the harness is seeded with.

    This is what licenses "diff in sim space": the sim is seeded with
    eval-skills/<skill>/db.json, a real run starts from vendor tau2's own db.json. If
    transforming the latter does not reproduce the former, the two sides begin in different
    worlds and every downstream state diff measures the transform instead of the simulator.
    """
    from .state_transform import transform_real_state

    overlay = REPO / "eval-skills" / skill / "db.json"
    meta_path = REPO / "eval-skills" / skill / "meta.json"
    if not overlay.exists() or not meta_path.exists():
        print(f"  skip {skill}: no eval overlay")
        return
    meta = json.loads(meta_path.read_text())
    domain = meta.get("real_tau2_domain") or meta.get("domain")
    real_db = REPO / "vendor" / "tau2-bench" / "data" / "tau2" / "domains" / domain / "db.json"
    if not real_db.exists():
        print(f"  skip {skill}: no vendor db for domain {domain}")
        return

    got = transform_real_state(skill, json.loads(real_db.read_text()))
    want = json.loads(overlay.read_text())

    assert set(got) == set(want), (
        f"store names differ: transformed real {sorted(got)} vs sim overlay {sorted(want)}")
    for store in sorted(want):
        assert len(got[store]) == len(want[store]), (
            f"{store}: {len(got[store])} rows transformed vs {len(want[store])} in the overlay")
    assert got == want, "transformed real seed != sim seed — the two sides start in different worlds"


def _run() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"  ok   {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"  FAIL {t.__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


# ── provenance ───────────────────────────────────────────────────────────────


def test_eval_provenance_names_this_checkout():
    prov = cap.eval_provenance()
    assert re.fullmatch(r"[0-9a-f]{40}", prov["eval_commit"]), prov
    assert isinstance(prov["eval_dirty"], bool)
    assert "agent_llm_timeout_s" in prov


def test_live_provenance_is_empty_when_the_harness_cannot_be_read():
    assert cap.live_provenance("http://127.0.0.1:9/mcp/sse") == {}


def test_resume_refuses_a_different_skill_generation_or_harness_commit():
    """A resumed cell must be ONE sample: tasks answered by two skill generations or two harness
    versions cannot be pooled into one row."""
    was = {"sim": {"skill_generation": "tau2-retail_261020-165700", "harness_commit": "a" * 40}}
    assert cap.provenance_conflict(was, was) is None
    newer_code = {"sim": {**was["sim"], "harness_commit": "b" * 40}}
    assert "harness_commit" in cap.provenance_conflict(was, newer_code)
    other_skill = {"sim": {**was["sim"], "skill_generation": "tau2-retail_261001-103225"}}
    assert "skill_generation" in cap.provenance_conflict(was, other_skill)
    # A cell recorded before provenance existed has nothing to compare: not a conflict.
    assert cap.provenance_conflict({}, was) is None


if __name__ == "__main__":
    import sys

    sys.exit(_run())

