"""Tests for cost_meter — with a bias toward the paths that would otherwise produce a
plausible-looking WRONG number: a counter that went backwards, a model with no price, a
trajectory where only some messages carry a cost.
"""

from __future__ import annotations

import json

import pytest

from simulation_evaluation.tau2_kit.eval import cost_meter as cm


# --------------------------------------------------------------------- time
def test_stopwatch_measures_and_survives_an_exception():
    sw = cm.Stopwatch()
    assert sw.seconds is None          # unfinished must never read as fast
    with sw:
        pass
    assert sw.seconds is not None and sw.seconds >= 0

    # A task that failed after real work still cost that time; the caller needs it.
    sw2 = cm.Stopwatch()
    with pytest.raises(ValueError):
        with sw2:
            raise ValueError("boom")
    assert sw2.seconds is not None


def test_timed_writes_into_the_row_even_on_failure():
    row: dict = {}
    with pytest.raises(RuntimeError):
        with cm.timed(row, "sim_replay_s"):
            raise RuntimeError("replay died")
    assert "sim_replay_s" in row and row["sim_replay_s"] is not None


# -------------------------------------------------------------- usage delta
def test_usage_delta_subtracts_field_wise():
    before = {"calls": 10, "input_tokens": 1000, "output_tokens": 100,
              "total_tokens": 1100, "cached_input_tokens": 500, "llm_seconds": 5.0,
              "model": "m"}
    after = {"calls": 17, "input_tokens": 9000, "output_tokens": 400,
             "total_tokens": 9400, "cached_input_tokens": 6000, "llm_seconds": 44.5,
             "model": "m"}
    d = cm.usage_delta(before, after)
    assert d["calls"] == 7
    assert d["input_tokens"] == 8000
    assert d["output_tokens"] == 300
    assert d["total_tokens"] == 8300
    assert d["cached_input_tokens"] == 5500
    assert d["llm_seconds"] == 39.5
    assert d["model"] == "m"


def test_usage_delta_treats_missing_before_as_zero():
    # The reset-then-read path: no "before" reading, counter starts at zero.
    d = cm.usage_delta(None, {"calls": 3, "input_tokens": 30, "output_tokens": 3,
                              "total_tokens": 33, "cached_input_tokens": 0,
                              "llm_seconds": 1.5, "model": "m"})
    assert d["calls"] == 3 and d["input_tokens"] == 30


def test_usage_delta_is_none_without_an_after_reading():
    assert cm.usage_delta({"calls": 1}, None) is None


def test_negative_delta_becomes_none_not_a_small_number():
    # Harness restarted mid-task: its counter reset, so after < before. Reporting the raw
    # difference would attribute a negative (or, per-field, a nonsensical) bill to this task.
    d = cm.usage_delta({"calls": 100, "input_tokens": 500_000}, {"calls": 2, "input_tokens": 900})
    assert d["calls"] is None
    assert d["input_tokens"] is None


def test_non_numeric_counter_fields_become_none():
    d = cm.usage_delta({}, {"calls": "seven", "input_tokens": None})
    assert d["calls"] is None and d["input_tokens"] is None


# ----------------------------------------------------------------- pricing
def test_price_returns_none_for_an_unknown_model(monkeypatch, tmp_path):
    monkeypatch.setenv(cm._PRICES_ENV, str(tmp_path / "absent.json"))
    cm._overrides_cache = None
    assert cm.price("a-private-gateway-name-nobody-knows", 1000, 100) is None


def test_price_returns_none_when_inputs_are_missing():
    assert cm.price(None, 10, 1) is None
    assert cm.price("gpt-4o", None, 1) is None


def test_explicit_override_prices_a_gateway_model(monkeypatch, tmp_path):
    prices = tmp_path / "model_prices.json"
    prices.write_text(json.dumps(
        {"prices_usd_per_1m": {"our-model": {"input": 1.0, "output": 10.0}}}))
    monkeypatch.setenv(cm._PRICES_ENV, str(prices))
    cm._overrides_cache = None
    # 1M input at $1 + 100k output at $10 → 1.0 + 1.0
    assert cm.price("our-model", 1_000_000, 100_000) == pytest.approx(2.0)


def test_alias_maps_a_gateway_name_onto_a_known_model(monkeypatch, tmp_path):
    prices = tmp_path / "model_prices.json"
    prices.write_text(json.dumps({"aliases": {"gw-x": "unknown-to-litellm-too"},
                                  "prices_usd_per_1m": {"unknown-to-litellm-too":
                                                        {"input": 2.0, "output": 4.0}}}))
    monkeypatch.setenv(cm._PRICES_ENV, str(prices))
    cm._overrides_cache = None
    assert cm.price("gw-x", 1_000_000, 1_000_000) == pytest.approx(6.0)


def test_malformed_override_does_not_raise(monkeypatch, tmp_path):
    prices = tmp_path / "model_prices.json"
    prices.write_text(json.dumps({"prices_usd_per_1m": {"m": {"input": "free"}}}))
    monkeypatch.setenv(cm._PRICES_ENV, str(prices))
    cm._overrides_cache = None
    assert cm.price("m", 10, 10) is None      # falls through, never crashes a run


# ----------------------------------------------------------- priced_usage
def test_priced_usage_flattens_and_derives(monkeypatch, tmp_path):
    prices = tmp_path / "p.json"
    prices.write_text(json.dumps({"prices_usd_per_1m": {"m": {"input": 1.0, "output": 1.0}}}))
    monkeypatch.setenv(cm._PRICES_ENV, str(prices))
    cm._overrides_cache = None
    out = cm.priced_usage({"calls": 4, "input_tokens": 1_000_000, "output_tokens": 0,
                           "total_tokens": 1_000_000, "cached_input_tokens": 10,
                           "llm_seconds": 9.5, "model": "m"})
    assert out["sim_total_tokens"] == 1_000_000
    assert out["sim_cost_usd"] == pytest.approx(1.0)
    assert out["sim_tokens_per_call"] == 250_000.0


def test_priced_usage_of_nothing_is_all_none():
    out = cm.priced_usage(None)
    assert out["sim_total_tokens"] is None
    assert out["sim_cost_usd"] is None
    assert out["sim_tokens_per_call"] is None


def test_priced_usage_derives_total_when_the_harness_omits_it():
    out = cm.priced_usage({"input_tokens": 90, "output_tokens": 10, "calls": 2})
    assert out["sim_total_tokens"] == 100
    assert out["sim_tokens_per_call"] == 50.0


# ------------------------------------------------------- trajectory usage
class _Msg:
    """Duck-type of a tau2 message (attribute access, no model_dump)."""

    def __init__(self, role, usage=None, cost=None):
        self.role, self.usage, self.cost = role, usage, cost


def test_trajectory_usage_splits_agent_and_user_and_skips_tools():
    msgs = [
        _Msg("assistant", {"prompt_tokens": 1000, "completion_tokens": 50}, 0.01),
        _Msg("tool", {"prompt_tokens": 99999, "completion_tokens": 99999}, 9.99),  # ignored
        _Msg("user", {"prompt_tokens": 200, "completion_tokens": 20}, 0.002),
        _Msg("assistant", {"prompt_tokens": 1500, "completion_tokens": 70}, 0.015),
    ]
    u = cm.trajectory_usage(msgs)
    assert u["agent_input_tokens"] == 2500
    assert u["agent_output_tokens"] == 120
    assert u["agent_total_tokens"] == 2620
    assert u["agent_cost_usd"] == pytest.approx(0.025)
    assert u["user_total_tokens"] == 220
    assert u["user_cost_usd"] == pytest.approx(0.002)
    assert u["n_llm_messages"] == 3


def test_trajectory_usage_sums_what_it_knows_and_counts_the_gaps():
    # tau2's get_cost returns None for the whole run if ANY message lacks a cost. We keep the
    # partial total and make the gap visible instead.
    msgs = [
        _Msg("assistant", {"prompt_tokens": 100, "completion_tokens": 10}, 0.5),
        _Msg("assistant", None, None),
    ]
    u = cm.trajectory_usage(msgs)
    assert u["agent_cost_usd"] == pytest.approx(0.5)
    assert u["n_missing_cost"] == 1
    assert u["n_missing_usage"] == 1


def test_trajectory_usage_totals_are_none_when_nothing_is_priced():
    u = cm.trajectory_usage([_Msg("assistant", None, None)])
    assert u["agent_cost_usd"] is None       # not 0.0 — free and unknown must differ


def test_trajectory_usage_accepts_harness_spelling_and_dicts():
    u = cm.trajectory_usage([{"role": "assistant",
                              "usage": {"input_tokens": 7, "output_tokens": 3},
                              "cost": 0.001}])
    assert u["agent_total_tokens"] == 10


def test_trajectory_usage_of_nothing_is_zeroed_not_crashing():
    for empty in (None, [], ()):
        u = cm.trajectory_usage(empty)
        assert u["agent_total_tokens"] == 0 and u["agent_cost_usd"] is None


# ------------------------------------------------------------- transport
def test_harness_usage_returns_none_when_nothing_is_listening():
    # Port 1 has no harness; an old harness answering 404 lands in the same branch.
    assert cm.harness_usage("http://127.0.0.1:1/mcp/sse", timeout=1) is None


def test_reset_harness_usage_is_false_when_nothing_is_listening():
    assert cm.reset_harness_usage("http://127.0.0.1:1/mcp/sse", timeout=1) is False


# --------------------------------------------------------------- rollup
def test_summarize_cost_totals_means_medians_and_missingness():
    rows = [
        {"task_s": 10.0, "sim_total_tokens": 1000, "sim_cost_usd": 0.01, "sim_model": "m"},
        {"task_s": 20.0, "sim_total_tokens": 3000, "sim_cost_usd": 0.03, "sim_model": "m"},
        {"task_s": 30.0, "sim_total_tokens": None, "sim_cost_usd": None},   # unmeasured
    ]
    s = cm.summarize_cost(rows)
    assert s["n_tasks"] == 3
    assert s["sim_total_tokens"]["total"] == 4000
    assert s["sim_total_tokens"]["n"] == 2            # summed over what exists
    assert s["n_missing_sim_tokens"] == 1
    assert s["n_missing_sim_cost"] == 1
    assert s["task_s"]["median"] == 20.0
    assert s["sim_models"] == ["m"]


def test_summarize_cost_median_of_an_even_count():
    s = cm.summarize_cost([{"task_s": 1.0}, {"task_s": 3.0}])
    assert s["task_s"]["median"] == 2.0


def test_summarize_cost_of_nothing_is_empty_not_zero():
    s = cm.summarize_cost([])
    assert s["n_tasks"] == 0
    assert s["sim_cost_usd"]["total"] is None


# --------------------------------------------------------------- display
def test_format_cost_is_compact_and_safe_on_nothing():
    assert cm.format_cost(None) == ""
    txt = cm.format_cost({"task_s": 12.44, "sim_calls": 7, "sim_total_tokens": 86430,
                          "sim_cost_usd": 0.0421})
    assert "12.4s" in txt and "7 calls" in txt and "86.4k tok" in txt and "$0.0421" in txt


def test_format_cost_sums_every_cost_component():
    txt = cm.format_cost({"sim_cost_usd": 0.01, "agent_cost_usd": 0.02, "user_cost_usd": 0.01})
    assert "$0.0400" in txt


# ------------------------------------------------- one rule for "what a side cost"
def test_rollup_usd_sums_every_cost_component():
    # The bug this guards: a display that sums a hand-picked subset (simulator + agent) while the
    # ratio beside it sums everything. On a real retail task that understated the sim side by the
    # user simulator's $0.0090 and the real side by $0.0058 — small, and silently inconsistent.
    rollup = {
        "sim_cost_usd": {"total": 0.551485},
        "agent_cost_usd": {"total": 0.088889},
        "user_cost_usd": {"total": 0.009031},
        "sim_total_tokens": {"total": 208589},      # not a cost: must be ignored
    }
    assert cm.rollup_usd(rollup) == pytest.approx(0.649405)


def test_rollup_usd_ignores_unpriced_components():
    rollup = {"sim_cost_usd": {"total": None}, "agent_cost_usd": {"total": 0.07}}
    assert cm.rollup_usd(rollup) == pytest.approx(0.07)


def test_rollup_usd_is_none_when_nothing_is_priced():
    assert cm.rollup_usd({"sim_cost_usd": {"total": None}}) is None
    assert cm.rollup_usd(None) is None
    assert cm.rollup_usd({}) is None


def test_rollup_usd_reads_other_stats():
    assert cm.rollup_usd({"agent_cost_usd": {"mean": 0.5}}, stat="mean") == pytest.approx(0.5)


def test_rollup_usd_agrees_with_the_per_task_sum():
    """The per-task `sim_usd` in compare.py sums the task's own *_cost_usd fields; the rollup sums
    the same components over tasks. For one task the two must land on the same number."""
    task_cost = {"sim_cost_usd": 0.551485, "agent_cost_usd": 0.088889, "user_cost_usd": 0.009031}
    per_task = round(sum(v for k, v in task_cost.items() if k.endswith("_cost_usd")), 6)
    rolled = cm.rollup_usd(cm.summarize_cost([task_cost]))
    assert rolled == pytest.approx(per_task)
