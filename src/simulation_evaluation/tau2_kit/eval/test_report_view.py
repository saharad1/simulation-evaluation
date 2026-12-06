"""
Unit tests for the report VIEW helpers in fidelity.py — the rendering side of the diff.

Only the pure helpers (``_bag_key``, ``_delta``, ``_tree_lines``); no run dir, no tau2, no MCP.

These exist because the view has its own copy of the scorer's list-alignment logic, and the two
drifting apart is silent: the page simply describes a divergence the grade does not agree with. The
float quantizer broke exactly that way — the scorer bucketed ``0.04999999999999716`` and ``0.05`` as
one element while the view keyed on raw JSON and drew them as one removed + one added.

Run:  python -m simulation_evaluation.tau2_kit.eval.test_report_view
"""

from __future__ import annotations

import re

from .fidelity import _bag_key, _changes, _delta, _raw_pair, _tree_lines
from .state_diff import _canon, _canonical, _equal

NOISY = 53.48 - 53.43          # 0.04999999999999716 — what tau2 retail actually writes


def _text(html: str) -> str:
    """Rendered lines with tags stripped, for asserting on what a reader actually sees."""
    return re.sub(r"<[^>]+>", "", html)


def test_bag_key_matches_the_scorers_bucketing():
    # THE invariant: the view must bucket a keyless element exactly as state_diff._bag does, or the
    # two disagree about which element corresponds to which.
    for e in ({"amount": NOISY}, {"amount": 0.05}, {"a": [2, 1]}, {"a": [1, 2]}, 1, "x"):
        assert _bag_key(e) == _canon(_canonical(e)), e
    # ...which means a float-noise pair is ONE bucket, and a reorder is too.
    assert _bag_key({"amount": NOISY}) == _bag_key({"amount": 0.05})
    assert _bag_key({"a": [2, 1]}) == _bag_key({"a": [1, 2]})
    # ...while a genuine difference is not.
    assert _bag_key({"amount": 0.05}) != _bag_key({"amount": 0.06})


def test_noise_pair_renders_in_place_not_as_remove_plus_add():
    # The regression: keyed on raw JSON, these two elements landed in different buckets and rendered
    # as "− {amount: 0.0499…}" and "+ {amount: 0.05}" — a divergence the scorer says is not there.
    out = _tree_lines([{"amount": NOISY}], [{"amount": 0.05}])
    assert "−" not in out and "+" not in out          # no spurious removal / addition
    body = _text(out)
    assert "0.04999999999999716" in body and "0.05" in body   # both sides, verbatim


def test_noise_pair_beside_a_real_divergence_keeps_them_separate():
    # The forgiven pair aligns in place; the genuinely differing element still reads as removed+added.
    out = _tree_lines([{"amount": NOISY}, {"x": 1}], [{"amount": 0.05}, {"x": 2}])
    assert out.count("−") == 1 and out.count("+") == 1
    body = _text(out)
    assert "0.04999999999999716" in body and "0.05" in body


def test_matched_elements_are_drawn_against_their_counterpart():
    # A matched element renders against the OTHER side's copy, not against itself — otherwise a
    # forgiven pair prints the real value twice and the sim's value never appears.
    out = _tree_lines([{"amount": NOISY}], [{"amount": 0.05}])
    assert "0.05" in _text(out), "sim value must reach the page"


def test_identical_lists_still_render_muted():
    # Regression guard on the change above: equal elements must look exactly as before.
    out = _tree_lines([{"a": 1}, {"b": 2}], [{"a": 1}, {"b": 2}])
    assert "−" not in out and "+" not in out
    assert "→" not in out                            # nothing presented as a change


def test_surplus_copy_is_still_detected():
    # Multiset semantics survive: real returned the element twice, the sim once → exactly one missing.
    assert _tree_lines([{"a": 1}, {"a": 1}], [{"a": 1}]).count("−") == 1


def test_delta_forgives_noise_on_every_branch():
    # _delta feeds the drill-down and has FOUR descent paths. Fixing only the keyless-list one left
    # scalars and dict / keyed-list leaves still reporting a divergence the grade says is not there,
    # so every branch is pinned here.
    assert _delta(NOISY, 0.05) == []                                        # scalar
    assert _delta({"amount": NOISY}, {"amount": 0.05}) == []                # dict leaf
    assert _delta([{"id": "x", "amount": NOISY}],
                  [{"id": "x", "amount": 0.05}]) == []                      # keyed list
    assert _delta([{"amount": NOISY}], [{"amount": 0.05}]) == []            # keyless list (multiset)


def test_delta_still_reports_real_divergences():
    # The forgiveness must not swallow genuine differences on any of those same branches.
    assert _delta(0.05, 0.06) != []
    assert _delta({"amount": 0.05}, {"amount": 0.06}) != []
    assert _delta([{"id": "x", "amount": 0.05}], [{"id": "x", "amount": 0.06}]) != []
    assert _delta([{"amount": 0.05}], [{"amount": 0.06}]) != []
    assert _delta({"a": 1e-7}, {"a": 0.0}) != []          # sub-grid: not collapsed to zero


def test_changes_forgives_noise_while_keeping_raw_values():
    # _changes is what the report actually calls; it canonicalizes with quantize=False (so displayed
    # values stay raw) and relies on _delta's equality to forgive. Both halves asserted together.
    assert _changes({"cat": "wrong", "real": {"amount": NOISY}, "sim": {"amount": 0.05}}) == []
    got = _changes({"cat": "wrong", "real": {"amount": 0.05}, "sim": {"amount": 0.06}})
    assert got == [("amount", 0.05, 0.06)]
    # a one-sided field is untouched by any of this
    assert _changes({"cat": "missing", "real": {"a": 1}})[0][1] == {"a": 1}


def test_view_and_scorer_never_disagree_about_what_differs():
    """THE contract, stated once over many shapes: ``_delta`` reports an entry iff the SCORER calls
    the pair unequal.

    Every float-noise bug so far was one branch of the view drifting from the scorer — the keyless-list
    bag key, then the scalar / dict / keyed-list descent. Per-branch tests catch each only after
    someone thinks to write it; this catches any of them, including branches added later.
    """
    shapes = [
        (NOISY, 0.05), (0.05, 0.05), (0.05, 0.06), (1e-7, 0.0), (1200.0, 1200.0),
        ({"amount": NOISY}, {"amount": 0.05}),
        ({"amount": NOISY, "x": 1}, {"amount": 0.05, "x": 1}),
        ({"amount": NOISY, "x": 1}, {"amount": 0.05, "x": 2}),
        ([{"id": "x", "amount": NOISY}], [{"id": "x", "amount": 0.05}]),
        ([{"amount": NOISY}], [{"amount": 0.05}]),
        ([{"amount": NOISY}, {"x": 1}], [{"amount": 0.05}, {"x": 2}]),
        ([{"a": 1}, {"a": 1}], [{"a": 1}]),
        ({"n": {"deep": {"amount": NOISY}}}, {"n": {"deep": {"amount": 0.05}}}),
        ([2, 1], [1, 2]),
        ({"a": [{"amount": NOISY}]}, {"a": [{"amount": 0.05}]}),
    ]
    for r, s in shapes:
        scorer_equal = _equal(r, s)
        view_silent = _delta(r, s) == []
        assert scorer_equal == view_silent, (
            f"_delta disagrees with scorer on {r!r} vs {s!r}: scorer_equal={scorer_equal}, "
            f"view_silent={view_silent}")
        # Same contract on the RENDERED page, which reaches the bag key by a different route than
        # _delta: when the scorer calls a pair equal, the page must not draw a removal or an addition.
        # (Checked separately because _delta alone leaves the _tree_lines path unguarded — reverting
        # _bag_key to a raw json.dumps passed the assertion above while the render still showed a
        # spurious −/+ pair.)
        if scorer_equal:
            out = _tree_lines(r, s)
            assert "−" not in out and "+" not in out, (
                f"page shows a divergence the scorer forgave, on {r!r} vs {s!r}: {_text(out)}")


def test_numeric_type_pair_is_marked_forgiven_not_wrong():
    """``1200.0`` (real) vs ``"1200"`` (sim) in the RAW block: shown on both sides, but amber.

    The scorer calls that call ``faithful``/``numeric_type`` (see ``response_diff._canon_nums``), so
    painting it red/green made the raw block contradict the verdict on the very same row. Amber keeps
    the type gap visible — it is the only place it is observable — without claiming the sim is wrong.
    """
    rh, sh, _, _ = _raw_pair(1200.0, {"returns": "1200"})
    assert 'class="eqv">1200.0' in rh, rh
    assert 'class="eqv">&quot;1200&quot;' in sh, sh
    assert 'class="r"' not in rh and 'class="s"' not in sh, (rh, sh)


def test_float_noise_pair_is_marked_forgiven_not_wrong():
    """The OTHER forgiven number case, on the same amber branch: rounding, not type.

    ``0.04999999999999716`` (real) vs ``0.05`` (sim) — tau2's own retail tools round inconsistently,
    so the scorer quantizes and calls it ``faithful``/``float_noise``. It must read amber for the same
    reason the type gap does; red/green would contradict the verdict. Guarded separately because the
    branch could regress to type-only coercion and still pass the ``1200.0`` test.
    """
    rh, sh, _, _ = _raw_pair({"amount": NOISY}, {"returns": {"amount": 0.05}})
    assert 'class="eqv">&quot;amount&quot;: 0.04999999999999716' in rh, rh
    assert 'class="eqv">&quot;amount&quot;: 0.05' in sh, sh
    assert 'class="r"' not in rh and 'class="s"' not in sh, (rh, sh)


def test_genuine_divergence_is_still_red_and_green():
    """The amber branch must not swallow a real one: a different NUMBER is not a type gap."""
    rh, sh, _, _ = _raw_pair({"price": 346}, {"returns": {"price": 491}})
    assert 'class="r"' in rh and 'class="s"' in sh, (rh, sh)
    assert "eqv" not in rh + sh, (rh, sh)


def test_forgiven_and_real_divergence_coexist_in_one_payload():
    """Per-leaf, not per-payload: a forgiven type gap beside a genuine divergence keeps both colours."""
    rh, _, _, _ = _raw_pair({"total": 1200.0, "price": 346},
                            {"returns": {"total": "1200", "price": 491}})
    assert 'class="eqv">&quot;total&quot;: 1200.0' in rh, rh
    assert 'class="r">&quot;price&quot;: 346' in rh, rh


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


if __name__ == "__main__":
    import sys

    sys.exit(_run())
