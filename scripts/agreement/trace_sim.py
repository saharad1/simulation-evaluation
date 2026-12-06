#!/usr/bin/env python3
"""Tool-call trace similarity between a real and a simulated trajectory.

    scripts/agreement/trace_sim.py --self-check

Imported by ``behavior.py``. Compares two trajectories using only tool names and input
parameters (no tool outputs, no LLM judge), and reports two independent scores in [0, 1]:

  WSS  Write Sequence Similarity — order-sensitive. Normalized Levenshtein distance over the two
       ordered write sequences; insertion/deletion cost 1, substitution cost 1 - s(a, b):

           WSS = 1 - D(W_r, W_s) / max(|W_r|, |W_s|)

  RCS  Read Call Similarity — order-insensitive. Maximum-weight one-to-one matching of the read
       calls (Hungarian algorithm) under s:

           RCS = 2 * sum_{(i,j) in M*} s(r_i, r_j) / (|R_r| + |R_s|)

  s(a, b) = 0 if the tool names differ, else the fraction of parameters whose values match over
  the union of parameter keys (a key present on one side only is a mismatch). Two calls of the
  same tool with no parameters at all are identical: s = 1.

Empty sequences: None (reported as N/A) when both sides lack that operation type, 0 when only one
side is empty — the formulas give 0 there by themselves.

These are tool-call trace similarities, not guarantees of equivalent database behavior.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from typing import Any

Call = tuple[str, dict]


def _value(v: Any) -> str:
    """Canonical form of a parameter value, for equality only."""
    return json.dumps(v, sort_keys=True)


def _is_scalar_list(v: Any) -> bool:
    return isinstance(v, list) and all(not isinstance(x, (dict, list)) for x in v)


def _multiset_jaccard(a: list, b: list) -> float:
    """|A ∩ B| / |A ∪ B| as multisets of canonical values; two empty lists agree."""
    ca, cb = Counter(_value(x) for x in a), Counter(_value(x) for x in b)
    union = sum((ca | cb).values())
    return 1.0 if union == 0 else sum((ca & cb).values()) / union


def value_similarity(a: Any, b: Any) -> float:
    """How alike two parameter values are, 0..1.

    Single values (strings, numbers, identifiers) are exact: a different order_id is a different
    record. Lists are compared as multisets, order ignored, with partial credit for the items
    they share. Objects score the mean of their sub-fields over the union of keys (a key on one
    side only is 0), recursively.
    """
    if isinstance(a, dict) and isinstance(b, dict):
        keys = set(a) | set(b)
        if not keys:
            return 1.0
        return sum(value_similarity(a[k], b[k]) if k in a and k in b else 0.0
                   for k in keys) / len(keys)
    if isinstance(a, list) and isinstance(b, list):
        return _multiset_jaccard(a, b)
    return 1.0 if _value(a) == _value(b) else 0.0


def _parallel_groups(args: dict) -> dict[int, tuple[str, ...]]:
    """Keys whose values are scalar lists of the same length (≥ 2 keys), grouped by length.
    Such lists are read as rows: item_ids[i] goes with new_item_ids[i]."""
    by_len: dict[int, list[str]] = {}
    for k in sorted(args):
        if _is_scalar_list(args[k]) and args[k]:
            by_len.setdefault(len(args[k]), []).append(k)
    return {n: tuple(ks) for n, ks in by_len.items() if len(ks) >= 2}


def call_similarity(a: Call, b: Call) -> float:
    """s(a, b): 0 across tools, else the mean value similarity over the union of parameter keys.

    A key present on one side only counts 0. Parallel lists (same-length scalar lists, e.g.
    item_ids / new_item_ids) present on both sides are compared together, as rows, so reordering
    the pairs is free but re-pairing them is not; each key in the group gets the row similarity.
    """
    (tool_a, args_a), (tool_b, args_b) = a, b
    if tool_a != tool_b:
        return 0.0
    args_a, args_b = args_a or {}, args_b or {}
    keys = set(args_a) | set(args_b)
    if not keys:
        return 1.0
    scores: dict[str, float] = {}
    def rows(args: dict, ks: tuple[str, ...]) -> list[list] | None:
        """The group's values as rows, or None if they cannot be read as rows on this side."""
        vals = [args.get(k) for k in ks]
        if not all(_is_scalar_list(v) for v in vals) or len({len(v) for v in vals}) != 1:
            return None
        return [list(r) for r in zip(*vals)]

    groups = set(_parallel_groups(args_a).values()) | set(_parallel_groups(args_b).values())
    for ks in groups:
        rows_a, rows_b = rows(args_a, ks), rows(args_b, ks)
        if rows_a is None or rows_b is None:
            continue  # not paired on both sides: each key is compared on its own below
        sim = _multiset_jaccard(rows_a, rows_b)
        for k in ks:
            scores[k] = sim
    for k in keys:
        if k not in scores:
            scores[k] = (value_similarity(args_a[k], args_b[k])
                         if k in args_a and k in args_b else 0.0)
    return sum(scores.values()) / len(keys)


def wss(real: list[Call], sim: list[Call]) -> float | None:
    """Write Sequence Similarity: 1 - normalized parameter-aware edit distance."""
    n, m = len(real), len(sim)
    if n == 0 and m == 0:
        return None
    d = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = float(i)
    for j in range(m + 1):
        d[0][j] = float(j)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(
                d[i - 1][j] + 1.0,  # deletion: a real write the sim did not make
                d[i][j - 1] + 1.0,  # insertion: a sim write real did not make
                d[i - 1][j - 1] + (1.0 - call_similarity(real[i - 1], sim[j - 1])),
            )
    return 1.0 - d[n][m] / max(n, m)


def write_alignment(real: list[Call], sim: list[Call]) -> tuple[set[int], set[int]]:
    """Indices of writes paired with an IDENTICAL write (s = 1) in a minimum-cost WSS alignment.

    Recomputes the edit-distance table and walks one optimal path back, preferring a pairing
    over a deletion or insertion when costs tie. Writes outside the returned sets have no
    identical partner in that alignment: missing, extra, reordered, or with other parameters.
    """
    n, m = len(real), len(sim)
    sub = [[1.0 - call_similarity(real[i], sim[j]) for j in range(m)] for i in range(n)]
    d = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = float(i)
    for j in range(m + 1):
        d[0][j] = float(j)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + sub[i - 1][j - 1])
    keep_r: set[int] = set()
    keep_s: set[int] = set()
    i, j = n, m
    while i > 0 and j > 0:
        if abs(d[i][j] - (d[i - 1][j - 1] + sub[i - 1][j - 1])) < 1e-12:
            if sub[i - 1][j - 1] == 0.0:
                keep_r.add(i - 1)
                keep_s.add(j - 1)
            i, j = i - 1, j - 1
        elif abs(d[i][j] - (d[i - 1][j] + 1)) < 1e-12:
            i -= 1
        else:
            j -= 1
    return keep_r, keep_s


def identical_reads(real: list[Call], sim: list[Call]) -> tuple[set[int], set[int]]:
    """Indices of reads with an identical read (s = 1) on the other side, each partner used once."""
    used: set[int] = set()
    keep_r: set[int] = set()
    for i, c in enumerate(real):
        j = next((j for j, d in enumerate(sim) if j not in used and call_similarity(c, d) == 1.0),
                 None)
        if j is not None:
            used.add(j)
            keep_r.add(i)
    return keep_r, used


def _max_weight_matching(w: list[list[float]]) -> float:
    """Total weight of a maximum-weight one-to-one matching on an n x m weight matrix.

    Hungarian algorithm (O(k^3), k = max(n, m)) on the padded square cost matrix
    ``cost = max_w - w``; padding cells weigh 0. Weights here are in [0, 1].
    """
    n = len(w)
    m = len(w[0]) if n else 0
    k = max(n, m)
    if k == 0:
        return 0.0
    big = 1.0
    cost = [[big - (w[i][j] if i < n and j < m else 0.0) for j in range(k)] for i in range(k)]
    inf = float("inf")
    u, v = [0.0] * (k + 1), [0.0] * (k + 1)
    p, way = [0] * (k + 1), [0] * (k + 1)  # p[j]: row matched to column j (1-based)
    for i in range(1, k + 1):
        p[0] = i
        j0 = 0
        minv = [inf] * (k + 1)
        used = [False] * (k + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], inf, 0
            for j in range(1, k + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(k + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    total = 0.0
    for j in range(1, k + 1):
        i = p[j]
        if i and i - 1 < n and j - 1 < m:
            total += w[i - 1][j - 1]
    return total


def rcs(real: list[Call], sim: list[Call]) -> float | None:
    """Read Call Similarity: optimal one-to-one matching of reads, order ignored."""
    if not real and not sim:
        return None
    if not real or not sim:
        return 0.0
    w = [[call_similarity(a, b) for b in sim] for a in real]
    return 2.0 * _max_weight_matching(w) / (len(real) + len(sim))


def _self_check() -> None:
    import itertools
    import random

    up = lambda **kw: ("update_user", kw)  # noqa: E731
    # s(a, b) — the spec's own example, then the edges.
    assert call_similarity(up(id=42, status="active"), up(id=42, status="inactive")) == 0.5
    assert call_similarity(up(id=42), ("get_user", {"id": 42})) == 0.0
    assert call_similarity(up(id=1), up(id=1, extra=2)) == 0.5  # one-sided key = mismatch
    assert call_similarity(("list", {}), ("list", {})) == 1.0
    assert call_similarity(up(ids=[1, 2]), up(ids=[1, 2])) == 1.0
    # Parameter matching, variant B (2026-10-21): order-free lists with partial credit, objects
    # by sub-field, single values (identifiers included) exact.
    assert call_similarity(up(ids=[1, 2]), up(ids=[2, 1])) == 1.0  # list order ignored
    assert call_similarity(up(ids=[1, 2]), up(ids=[1])) == 0.5  # 1 of 2 list items
    addr = {"a1": "1 Main", "a2": "", "city": "X", "country": "US", "state": "NY", "zip": "1"}
    assert abs(call_similarity(up(address=addr), up(address={**addr, "zip": "2"})) - 5 / 6) < 1e-12
    assert call_similarity(up(order_id="#W1"), up(order_id="#W2")) == 0.0  # identifiers exact
    # Parallel lists keep their pairing: item_ids[i] is exchanged for new_item_ids[i].
    ex = lambda i, n: ("exchange", {"order_id": "o", "item_ids": i, "new_item_ids": n})  # noqa: E731
    assert call_similarity(ex(["a", "b"], ["x", "y"]), ex(["b", "a"], ["y", "x"])) == 1.0
    assert call_similarity(ex(["a", "b"], ["x", "y"]), ex(["a", "b"], ["y", "x"])) == 1 / 3
    # Task 5 shape: one of two exchanged items → both paired lists 0.5 → s = (1 + .5 + .5) / 3.
    assert call_similarity(ex(["a", "b"], ["x", "y"]), ex(["a"], ["x"])) == 2 / 3
    # Lists that cannot be read as rows on one side are compared key by key, never truncated.
    assert call_similarity(ex(["a", "b"], ["x", "y"]), ex(["a", "b"], ["x"])) == (1 + 1 + 0.5) / 3

    a, b, c = up(id=1, s="x"), ("cancel", {"id": 1}), ("refund", {"id": 1})
    # WSS
    assert wss([a, b], [a, b]) == 1.0
    assert wss([], []) is None
    assert wss([a], []) == 0.0 and wss([], [a]) == 0.0
    assert wss([a], [a, b]) == 0.5  # one extra write
    assert wss([b, c], [c, b]) == 0.0  # order swapped: two full substitutions (or del + ins)
    assert wss([a], [up(id=1, s="y")]) == 0.5  # one of two parameters differs
    assert wss([a, b, c], [a, c]) == 1 - 1 / 3  # one missing write

    # Which writes have an identical partner under the WSS alignment (used for colouring).
    assert write_alignment([a, b], [a, b]) == ({0, 1}, {0, 1})
    assert write_alignment([a], [a, b]) == ({0}, {0})
    assert write_alignment([a], [up(id=1, s="y")]) == (set(), set())  # partial match: still a diff
    assert write_alignment([a, b, c], [a, c]) == ({0, 2}, {0, 1})
    # Reads: an identical read anywhere on the other side, each used once.
    assert identical_reads([("g", {"i": 1}), ("g", {"i": 1})], [("g", {"i": 1})]) == ({0}, {0})

    # RCS
    r1, r2, r3 = ("get", {"id": 1}), ("get", {"id": 2}), ("find", {"q": "z"})
    assert rcs([r1, r2, r3], [r3, r1, r2]) == 1.0  # order ignored
    assert rcs([], []) is None
    assert rcs([r1], []) == 0.0
    assert abs(rcs([r1], [r1, r2]) - 2 / 3) < 1e-12
    assert rcs([r1], [r2]) == 0.0  # same tool, its only parameter differs

    # The matching is optimal: compare with brute force on random small matrices.
    rng = random.Random(0)
    for _ in range(300):
        n, m = rng.randint(1, 5), rng.randint(1, 5)
        w = [[rng.choice([0.0, 0.25, 0.5, 1.0]) for _ in range(m)] for _ in range(n)]
        if n <= m:
            best = max(sum(w[i][cols[i]] for i in range(n))
                       for cols in itertools.permutations(range(m), n))
        else:
            best = max(sum(w[rows[j]][j] for j in range(m))
                       for rows in itertools.permutations(range(n), m))
        got = _max_weight_matching(w)
        assert abs(got - best) < 1e-9, (w, got, best)
    print("self-check OK")


if __name__ == "__main__":
    if "--self-check" in sys.argv:
        _self_check()
    else:
        print(__doc__)
