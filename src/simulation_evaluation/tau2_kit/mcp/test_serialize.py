"""The one check behind ``_json_default``: a CONTAINER of pydantic models must serialize as
structured JSON, never as element reprs.

This is ground truth for response fidelity — ``search_direct_flight`` returns
``list[DirectFlight]``, and the old ``default=str`` collapsed each flight into one opaque
string (``"flight_number='HAT139' origin='ORD' …"``). A whole flight then counted as ONE leaf
instead of ~13 fields, so list-returning tools were nearly invisible to the grade. No tau2 env
needed: a local model reproduces the exact shape.
"""

from __future__ import annotations

import json

from pydantic import BaseModel

from .mcp_real_env_server import _serialize, _structured


class _Leg(BaseModel):
    flight_number: str
    prices: dict[str, int]


def test_list_of_models_serializes_as_dicts() -> None:
    out = json.loads(_serialize([_Leg(flight_number="HAT139", prices={"economy": 114})]))
    assert isinstance(out[0], dict), f"element serialized as {type(out[0])}: {out[0]!r}"
    assert out[0]["flight_number"] == "HAT139"
    assert out[0]["prices"]["economy"] == 114  # nested dict survives, not stringified


def test_nested_and_bare_shapes_still_work() -> None:
    # model inside a dict inside a list — the fallback must recurse, not just handle depth 1
    out = json.loads(_serialize([{"legs": [_Leg(flight_number="HAT1", prices={})]}]))
    assert out[0]["legs"][0]["flight_number"] == "HAT1"
    # a BARE model still takes the model_dump_json path (unchanged behaviour)
    assert json.loads(_serialize(_Leg(flight_number="HAT2", prices={})))["flight_number"] == "HAT2"
    # plain dict/scalar/None returns are untouched
    assert json.loads(_serialize({"a": 1})) == {"a": 1}
    assert _serialize(2.0) == "2.0"
    assert _serialize(None) == "null"


def test_structured_unpacks_models_in_containers() -> None:
    """``_structured`` feeds the MCP SDK, which rejects a non-JSON-encodable value."""
    got = _structured([_Leg(flight_number="HAT139", prices={"economy": 114})])
    assert isinstance(got["returns"][0], dict)
    assert got["returns"][0]["flight_number"] == "HAT139"
    assert _structured({"a": 1}) == {"returns": {"a": 1}}  # plain value still just wrapped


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
