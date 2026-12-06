"""Tests for return-type overrides in the native OpenAPI exporter.

``test_override_matches_body`` keeps ``return_overrides/telecom.json`` honest: each override's
``corrected`` must agree with EVERY ``return`` in that tool's body in
vendor/tau2-bench/src/tau2/domains/telecom/tools.py (read by AST, never imported).
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from simulation_evaluation.tau2_kit.simulation import native_openapi_export as ne
from simulation_evaluation.tau2_kit.simulation.native_openapi_export import (
    build_openapi,
    load_overrides,
)

REPO = Path(__file__).resolve().parents[4]
OVERRIDES = Path(ne.__file__).parent / "return_overrides" / "telecom.json"
TOOLS_PY = REPO / "vendor/tau2-bench/src/tau2/domains/telecom/tools.py"


def _tool_returns(tool: str) -> list[ast.Return]:
    tree = ast.parse(TOOLS_PY.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == tool:
            return [n for n in ast.walk(node) if isinstance(n, ast.Return)]
    raise AssertionError(f"tool {tool} not found in {TOOLS_PY}")


def _is_str_expr(expr: ast.expr) -> bool:
    return (isinstance(expr, ast.Constant) and isinstance(expr.value, str)) or isinstance(
        expr, ast.JoinedStr
    )


def _getter(type_name: str) -> str:
    return "get_customer_by_id" if type_name == "Customer" else f"_get_{type_name.lower()}_by_id"


def _called_name(expr: ast.expr | None) -> str | None:
    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute):
        return expr.func.attr
    return None


def test_override_matches_body():
    entries = json.loads(OVERRIDES.read_text())
    assert {e["tool"] for e in entries} == {
        "suspend_line",
        "resume_line",
        "refuel_data",
        "enable_roaming",
        "get_details_by_id",
        "get_data_usage",
    }
    for entry in entries:
        assert set(entry) == {"tool", "declared", "corrected", "source_line"}, entry
        returns = _tool_returns(entry["tool"])
        assert returns, entry["tool"]
        assert entry["source_line"] in {r.lineno for r in returns}, entry["tool"]
        corrected = entry["corrected"]
        for ret in returns:
            where = (entry["tool"], ret.lineno)
            if corrected == "str":
                assert _is_str_expr(ret.value), where
            elif "object" in corrected:
                assert isinstance(ret.value, ast.Dict), where
                keys = [k.value for k in ret.value.keys]  # type: ignore[union-attr]
                assert keys == list(corrected["object"]), (where, keys)
                for key, val in zip(keys, ret.value.values):
                    if corrected["object"][key] == "str" and isinstance(val, ast.Constant):
                        # literals must be strings; names/attributes (e.g. a str param) can't
                        # be checked statically
                        assert isinstance(val.value, str), (where, key)
            else:
                getters = {_getter(t) for t in corrected["oneOf"]}
                assert _called_name(ret.value) in getters, (where, _called_name(ret.value))
        if isinstance(corrected, dict) and "oneOf" in corrected:
            used = {_called_name(r.value) for r in returns}
            assert used == {_getter(t) for t in corrected["oneOf"]}


def test_retail_airline_unchanged():
    assert load_overrides("retail") == {}
    assert load_overrides("airline") == {}


def test_unknown_type_rejected(tmp_path, monkeypatch):
    d = tmp_path / "return_overrides"
    d.mkdir()
    (d / "telecom.json").write_text(
        json.dumps(
            [{"tool": "x", "declared": "d", "corrected": {"object": {"x": "Nope"}}, "source_line": 1}]
        )
    )
    monkeypatch.setattr(ne, "OVERRIDES_DIR", d)
    with pytest.raises(AttributeError):
        load_overrides("telecom")


def _value(spec: dict, tool: str) -> dict:
    schema = spec["paths"][f"/{tool}"]["post"]["responses"]["200"]["content"]["application/json"][
        "schema"
    ]
    assert set(schema["properties"]) == {"returns"}
    return schema["properties"]["returns"]


@pytest.mark.slow
def test_non_overridden_tools_unchanged(monkeypatch):
    with_ov = build_openapi("telecom")
    overridden = set(load_overrides("telecom"))
    monkeypatch.setattr(ne, "load_overrides", lambda domain: {})
    without = build_openapi("telecom")
    assert set(with_ov["paths"]) == set(without["paths"])
    for path in without["paths"]:
        tool = path.lstrip("/")
        if tool in overridden:
            assert with_ov["paths"][path] != without["paths"][path]
            # envelope kept: only the value schema differs
            a = with_ov["paths"][path]["post"]["responses"]["200"]["content"]["application/json"][
                "schema"
            ]
            b = without["paths"][path]["post"]["responses"]["200"]["content"]["application/json"][
                "schema"
            ]
            assert {k: v for k, v in a.items() if k != "properties"} == {
                k: v for k, v in b.items() if k != "properties"
            }
        else:
            assert with_ov["paths"][path] == without["paths"][path], tool


@pytest.mark.slow
def test_telecom_shapes():
    spec = build_openapi("telecom")
    refuel = _value(spec, "refuel_data")
    assert set(refuel["properties"]) == {"message", "new_data_refueling_gb", "charge"}
    assert _value(spec, "enable_roaming") == {"type": "string"}
    assert len(_value(spec, "get_details_by_id")["oneOf"]) == 5
    line = _value(spec, "suspend_line")["properties"]["line"]
    assert len(line["properties"]) == 12
    usage = _value(spec, "get_data_usage")
    assert usage["properties"]["cycle_end_date"] == {"type": "string", "format": "date"}
    assert "$ref" not in json.dumps(spec) and "$defs" not in json.dumps(spec)


# --- components.schemas: TelecomDB record types declared so the harness derives every store ---

TELECOM_RECORDS = {"Plan", "Customer", "Line", "Bill", "Device"}


def test_telecom_components_are_db_record_types():
    from tau2.domains.telecom import data_model as dm

    comps = ne.load_components("telecom")
    assert set(comps) == TELECOM_RECORDS
    # every TelecomDB table's element type is declared, nothing else
    tables = {
        f.annotation.__args__[0].__name__ for f in dm.TelecomDB.model_fields.values()
    }
    assert tables == TELECOM_RECORDS
    for name, schema in comps.items():
        model = getattr(dm, name)
        assert set(schema["properties"]) == set(model.model_fields), name
        assert "$ref" not in json.dumps(schema) and "$defs" not in json.dumps(schema)
        assert '"date-time"' not in json.dumps(schema)


def test_retail_airline_have_no_components():
    assert ne.load_components("retail") == {}
    assert ne.load_components("airline") == {}


@pytest.mark.slow
def test_telecom_spec_declares_components():
    spec = build_openapi("telecom")
    assert set(spec["components"]["schemas"]) == TELECOM_RECORDS
    assert spec["components"]["schemas"]["Line"]["properties"] == _value(spec, "suspend_line")[
        "properties"
    ]["line"]["properties"]


@pytest.mark.slow
def test_retail_spec_has_no_components():
    assert "components" not in build_openapi("retail")
