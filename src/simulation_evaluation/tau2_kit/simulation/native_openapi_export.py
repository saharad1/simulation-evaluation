"""
Export a tau2-bench domain's tools as an OpenAPI 3.1 document.

Why: the `simulation-harness` consumes an **OpenAPI spec** and then
LLM-*simulates* the tools (it fakes responses; no real backend). tau2-bench has
no OpenAPI — its tools are Python objects — so to "run the simulation on
tau-bench" we describe those tools in OpenAPI and POST the result to the harness
(`POST /api/v1/simulation`).

Mapping — one tau2 tool → one OpenAPI operation:
    operationId        = tool name          (becomes the harness's MCP tool name)
    POST /<tool_name>  = synthetic path     (no real endpoint; harness never calls it)
    requestBody schema = the tool's INPUT schema  (tool.params)
    200 response schema= the tool's RETURN schema (tool.returns)

Schemas are **fully inlined** (no $ref): pydantic emits nested `#/$defs/...`
references, but the harness's parser only resolves top-level refs, so nested ones
would dangle. Inlining sidesteps that everywhere.

Readability: this module is built so you can *understand* the specs, not just
produce them. `export()` writes both the OpenAPI JSON and a plain-English Markdown
summary, and prints a console digest.

    python -m simulation_evaluation.tau2_kit export-openapi --domain airline
"""

from __future__ import annotations

import copy
import json
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

# tau2 import is deferred into build_openapi so importing this module stays cheap.

PROJECT_ROOT = Path(__file__).resolve().parents[4]

# Artifacts are organised per-domain: artifacts/taubench/<domain>/{specs,runs,evals}.
# A domain's specs are grouped ONE FOLDER PER CAPTURE so the lineage is physical:
#   specs/<stamp>-<title>/
#     list_tools.json   — the raw MCP spec captured (source of truth)
#     openapi.json      — the OpenAPI derived FROM that list_tools.json (+ readable .md)
# Each capture is self-contained: the dump and the OpenAPI built from it live together,
# so a re-capture is a NEW folder and never overwrites a prior derivation.
DEFAULT_TAUBENCH_ROOT = PROJECT_ROOT / "artifacts" / "taubench"


def domain_specs_dir(domain: str) -> Path:
    """Per-domain specs root: ``artifacts/taubench/<domain>/specs/`` (holds capture folders)."""
    return DEFAULT_TAUBENCH_ROOT / domain / "specs"


def safe_label(s: str) -> str:
    """Filesystem-safe label for capture-folder names."""
    return "".join(c if c.isalnum() or c in "-_." else "-" for c in str(s)).strip("-") or "spec"


def capture_dir(domain: str, stamp: str, title: str) -> Path:
    """One capture's folder: ``<domain>/specs/<stamp>-<title>/`` (holds list_tools + openapi)."""
    return domain_specs_dir(domain) / f"{stamp}-{safe_label(title)}"


# --------------------------------------------------------------------------
# Schema inlining: turn pydantic's {$defs + #/$defs/X refs} into a ref-free schema
# --------------------------------------------------------------------------
def _inline_defs(schema: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of ``schema`` with every ``#/$defs/...`` ref inlined.

    pydantic puts shared models under a top-level ``$defs`` and references them
    with ``{"$ref": "#/$defs/Name"}`` (possibly nested in arrays/anyOf). We splice
    the definitions in place and drop ``$defs`` so the result has no ``$ref``.
    A stack guards against (unexpected) cyclic models — a cycle degrades to a
    generic ``{"type": "object"}`` rather than recursing forever.
    """
    defs = schema.get("$defs", {})

    def resolve(node: Any, stack: tuple[str, ...]) -> Any:
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str) and ref.startswith("#/$defs/"):
                name = ref.split("/")[-1]
                if name in stack:  # cycle — bail out gracefully
                    return {"type": "object", "description": f"(recursive {name})"}
                target = defs.get(name, {})
                return resolve(copy.deepcopy(target), stack + (name,))
            return {k: resolve(v, stack) for k, v in node.items() if k != "$defs"}
        if isinstance(node, list):
            return [resolve(x, stack) for x in node]
        return node

    return resolve({k: v for k, v in schema.items() if k != "$defs"}, ())


# --------------------------------------------------------------------------
# Datetime fidelity: tau2 uses NAIVE timestamps (e.g. "2025-01-15T10:30:00",
# EST, no offset — see each field's own description and the db.toml seed rows).
# pydantic auto-stamps `format: "date-time"` onto every `datetime.datetime`, but
# that keyword means RFC 3339 (offset REQUIRED), which tau2's values don't satisfy.
# The harness validates the spec with openapi-spec-validator, which enforces RFC
# 3339 on `default`s strictly — and, more importantly, a `date-time` format would
# push the simulator to emit offset-bearing timestamps that diverge from the real
# env's naive ones. So we drop `format: "date-time"` and keep the real shape as an
# `example`. `format: "date"` is left intact: "YYYY-MM-DD" is valid RFC 3339
# full-date and already matches tau2's real date values.
# --------------------------------------------------------------------------
def _relax_datetime_formats(node: Any) -> Any:
    """Recursively drop ``format: "date-time"`` (mislabel for tau2's naive
    timestamps), replacing it with an ``example`` of the real string shape."""
    if isinstance(node, dict):
        out = {k: _relax_datetime_formats(v) for k, v in node.items()}
        if out.get("type") == "string" and out.get("format") == "date-time":
            del out["format"]
            out.setdefault("example", "2025-01-15T10:30:00")
        return out
    if isinstance(node, list):
        return [_relax_datetime_formats(x) for x in node]
    return node


# --------------------------------------------------------------------------
# Return-type overrides: some tools declare a vague return type (``Dict[str, Any]``, or the
# wrong one) although the real value has a known shape. The harness derives its data stores from
# success-response schemas, so we correct the spec input (never vendor code). Files live in
# return_overrides/<domain>.json: a JSON list of {tool, declared, corrected, source_line};
# ``corrected`` is a primitive name (str|float|int|bool|date), a class name in
# tau2.domains.<domain>.data_model, {"object": {field: type}} (all fields required), or
# {"oneOf": [type, ...]}.
# --------------------------------------------------------------------------
OVERRIDES_DIR = Path(__file__).parent / "return_overrides"

_PRIMITIVES: dict[str, dict[str, Any]] = {
    "str": {"type": "string"},
    "float": {"type": "number"},
    "int": {"type": "integer"},
    "bool": {"type": "boolean"},
    "date": {"type": "string", "format": "date"},
}


def _type_schema(domain: str, corrected: Any) -> dict[str, Any]:
    """Resolve one ``corrected`` spec to a ref-free JSON schema."""
    if isinstance(corrected, dict):
        if "object" in corrected:
            fields = corrected["object"]
            return {
                "type": "object",
                "properties": {f: _type_schema(domain, t) for f, t in fields.items()},
                "required": list(fields),
            }
        if "oneOf" in corrected:
            return {"oneOf": [_type_schema(domain, t) for t in corrected["oneOf"]]}
        raise ValueError(f"unsupported override form: {corrected!r}")
    if corrected in _PRIMITIVES:
        return dict(_PRIMITIVES[corrected])
    import importlib

    data_model = importlib.import_module(f"tau2.domains.{domain}.data_model")
    # Inline here: a class nested as a field carries its own $defs, which an outer
    # _inline_defs pass would not see.
    return _inline_defs(getattr(data_model, corrected).model_json_schema())


def load_overrides(domain: str) -> dict[str, dict[str, Any]]:
    """``{tool_name: value_schema}`` from ``return_overrides/<domain>.json``; ``{}`` if absent."""
    path = OVERRIDES_DIR / f"{domain}.json"
    if not path.exists():
        return {}
    return {
        e["tool"]: _relax_datetime_formats(_inline_defs(_type_schema(domain, e["corrected"])))
        for e in json.loads(path.read_text())
    }


# --------------------------------------------------------------------------
# Record types as ``components.schemas``: a tool-style spec without components makes the harness
# derive its stores from success responses alone, where telecom's record types only appear inside
# a ``oneOf`` (``get_details_by_id``) or next to a partial projection (``get_data_usage``'s
# line-like object) — the 2026-10-21 generation got a 5-field ``Line`` and no ``plans``. When
# ``components.schemas`` is present the harness takes it as the entity map, so we declare each DB
# table's record type there. Files live in record_types/<domain>.json: a JSON list of class names
# in tau2.domains.<domain>.data_model. Paths stay fully inlined (no $ref), as above.
# --------------------------------------------------------------------------
RECORD_TYPES_DIR = Path(__file__).parent / "record_types"


def load_components(domain: str) -> dict[str, dict[str, Any]]:
    """``{class_name: schema}`` from ``record_types/<domain>.json``; ``{}`` if absent."""
    path = RECORD_TYPES_DIR / f"{domain}.json"
    if not path.exists():
        return {}
    return {
        name: _relax_datetime_formats(_inline_defs(_type_schema(domain, name)))
        for name in json.loads(path.read_text())
    }


# --------------------------------------------------------------------------
# Build the OpenAPI document
# --------------------------------------------------------------------------
def build_openapi(domain: str = "retail") -> dict[str, Any]:
    """Build an OpenAPI 3.1 dict describing ``domain``'s agent tools."""
    from tau2.runner import build_environment

    env = build_environment(domain)
    overrides = load_overrides(domain)
    paths: dict[str, Any] = {}

    for tool in env.get_tools():
        fn = tool.openai_schema["function"]
        name = fn["name"]
        description = fn.get("description", "") or name
        input_schema = _relax_datetime_formats(_inline_defs(fn["parameters"]))
        return_schema = _relax_datetime_formats(_inline_defs(tool.returns.model_json_schema()))
        if name in overrides:
            # tool.returns is tau2's envelope {"properties": {"returns": <value>}}; replace the
            # value only, keeping the envelope identical to non-overridden tools.
            return_schema["properties"]["returns"] = overrides[name]

        paths[f"/{name}"] = {
            "post": {
                "operationId": name,
                "summary": description.splitlines()[0][:120],
                "description": description,
                "requestBody": {
                    "required": True,
                    "content": {"application/json": {"schema": input_schema}},
                },
                "responses": {
                    "200": {
                        "description": "Tool result.",
                        "content": {"application/json": {"schema": return_schema}},
                    }
                },
            }
        }

    spec: dict[str, Any] = {
        "openapi": "3.1.0",
        "info": {
            "title": f"tau2-{domain}",
            "version": "1.0.0",
            "description": (
                f"tau2-bench '{domain}' domain tools, exported as OpenAPI so the "
                "simulation-harness can simulate them. Responses are LLM-faked by "
                "the harness, not tau2's real logic."
            ),
        },
        "paths": paths,
    }
    components = load_components(domain)
    if components:
        spec["components"] = {"schemas": components}
    return spec


# --------------------------------------------------------------------------
# Human-readable summary (so the specs are easy to understand)
# --------------------------------------------------------------------------
def _type_str(sch: dict[str, Any]) -> str:
    """Compact, human-friendly type label for a JSON-Schema node."""
    if "enum" in sch:
        return "enum[" + " | ".join(str(v) for v in sch["enum"]) + "]"
    if "anyOf" in sch:
        return " | ".join(_type_str(s) for s in sch["anyOf"])
    t = sch.get("type")
    if t == "array":
        return f"array<{_type_str(sch.get('items', {}))}>"
    if t == "object":
        return sch.get("title", "object")
    return t or "any"


def _return_str(ret: dict[str, Any]) -> str:
    """Readable return type. tau2 wraps returns as {properties:{returns:<schema>}};
    unwrap that single field so we show the real type instead of 'returns'."""
    props = ret.get("properties")
    if isinstance(props, dict) and set(props) == {"returns"}:
        return _type_str(props["returns"])
    return _type_str(ret)


def summarize_spec(spec: dict[str, Any]) -> str:
    """Render the OpenAPI doc as readable Markdown: one section per tool."""
    info = spec["info"]
    lines = [
        f"# {info['title']} — tool specs",
        "",
        info.get("description", ""),
        "",
        f"**{len(spec['paths'])} tools.** Each is `POST <path>`; the request body is "
        "the tool's inputs, the 200 response is its return shape.",
        "",
    ]
    for path, item in spec["paths"].items():
        op = item["post"]
        schema = op["requestBody"]["content"]["application/json"]["schema"]
        props: dict[str, Any] = schema.get("properties", {})
        required = set(schema.get("required", []))
        ret = op["responses"]["200"]["content"]["application/json"]["schema"]

        lines.append(f"## `{op['operationId']}`  ({op['summary']})")
        desc = op["description"].strip()
        if desc and desc != op["summary"]:
            lines.append(f"\n{desc}\n")
        if props:
            lines.append("| param | type | required | description |")
            lines.append("|---|---|---|---|")
            for pname, psch in props.items():
                req = "yes" if pname in required else "no"
                pdesc = (psch.get("description", "") or "").replace("\n", " ")[:80]
                lines.append(f"| `{pname}` | {_type_str(psch)} | {req} | {pdesc} |")
        else:
            lines.append("_No parameters._")
        lines.append(f"\n**returns:** `{_return_str(ret)}`\n")
    return "\n".join(lines)


def print_digest(spec: dict[str, Any]) -> None:
    """One-line-per-tool console digest (quick glance)."""
    print(f"\n{spec['info']['title']}: {len(spec['paths'])} tools")
    for path, item in spec["paths"].items():
        op = item["post"]
        props = op["requestBody"]["content"]["application/json"]["schema"].get("properties", {})
        req = op["requestBody"]["content"]["application/json"]["schema"].get("required", [])
        print(f"  - {op['operationId']:<34} {len(props):>2} params ({len(req)} required)")


# --------------------------------------------------------------------------
# Export + push
# --------------------------------------------------------------------------
def export(domain: str, out_path: Optional[Path] = None) -> Path:
    """Write ``<out>.json`` (OpenAPI) and ``<out>.md`` (readable summary)."""
    spec = build_openapi(domain)
    if out_path is None:
        stamp = datetime.now().strftime("%Y-%m-%d-%H%M%S")
        out_path = capture_dir(domain, stamp, f"tau2-{domain}") / "openapi.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    out_path.write_text(json.dumps(spec, indent=2))
    md_path = out_path.with_suffix(".md")
    md_path.write_text(summarize_spec(spec))

    print_digest(spec)
    print(f"\nOpenAPI : {out_path}")
    print(f"Readable: {md_path}")
    return out_path


def push(spec: dict[str, Any], base_url: str, name: Optional[str] = None) -> dict[str, Any]:
    """POST the spec to a running harness at ``base_url`` (/api/v1/simulation)."""
    url = base_url.rstrip("/") + "/api/v1/simulation"
    body = {"openapi_spec": spec}
    if name:
        body["name"] = name
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req) as resp:  # noqa: S310 (trusted local URL)
        return json.loads(resp.read().decode())


def export_cli(domain: str, out: Optional[str] = None, push_url: Optional[str] = None) -> int:
    """CLI entry: build, write JSON + Markdown, and optionally push to a harness."""
    out_path = Path(out) if out else None
    spec = build_openapi(domain)

    if out_path is None:
        stamp = datetime.now().strftime("%Y-%m-%d-%H%M%S")
        out_path = capture_dir(domain, stamp, f"tau2-{domain}") / "openapi.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(spec, indent=2))
    md_path = out_path.with_suffix(".md")
    md_path.write_text(summarize_spec(spec))

    print_digest(spec)
    print(f"\nOpenAPI : {out_path}")
    print(f"Readable: {md_path}")

    if push_url:
        print(f"\nPushing to harness at {push_url} ...")
        try:
            result = push(spec, push_url, name=f"tau2-{domain}")
            print("Harness response:", json.dumps(result, indent=2)[:600])
        except Exception as exc:  # noqa: BLE001
            print(f"Push failed: {type(exc).__name__}: {exc}")
            return 1
    return 0
