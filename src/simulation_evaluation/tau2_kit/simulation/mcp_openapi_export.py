"""
Generic **MCP → OpenAPI 3.1** exporter — works on ANY MCP server.

Where [native_openapi_export.py](native_openapi_export.py) reads tau2's Python tool
objects directly (tau-bench only, input+output schemas), this reads whatever a server advertises over MCP
``list_tools``, so it works on *any* MCP server: the tau-bench real server, the sim
harness, or a third-party server. The output feeds the same place — the
simulation-harness (``push``) or any OpenAPI consumer.

Two-stage pipeline (the raw specs are the source of truth; the OpenAPI is derived).
Each capture is ONE folder so the lineage is physical — the dump and the OpenAPI built
from it live together and a re-capture never overwrites a prior one:

    MCP server ──► specs/<stamp>-<title>/list_tools.json ──► same folder/openapi.json
       capture          (raw, as advertised)                   (derived: $defs inlined)

    extract_specs_cli      (stage 1: server → <capture>/list_tools.json, no OpenAPI)
    openapi_from_specs_cli (stage 2: a saved list_tools.json → openapi.json beside it, OFFLINE)
    export_cli_mcp         (both stages in one shot; still derives the OpenAPI
                            from the persisted list_tools.json, not a side capture)

"Use as much as it gets":
    MCP **always** provides ``inputSchema`` (required; at minimum ``{"type":"object"}``)
    and **may** provide ``outputSchema`` (optional). So each tool becomes:

        POST /<name>
          requestBody schema = inlined inputSchema      (always)
          200 response schema = inlined outputSchema     (when advertised)
                              | generic {"type":"object"} (best effort otherwise)

Schemas are **inlined** (``$defs`` spliced in, no ``$ref``) in the OpenAPI: an MCP
``inputSchema`` can carry nested refs (e.g. tau-bench airline's ``book_reservation``),
and the harness's parser only resolves top-level refs. The raw mcp_specs dump keeps
the schemas exactly as advertised (refs intact); ``build_openapi_from_raw_specs`` is
the single transform that inlines them. We reuse ``native_openapi_export._inline_defs`` plus
its ``summarize_spec`` / ``print_digest`` / ``push``.

    python -m simulation_evaluation.tau2_kit export-openapi-mcp --url http://localhost:8087/mcp/sse --domain airline
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

from simulation_evaluation.tau2_kit.simulation.native_openapi_export import (
    _inline_defs,
    capture_dir,
    domain_specs_dir,
    print_digest,
    push,
    summarize_spec,
)

#: 200 schema used when a tool advertises no ``outputSchema`` (best-effort).
GENERIC_200: dict[str, Any] = {
    "type": "object",
    "description": "Tool result (the MCP server advertised no output schema).",
}


# --------------------------------------------------------------------------
# The one transform: raw mcp_specs (persisted shape) → OpenAPI 3.1
# --------------------------------------------------------------------------
def build_openapi_from_raw_specs(
    specs: list[dict], title: str = "mcp", description: Optional[str] = None
) -> dict[str, Any]:
    """Build an OpenAPI 3.1 dict from the **mcp_specs** shape.

    ``specs`` is a list of ``{name, description, inputSchema, outputSchema?}`` dicts —
    exactly what a capture's ``list_tools.json`` stores under ``"tools"``. This is
    the single source-of-truth transform: both the live path (``export_cli_mcp``) and
    the offline path (``openapi_from_specs_cli``) go through here, so the OpenAPI is
    always a pure derivation of the persisted specs. Input is always emitted; output is
    emitted (inlined) when advertised, else a generic 200.
    """
    paths: dict[str, Any] = {}
    n_with_output = 0

    for t in specs:
        name = t["name"]
        desc = (t.get("description") or name)
        input_schema = _inline_defs(t.get("inputSchema") or {"type": "object"})

        out_schema = t.get("outputSchema")
        if out_schema:
            response_schema = _inline_defs(out_schema)
            n_with_output += 1
        else:
            response_schema = dict(GENERIC_200)

        paths[f"/{name}"] = {
            "post": {
                "operationId": name,
                "summary": desc.splitlines()[0][:120],
                "description": desc,
                "requestBody": {
                    "required": True,
                    "content": {"application/json": {"schema": input_schema}},
                },
                "responses": {
                    "200": {
                        "description": "Tool result.",
                        "content": {"application/json": {"schema": response_schema}},
                    }
                },
            }
        }

    return {
        "openapi": "3.1.0",
        "info": {
            "title": title,
            "version": "1.0.0",
            "description": description
            or (
                f"Tools from MCP server '{title}', exported as OpenAPI. "
                f"{len(paths)} tools; {n_with_output} advertise an output schema "
                f"({len(paths) - n_with_output} use a generic 200)."
            ),
        },
        "paths": paths,
    }


# --------------------------------------------------------------------------
# Shim ↔ raw-spec conversion (so live shims and persisted dicts share one transform)
# --------------------------------------------------------------------------
def _shim_to_spec(tool) -> dict[str, Any]:
    """Convert a live MCP tool shim → the persisted mcp_specs dict shape.

    A shim carries ``name`` / ``description`` / ``input_schema`` / ``output_schema``
    (see ``mcp_client._McpToolShim``). Schemas are kept **raw** (refs intact) — inlining
    happens later in ``build_openapi_from_raw_specs``.
    """
    spec: dict[str, Any] = {
        "name": tool.name,
        "description": getattr(tool, "description", "") or "",
        "inputSchema": getattr(tool, "input_schema", None) or {"type": "object"},
    }
    out_schema = getattr(tool, "output_schema", None)
    if out_schema:  # MCP-optional — only present when the server advertises it
        spec["outputSchema"] = out_schema
    return spec


def build_openapi_from_tools(
    tools: list, title: str = "mcp", description: Optional[str] = None
) -> dict[str, Any]:
    """Build an OpenAPI 3.1 dict from live MCP tool shims (delegates to the raw transform)."""
    return build_openapi_from_raw_specs(
        [_shim_to_spec(t) for t in tools], title=title, description=description
    )


# --------------------------------------------------------------------------
# Connect to a server and build (two entry points: given-client, or by-URL)
# --------------------------------------------------------------------------
def build_openapi_from_client(
    client, title: str = "mcp", description: Optional[str] = None
) -> dict[str, Any]:
    """Build from an already-open MCP client (caller owns its lifecycle).

    Works with any client exposing ``list_tools()`` → shims — i.e. both
    ``McpToolClient`` (network) and ``McpInProcessClient`` (in-process).
    """
    return build_openapi_from_tools(client.list_tools(), title=title, description=description)


def build_openapi_from_url(
    url: str,
    transport: str = "sse",
    title: Optional[str] = None,
    description: Optional[str] = None,
) -> dict[str, Any]:
    """Open a network MCP session to ``url``, build the spec, and close it."""
    from simulation_evaluation.tau2_kit.mcp.mcp_client import McpToolClient

    client = McpToolClient(url, transport)
    try:
        tools = client.list_tools()
    finally:
        client.close()
    return build_openapi_from_tools(
        tools, title=title or _title_from_url(url), description=description
    )


def _title_from_url(url: str) -> str:
    """A filename/title-safe label derived from the endpoint (host:port)."""
    netloc = urlparse(url).netloc or "mcp"
    return "mcp-" + netloc.replace(":", "-")


def _raw_tools_payload(
    url: str, transport: str, stamp: str, title: str, tools: list
) -> dict[str, Any]:
    """The raw ``list_tools`` dump, schemas kept exactly as advertised (NOT inlined).

    This is the source-of-truth record of what the MCP server publishes — the OpenAPI
    spec is *derived* from its ``"tools"`` (input always, output when advertised).
    ``title`` is stored so the offline derivation can reproduce the same spec name.
    """
    items = [_shim_to_spec(t) for t in tools]
    return {
        "source_url": url,
        "transport": transport,
        "exported_at": stamp,
        "title": title,
        "n_tools": len(items),
        "tools": items,
    }


# --------------------------------------------------------------------------
# Shared output writer (JSON + Markdown + optional harness push)
# --------------------------------------------------------------------------
def _write_openapi_outputs(spec: dict[str, Any], out_path: Path, push_url: Optional[str]) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(spec, indent=2))
    md_path = out_path.with_suffix(".md")
    md_path.write_text(summarize_spec(spec))

    print_digest(spec)
    print(f"\nOpenAPI  : {out_path}")
    print(f"Readable : {md_path}")

    if push_url:
        print(f"\nPushing to harness at {push_url} ...")
        try:
            result = push(spec, push_url, name=spec["info"]["title"])
            print("Harness response:", json.dumps(result, indent=2)[:600])
        except Exception as exc:  # noqa: BLE001
            print(f"Push failed: {type(exc).__name__}: {exc}")
            return 1
    return 0


# --------------------------------------------------------------------------
# Stage 1 — capture a live server's list_tools → <capture>/list_tools.json
# --------------------------------------------------------------------------
def _capture_specs(
    url: str, transport: str, domain: Optional[str], title: Optional[str]
) -> tuple[Path, dict[str, Any]]:
    """Pull ``list_tools`` from ``url`` and write ``<domain>/specs/<stamp>-<title>/list_tools.json``.

    Returns ``(capture_folder, payload)`` — the OpenAPI (when built) lands in the SAME
    folder. ``domain`` selects the bucket (``_misc`` when None).
    """
    from simulation_evaluation.tau2_kit.mcp.mcp_client import McpToolClient

    client = McpToolClient(url, transport)
    try:
        tools = client.list_tools()
    finally:
        client.close()

    spec_title = title or _title_from_url(url)
    stamp = datetime.now().strftime("%Y-%m-%d-%H%M%S")
    payload = _raw_tools_payload(url, transport, stamp, spec_title, tools)

    folder = capture_dir(domain or "_misc", stamp, spec_title)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "list_tools.json").write_text(json.dumps(payload, indent=2))
    return folder, payload


def extract_specs_cli(
    url: str,
    transport: str = "sse",
    domain: Optional[str] = None,
    title: Optional[str] = None,
) -> int:
    """STAGE 1 CLI: capture a live MCP server's ``list_tools`` → ``<capture>/list_tools.json`` only."""
    folder, payload = _capture_specs(url, transport, domain, title)
    raw_path = folder / "list_tools.json"
    print(f"Captured {payload['n_tools']} tools from {url}")
    print(f"MCP specs: {raw_path}")
    print(f"\nNext: build the OpenAPI from this capture with\n"
          f"  python -m simulation_evaluation.tau2_kit openapi-from-specs --specs {raw_path}")
    return 0


# --------------------------------------------------------------------------
# Stage 2 — saved list_tools.json → openapi.json beside it (offline; no server)
# --------------------------------------------------------------------------
def _resolve_specs_file(specs: str, domain: Optional[str]) -> tuple[Optional[Path], Optional[str]]:
    """Resolve ``--specs`` to a concrete ``list_tools.json`` + an inferred domain.

    Accepts:
      - a path to a ``list_tools.json`` (or a capture folder containing one), or
      - a domain name → the newest capture folder under ``<domain>/specs/`` that has one.
    Domain is inferred from a ``.../<domain>/specs/<capture>/...`` path when not given.
    """
    def _infer_domain(path: Path) -> Optional[str]:
        parts = path.parts
        if "specs" in parts:
            i = parts.index("specs")
            if i >= 1:
                return parts[i - 1]
        return None

    p = Path(specs)
    if p.is_file():
        return p, _infer_domain(p)
    if p.is_dir() and (p / "list_tools.json").is_file():
        return p / "list_tools.json", _infer_domain(p)

    # Treat ``specs`` as a domain name → newest capture folder with a list_tools.json.
    for cand_domain in (specs, domain):
        if not cand_domain:
            continue
        captures = sorted(
            d for d in domain_specs_dir(cand_domain).glob("*") if (d / "list_tools.json").is_file()
        )
        if captures:
            return captures[-1] / "list_tools.json", cand_domain
    return None, None


def openapi_from_specs_cli(
    specs: str,
    domain: Optional[str] = None,
    title: Optional[str] = None,
    out: Optional[str] = None,
    push_url: Optional[str] = None,
) -> int:
    """STAGE 2 CLI (OFFLINE): build the OpenAPI from a saved ``list_tools.json``. No server.

    The OpenAPI is written **into the same capture folder** as the source dump (so the
    lineage stays physical), unless ``--out`` overrides the path.
    """
    specs_path, _inferred_domain = _resolve_specs_file(specs, domain)
    if specs_path is None:
        print(f"❌ no list_tools.json found for {specs!r} "
              f"(pass a path to a capture's list_tools.json, or a domain with a saved capture).")
        return 1

    payload = json.loads(specs_path.read_text())
    tools = payload.get("tools", [])
    if not tools:
        print(f"❌ {specs_path} has no 'tools' to build from.")
        return 1

    spec_title = title or payload.get("title") or "mcp"
    spec = build_openapi_from_raw_specs(tools, title=spec_title)

    print(f"Source specs: {specs_path}  ({len(tools)} tools)")
    # Derive into the SAME capture folder as the dump (lineage), unless --out given.
    out_path = Path(out) if out else (specs_path.parent / "openapi.json")
    return _write_openapi_outputs(spec, out_path, push_url)


# --------------------------------------------------------------------------
# Combined — both stages in one shot (still derives OpenAPI from persisted specs)
# --------------------------------------------------------------------------
def export_cli_mcp(
    url: str,
    transport: str = "sse",
    out: Optional[str] = None,
    title: Optional[str] = None,
    push_url: Optional[str] = None,
    domain: Optional[str] = None,
) -> int:
    """CLI entry: capture a server's tools, persist the raw specs, then derive the OpenAPI.

    The lineage is real: we write ``<capture>/list_tools.json`` first, then build the
    OpenAPI **from that payload** (not a parallel capture) into the SAME folder, so the
    on-disk dump is the source of truth. The capture folder is
    ``<domain>/specs/<stamp>-<title>/`` (``_misc`` when ``--domain`` is omitted).
    """
    folder, payload = _capture_specs(url, transport, domain, title)
    print(f"\nMCP specs: {folder / 'list_tools.json'}  ({payload['n_tools']} tools)")

    spec = build_openapi_from_raw_specs(payload["tools"], title=payload["title"])
    out_path = Path(out) if out else (folder / "openapi.json")
    return _write_openapi_outputs(spec, out_path, push_url)
