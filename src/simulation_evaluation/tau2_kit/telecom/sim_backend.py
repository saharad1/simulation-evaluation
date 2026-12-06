"""Backend protocol for the simulated agent platform, plus a perfect test double."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Protocol
from urllib.parse import quote, urlsplit, urlunsplit

from pydantic import ValidationError

from tau2.domains.telecom.data_model import TelecomDB
from tau2.domains.telecom.tools import TelecomTools
from tau2.environment.environment import Environment


class SimBackend(Protocol):
    def put_database(self, db: dict) -> None: ...
    def get_state(self) -> dict: ...
    def update_record(self, store: str, record_id: str, patch: dict) -> None: ...
    def call_tool(self, name: str, arguments: dict) -> str: ...
    def close(self) -> None: ...


#: Primary key of each ``TelecomDB`` table (tau2-bench ``telecom/data_model.py``).
TABLE_PK = {"plans": "plan_id", "customers": "customer_id", "lines": "line_id", "bills": "bill_id", "devices": "device_id"}


class PerfectSimBackend:
    """A real TelecomTools behind the SimBackend protocol (identity-mapping test double).

    Answers are serialized with Environment.to_json_str (the path Environment.get_response uses),
    and exceptions become "Error: <e>" as in get_response, so answers equal the real side's.
    """

    def __init__(self) -> None:
        self.tools: TelecomTools | None = None

    def verify_target(self) -> None:
        """Nothing to verify: an in-process double serves no one else."""

    def put_database(self, db: dict) -> None:
        self.tools = TelecomTools(TelecomDB.model_validate(db))

    def get_state(self) -> dict:
        return self.tools.db.model_dump(mode="json")

    def update_record(self, store: str, record_id: str, patch: dict) -> None:
        """Merge ``patch`` into one record, failing like the harness's PATCH (404 / 422)."""
        db = self.get_state()
        pk = TABLE_PK.get(store)
        rec = next((r for r in db.get(store) or [] if pk and r.get(pk) == record_id), None)
        if rec is None:
            raise HarnessError(404, f"no record {record_id!r} in store {store!r}")
        rec.update(patch)
        try:
            self.tools = TelecomTools(TelecomDB.model_validate(db))
        except ValidationError as e:
            raise HarnessError(422, str(e)) from e

    def call_tool(self, name: str, arguments: dict) -> str:
        try:
            return Environment.to_json_str(self.tools.use_tool(name, **arguments))
        except Exception as e:  # noqa: BLE001 - error strings are answers
            return f"Error: {e}"

    def close(self) -> None:
        pass


class HarnessError(Exception):
    def __init__(self, status: int, body: str) -> None:
        super().__init__(f"harness HTTP {status}: {body}")
        self.status = status
        self.body = body


#: The simulation name the telecom harness was started with (``GET /api/v1/simulation`` -> ``name``).
TELECOM_SIM = "tau2-telecom"


class HarnessBackend:
    """The LLM simulation harness: REST for seed/state, MCP for tool calls.

    Before the first write (seed PUT or record PATCH) it checks the harness serves
    ``expected_sim``: a PUT resets the harness's thread, so seeding someone else's harness
    (another domain) would wreck their run.
    """

    def __init__(
        self,
        url: str | None = None,
        task_id: str | None = None,
        run_id: str | None = None,
        expected_sim: str = TELECOM_SIM,
    ) -> None:
        self.url = url or os.environ.get("SIM_MCP_URL", "")
        if not self.url:
            raise RuntimeError("no harness URL: pass url or set SIM_MCP_URL")
        parts = urlsplit(self.url)
        self._base = urlunsplit((parts.scheme, parts.netloc, "", "", ""))
        self.task_id, self.run_id = task_id, run_id
        self.expected_sim = expected_sim
        self._verified = False
        self._client = None

    def _open(self, req: urllib.request.Request) -> str:
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310 (trusted harness)
                if resp.status != 200:
                    raise HarnessError(resp.status, resp.read().decode(errors="replace"))
                return resp.read().decode()
        except urllib.error.HTTPError as e:
            raise HarnessError(e.code, e.read().decode(errors="replace")) from e

    def verify_target(self) -> None:
        """Raise HarnessError unless the harness serves ``expected_sim`` (no write is sent)."""
        if self._verified:
            return
        body = self._open(urllib.request.Request(f"{self._base}/api/v1/simulation"))
        try:
            name = json.loads(body).get("name")
        except (ValueError, AttributeError):
            name = None
        if name != self.expected_sim:
            raise HarnessError(
                409, f"harness at {self._base} serves simulation {name!r}, expected {self.expected_sim!r}; refusing to seed it"
            )
        self._verified = True

    def put_database(self, db: dict) -> None:
        self.verify_target()
        req = urllib.request.Request(
            f"{self._base}/api/v1/simulation/database",
            data=json.dumps(db).encode(),
            headers={"Content-Type": "application/json"},
            method="PUT",
        )
        self._open(req)

    def update_record(self, store: str, record_id: str, patch: dict) -> None:
        """PATCH one record of the live thread store; the harness keeps the agent thread."""
        self.verify_target()
        req = urllib.request.Request(
            f"{self._base}/api/v1/simulation/state/{quote(store, safe='')}/{quote(record_id, safe='')}"
            "?thread_id=default",
            data=json.dumps(patch).encode(),
            headers={"Content-Type": "application/json"},
            method="PATCH",
        )
        self._open(req)

    def get_state(self) -> dict:
        data = json.loads(self._open(urllib.request.Request(f"{self._base}/api/v1/simulation/state?thread_id=default")))
        return data if isinstance(data, dict) else {}

    def call_tool(self, name: str, arguments: dict) -> str:
        if self._client is None:
            from simulation_evaluation.tau2_kit.mcp.mcp_client import McpToolClient

            self._client = McpToolClient(
                self.url, os.environ.get("SIM_MCP_TRANSPORT", "sse"), task_id=self.task_id, run_id=self.run_id
            )
        return self._client.call_tool(name, arguments)

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None
