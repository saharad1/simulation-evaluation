import io
import json
import urllib.error
import urllib.request

import pytest

from .replay import Mapping, replay_sim
from .sim_backend import HarnessBackend, HarnessError, PerfectSimBackend
from .tasks import smoke_tasks

ID = Mapping(to_sim=lambda d: d, from_sim=lambda s, base: s)


def _raise_422(*a, **k):
    raise urllib.error.HTTPError("http://h/x", 422, "Unprocessable", {}, io.BytesIO(b'{"detail":"bad"}'))


def test_rest_base():
    assert HarnessBackend("http://h:8090/mcp/sse")._base == "http://h:8090"


def test_put_database_error_raises(monkeypatch):
    monkeypatch.setattr(urllib.request, "urlopen", _raise_422)
    with pytest.raises(HarnessError) as ei:
        HarnessBackend("http://h:8090/mcp/sse").put_database({})
    assert ei.value.status == 422 and "bad" in ei.value.body


@pytest.mark.slow
def test_replay_sim_put_error_is_pipeline_error(monkeypatch):
    monkeypatch.setattr(urllib.request, "urlopen", _raise_422)
    r = replay_sim(smoke_tasks()[0], HarnessBackend("http://h:8090/mcp/sse"), ID)
    assert r.status == "pipeline_error" and "422" in r.error


@pytest.mark.slow
def test_transport_error_is_pipeline_error_not_invalid():
    class Bad(PerfectSimBackend):
        def call_tool(self, name, arguments):
            raise ValueError("bad json")

    for t in smoke_tasks():
        if any(a.requestor == "assistant" for a in t.evaluation_criteria.actions or []):
            break
    r = replay_sim(t, Bad(), ID)
    assert r.status == "pipeline_error" and "bad json" in r.error


class _Resp:
    status = 200

    def __init__(self, body: bytes) -> None:
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _fake_urlopen(name: str, seen: list):
    def urlopen(req, timeout=None):
        method = req.get_method() if hasattr(req, "get_method") else "GET"
        url = req.full_url if hasattr(req, "full_url") else req
        seen.append((method, url))
        if method == "GET" and url.endswith("/api/v1/simulation"):
            return _Resp(json.dumps({"name": name, "status": "ready"}).encode())
        return _Resp(b"{}")

    return urlopen


def test_put_refused_on_a_non_telecom_harness(monkeypatch):
    seen: list = []
    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen("tau2-retail", seen))
    with pytest.raises(HarnessError) as ei:
        HarnessBackend("http://h:8086/mcp/sse").put_database({})
    assert "tau2-retail" in str(ei.value)
    assert not any(m == "PUT" for m, _ in seen)


def test_put_allowed_on_the_telecom_harness(monkeypatch):
    seen: list = []
    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen("tau2-telecom", seen))
    HarnessBackend("http://h:8096/mcp/sse").put_database({})
    assert seen[0] == ("GET", "http://h:8096/api/v1/simulation")
    assert seen[-1] == ("PUT", "http://h:8096/api/v1/simulation/database")


def _patch_urlopen(name: str, seen: list):
    def urlopen(req, timeout=None):
        method = req.get_method() if hasattr(req, "get_method") else "GET"
        url = req.full_url if hasattr(req, "full_url") else req
        seen.append((method, url, req.data if hasattr(req, "data") else None))
        if method == "GET" and url.endswith("/api/v1/simulation"):
            return _Resp(json.dumps({"name": name, "status": "ready"}).encode())
        return _Resp(b'{"bill_id": "B 1", "status": "Paid"}')

    return urlopen


def test_update_record_patches_one_record_after_identity_check(monkeypatch):
    seen: list = []
    monkeypatch.setattr(urllib.request, "urlopen", _patch_urlopen("tau2-telecom", seen))
    HarnessBackend("http://h:8096/mcp/sse").update_record("bills", "B 1", {"status": "Paid"})
    assert [(m, u) for m, u, _ in seen] == [
        ("GET", "http://h:8096/api/v1/simulation"),
        ("PATCH", "http://h:8096/api/v1/simulation/state/bills/B%201?thread_id=default"),
    ]
    assert json.loads(seen[-1][2]) == {"status": "Paid"}


def test_update_record_refused_on_a_non_telecom_harness(monkeypatch):
    seen: list = []
    monkeypatch.setattr(urllib.request, "urlopen", _patch_urlopen("tau2-retail", seen))
    with pytest.raises(HarnessError):
        HarnessBackend("http://h:8086/mcp/sse").update_record("bills", "B1", {"status": "Paid"})
    assert not any(m == "PATCH" for m, _, _ in seen)


def test_update_record_error_raises(monkeypatch):
    b = HarnessBackend("http://h:8096/mcp/sse")
    b._verified = True
    monkeypatch.setattr(urllib.request, "urlopen", _raise_422)
    with pytest.raises(HarnessError) as ei:
        b.update_record("bills", "B1", {"status": "Settled"})
    assert ei.value.status == 422


@pytest.mark.slow
def test_perfect_backend_update_record():
    from .replay import build_env, _agent_db

    b = PerfectSimBackend()
    b.put_database(_agent_db(build_env(smoke_tasks()[0])))
    bill_id = b.get_state()["bills"][0]["bill_id"]
    b.update_record("bills", bill_id, {"status": "Paid"})
    assert b.get_state()["bills"][0]["status"] == "Paid"
    with pytest.raises(HarnessError) as ei:
        b.update_record("bills", "nope", {"status": "Paid"})
    assert ei.value.status == 404
    with pytest.raises(HarnessError) as ei:
        b.update_record("bills", bill_id, {"status": "Settled"})
    assert ei.value.status == 422
