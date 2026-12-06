"""scripts/fidelity/run.sh must never land a telecom run on the retail grid (8086-8094).

The grid script defaults HARNESS_BASE_PORT to 8086, the retail grid. `just fid telecom smoke
minimal_skill` without an explicit base would otherwise DELETE/attach/seed telecom on :8087 — someone
else's harness. Both cases below stop before any network call: one at the port guard, the other at
the (deliberately bogus) entry lookup that follows it.
"""

import os
import pathlib
import subprocess

RUN = pathlib.Path(__file__).with_name("run.sh")


def _run(env_extra: dict, *args: str) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k != "HARNESS_BASE_PORT"}
    env.update(env_extra)
    return subprocess.run(["bash", str(RUN), *args], env=env, capture_output=True, text=True,
                          timeout=120)


def test_telecom_refuses_retail_range():
    r = _run({"HARNESS_BASE_PORT": "8086"}, "telecom", "no-such-entry", "minimal_skill")
    assert r.returncode != 0
    assert "refusing" in r.stdout and ":8087" in r.stdout, r.stdout + r.stderr


def test_telecom_defaults_to_its_own_grid():
    # Unset base → 8096+1, outside the retail range, so the script gets past the guard and fails
    # on the bogus entry instead.
    r = _run({}, "telecom", "no-such-entry", "minimal_skill")
    assert r.returncode != 0
    assert "refusing" not in r.stdout, r.stdout
    assert "telecom grid base :8096" in r.stdout, r.stdout
    assert "could not resolve entry" in r.stdout, r.stdout + r.stderr
