"""A status probe that runs past its deadline is stopped, also where os.killpg does not exist (Windows)."""

from __future__ import annotations

import os
import subprocess
import sys
import time

import pytest

from freefall import accounts


def _sleeper(tmp_path, timeout=0.1):
    start = time.monotonic()
    result = accounts.run_status(
        [sys.executable, "-c", "import time; time.sleep(10)"], dict(os.environ), str(tmp_path), timeout=timeout
    )
    return result, time.monotonic() - start


def test_run_status_stops_a_timed_out_child(tmp_path):
    result, elapsed = _sleeper(tmp_path)
    assert result is None
    assert elapsed < 5.0


def test_run_status_falls_back_to_kill_without_killpg(tmp_path, monkeypatch):
    monkeypatch.delattr(os, "killpg", raising=False)
    result, elapsed = _sleeper(tmp_path)
    assert result is None
    assert elapsed < 5.0


def test_run_status_kills_the_process_when_killpg_is_missing(monkeypatch):
    killed = []

    class FakeProc:
        pid = 12345
        returncode = 1

        def communicate(self, timeout=None):
            if not killed:
                raise subprocess.TimeoutExpired("probe", timeout)
            return b"", None

        def kill(self):
            killed.append(True)

    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: FakeProc())
    monkeypatch.delattr(accounts.os, "killpg", raising=False)
    assert accounts.run_status(["probe"], {}, ".") is None
    assert killed == [True]


posix_only = pytest.mark.skipif(sys.platform == "win32", reason="no agent CLI is trusted on Windows yet")


@posix_only
def test_probe_reports_a_hanging_status_command_as_timed_out(tmp_path):
    """`pi --list-models` loads Node.js and Pi's model catalogue: a stuck one
    must not hold up the doctor or the app's sign-in check."""
    cli = accounts.AgentCLI(
        "slow", "python", ("-c", "import time; time.sleep(10)"), "Slow", "-", accounts._classify_exit
    )
    start = time.monotonic()
    assert accounts.probe(cli, sys.executable, dict(os.environ), tmp_path, timeout=0.1) == accounts.TIMED_OUT
    assert time.monotonic() - start < 5.0


@posix_only
def test_probe_sets_the_clis_own_environment(tmp_path):
    check = "import os, sys; sys.exit(0 if os.environ.get('PI_OFFLINE') == '1' else 3)"
    pi_like = accounts.AgentCLI("x", "python", ("-c", check), "X", "-", accounts._classify_exit, (("PI_OFFLINE", "1"),))
    plain = accounts.AgentCLI("y", "python", ("-c", check), "Y", "-", accounts._classify_exit)
    assert accounts.probe(pi_like, sys.executable, {"PI_OFFLINE": "0"}, tmp_path) == accounts.SIGNED_IN
    assert (
        accounts.probe(plain, sys.executable, {"PI_OFFLINE": "1"}, tmp_path) == accounts.SIGNED_OUT
    )  # never passed on
