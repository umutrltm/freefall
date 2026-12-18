"""Agent CLIs signed in on this computer, with fake CLIs in a throwaway home.

No real codex, claude, agy or pi runs: PATH is empty and the fakes sit in the
home's ~/.local/bin, which is searched first. Each fake is a tiny shell script."""

from __future__ import annotations

import stat
import sys
import time
from pathlib import Path

import pytest

from freefall import accounts
from freefall.cli import agent_accounts_check
from freefall.providers import pi

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="shell-script fakes and POSIX ownership checks")


@pytest.fixture
def home(tmp_path: Path) -> Path:
    (tmp_path / ".local/bin").mkdir(parents=True)
    return tmp_path


def fake(home: Path, name: str, script: str) -> None:
    p = home / ".local/bin" / name
    p.write_text("#!/bin/sh\n" + script + "\n")
    p.chmod(0o755)


# What `pi --list-models` prints: Pi's model table (trailing spaces and all).
PI_TABLE = (
    "provider      model                         context  max-out  thinking  images\n"
    "anthropic     claude-haiku-4-5              200K     64K      yes       yes   \n"
    "openai-codex  gpt-6-luna                    272K     128K     yes       yes   \n"
    "openrouter    z-ai/glm-5.3:free             1.0M     943.7K   yes       no    \n"
)


def by_id(cli_id: str) -> accounts.AgentCLI:
    return next(c for c in accounts.CLIS if c.id == cli_id)


def only(*ids: str) -> tuple[accounts.AgentCLI, ...]:
    return tuple(by_id(i) for i in ids)


def detect(home: Path, clis=accounts.CLIS, timeout: float = 3, **env: str) -> dict[str, str]:
    return accounts.detect(clis, env={"HOME": str(home), "PATH": "", **env}, home=home, timeout=timeout)


def test_signed_in_signed_out_and_missing(home):
    fake(home, "codex", '[ "$1 $2" = "login status" ] && echo "Logged in using ChatGPT" && exit 0; exit 9')
    fake(home, "claude", '[ "$1 $2" = "auth status" ] || exit 9; echo \'{"loggedIn": false}\'')
    # Only fakes under this home may be found: skip agy (a real one may be installed).
    found = detect(home, only("codex", "claude"))
    assert found == {"codex": accounts.SIGNED_IN, "claude": accounts.SIGNED_OUT}


def test_missing_cli(home, monkeypatch):
    # Nothing under this home, and the usual system folders hidden: not found.
    monkeypatch.setattr(accounts.chatgpt, "_candidate_dirs", lambda h: [str(h / ".local/bin")])
    assert detect(home) == {c.id: accounts.MISSING for c in accounts.CLIS}


def test_every_status_command(home, monkeypatch):
    monkeypatch.setattr(accounts.chatgpt, "_candidate_dirs", lambda h: [str(h / ".local/bin")])
    fake(home, "codex", 'echo "Logged in using an API key - sk-***"')
    fake(
        home,
        "claude",
        '[ "$1 $2" = "auth status" ] || exit 9; echo \'note\'; echo \'{"loggedIn": true, "subscriptionType": "max"}\'',
    )
    fake(home, "agy", '[ "$1 $2" = "login --status" ] && exit 0; exit 1')
    fake(
        home,
        "pi",
        f'[ "$*" = "--list-models --offline --no-extensions --no-approve" ] || exit 9; printf \'{PI_TABLE}\'',
    )
    found = detect(home)
    assert found == {
        "codex": accounts.API_KEY_ONLY,
        "claude": accounts.SIGNED_IN,
        "antigravity": accounts.SIGNED_IN,
        "pi": accounts.SIGNED_IN,
    }
    lines = accounts.summary(found)
    assert not any("max" in line or "sk-" in line or "gpt-6" in line for line in lines)  # only categories
    assert "Anthropic API key" in lines[1]
    assert (
        lines[3]
        == "Pi (pi): signed in; use provider pi: (no API key; any model Pi is signed in to except a Claude plan)"
    )


def test_a_hanging_cli_times_out_without_holding_up_the_others(home, monkeypatch):
    monkeypatch.setattr(accounts.chatgpt, "_candidate_dirs", lambda h: [str(h / ".local/bin")])
    fake(home, "codex", "exec sleep 30")
    fake(home, "claude", "sleep 30 &\nwait")  # leaves a child holding the pipe
    fake(home, "agy", "exit 0")
    fake(home, "pi", "echo 'No models available. Use /login to log into a provider.'")
    # Each probe has its own timeout. 4 s leaves the fast CLI room to start
    # on a loaded machine (at 1 s, `exit 0` itself timed out under load),
    # while the two hanging ones run past it either way.
    timeout = 4
    start = time.monotonic()
    found = detect(home, timeout=timeout)
    took = time.monotonic() - start
    assert found == {
        "codex": accounts.TIMED_OUT,
        "claude": accounts.TIMED_OUT,
        "antigravity": accounts.SIGNED_IN,
        "pi": accounts.SIGNED_OUT,
    }
    # In turn, the two hanging probes alone would take 2 x timeout.
    assert took < 2 * timeout - 1, f"probes ran in turn or waited past the deadline: {took:.1f}s"


def test_the_child_gets_no_keys(home):
    fake(home, "claude", '[ -z "$ANTHROPIC_API_KEY$OPENAI_API_KEY" ] || exit 3; echo \'{"loggedIn": true}\'')
    found = detect(home, only("claude"), ANTHROPIC_API_KEY="sk-test", OPENAI_API_KEY="sk-test")
    assert found == {"claude": accounts.SIGNED_IN}


def test_an_untrusted_cli_is_never_run(home, monkeypatch):
    monkeypatch.setattr(accounts.chatgpt, "_candidate_dirs", lambda h: [str(h / ".local/bin")])
    marker = home / "ran"
    fake(home, "agy", f"touch {marker}; exit 0")
    folder = home / ".local/bin"
    folder.chmod(folder.stat().st_mode | stat.S_IWOTH)  # world-writable: anyone could swap it
    try:
        assert detect(home, only("antigravity")) == {"antigravity": accounts.MISSING}
    finally:
        folder.chmod(0o755)
    assert not marker.exists()
    # A relative or current-folder PATH entry is never searched.
    monkeypatch.chdir(folder)
    assert accounts.find(by_id("antigravity"), env={"PATH": ".:bin"}, home=home / "nobody") is None


def test_classify_keeps_a_category_only():
    claude = by_id("claude").classify
    assert claude(0, '{"loggedIn": true}') == accounts.SIGNED_IN
    assert claude(0, "not json") == accounts.UNKNOWN
    assert claude(0, '{"loggedIn": "yes"}') == accounts.UNKNOWN
    assert claude(1, '{"loggedIn": true}') == accounts.SIGNED_OUT
    assert by_id("codex").classify(1, "Not logged in") == accounts.SIGNED_OUT
    assert by_id("antigravity").classify(2, "") == accounts.SIGNED_OUT


def test_doctor_lines_come_from_detect_only():
    lines = agent_accounts_check(lambda: {"codex": accounts.SIGNED_IN, "claude": accounts.MISSING})
    assert lines[0] == "ChatGPT (codex): signed in; use provider chatgpt: (no API key)"
    assert lines[1] == "Claude (claude): not found"
    assert lines[2] == "Antigravity (agy): not found"
    assert lines[3] == "Pi (pi): not found"


@pytest.mark.parametrize(
    "code, text, state",
    [
        (0, PI_TABLE, accounts.SIGNED_IN),
        # Signed in only to a Claude plan, a Claude Code bridge or text-only models: nothing Freefall would use.
        (0, PI_TABLE.replace("openai-codex  gpt-6-luna", "claude-bridge claude-opus-5"), accounts.SIGNED_OUT),
        (0, "\n".join(PI_TABLE.splitlines()[::3]), accounts.SIGNED_OUT),
        (0, PI_TABLE.splitlines()[0], accounts.SIGNED_OUT),  # the table, no rows
        (0, "Warning: no models\nNo models available. Use /login to log into a provider.", accounts.SIGNED_OUT),
        (0, "", accounts.UNKNOWN),
        (0, "<html>502 Bad Gateway</html>", accounts.UNKNOWN),
        (127, "env: node: No such file or directory", accounts.UNKNOWN),  # Pi needs Node.js
        (0, "env: node: No such file or directory", accounts.UNKNOWN),
        (1, PI_TABLE, accounts.UNKNOWN),
    ],
)
def test_pi_is_signed_in_only_to_models_freefall_would_use(code, text, state):
    assert by_id("pi").classify(code, text) == state


def test_pi_runs_offline_with_its_own_folders_and_no_keys_or_tokens(home):
    agent = home / ".pi/agent/bin"
    agent.mkdir(parents=True)
    (agent / "pi").write_text(
        "#!/bin/sh\n"
        '[ "$PI_OFFLINE$PI_SKIP_VERSION_CHECK" = "11" ] || exit 4\n'
        '[ "$PI_CODING_AGENT_DIR" = "/h/agent" ] && [ "$XDG_DATA_HOME" = "/h/data" ] || exit 5\n'
        '[ -z "$ANTHROPIC_OAUTH_TOKEN$OPENROUTER_API_KEY" ] || exit 6\n'
        # Node.js reads extra certificates (a proxy that re-signs TLS) from a path; never code to load.
        '[ "$NODE_EXTRA_CA_CERTS" = "/h/corp-ca.pem" ] && [ -z "$NODE_OPTIONS" ] || exit 7\n'
        f"printf '{PI_TABLE}'\n"
    )
    (agent / "pi").chmod(0o755)
    env = dict(
        PI_CODING_AGENT_DIR="/h/agent",
        XDG_DATA_HOME="/h/data",
        NODE_EXTRA_CA_CERTS="/h/corp-ca.pem",
        NODE_OPTIONS="--require /h/preload.js",
        ANTHROPIC_OAUTH_TOKEN="t",
        OPENROUTER_API_KEY="k",
    )
    # Pi's installer folder is searched; FREEFALL_PI_BIN names one directly.
    assert detect(home, only("pi"), **env) == {"pi": accounts.SIGNED_IN}
    other = home / "elsewhere/pi"
    other.parent.mkdir()
    other.write_bytes((agent / "pi").read_bytes())
    other.chmod(0o755)
    assert accounts.find(by_id("pi"), env={"FREEFALL_PI_BIN": str(other)}, home=home) == str(other)


def test_pis_whole_model_table_is_read_past_64_kib(home):
    """About 100 bytes a model, sorted by provider: a Pi signed in to a few
    large catalogues passes 64 KiB, and the doctor must still find the
    selected model when its provider sorts last."""
    rows = "".join(f"openrouter    vendor/model-{i:05d}{' ' * 40}  200K  64K  yes  yes\n" for i in range(1500))
    (home / "table.txt").write_text(
        PI_TABLE + rows + "zai           glm-4.6v      200K     64K      yes       yes   \n"
    )
    fake(home, "pi", f'cat "{home}/table.txt"')
    cli = by_id("pi")
    exe = accounts.find(cli, env={"PATH": ""}, home=home)
    assert exe and cli.limit >= 1024 * 1024 > 64 * 1024 == accounts.LIMIT
    code, out = accounts.status_output(cli, exe, {"HOME": str(home), "PATH": ""}, home)
    assert code == 0 and len(out.encode()) > 64 * 1024
    assert ("zai", "glm-4.6v", True) in pi.model_rows(out)
