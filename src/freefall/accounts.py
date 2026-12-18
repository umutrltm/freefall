"""Agent CLIs signed in on this computer ("Signed in on this Mac").

Runs each CLI's own status command, all at once, each with its own
deadline: `codex login status`, `claude auth status`, `agy login --status`,
`pi --list-models --offline --no-extensions --no-approve`. Same boundary as
the ChatGPT plan provider (providers/chatgpt.py):

- The CLI is found in the usual install folders, then absolute PATH folders
  (never empty, relative or current-folder entries), and run only if
  `trusted_executable` passes, with a trimmed environment (no API keys) and the
  home folder as working folder.
- Freefall never reads, copies or opens another tool's credential files or
  tokens; the CLI keeps its own state. The output is reduced to a category and
  dropped (it can hold an email address or a masked key).

Two sign-ins can be used as a model today: ChatGPT through the Codex CLI
(`chatgpt:`), and the providers Pi is signed in to through the Pi CLI (`pi:`).
Anthropic's terms do not let other apps route requests through a Claude Free,
Pro, Max or Ultra plan, so a signed-in Claude Code leads to an Anthropic API
key instead, and Pi's own Claude sign-in is never used. There is no
Antigravity route yet. Kept in step with
app/Sources/FreefallCore/AgentAccounts.swift.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .providers import chatgpt, pi

TIMEOUT = 5.0  # seconds per status command
LIMIT = 64 * 1024  # bytes of output read, at most
# `pi --list-models` prints a row of about 100 bytes per model: a Pi signed in
# to a few large catalogues (OpenRouter, Vercel AI Gateway) passes 64 KiB.
PI_LIMIT = 1024 * 1024

SIGNED_IN, API_KEY_ONLY, SIGNED_OUT, UNKNOWN, TIMED_OUT, MISSING = (
    "signed-in",
    "api-key-only",
    "signed-out",
    "unknown",
    "timed-out",
    "missing",
)


def _classify_codex(code: int, text: str) -> str:
    t = text.lower()
    if code != 0 or "not logged in" in t:
        return SIGNED_OUT
    if "chatgpt" in t:
        return SIGNED_IN
    if "api key" in t:
        return API_KEY_ONLY
    return UNKNOWN


def _classify_claude(code: int, text: str) -> str:
    if code != 0:
        return SIGNED_OUT
    start, end = text.find("{"), text.rfind("}")
    try:
        data = json.loads(text[start : end + 1]) if start >= 0 < end else None
    except ValueError:
        return UNKNOWN
    logged_in = data.get("loggedIn") if isinstance(data, dict) else None
    if not isinstance(logged_in, bool):
        return UNKNOWN
    return SIGNED_IN if logged_in else SIGNED_OUT


def _classify_exit(code: int, text: str) -> str:
    return SIGNED_IN if code == 0 else SIGNED_OUT


def _classify_pi(code: int, text: str) -> str:
    """`pi --list-models` prints a table of the models whose provider Pi has a
    sign-in or key for (model names only, never the sign-in). Signed in means
    at least one of them is a model Freefall would use: it takes images. Same
    rules as `PiAgent.classify` in the app."""
    if code != 0 or "env: node" in text:  # 127: Pi's launcher found no Node.js
        return UNKNOWN
    if pi.usable_models(text):
        return SIGNED_IN
    if pi.model_rows(text) or pi.has_table(text) or "No models available" in text:
        return SIGNED_OUT
    return UNKNOWN


@dataclass(frozen=True)
class AgentCLI:
    id: str
    binary: str
    args: tuple[str, ...]
    account: str  # what the account is called
    route: str  # what using it means in Freefall
    classify: Callable[[int, str], str]
    env: tuple[tuple[str, str], ...] = ()  # set for this CLI's status command
    limit: int = LIMIT  # bytes of its output read, at most


CLIS = (
    AgentCLI("codex", "codex", ("login", "status"), "ChatGPT", "provider chatgpt: (no API key)", _classify_codex),
    AgentCLI(
        "claude",
        "claude",
        ("auth", "status"),
        "Claude",
        "an Anthropic API key (other apps may not use a Claude plan)",
        _classify_claude,
    ),
    AgentCLI(
        "antigravity",
        "agy",
        ("login", "--status"),
        "Antigravity",
        "a Gemini API key (no Antigravity route yet)",
        _classify_exit,
    ),
    AgentCLI(
        "pi",
        "pi",
        ("--list-models", "--offline", "--no-extensions", "--no-approve"),
        "Pi",
        "provider pi: (no API key; any model Pi is signed in to)",
        _classify_pi,
        tuple(pi.FIXED_ENV.items()),
        limit=PI_LIMIT,
    ),
)

# Where a CLI keeps its own settings (Pi's launcher finds its Node.js under
# XDG_DATA_HOME), and the extra certificate file Node.js CLIs read behind a
# proxy that re-signs TLS (a path); never a key, never NODE_OPTIONS.
_CONFIG_VARS = ("CLAUDE_CONFIG_DIR", "PI_CODING_AGENT_DIR", "XDG_DATA_HOME", "NODE_EXTRA_CA_CERTS")


def find(cli: AgentCLI, env: dict[str, str] | None = None, home: Path | None = None) -> str | None:
    """Absolute path to a trusted `cli.binary`, or None. Looks only; never installs."""
    if chatgpt.ownership_issue():
        return None
    env = os.environ if env is None else env
    if cli.id == "codex":
        return chatgpt.find_codex(None, env=env, home=home)
    if cli.id == "pi":
        return pi.find_pi(None, env=env, home=home)
    seen: set[str] = set()
    for folder in [*chatgpt._candidate_dirs(home or Path.home()), *chatgpt._path_dirs(env)]:
        if folder in seen or not chatgpt._safe_owner(Path(folder)):
            continue
        seen.add(folder)
        found = chatgpt.trusted_executable(os.path.join(folder, cli.binary))
        if found:
            return found
    return None


def run_status(
    argv: list[str], env: dict[str, str], cwd: str, timeout: float = TIMEOUT, limit: int = LIMIT
) -> tuple[int, str] | None:
    """(exit code, first `limit` bytes of output) or None when it could not
    start or ran past `timeout`. The CLI runs in its own process group, so a
    child it left behind is stopped too."""
    try:
        p = subprocess.Popen(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
            cwd=cwd,
            start_new_session=True,
        )
    except OSError:
        return None
    try:
        out, _ = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            # Windows has neither killpg nor SIGKILL: stop the CLI itself.
            if hasattr(os, "killpg") and hasattr(signal, "SIGKILL"):
                os.killpg(p.pid, signal.SIGKILL)
            else:
                p.kill()
        except OSError:
            p.kill()
        try:
            p.communicate(timeout=1)
        except subprocess.TimeoutExpired:
            pass
        return None
    return p.returncode, out[:limit].decode("utf-8", "replace")


def check(cli: AgentCLI, env: dict[str, str] | None = None, home: Path | None = None, timeout: float = TIMEOUT) -> str:
    """One CLI's category: signed-in, api-key-only, signed-out, unknown, timed-out or missing."""
    env = dict(os.environ if env is None else env)
    home = home or Path.home()
    exe = find(cli, env, home)
    if not exe:
        return MISSING
    return probe(cli, exe, env, home, timeout)


def probe(cli: AgentCLI, exe: str, env: dict[str, str], home: Path, timeout: float = TIMEOUT) -> str:
    """Run the status command of `exe`, a trusted path to `cli`, and keep
    only its category: signed-in, api-key-only, signed-out, unknown or
    timed-out."""
    r = status_output(cli, exe, env, home, timeout)
    return TIMED_OUT if r is None else cli.classify(*r)


def status_output(
    cli: AgentCLI, exe: str, env: dict[str, str], home: Path, timeout: float = TIMEOUT
) -> tuple[int, str] | None:
    """(exit code, output) of the status command of `exe`, a trusted path to
    `cli`, in a trimmed environment, or None when it could not start or ran
    past `timeout`. For a caller that needs more than the category: the
    doctor reads Pi's model table (model names, never a sign-in)."""
    child = chatgpt.child_env(exe, env, home)
    child.update({k: env[k] for k in _CONFIG_VARS if k in env})
    child.update(cli.env)
    extra = pi.bridge_args(env, home) if cli.id == "pi" else []  # its models are listed too
    return run_status([exe, *cli.args, *extra], child, str(home), timeout, cli.limit)


def detect(
    clis: tuple[AgentCLI, ...] = CLIS,
    env: dict[str, str] | None = None,
    home: Path | None = None,
    timeout: float = TIMEOUT,
) -> dict[str, str]:
    """Every CLI at once; returns when all answered or ran out of time."""
    out: dict[str, str] = {}
    threads = [
        threading.Thread(target=lambda c=c: out.__setitem__(c.id, check(c, env, home, timeout)), daemon=True)
        for c in clis
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout + 3)
    return {c.id: out.get(c.id, TIMED_OUT) for c in clis}


def summary(found: dict[str, str]) -> list[str]:
    """Plain lines for `freefall doctor`: what is signed in and what Freefall does with it."""
    words = {
        SIGNED_IN: "signed in",
        API_KEY_ONLY: "signed in with an API key",
        SIGNED_OUT: "not signed in",
        UNKNOWN: "sign-in state unknown",
        TIMED_OUT: f"no answer within {TIMEOUT:g} s",
        MISSING: "not found",
    }
    lines = []
    for c in CLIS:
        state = found.get(c.id, MISSING)
        line = f"{c.account} ({c.binary}): {words[state]}"
        if state == SIGNED_IN:
            line += f"; use {c.route}"
        lines.append(line)
    return lines
