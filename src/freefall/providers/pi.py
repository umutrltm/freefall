"""Pi provider: plans through the user's own Pi coding agent.

`pi:<provider>/<model>[:<thinking>]` runs the Pi CLI (pi.dev) the user already
installed and signed in with (`pi`, then `/login`), in RPC mode over stdio (one
JSON object per line). Any model Pi is signed in to (the OpenAI Codex plan,
GitHub Copilot, an OpenRouter key kept in Pi, ...) can then plan for Freefall
with no API key in Freefall. Same boundary as the ChatGPT plan provider
(providers/chatgpt.py), whose helpers find and trust the CLI here too.

What Freefall does and does not do here:

- It finds `pi` in Pi's own install folders (~/.local/bin, ~/.pi/agent/bin),
  the usual install folders, then absolute PATH folders (never empty,
  relative or current-folder entries), or takes an absolute `pi_bin` /
  FREEFALL_PI_BIN. The file and its folder must be owned by root or the user
  and not writable by others. It never installs or downloads Pi, and runs it
  with that one path, a trimmed environment (no API keys or tokens) and "/"
  as working folder.
- It never reads, copies or forwards Pi's credentials, and never asks Pi for
  them. Pi signs in by itself; which providers it can reach comes from its
  own list of available models, which holds no key.
- It offers every model Pi is signed in to that reads images, a Claude
  sign-in kept in Pi included. Only the model the user picked ever runs.
- Pi runs locked down: no tools, skills, prompt templates, themes,
  context files, MCP servers, project settings or session file, no network at
  start, and Freefall's own system prompt. No extension is loaded but
  claude-bridge, and only for its own models. Before anything about the screen
  is sent, Pi must report exactly the model Freefall asked for (Pi otherwise
  takes a near name, a custom model or its own default), a model that takes
  images, from a provider Pi is signed in to. Pi reloads its models for every
  fresh session, so the model is checked again before every request, and a
  reply from any other model closes that Pi for good. If Pi starts a tool or
  asks a question anyway, the turn is stopped and the step fails closed.
- Pi may retry a reply that failed with no HTTP status (a dropped
  connection) before any of its text reached the brain. Any other retry is
  stopped: once text has arrived (that text is not taken back), for a busy or
  failing server (the brain retries those once itself, never on top of Pi's
  retries), and from a summary of the turn, so the text of a failed attempt
  never runs twice.
- The reply streams as plain text, so its lines go through the same
  LineParser, safety gate and mode (dry-run, background, drive) as every
  other provider.

Each `stream()` call is one prompt in a fresh Pi session: the brain sends a
fresh system prompt and context every turn, so no history is kept in Pi. One
Pi process is shared per event loop and command line, runs one turn at a time,
is replaced after RECYCLE_AFTER prompts, and is closed after IDLE_CLOSE_S
unused (the next turn starts a new one).
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Sequence

from ..commands import model_space
from ..redact import redact_provider_text
from . import chatgpt
from .base import Frame, Message, ProviderError, StreamTiming, ToolSpec, blip_delay

# Pi's thinking levels, lowest first. "off" unless the spec or pi_thinking says otherwise.
THINKING = ("off", "minimal", "low", "medium", "high", "xhigh", "max")
_PROVIDER_ID = re.compile(r"[a-z0-9][a-z0-9._-]*")  # as Freefall passes it (fullmatch)
_LISTED_PROVIDER = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")  # as Pi prints it: a custom id may have capitals
_MODEL_ID = re.compile(r"(?!-)[^\s\x00-\x1f\x7f]+")  # never read as a flag, one argument
# The only blanks trimmed around a model. Whoever names the company that gets
# the screen (config.pi_recipient, the app's Disclosure.piCompany, the Linux
# client's pi_recipient in disclosure.rs) reads the raw text after `pi:` and
# trims these only, so no other character can make a spec run a provider they
# name by another id.
_SPACE = " \t\r\n"

# Pi's system prompt cannot change after it starts, and the brain's changes
# every turn: this one stays fixed, and each turn's instructions travel in
# the user message (build_message).
PREAMBLE = (
    "You are the planner inside Freefall, an app that operates this computer for its user. Each user message "
    "holds this turn's instructions, then the request, with screenshots. Follow those instructions exactly and "
    "reply only in the format they ask for. You have no tools."
)
RECYCLE_AFTER = 24  # prompts per Pi process; a new one starts for the next turn
HANDSHAKE_S = 15.0  # Pi's start and model check, and each fresh session's
SETTLE_S = 5.0  # what is left of a stopped turn, before the process is replaced
IDLE_CLOSE_S = 600.0  # an unused Pi process (about 100 MiB) is closed; the next turn starts a new one

# What the app shows (protocol/pi-error-cases.json has each as the app gets
# it). Never "401", "403", "api key" or "unauthorized" in Freefall's own
# words: the app reads those as a key to re-enter in Freefall, and Pi's keys
# live in Pi.
NEEDS_MODEL = (
    "Pi needs a model written as provider/model, for example openai-codex/gpt-6-luna "
    "(pi:openai-codex/gpt-6-luna as a brain spec)."
)
INSTALL_HINT = (
    "Pi is not installed on this computer, or Freefall does not trust its file (it must belong to you or root and "
    "not be writable by others). Install it from pi.dev, run pi in a terminal and type /login, or set pi_bin / "
    "FREEFALL_PI_BIN to its full path."
)
NO_OWNERSHIP = (
    "Freefall could not find a trusted Pi CLI because file ownership checks are unavailable on this platform. "
    "Choose another provider."
)
NODE_HINT = "Pi needs Node.js 22.19 or later on this computer."
SIGN_IN_HINT = "In Terminal run pi and type /login."
TOOL_REFUSED = "Pi tried to use a tool, which Freefall does not allow; the step was stopped."
COMPACTED = "Pi ran out of room for this turn and would have planned from a summary; the step was stopped."
SECOND_REPLY = "Pi started a second reply in the same turn, which Freefall does not allow; the step was stopped."
NO_ANSWER = "Pi did not answer within {:.0f} s"  # seconds
TOOK_LONGER = "the Pi turn took longer than {:.0f} s"  # the app reads "took longer" as "The model took too long"


def signed_out_text(provider: str) -> str:
    return f"Pi is not signed in to {provider}, or its sign-in expired or was refused. {SIGN_IN_HINT}"


def not_available(provider: str, model_id: str) -> str:
    """Pi lists only models whose provider it has a sign-in or key for. A
    key that lives only in the user's shell is not one: Freefall runs Pi
    without it."""
    return (
        f"Pi is not signed in to {provider}, or does not know the model {model_id}. In Terminal run pi and type "
        "/login (a key exported only in your shell does not reach Pi when Freefall runs it)."
    )


def no_images(want: str) -> str:
    return f"The Pi model {want} does not take images, so it cannot see the screen."


def usage_limit(provider: str) -> str:
    return f"Your {provider} plan's usage limit is reached (from Pi). Try again later or pick another Pi model."


def bare_model(model: str) -> str:
    """The model part of a spec as the app names it: blanks around it and one
    leading `pi:` (any case: a model written as the whole spec) removed. Only
    one, as every namer removes: a second `pi:` stays, and the provider id it
    leaves (`pi:openai-codex`) is refused."""
    m = model.strip(_SPACE)
    if m[:3].isascii() and m[:3].lower() == "pi:":
        m = m[3:].strip(_SPACE)
    return m


def parse_model(bare: str, thinking: str = "off") -> tuple[str, str, str] | None:
    """`<provider>/<model id>[:<thinking>]` (a `bare_model`, never stripped
    again) -> (provider, model id, thinking level), or None when it is not
    written that way. The model id is everything after the first "/"
    (OpenRouter's hold one too). A last `:<level>` sets the thinking level;
    any other suffix (OpenRouter's `:free`) stays part of the id. Without a
    level, `thinking` applies."""
    provider, sep, model_id = bare.partition("/")
    if not provider.isascii():
        return None  # lowercased, a look-alike letter could become another provider's id
    provider = provider.lower()  # Pi matches provider ids in any case
    head, colon, level = model_id.rpartition(":")
    if colon and level in THINKING:
        model_id, thinking = head, level
    if not sep or not _PROVIDER_ID.fullmatch(provider) or not _MODEL_ID.fullmatch(model_id):
        return None
    return provider, model_id, thinking


def same_provider(got: str, want: str) -> bool:
    """Pi's spelling of a provider id against Freefall's lowercase one: Pi
    takes a custom provider's id in any case and reports it as written."""
    return got.isascii() and got.lower() == want


def model_problem(got_provider: str, got_id: str, provider: str, model_id: str) -> str | None:
    """Why the model Pi holds (or answered with) is not the one Freefall
    asked for, in plain words; None when it is. The id Pi reports is always
    the one it was configured with, never the provider's own model name."""
    if not same_provider(got_provider, provider) or got_id != model_id:
        picked = f"{got_provider}/{got_id}" if got_provider else "no model"
        return f"Pi picked {picked} instead of {provider}/{model_id}; check the model name with pi --list-models."
    return None


def state_problem(state: dict, provider: str, model_id: str) -> str | None:
    """`model_problem` for Pi's answer to `get_state`, plus: the model takes
    images (the planner must see the screen)."""
    model = (state.get("data") or {}).get("model") if state.get("success") else None
    model = model if isinstance(model, dict) else {}
    problem = model_problem(str(model.get("provider") or ""), str(model.get("id") or ""), provider, model_id)
    if problem is None and "image" not in (model.get("input") or []):
        problem = no_images(f"{provider}/{model_id}")
    return problem


def from_pi(text: str, **kw: Any) -> ProviderError:
    """An error in Pi's or its provider's words. Pi keeps the key or
    sign-in, never Freefall, so a 401 or 403 in it never asks to re-enter a
    key in Freefall (base.next_step)."""
    return ProviderError(text, key_in_freefall=False, **kw)


# ------------------------------------------------------------------ finding Pi
def _candidate_dirs(home: Path) -> list[str]:
    """Where `pi` usually lives: Pi's installer links ~/.local/bin/pi to
    ~/.pi/agent/bin; npm and Homebrew put it where the Codex CLI goes.
    Searched before PATH, so an earlier PATH folder cannot shadow it."""
    own = [str(home / ".local/bin"), str(home / ".pi/agent/bin")]
    return own + [d for d in chatgpt._candidate_dirs(home) if d not in own]


def find_pi(config: Any = None, env: dict[str, str] | None = None, home: Path | None = None) -> str | None:
    """Absolute path to the user's Pi CLI, or None. Looks only; never installs.

    An explicit `pi_bin` / FREEFALL_PI_BIN must be an absolute path to a
    trusted executable, and nothing else is tried. Otherwise Pi's own and the
    usual install folders come first, then absolute PATH folders (empty,
    relative and current-folder entries are skipped). Every candidate must
    pass `chatgpt.trusted_executable`. None on a platform without ownership
    checks (Windows)."""
    if chatgpt.ownership_issue():
        return None
    environ = dict(os.environ) if env is None else env
    explicit = (getattr(config, "pi_bin", "") or environ.get("FREEFALL_PI_BIN") or "").strip()
    if explicit:
        p = os.path.expanduser(explicit)
        return chatgpt.trusted_executable(p) if os.path.isabs(p) else None
    seen: set[str] = set()
    for folder in [*_candidate_dirs(home or Path.home()), *chatgpt._path_dirs(environ)]:
        if folder in seen or not chatgpt._safe_owner(Path(folder)):
            continue
        seen.add(folder)
        found = chatgpt.trusted_executable(os.path.join(folder, "pi"))
        if found:
            return found
    return None


# What Pi gets of the brain's environment: the Codex CLI's list, with Pi's
# own folder settings instead of CODEX_HOME, and the extra certificate file
# Node.js reads (behind a proxy that re-signs TLS; a path, never a secret;
# never NODE_OPTIONS, which could load code). Never an API key or a token: Pi
# takes ANTHROPIC_OAUTH_TOKEN and the like as a sign-in.
_ENV_KEEP = (chatgpt._ENV_KEEP - {"CODEX_HOME"}) | {"PI_CODING_AGENT_DIR", "XDG_DATA_HOME", "NODE_EXTRA_CA_CERTS"}
# Pi's own switches: no model catalogue download and no version check at start.
FIXED_ENV = {"PI_OFFLINE": "1", "PI_SKIP_VERSION_CHECK": "1"}


def child_env(pi: str, env: dict[str, str] | None = None, home: Path | None = None) -> dict[str, str]:
    """A trimmed environment for Pi. Pi is a Node.js program
    (`#!/usr/bin/env node`) and an app started from the Finder has no node
    on PATH, so PATH holds the trusted folders node may be in: where `pi` was
    found and where it really lives, the usual install folders, the Node.js
    Pi's installer keeps, and the system folders."""
    environ = dict(os.environ) if env is None else env
    home = home or Path.home()
    out = {k: v for k, v in environ.items() if k in _ENV_KEEP or k.startswith("LC_")}
    out.update(FIXED_ENV)
    data = environ.get("XDG_DATA_HOME") or str(home / ".local/share")
    folders = [
        os.path.dirname(pi),
        os.path.dirname(os.path.realpath(pi)),
        *_candidate_dirs(home),
        os.path.join(data, "pi-node", "current", "bin"),
        *chatgpt._SYSTEM_PATH,
    ]
    path: list[str] = []
    for f in folders:
        if f not in path and os.path.isabs(f) and os.path.isdir(f) and chatgpt._safe_owner(Path(f)):
            path.append(f)
    out["PATH"] = os.pathsep.join(path)
    return out


# Pi's switches for a Freefall turn: nothing that can act, nothing of the
# user's own Pi set-up in the prompt, nothing saved, no network at start.
LOCKDOWN = (
    "--no-session",  # nothing saved in ~/.pi/agent/sessions
    "--no-tools",  # no read, bash, edit or write tool
    "--no-extensions",  # no virtual model, extension tool or dialog (an explicit -e still loads: bridge_args)
    "--no-skills",
    "--no-prompt-templates",
    "--no-themes",
    "--no-context-files",  # no AGENTS.md or CLAUDE.md in the prompt
    "--no-mcp",
    "--offline",  # no model catalogue download or version check
    "--no-approve",  # a working folder's .pi/ settings are ignored
)


BRIDGE = "claude-bridge"  # the provider id of the pi-claude-bridge extension


def bridge_args(env: dict[str, str] | None = None, home: Path | None = None) -> list[str]:
    """`-e <folder>` for the pi-claude-bridge extension when the user
    installed it in Pi, else nothing. It is the one extension Freefall loads:
    it adds models (claude-bridge/...) and runs Claude Code with no tools of
    its own. Same rule as `PiAgent.bridgeArguments` in the app."""
    environ = dict(os.environ) if env is None else env
    agent = environ.get("PI_CODING_AGENT_DIR") or str((home or Path.home()) / ".pi/agent")
    folder = Path(agent).expanduser() / "npm/node_modules/pi-claude-bridge"
    ok = folder.is_absolute() and (folder / "package.json").is_file() and chatgpt._safe_owner(folder)
    return ["-e", str(folder)] if ok else []


def launch_argv(pi: str, provider: str, model_id: str, thinking: str) -> list[str]:
    """The locked-down `pi --mode rpc` command line: LOCKDOWN, the exact
    provider, model and thinking level (never Pi's own defaults), and
    Freefall's system prompt with nothing appended from Pi's folder
    (APPEND_SYSTEM.md). The bridge is loaded only for its own models."""
    extension = bridge_args() if provider == BRIDGE else []
    choice = ["--thinking", thinking, "--provider", provider, "--model", model_id]
    return [
        pi,
        "--mode",
        "rpc",
        *LOCKDOWN,
        *extension,
        *choice,
        "--system-prompt",
        PREAMBLE,
        "--append-system-prompt",
        "",
    ]


# ------------------------------------------------------------ Pi's model table
_TABLE_HEAD = ["provider", "model", "context", "max-out", "thinking", "images"]


def model_rows(text: str) -> list[tuple[str, str, bool]]:
    """(provider, model id, takes images) per row of `pi --list-models`: six
    space-aligned columns, the last two yes or no. Provider ids stay as Pi
    prints them. The header, warnings and "No models available" are not rows."""
    rows = []
    for line in text.splitlines():
        cols = line.split()
        ok = len(cols) == 6 and cols[4] in ("yes", "no") and cols[5] in ("yes", "no")
        if ok and _LISTED_PROVIDER.fullmatch(cols[0]):
            rows.append((cols[0], cols[1], cols[5] == "yes"))
    return rows


def has_table(text: str) -> bool:
    """Pi printed its model table (a table with no rows is still an answer)."""
    return any(line.split() == _TABLE_HEAD for line in text.splitlines())


def usable_models(text: str) -> list[str]:
    """`provider/model` for each row Freefall would use: the model takes
    images (the planner must see the screen)."""
    return [f"{p}/{m}" for p, m, images in model_rows(text) if images]


def listed_problem(rows: list[tuple[str, str, bool]], provider: str, model_id: str) -> str | None:
    """Why Pi's model table says this model cannot plan for Freefall (not
    listed: no sign-in, or no such model; or it takes no images), or None."""
    for p, m, images in rows:
        if same_provider(p, provider) and m == model_id:
            return None if images else no_images(f"{provider}/{model_id}")
    return not_available(provider, model_id)


# ---------------------------------------------------------------------- errors
# Pi's text when a provider answered with an HTTP error: "<status>: <body>".
_LEADING_STATUS = re.compile(r"(\d{3}):\s*(.*)", re.S)
# A status written elsewhere: "503 Service Unavailable", "OpenAI API error (503): ...", "... (429): ...".
_STATUS = re.compile(r"^(\d{3})\b|API error \((\d{3})\)|\((\d{3})\):")
# Words that say Pi has no working sign-in for the provider: none stored, an
# OAuth sign-in it could not refresh, or a key or token the provider refused.
_BAD = r"(?:invalid|expired|revoked|incorrect)"
_KEY = r"(?:keys?|token|credentials?)"
_SIGN_IN_WORDS = re.compile(
    rf"""
    no\ api\ key\ (?:found|for|provided) | did(?:n['\u2019]t|\ not)\ provide\ an\ api\ key | authentication\ failed
    # "Incorrect API key provided", "invalid x-api-key", "invalid authentication credentials"
    | (?<![a-z]) {_BAD}
      (?:[\W_]+ (?:api|x|access|auth|authentication|bearer|oauth|refresh|session|secret|security|your|the|an?))*
      [\W_]+ {_KEY} (?![a-z])
    # "API key not valid", "the security token included in the request is invalid", "token has expired"
    | (?<![a-z]) {_KEY}
      (?:[\W_]+ (?:is|was|has|have|had|been|are|you|provided|entered|supplied|included|in|the|request|now))*
      [\W_]+ (?:{_BAD}|not[\W_]+valid) (?![a-z])
    """,
    re.I | re.X,
)
# A 401 in words, for a text with no status Freefall reads.
_UNAUTHORIZED = re.compile(r"unauthori[sz]ed|status code 401(?!\d)|\bHTTP 401(?!\d)", re.I)
_USAGE_LIMIT = re.compile(r"usage.?limit", re.I)


def _first_part(raw: Any) -> str:
    """Pi's error up to its first blank line, on one line: what follows is
    Pi's own sign-in help, with paths on this computer."""
    return " ".join(str(raw or "").split("\n\n")[0].split())


def http_status(text: str) -> tuple[int | None, str | None]:
    """The HTTP status in Pi's error text ("<status>: <body>", "503 Service
    Unavailable", "<X> API error (<status>): ...", "... (<status>): ..."), or
    None; and the provider's body when Pi wrote it as "<status>: <body>"."""
    lead = _LEADING_STATUS.fullmatch(text)
    if lead:
        return int(lead.group(1)), lead.group(2)
    found = _STATUS.search(text)
    return (int(next(g for g in found.groups() if g)) if found else None), None


def _no_sign_in(text: str, status: int | None) -> bool:
    """Pi has no working sign-in for the provider. The status decides first:
    a 401 always; a 403 only in sign-in words (a moderation flag or a model
    the plan lacks is a refusal, not a sign-in to redo); any other status
    never (a busy or failing server's text may well name a key). Only a text
    with no status is judged by its words."""
    if _USAGE_LIMIT.search(text):
        return False  # a plan's usage limit: that plan is signed in
    if status == 401:
        return True
    if status == 403:
        return bool(_SIGN_IN_WORDS.search(text))
    return status is None and bool(_SIGN_IN_WORDS.search(text) or _UNAUTHORIZED.search(text))


def signed_out(raw: Any) -> bool:
    """Pi's error says it has no working sign-in for the provider (a usage
    limit is not that: the plan is signed in). As `pi_error` reads it."""
    text = _first_part(raw)
    return _no_sign_in(text, http_status(text)[0])


def _message(body: str) -> str:
    """A provider's error body as Pi passed it on: its message (`message` or
    `error.message`) when it is JSON, else the text as it is."""
    try:
        data = json.loads(body)
    except (ValueError, RecursionError):
        return body
    if isinstance(data, list) and data and isinstance(data[0], dict):
        data = data[0]
    if isinstance(data, dict):
        err = data.get("error")
        for found in (data.get("message"), err.get("message") if isinstance(err, dict) else None):
            if isinstance(found, str) and found.strip():
                return found
    return body


def pi_error(provider: str, raw: Any, retry_ms: float | None = None) -> ProviderError:
    """Pi's error in plain words. A plan's usage limit and a missing or
    refused sign-in (`_no_sign_in`: the status first, words only without
    one) get the next step instead of Pi's wording (the app would read a key
    or a 401 in it as a key to re-enter in Freefall). Any other refusal (4xx)
    says the provider refused the request. Anything else keeps Pi's words,
    scrubbed and cut, with the HTTP status they hold, so a busy or failing
    server gets the brain's one retry and its advice. `retry_ms`: Pi would
    have retried after that long (Freefall stopped it): a failure with no
    status then counts as a busy server too."""
    text = _first_part(raw) or "the request failed with no reason given"
    if _USAGE_LIMIT.search(text):
        return from_pi(usage_limit(provider))
    status, body = http_status(text)
    if _no_sign_in(text, status):
        return from_pi(signed_out_text(provider))
    reason = text if body is None else _message(body)
    # Scrubbed before it is cut, so a key a provider echoes is never half left.
    reason = redact_provider_text(" ".join(reason.split()))[:300] or "no reason given"
    if status is not None and 400 <= status < 500 and status not in (408, 429):
        return from_pi(f"Pi: {provider} refused the request ({status}): {reason}", status=status)
    shown = f"Pi: {reason}" if body is None else f"Pi: {status}: {reason}"
    if status is None and retry_ms is not None:
        return from_pi(shown, status=503, retry_after=min(5.0, max(0.0, retry_ms) / 1000))
    return from_pi(shown, status=status)


# Node.js's last line when the program it runs dies of an error nothing
# caught (Pi's RPC mode catches none): "Node.js v22.22.2", after a blank line.
_NODE_FOOTER = re.compile(r"Node\.js v(\d+)\.(\d+)\.\d+\S*")
NODE_MIN = (22, 19)  # the Node.js NODE_HINT asks for


def last_words(lines: Sequence[str]) -> tuple[str, bool]:
    """Pi's last words on stderr: its last 3 non-empty lines without Node.js's
    footer (which would otherwise end every crash's tail), joined by " | "
    and cut to 400 characters; and whether that footer names a Node.js older
    than Pi needs."""
    kept: list[str] = []
    old = False
    for line in lines:
        line = line.strip()
        footer = _NODE_FOOTER.fullmatch(line)
        if footer:
            old = (int(footer[1]), int(footer[2])) < NODE_MIN
        elif line:
            kept.append(line)
    return " | ".join(kept[-3:])[-400:], old


# ------------------------------------------------------------------- transport
class Transport(chatgpt.Transport):
    """One Pi process as JSON records, plus what a stopped turn needs: a write
    that never waits, how the process ended and its last words."""

    def send_nowait(self, msg: dict) -> None:
        raise NotImplementedError

    async def exit_code(self, wait_s: float) -> int | None:
        """The exit code once the process has ended, None if it still runs after `wait_s`."""
        return None

    def stderr_lines(self) -> list[str]:
        """The process's last lines on stderr, oldest first."""
        return []


class PiTransport(chatgpt.ProcessTransport, Transport):
    """Pi in RPC mode on its stdio: records split on LF only (Pi's text can
    hold U+2028), lines up to 32 MiB (each prompt's screenshots come back in
    Pi's events). Pi runs in its own session, so a Ctrl-C in the terminal
    reaches only Freefall, which stops Pi by its pid: stdin closed, then
    SIGTERM, then SIGKILL."""

    _exit_task: asyncio.Task | None = None

    async def start(self) -> None:
        try:
            self.proc = await asyncio.create_subprocess_exec(
                *self.argv,
                cwd=self.cwd,
                env=self.env,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                limit=32 * 1024 * 1024,
                start_new_session=True,
            )
        except OSError as exc:
            raise ProviderError(f"could not start Pi ({exc.strerror or exc})") from exc
        pid = self.proc.pid
        chatgpt._LIVE_PIDS.add(pid)  # stopped when the brain exits, as the Codex CLI is
        self._err_task = asyncio.create_task(self._drain_stderr())

        def forget(task: asyncio.Task) -> None:
            # A Pi that ended on its own (a crash, a kill) is forgotten once it
            # is reaped, even with no turn to notice: its pid may soon be
            # another program's, and the brain's exit handler signals every
            # pid it holds. A watch cancelled because the brain is closing or
            # exiting keeps it.
            if not task.cancelled() and task.exception() is None:
                chatgpt._LIVE_PIDS.discard(pid)

        self._exit_task = asyncio.create_task(self.proc.wait())
        self._exit_task.add_done_callback(forget)

    def _line(self, msg: dict) -> bytes:
        return (json.dumps(msg, separators=(",", ":")) + "\n").encode()

    async def send(self, msg: dict) -> None:
        if not self.proc or not self.proc.stdin or self.proc.stdin.is_closing():
            raise ProviderError("Pi is not running")
        self.proc.stdin.write(self._line(msg))
        try:
            await self.proc.stdin.drain()
        except (BrokenPipeError, ConnectionResetError) as exc:
            raise ProviderError("Pi closed its input") from exc

    def send_nowait(self, msg: dict) -> None:
        if self.proc and self.proc.stdin and not self.proc.stdin.is_closing():
            try:
                self.proc.stdin.write(self._line(msg))
            except (BrokenPipeError, ConnectionResetError):
                pass

    async def exit_code(self, wait_s: float) -> int | None:
        p = self.proc
        if p is None:
            return None
        try:
            async with asyncio.timeout(wait_s):
                await p.wait()
        except TimeoutError:
            return None
        chatgpt._LIVE_PIDS.discard(p.pid)  # gone: its pid may soon be another program's
        if self._err_task:
            await asyncio.wait({self._err_task}, timeout=1)  # its last words
        return p.returncode

    def stderr_lines(self) -> list[str]:
        return list(self._err)

    async def close(self) -> None:
        p = self.proc
        if p is None:
            return
        try:
            if p.returncode is None:
                if p.stdin and not p.stdin.is_closing():
                    p.stdin.close()  # Pi ends when its input does
                if await self.exit_code(2) is None:
                    p.terminate()
                    if await self.exit_code(1) is None:
                        p.kill()
                        await p.wait()
        except ProcessLookupError:
            pass
        finally:
            chatgpt._LIVE_PIDS.discard(p.pid)
            if self._err_task:
                self._err_task.cancel()
            if self._exit_task:
                self._exit_task.cancel()


# ---------------------------------------------------------------------- client
# Ends a stopped turn whose prompt Pi refused: no events follow a refusal.
_REFUSED_PROMPT_SETTLED = {"type": "agent_settled", "synthetic": True}


class PiClient:
    """One Pi process. A command's response comes back by its id; session
    events (one turn's stream) queue up in order. One turn at a time holds
    `lock`; Pi rejects a second prompt while it streams."""

    def __init__(self, transport: Transport):
        self.t = transport
        self.loop = asyncio.get_running_loop()
        self.lock = asyncio.Lock()
        self.events: asyncio.Queue[dict | None] = asyncio.Queue()
        self.closed = False
        self.prompts = 0  # prompts sent to this process
        self.unsettled = False  # a stopped turn may still be running in Pi
        self._next = 0
        self._pending: dict[str, asyncio.Future] = {}
        self._reader: asyncio.Task | None = None
        self._idle: asyncio.TimerHandle | None = None
        self._closing: asyncio.Task | None = None

    def start(self) -> None:
        self._reader = asyncio.create_task(self._read_loop())

    def idle(self) -> None:
        """No turn holds this Pi now: it is closed if none takes it within
        IDLE_CLOSE_S (each process holds about 100 MiB, and a brain can start
        one per model: another model in an MCP task, a structured:pi decider,
        another thinking level). The next turn then starts a new one."""
        if self._idle is not None:
            self._idle.cancel()
        if not self.closed:
            self._idle = self.loop.call_later(IDLE_CLOSE_S, self._close_if_idle)

    def _close_if_idle(self) -> None:
        self._idle = None
        if self.closed or self.lock.locked():
            return  # a turn holds it: the wait starts again when the turn ends
        # Marked at once, so no turn takes it while it closes. What is left
        # of a stopped turn has long ended (or never will): it goes too.
        self.closed = True
        self._closing = self.loop.create_task(self.close())

    async def _read_loop(self) -> None:
        try:
            while (msg := await self.t.recv()) is not None:
                if msg.get("type") != "response":
                    self.events.put_nowait(msg)
                    continue
                # A command sent on the way out (an abort) has no one waiting for its answer.
                fut = self._pending.pop(str(msg.get("id")), None)
                if fut is not None and not fut.done():
                    fut.set_result(msg)
                else:
                    self._unread(msg)
        except ProviderError:
            pass
        finally:
            self.closed = True
            for fut in self._pending.values():
                if not fut.done():
                    fut.set_result(None)
            self._pending.clear()
            self.events.put_nowait(None)

    def _unread(self, msg: dict) -> None:
        """A response its turn was stopped before reading. Pi refusing that
        turn's prompt means no run started: the turn is over."""
        if msg.get("command") == "prompt" and msg.get("success") is False:
            self.events.put_nowait(dict(_REFUSED_PROMPT_SETTLED))

    async def request(self, kind: str, **fields: Any) -> dict:
        """Send one command and wait for Pi's response to it (a refusal,
        `success` false, is returned). Raises when Pi stops first. The caller
        sets the deadline."""
        if self.closed:
            raise await self.stopped()
        self._next += 1
        rid = f"ff{self._next}"
        fut = self.loop.create_future()
        self._pending[rid] = fut
        try:
            await self.t.send({"id": rid, "type": kind, **fields})
            msg = await fut
        except asyncio.CancelledError:
            if fut.done() and not fut.cancelled() and fut.result() is not None:
                self._unread(fut.result())  # answered in the same step the turn was stopped
            raise
        finally:
            self._pending.pop(rid, None)
        if msg is None:
            raise await self.stopped()
        return msg

    def notify(self, kind: str, **fields: Any) -> None:
        """Send a command and wait for nothing, so a stopped turn is never
        held up. Its response, if any, is dropped."""
        if not self.closed:
            self.t.send_nowait({"type": kind, **fields})

    async def stopped(self) -> ProviderError:
        """Why Pi stopped answering, in plain words, once it has exited: no
        Node.js or one too old for Pi, else Pi's last words (`last_words`)."""
        code = await self.t.exit_code(2)
        tail, old_node = last_words(self.t.stderr_lines())
        if code == 127 or old_node or "env: node" in tail:
            return ProviderError(NODE_HINT)
        return from_pi("Pi stopped" + (f": {tail}" if tail else ""))

    async def settle(self, wait_s: float) -> bool:
        """Read past what is left of a stopped turn, up to Pi's agent_settled.
        False when Pi does not get there within `wait_s`, or stops. A run that
        starts meanwhile is stopped again: Pi drops an abort that arrives
        while the prompt is still starting."""
        try:
            async with asyncio.timeout(wait_s):
                while (ev := await self.events.get()) is not None:
                    kind = ev.get("type")
                    if kind == "agent_settled":
                        self.unsettled = False
                        return True
                    if kind in ("agent_start", "turn_start", "message_start"):
                        self.notify("abort")  # nothing to stop is a no-op for Pi
        except TimeoutError:
            pass
        return False

    def discard(self) -> None:
        """Drop queued events: they belong to an earlier turn."""
        while not self.events.empty():
            if self.events.get_nowait() is None:
                self.events.put_nowait(None)  # Pi is gone: the turn must see it
                return

    async def close(self) -> None:
        self.closed = True
        if self._idle is not None:
            self._idle.cancel()
            self._idle = None
        await self.t.close()
        if self._reader:
            self._reader.cancel()


async def handshake(client: PiClient, provider: str, model_id: str) -> None:
    """Before anything about the screen is sent: Pi runs exactly the model
    Freefall asked for (it otherwise takes a near name, a custom model or its
    own default), the model takes images, and Pi is
    signed in to its provider (only those are in its available models)."""
    try:
        async with asyncio.timeout(HANDSHAKE_S):
            problem = state_problem(await client.request("get_state"), provider, model_id)
            if problem:
                raise ProviderError(problem)
            listed = await client.request("get_available_models")
    except TimeoutError as exc:
        raise ProviderError(NO_ANSWER.format(HANDSHAKE_S)) from exc
    models = (listed.get("data") or {}).get("models") if listed.get("success") else None
    for m in models if isinstance(models, list) else []:
        if isinstance(m, dict) and same_provider(str(m.get("provider") or ""), provider) and m.get("id") == model_id:
            return
    raise ProviderError(not_available(provider, model_id))


# One Pi process per command line, on the event loop that started it.
_CLIENTS: dict[tuple[str, ...], PiClient] = {}
_LOCKS: dict[tuple[str, ...], tuple[asyncio.AbstractEventLoop, asyncio.Lock]] = {}


async def shared_client(
    argv: list[str],
    provider: str,
    model_id: str,
    transport_factory: Callable[[list[str]], Transport] | None = None,
) -> PiClient:
    """The Pi process for this command line: reused while it runs, replaced
    after RECYCLE_AFTER prompts when no turn holds it (bounds what Pi keeps,
    such as provider connections), and started and checked when there is none.
    A process that fails the check is closed, never kept: after the user signs
    in with `pi` and /login, the next request starts one that sees it."""
    loop = asyncio.get_running_loop()
    key = tuple(argv)
    if key not in _LOCKS or _LOCKS[key][0] is not loop:
        _LOCKS[key] = (loop, asyncio.Lock())
    async with _LOCKS[key][1]:
        client = _CLIENTS.get(key)
        if client is not None and client.loop is loop:
            if not client.closed and (client.prompts < RECYCLE_AFTER or client.lock.locked()):
                return client
            await client.close()  # it stopped, or had its share of prompts
        transport = transport_factory(argv) if transport_factory else PiTransport(argv, "/", child_env(argv[0]))
        if hasattr(transport, "start"):
            await transport.start()
        client = PiClient(transport)
        client.start()
        try:
            await handshake(client, provider, model_id)
        except BaseException:
            await client.close()
            raise
        _CLIENTS[key] = client
        client.idle()  # a warmed Pi that no turn takes is closed too
        return client


async def close_all() -> None:
    """Stop every Pi process this brain started (tests, the speed bench)."""
    for key, client in list(_CLIENTS.items()):
        _CLIENTS.pop(key, None)
        await client.close()
    _LOCKS.clear()


# -------------------------------------------------------------------- provider
def build_message(messages: Sequence[Message]) -> str:
    """The one user message Pi gets per turn: the planner's system prompt as
    this turn's instructions, then the request. A single request is passed
    as is; several messages are joined as [role] blocks."""
    system = "\n\n".join(m.content for m in messages if m.role == "system" and m.content)
    convo = [m for m in messages if m.role != "system" and m.content]
    if len(convo) == 1:
        text = convo[0].content
    else:
        text = "\n\n".join(f"[{m.role}]\n{m.content}" for m in convo)
    text = text or "Look at the screen and choose the next commands."
    return f"<instructions>\n{system}\n</instructions>\n\n{text}" if system else text


# What an extension shows without asking anything (pi docs, rpc-extension-ui).
# Any other request is a dialog, and fails the step.
_NOTICES = frozenset({"notify", "setStatus", "setWidget", "setTitle", "set_editor_text"})


def _compacts_to_retry(ev: dict) -> bool:
    """Pi summarizes the turn to plan it again (it ran out of room, or cut
    the reply short): the retry would plan from Pi's summary, not from
    Freefall's instructions, and repeat the lines already sent."""
    if ev.get("type") == "compaction_start":
        return ev.get("reason") == "overflow"
    return ev.get("type") == "compaction_end" and ev.get("willRetry") is True


class PiProvider:
    """Plans with a model the user's Pi is signed in to."""

    supports_images = True
    supports_audio_in = False

    def __init__(
        self,
        model: str = "",
        *,
        pi_bin: str | None = None,
        thinking: str = "off",
        argv: list[str] | None = None,
        transport_factory: Callable[[list[str]], Transport] | None = None,
        turn_timeout_s: float = 90.0,
    ):
        self.spec = bare_model(model)
        parsed = parse_model(self.spec, str(thinking or "off").strip().lower())
        self.provider, self.model_id, self.thinking = parsed or ("", "", "off")
        if parsed:
            level = "" if self.thinking == "off" else f":{self.thinking}"
            self.name = f"pi:{self.provider}/{self.model_id}{level}"
        else:
            self.name = f"pi:{self.spec}"
        # Pi reaches many companies' models: Gemini and Qwen ids point on a 0-1000 grid.
        self.coordinate_space = model_space(self.model_id)
        self.pi_bin = pi_bin
        self._argv = argv
        self._factory = transport_factory
        self.turn_timeout_s = turn_timeout_s
        self.timing = StreamTiming()

    def _refusal(self) -> str | None:
        """Why this spec never runs, decided before Pi starts; None when it may."""
        if not self.provider:
            return NEEDS_MODEL
        if self.thinking not in THINKING:
            return f"pi_thinking is {self.thinking!r}; use one of {', '.join(THINKING)}."
        return None

    def _launch(self) -> list[str]:
        if self._argv is None:
            if not self.pi_bin:
                raise ProviderError(NO_OWNERSHIP if chatgpt.ownership_issue() else INSTALL_HINT)
            self._argv = launch_argv(self.pi_bin, self.provider, self.model_id, self.thinking)
        return self._argv

    async def _client(self) -> PiClient:
        refusal = self._refusal()
        if refusal:
            raise ProviderError(refusal)
        return await shared_client(self._launch(), self.provider, self.model_id, self._factory)

    async def warm(self) -> None:
        """Start Pi and check its model now (nothing about the screen is sent),
        so the first request does not wait for it. A failure here changes
        nothing: the first request reports it as before."""
        await self._client()

    async def _take(self) -> PiClient:
        """The shared Pi process, held for this turn and idle: what is left of
        a stopped turn is read to its end first, or the process is replaced."""
        for _ in range(3):
            client = await self._client()
            try:
                async with asyncio.timeout(self.turn_timeout_s):
                    await client.lock.acquire()
            except TimeoutError as exc:
                raise ProviderError(TOOK_LONGER.format(self.turn_timeout_s)) from exc
            try:
                ready = not client.closed and (not client.unsettled or await client.settle(SETTLE_S))
            except BaseException:
                # Stopped while reading past the last turn: the lock is free
                # again, and the next turn reads on from where this one was.
                client.lock.release()
                raise
            if ready:
                client.discard()
                return client
            client.lock.release()
            await client.close()
        raise ProviderError("Pi stopped before it could take the request")

    async def _fresh_session(self, client: PiClient, deadline: float) -> None:
        """A new Pi session: no history, not even a stopped turn's request.
        Pi reloads its models for it, and falls back to its own default when
        the model it ran is gone: it must still hold exactly Freefall's model. Bounded like the
        handshake (and by the turn's `deadline`): a Pi that does not answer
        in time, or fails here, is closed before anything about the screen
        is sent, and the next turn starts and checks a new one."""
        own = asyncio.get_running_loop().time() + HANDSHAKE_S
        try:
            async with asyncio.timeout_at(min(own, deadline)):
                fresh = await client.request("new_session")
                if not fresh.get("success") or (fresh.get("data") or {}).get("cancelled"):
                    raise ProviderError("Pi could not start a fresh session; try again.")
                problem = state_problem(await client.request("get_state"), self.provider, self.model_id)
                if problem:
                    raise ProviderError(problem)
        except Exception as exc:
            await client.close()
            if isinstance(exc, TimeoutError) and own <= deadline:
                raise ProviderError(NO_ANSWER.format(HANDSHAKE_S)) from exc
            raise  # the turn's own deadline: it took longer

    async def stream(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 800,
    ) -> AsyncIterator[str]:
        self.timing = StreamTiming()
        message = build_message(messages)
        # Inline and in memory only: Pi takes the screenshots as base64, never as files.
        pictures = [{"type": "image", "data": f.b64(), "mimeType": f.mime} for f in images]
        client = await self._take()
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.turn_timeout_s
        sent = settled = False
        last: dict = {}
        failed: str | None = None  # why this turn failed, once Pi said so
        retry_ms: float | None = None  # Pi's wait before the retry Freefall stopped
        yielded = False  # some of this turn's text reached the brain
        replies = 0  # assistant replies Pi started in this turn
        retrying = False  # Pi plans the turn again after a failed reply that sent no text
        try:
            if client.prompts:
                await self._fresh_session(client, deadline)
            async with asyncio.timeout_at(deadline):
                client.prompts += 1
                sent = True
                reply = await client.request("prompt", message=message, **({"images": pictures} if pictures else {}))
            if not reply.get("success"):
                settled = True  # refused, so no events follow
                if signed_out(reply.get("error")):
                    await client.close()  # never kept signed out: a new one sees a later /login
                raise pi_error(self.provider, reply.get("error"))
            if (reply.get("data") or {}).get("disposition") != "started":
                raise ProviderError("Pi did not start a reply")
            self.timing.mark_headers()
            # A deadline per read, never around the yield below: that would
            # cancel the brain's own task (see chatgpt.py).
            while True:
                if deadline - loop.time() <= 0:
                    raise TimeoutError
                async with asyncio.timeout_at(deadline):
                    ev = await client.events.get()
                if ev is None:
                    raise await client.stopped()
                kind = str(ev.get("type") or "")
                if kind == "agent_settled":  # Pi does nothing more on its own (agent_end may retry)
                    settled = True
                    break
                if kind == "message_update":
                    update = ev.get("assistantMessageEvent") or {}
                    step = str(update.get("type") or "")
                    delta = update.get("delta")
                    if step == "text_delta" and isinstance(delta, str) and delta and failed is None:
                        self.timing.mark_token()
                        yielded = True
                        yield delta
                    elif step.startswith("toolcall"):
                        raise ProviderError(TOOL_REFUSED)
                elif kind in ("message_start", "message_end"):
                    msg = ev.get("message") or {}
                    if msg.get("role") != "assistant":
                        continue
                    answered = (str(msg.get("provider") or ""), str(msg.get("model") or ""))
                    problem = model_problem(*answered, self.provider, self.model_id)
                    if problem:  # another model answers: this Pi is never asked again
                        client.notify("abort")
                        await client.close()
                        raise ProviderError(problem)
                    if kind == "message_end":
                        last = msg
                        self._count(msg)
                    elif replies and not retrying:
                        # Only Pi's own retry of a reply that sent nothing may follow a reply.
                        if failed is not None:
                            raise pi_error(self.provider, failed, retry_ms)
                        raise ProviderError(SECOND_REPLY)
                    else:
                        replies, retrying = replies + 1, False
                elif kind == "auto_retry_start" and failed is None:
                    error = str(ev.get("errorMessage") or "")
                    status = http_status(_first_part(error))[0]
                    if yielded or status is not None or blip_delay(pi_error(self.provider, error)) is not None:
                        # Pi would plan the turn again after a pause: the text
                        # already sent is not taken back, and a busy or failing
                        # server (an HTTP status, or any failure the brain
                        # retries) gets the brain's own one retry, never on top
                        # of Pi's. The turn has failed: stop the retry and drop
                        # any text before Pi settles.
                        client.notify("abort_retry")
                        failed = error
                        wait = ev.get("delayMs")
                        retry_ms = float(wait) if isinstance(wait, (int, float)) else 1000.0
                    else:
                        # A dropped connection before any text: Pi's retry is the reply.
                        retrying = True
                elif kind in ("compaction_start", "compaction_end") and _compacts_to_retry(ev):
                    raise ProviderError(COMPACTED)
                elif kind == "extension_ui_request" and ev.get("method") in _NOTICES:
                    continue  # words for a person at Pi's own screen (the bridge's plan usage); nothing waits
                elif kind == "extension_ui_request":
                    if ev.get("id"):
                        client.notify("extension_ui_response", id=ev["id"], cancelled=True)
                    raise ProviderError(TOOL_REFUSED)
                elif kind.startswith(("tool_execution", "bash_execution")):
                    raise ProviderError(TOOL_REFUSED)
            if failed is None and last.get("stopReason") in ("error", "aborted"):
                failed = str(last.get("errorMessage") or "")
            if failed is not None:
                if signed_out(failed):
                    await client.close()
                raise pi_error(self.provider, failed, retry_ms)
        except TimeoutError as exc:
            raise ProviderError(TOOK_LONGER.format(self.turn_timeout_s)) from exc
        finally:
            if sent and not settled and not client.closed:
                # Stopped (Esc twice, a new utterance, an error, a refusal):
                # stop Pi too, without waiting. The next turn reads to the end
                # of this one first, or replaces the process.
                client.notify("abort")
                client.unsettled = True
            client.lock.release()
            client.idle()
            self.timing.mark_done()

    def _count(self, msg: dict) -> None:
        usage = msg.get("usage") or {}
        self.timing.input_tokens = usage.get("input", self.timing.input_tokens)
        self.timing.output_tokens = usage.get("output", self.timing.output_tokens)
        if msg.get("stopReason") == "length":
            self.timing.truncated = True  # the last line may be cut: the brain does not run it


def create(model: str, config: Any) -> PiProvider:
    return PiProvider(model, pi_bin=find_pi(config), thinking=getattr(config, "pi_thinking", "off"))
