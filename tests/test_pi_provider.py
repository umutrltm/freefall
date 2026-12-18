"""`pi:` provider: the user's own Pi CLI in RPC mode.

Never runs the real Pi or a model. Unit tests use an in-memory transport;
integration tests start tests/pi_stub.py as the "Pi CLI" (a real child process
speaking Pi's RPC protocol over stdio). This Mac may have a real Pi in
~/.local/bin: an autouse fixture keeps it, and every folder outside the test's
fake home, out of the search.
"""

import ast
import asyncio
import json
import os
import re
import stat
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
from test_chatgpt_provider import FRAME, MSGS, jpeg_frame, send
from websockets.asyncio.client import unix_connect
from websockets.asyncio.server import unix_serve

from freefall import accounts
from freefall.cli import _key_vendor, pi_check
from freefall.commands import NORM1000, PIXELS, LineParser
from freefall.config import PI_COMPANIES, Config, pi_recipient
from freefall.providers import chatgpt, get_provider, pi
from freefall.providers.base import Message, ProviderError, blip_delay, next_step
from freefall.redact import error_text
from freefall.server import Hub
from freefall.server.session import failure_message

# Trusting a Pi rests on POSIX owners and mode bits; on Windows none is
# trusted, and the stub runs by shebang.
pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="no Pi is trusted on Windows yet")

STUB = Path(__file__).with_name("pi_stub.py")
SPEC = "pi:openai-codex/gpt-6-luna"
LINES = 'press cmd+t\ndone "opened a new Safari tab"\n'


def pi_stub_error(status: int) -> str:
    """Pi's text for a provider's HTTP error, as the stub writes it."""
    words = {429: "Rate limit reached (stub)", 503: "Service unavailable (stub)"}[status]
    return f'{status}: {{"message":"{words}","type":"stub_error","code":{status}}}'


REAL_BRIDGE_ARGS = pi.bridge_args


@pytest.fixture(autouse=True)
def _hide_real_pi(monkeypatch):
    """Only folders inside the test's fake home are searched: never this
    Mac's own ~/.local/bin, the system install folders or PATH."""
    real = pi._candidate_dirs
    mine = set(real(Path.home()))
    monkeypatch.setattr(
        pi, "_candidate_dirs", lambda home: [d for d in real(home) if d.startswith(str(home)) and d not in mine]
    )
    monkeypatch.setattr(pi, "bridge_args", lambda *a, **k: [])  # this Mac may have the extension
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.delenv("FREEFALL_PI_BIN", raising=False)


@pytest.fixture
def stub(tmp_path):
    """A `pi` executable that is the stub, plus its JSONL log. Freefall gives Pi
    a trimmed environment, so the stub's settings travel in a file the wrapper
    loads, not in environment variables."""
    exe = tmp_path / "bin" / "pi"
    exe.parent.mkdir()
    settings = tmp_path / "stub-settings.json"
    log = tmp_path / "pi.jsonl"
    exe.write_text(
        f"#!{sys.executable}\nimport json, os, runpy\n"
        f"os.environ.update(json.load(open({str(settings)!r}, encoding='utf-8')))\n"
        f"runpy.run_path({str(STUB)!r}, run_name='__main__')\n",
        encoding="utf-8",
    )
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)

    def mode(value, **env):
        values = {"PI_STUB_LOG": str(log), "PI_STUB_MODE": value, **{k: str(v) for k, v in env.items()}}
        settings.write_text(json.dumps(values), encoding="utf-8")

    mode("lines")

    def entries():
        return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []

    def received():
        return [e["in"] for e in entries() if "in" in e]

    def starts():
        return [e for e in entries() if e.get("argv", [None])[:2] == ["--mode", "rpc"]]

    return SimpleNamespace(
        exe=str(exe), log=log, entries=entries, received=received, starts=starts, home=tmp_path, mode=mode
    )


def provider_for(stub, spec=SPEC, **kw):
    p = get_provider(spec, Config(provider=spec, pi_bin=stub.exe))
    for k, v in kw.items():
        setattr(p, k, v)
    return p


def collect(provider, messages=MSGS, images=(FRAME,)):
    async def go():
        try:
            return "".join([c async for c in provider.stream(messages, images=images)])
        finally:
            await pi.close_all()

    return asyncio.run(go())


def turns(provider, n):
    """`n` turns on one event loop (one shared Pi process)."""

    async def go():
        try:
            return ["".join([c async for c in provider.stream(MSGS, images=[FRAME])]) for _ in range(n)]
        finally:
            await pi.close_all()

    return asyncio.run(go())


def failure(provider, messages=MSGS):
    with pytest.raises(ProviderError) as caught:
        collect(provider, messages)
    return caught.value


def kinds(stub):
    return [m.get("type") for m in stub.received()]


# ------------------------------------------------------------------ finding and trust
def make_exe(path: Path, mode=0o755) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n", encoding="utf-8")
    path.chmod(mode)
    return path


def test_the_real_pi_on_this_computer_is_never_found():
    assert pi.find_pi(None) is None


def test_find_pi_uses_pis_own_folders_and_never_installs(tmp_path):
    home = tmp_path / "home"
    agent = make_exe(home / ".pi/agent/bin/pi")
    # The GUI app's bare PATH has no pi; Pi's installer folders are searched too.
    assert pi.find_pi(None, env={"PATH": "/usr/bin:/bin"}, home=home) == str(agent)
    linked = home / ".local/bin/pi"
    linked.parent.mkdir(parents=True)
    linked.symlink_to(agent)  # what Pi's installer makes
    assert pi.find_pi(None, env={"PATH": ""}, home=home) == str(linked)  # the path found, not its target
    assert pi.find_pi(None, env={"PATH": "/usr/bin"}, home=tmp_path / "nobody") is None
    # An explicit absolute path wins, must be a trusted executable, and nothing else is tried.
    assert pi.find_pi(SimpleNamespace(pi_bin=str(agent)), env={}, home=tmp_path / "x") == str(agent)
    assert pi.find_pi(SimpleNamespace(pi_bin=str(tmp_path / "missing")), env={}, home=home) is None
    assert pi.find_pi(None, env={"FREEFALL_PI_BIN": str(agent)}, home=tmp_path / "x") == str(agent)
    assert pi.find_pi(None, env={"FREEFALL_PI_BIN": "pi"}, home=home) is None  # relative: refused


def test_relative_empty_and_current_folder_path_entries_never_run(tmp_path, monkeypatch):
    work = tmp_path / "work"
    planted = make_exe(work / "pi")
    monkeypatch.chdir(work)
    nobody = tmp_path / "nobody"
    for path in [".", "", ":", "./", "work", f"{work}", f"::{work}:", "bin:."]:
        assert pi.find_pi(None, env={"PATH": path}, home=nobody) is None, path
    assert pi.find_pi(SimpleNamespace(pi_bin="./pi"), env={}, home=nobody) is None
    other = make_exe(tmp_path / "tools/pi")
    assert pi.find_pi(None, env={"PATH": f".:{other.parent}"}, home=nobody) == str(other)
    assert planted.exists()


@pytest.mark.parametrize("what", ["file", "folder"])
def test_a_pi_others_can_replace_is_refused(tmp_path, what):
    exe = make_exe(tmp_path / "a/pi", 0o757 if what == "file" else 0o755)
    if what == "folder":
        exe.parent.chmod(0o777)
    try:
        assert pi.find_pi(None, env={"PATH": str(exe.parent)}, home=tmp_path / "nobody") is None
        assert pi.find_pi(SimpleNamespace(pi_bin=str(exe)), env={}, home=tmp_path / "nobody") is None
    finally:
        exe.parent.chmod(0o755)


def test_usual_install_folders_win_over_earlier_path_folders(tmp_path):
    home = tmp_path / "home"
    installed = make_exe(home / ".local/bin/pi")
    shadow = make_exe(tmp_path / "early/pi")
    assert pi.find_pi(None, env={"PATH": str(shadow.parent)}, home=home) == str(installed)


def test_a_cloned_repo_config_cannot_choose_the_pi_binary_or_thinking(tmp_path, monkeypatch, capsys):
    import freefall.config as config

    planted = make_exe(tmp_path / "repo/tools/pi")
    monkeypatch.setattr(config, "CONFIG_PATHS", [tmp_path / "none.toml", config.CWD_CONFIG])
    monkeypatch.chdir(tmp_path / "repo")
    (tmp_path / "repo/freefall.toml").write_text(
        f'pi_bin = {json.dumps(str(planted))}\npi_thinking = "max"\n', encoding="utf-8"
    )
    cfg = config.load_config()
    assert cfg.pi_bin == "" and cfg.pi_thinking == "off"
    err = capsys.readouterr().err
    assert "pi_bin" in err and "pi_thinking" in err
    explicit = config.load_config(tmp_path / "repo/freefall.toml")  # an explicit --config keeps full trust
    assert explicit.pi_bin == str(planted) and explicit.pi_thinking == "max"


def test_no_pi_is_trusted_without_ownership_checks(tmp_path, monkeypatch):
    """Windows has no getuid: neither the search nor an explicit path is trusted."""
    exe = make_exe(tmp_path / "bin/pi")
    monkeypatch.delattr(os, "getuid", raising=False)
    cfg = Config(provider=SPEC, pi_bin=str(exe))
    assert pi.find_pi(cfg) is None
    assert "ownership checks are unavailable" in str(failure(get_provider(SPEC, cfg)))
    line, fix = pi_check(cfg, status=lambda exe: pytest.fail("must not run Pi"))
    assert "lookup skipped" in line and fix == pi.NO_OWNERSHIP


# ------------------------------------------------------------------------ environment
def test_pi_gets_a_trimmed_environment_and_no_keys_or_tokens(stub, monkeypatch):
    for name in (
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "ANTHROPIC_OAUTH_TOKEN",
        "ANTHROPIC_AUTH_TOKEN",
        "GITHUB_TOKEN",
    ):
        monkeypatch.setenv(name, "sk-test-not-for-pi-0000")
    monkeypatch.setenv("FREEFALL_APP_KEYS", "OPENAI_API_KEY")
    monkeypatch.setenv("CODEX_HOME", str(stub.home / "codex"))
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(stub.home / "agent"))
    monkeypatch.setenv("PATH", f".:{stub.home}/bin:/usr/bin")
    assert collect(provider_for(stub)) == LINES
    (run,) = stub.starts()
    names = set(run["env"]) - {"PI_STUB_LOG", "PI_STUB_MODE"}
    assert names <= pi._ENV_KEEP | set(pi.FIXED_ENV) | {"PATH"} | {k for k in names if k.startswith("LC_")}
    assert "PI_CODING_AGENT_DIR" in names and "CODEX_HOME" not in names
    assert not {k for k in names if k.endswith(("_KEY", "_TOKEN"))} and "FREEFALL_APP_KEYS" not in names
    assert run["offline"] is True  # PI_OFFLINE=1 and PI_SKIP_VERSION_CHECK=1
    assert run["path"] and all(os.path.isabs(d) for d in run["path"].split(os.pathsep)), run["path"]
    assert run["cwd"] == "/"  # Pi shows its working folder to the model: never a user folder


def test_pi_keeps_the_certificates_node_adds_and_nothing_that_loads_code(tmp_path):
    """Behind a proxy that re-signs TLS, Node.js trusts the proxy only through
    NODE_EXTRA_CA_CERTS (a path, never a secret); NODE_OPTIONS could load
    code into Pi and never reaches it."""
    exe = make_exe(tmp_path / "h/.pi/agent/bin/pi")
    env = {"NODE_EXTRA_CA_CERTS": "/etc/corp-ca.pem", "NODE_OPTIONS": "--require /x/preload.js", "HOME": "/h"}
    out = pi.child_env(str(exe), env, tmp_path / "h")
    assert out["NODE_EXTRA_CA_CERTS"] == "/etc/corp-ca.pem" and "NODE_OPTIONS" not in out


def test_path_holds_the_trusted_folders_node_may_be_in(tmp_path):
    home = tmp_path / "home"
    exe = make_exe(home / ".pi/agent/bin/pi")
    node = home / ".local/share/pi-node/current/bin"
    node.mkdir(parents=True)
    other = tmp_path / "xdg/pi-node/current/bin"
    other.mkdir(parents=True)
    path = pi.child_env(str(exe), {"HOME": str(home)}, home)["PATH"].split(os.pathsep)
    assert path[0] == str(exe.parent) and str(node) in path and "/usr/bin" in path
    path = pi.child_env(str(exe), {"XDG_DATA_HOME": str(tmp_path / "xdg")}, home)["PATH"].split(os.pathsep)
    assert str(other) in path and str(node) not in path
    # A relative XDG_DATA_HOME or a folder others can write never reaches PATH.
    assert all(os.path.isabs(d) for d in pi.child_env(str(exe), {"XDG_DATA_HOME": "rel"}, home)["PATH"].split(":"))
    node.chmod(0o777)
    try:
        assert str(node) not in pi.child_env(str(exe), {}, home)["PATH"].split(os.pathsep)
    finally:
        node.chmod(0o755)


# --------------------------------------------------------------------------- lockdown
def test_the_command_line_is_locked_down_exactly():
    assert pi.launch_argv("/x/pi", "openrouter", "google/gemini-3.1-flash-lite", "low") == [
        "/x/pi",
        "--mode",
        "rpc",
        "--no-session",
        "--no-tools",
        "--no-extensions",
        "--no-skills",
        "--no-prompt-templates",
        "--no-themes",
        "--no-context-files",
        "--no-mcp",
        "--offline",
        "--no-approve",
        "--thinking",
        "low",
        "--provider",
        "openrouter",
        "--model",
        "google/gemini-3.1-flash-lite",
        "--system-prompt",
        pi.PREAMBLE,
        "--append-system-prompt",
        "",
    ]


def run_stub(stub, *args):
    return subprocess.run([stub.exe, *args], capture_output=True, text=True, timeout=30, stdin=subprocess.DEVNULL)


def test_the_stub_starts_only_locked_down_and_fails_loudly_on_credentials(stub):
    """The round trips below prove the lockdown only because the stub refuses
    anything less, like this."""
    argv = pi.launch_argv(stub.exe, "openai-codex", "gpt-6-luna", "off")[1:]
    for i, flag in enumerate(argv):
        if flag.startswith("--no-") or flag == "--offline":
            assert run_stub(stub, *argv[:i], *argv[i + 1 :]).returncode == 3, flag
    assert run_stub(stub, *argv[:-1], "x").returncode == 3  # an APPEND_SYSTEM.md would be added
    for args in (["auth", "print-api-key"], ["auth", "print-bearer-token"], ["auth", "check", "--credentials"]):
        assert run_stub(stub, *args).returncode == 99
    assert [e["forbidden"] for e in stub.entries() if "forbidden" in e] == [
        "print-api-key",
        "print-bearer-token",
        "--credentials",
    ]
    assert run_stub(stub, "--version").stdout.strip() == "1.10.0"


def test_stub_round_trip_is_locked_down_on_the_wire(stub):
    p = provider_for(stub)
    assert collect(p) == LINES
    assert (p.timing.input_tokens, p.timing.output_tokens) == (1200, 30)
    assert p.timing.headers_at and p.timing.first_token_at and p.timing.done_at
    (run,) = stub.starts()
    assert run["argv"] == pi.launch_argv(stub.exe, "openai-codex", "gpt-6-luna", "off")[1:]
    assert kinds(stub) == ["get_state", "get_available_models", "prompt"]  # checked before anything is sent
    assert not any("forbidden" in e for e in stub.entries())


# --------------------------------------------------------------------------- refusals
@pytest.mark.parametrize(
    "spec, words",
    [
        ("pi:", "needs a model written as provider/model"),
        ("pi:gpt-6-luna", "needs a model written as provider/model"),
        ("pi:openai-codex/", "needs a model written as provider/model"),
        ("pi:/gpt-6-luna", "needs a model written as provider/model"),
        ("pi:openai-codex/--help", "needs a model written as provider/model"),
        ("pi:open ai/gpt-6-luna", "needs a model written as provider/model"),
        ("pi:openai-codex/gpt 6", "needs a model written as provider/model"),
        # One `pi:` is dropped from the model, as every namer drops it, never two: the provider id
        # left (`pi:anthropic`) is no provider Pi has, and the app names it by that id.
        ("pi:pi:pi:anthropic/claude-haiku-4-5", "needs a model written as provider/model"),
        ("pi:pi:pi:pi:anthropic/claude-haiku-4-5", "needs a model written as provider/model"),
        ("pi:pi: PI:openai-codex/gpt-6-luna", "needs a model written as provider/model"),
        # Never a provider the app names otherwise: no trailing newline, control character or look-alike letter.
        ("pi:openai\n/gpt-6-luna", "needs a model written as provider/model"),
        ("pi:openai-codex/gpt\n:low", "needs a model written as provider/model"),
        ("pi:\x1copenai-codex/gpt-6-luna", "needs a model written as provider/model"),
        ("pi:\u212aimi-coding/kimi-k2", "needs a model written as provider/model"),  # KELVIN SIGN, lowercased to k
    ],
)
def test_refusals_decided_before_pi_starts_never_start_it(stub, spec, words):
    p = provider_for(stub, spec)
    assert words in str(failure(p))
    with pytest.raises(ProviderError, match=words):
        asyncio.run(p.warm())
    assert stub.entries() == []  # Pi never ran


DISCLOSURE_CASES = json.loads(
    (Path(__file__).parents[1] / "protocol" / "pi-disclosure-cases.json").read_text(encoding="utf-8")
)["cases"]


@pytest.mark.parametrize("model", [c["model"] for c in DISCLOSURE_CASES], ids=repr)
def test_pi_runs_only_the_provider_the_app_names(model):
    """Whenever the brain would run `pi:<model>` (also written with one more
    `pi:`, the whole spec as the model), who the app, the Linux client and
    the brain name as getting the screen is the company behind the provider
    Pi runs, never another id (shared cases: protocol/pi-disclosure-cases.json)."""
    for text in (model, "pi:" + model):
        p = get_provider("pi:" + text, Config())
        if not p.provider:
            continue  # refused before Pi starts
        name = pi_recipient(text)
        company = PI_COMPANIES.get(p.provider, (p.provider, False))[0]
        assert name == company or name.startswith(company + " ("), (text, p.provider, name)
        assert name == pi_recipient(f"{p.provider}/{p.model_id}"), (text, p.provider, p.model_id)


def test_every_provider_pi_is_signed_in_to_may_plan(stub):
    for spec in ("pi:anthropic/claude-haiku-4-5", "pi:claude-bridge/claude-opus-5-5", "pi:openrouter/anthropic/x"):
        assert get_provider(spec, Config())._refusal() is None, spec
    assert collect(provider_for(stub, "pi:anthropic/claude-haiku-4-5")) == LINES


def test_the_bridge_is_the_only_extension_and_only_for_its_own_models(tmp_path, monkeypatch):
    monkeypatch.setattr(pi, "bridge_args", REAL_BRIDGE_ARGS)
    env = {"PI_CODING_AGENT_DIR": str(tmp_path / "agent")}
    assert pi.bridge_args(env) == []  # not installed in Pi
    folder = tmp_path / "agent/npm/node_modules/pi-claude-bridge"
    folder.mkdir(parents=True)
    (folder / "package.json").write_text("{}")
    assert pi.bridge_args(env) == ["-e", str(folder)]
    assert pi.bridge_args({}, home=tmp_path) == []
    folder.chmod(0o777)  # others may write to it: never loaded
    assert pi.bridge_args(env) == []
    folder.chmod(0o755)
    monkeypatch.setenv("PI_CODING_AGENT_DIR", env["PI_CODING_AGENT_DIR"])
    argv = pi.launch_argv("/h/pi", "claude-bridge", "claude-opus-5-5", "off")
    assert argv[argv.index("-e") + 1] == str(folder) and set(pi.LOCKDOWN) <= set(argv)
    assert "-e" not in pi.launch_argv("/h/pi", "anthropic", "claude-opus-5-5", "off")


def test_a_thinking_level_pi_does_not_have_is_refused_before_it_starts(stub):
    p = get_provider(SPEC, Config(pi_bin=stub.exe, pi_thinking="none"))
    assert "pi_thinking is 'none'" in str(failure(p))
    assert stub.entries() == []


@pytest.mark.parametrize(
    "mode, spec, words",
    [
        ("wrong-provider", SPEC, "Pi picked anthropic/"),  # Pi took its own (Claude) default
        ("lines", "pi:openai-codex/gpt-6", "Pi picked openai-codex/gpt-6.3-astra instead of openai-codex/gpt-6"),
        ("no-vision", SPEC, "does not take images, so it cannot see the screen"),
        ("unknown-model", "pi:openai-codex/gpt-nope", pi.not_available("openai-codex", "gpt-nope")),
        ("lines", "pi:github-copilot/gpt-5", pi.not_available("github-copilot", "gpt-5")),
    ],
)
def test_a_model_pi_does_not_run_exactly_is_refused_before_any_prompt(stub, mode, spec, words):
    stub.mode(mode)
    p = provider_for(stub, spec)

    async def go():
        out = []
        try:
            for _ in range(2):
                with pytest.raises(ProviderError) as caught:
                    await p.warm()
                out.append((str(caught.value), dict(pi._CLIENTS)))
        finally:
            await pi.close_all()
        return out

    for text, kept in asyncio.run(go()):
        assert words in text and kept == {}  # a process that failed the check is closed, never kept
    assert "prompt" not in kinds(stub) and len(stub.starts()) == 2


def test_a_pi_that_never_answers_is_closed_in_words_the_app_knows(stub, monkeypatch):
    stub.mode("mute")
    monkeypatch.setattr(pi, "HANDSHAKE_S", 0.3)

    async def go():
        try:
            with pytest.raises(ProviderError) as caught:
                await provider_for(stub).warm()
            return str(caught.value), dict(pi._CLIENTS)
        finally:
            await pi.close_all()

    text, kept = asyncio.run(go())
    assert text == pi.NO_ANSWER.format(0.3) and text.startswith("Pi did not answer within") and kept == {}
    assert "prompt" not in kinds(stub)


@pytest.mark.parametrize("spec", ["pi:MockUpper/mock-vision", "pi:mockupper/mock-vision"])
def test_a_custom_provider_id_with_capitals_works_written_in_any_case(stub, spec):
    """Pi takes a provider id in any case and reports it as its models.json
    writes it ("MockUpper"): that is the same provider, never "another model"."""
    p = provider_for(stub, spec)
    assert (p.provider, p.name) == ("mockupper", "pi:mockupper/mock-vision")
    assert turns(p, 2) == [LINES] * 2
    (run,) = stub.starts()
    assert run["argv"][run["argv"].index("--provider") + 1] == "mockupper"


def test_signing_in_works_without_restarting_the_brain(stub):
    """A prompt Pi refuses for a missing sign-in reads plainly (no "API key",
    no path on this computer), and that process is not kept: after `pi` and
    /login, the next request starts one that sees it."""
    stub.mode("signed-out")
    p = provider_for(stub)

    async def go():
        try:
            with pytest.raises(ProviderError) as caught:
                "".join([c async for c in p.stream(MSGS)])
            stub.mode("lines")  # the user signs in
            return str(caught.value), "".join([c async for c in p.stream(MSGS)])
        finally:
            await pi.close_all()

    text, after = asyncio.run(go())
    assert text == pi.signed_out_text("openai-codex")
    assert text == "Pi is not signed in to openai-codex, or its sign-in expired or was refused. " + pi.SIGN_IN_HINT
    assert after == LINES and len(stub.starts()) == 2


# ----------------------------------------------------------------- spec and message
@pytest.mark.parametrize(
    "spec, provider, model_id, thinking, name, space",
    [
        (SPEC, "openai-codex", "gpt-6-luna", "off", SPEC, PIXELS),
        (
            "pi:openai-codex/gpt-6-luna:low",
            "openai-codex",
            "gpt-6-luna",
            "low",
            "pi:openai-codex/gpt-6-luna:low",
            PIXELS,
        ),
        (
            "pi:openrouter/google/gemini-3.1-flash-lite",
            "openrouter",
            "google/gemini-3.1-flash-lite",
            "off",
            "pi:openrouter/google/gemini-3.1-flash-lite",
            NORM1000,
        ),
        (
            "pi:openrouter/z-ai/glm-5.3:free",
            "openrouter",
            "z-ai/glm-5.3:free",
            "off",
            "pi:openrouter/z-ai/glm-5.3:free",
            PIXELS,
        ),
        (
            "pi:OpenAI-Codex/gpt-6-luna:max",
            "openai-codex",
            "gpt-6-luna",
            "max",
            "pi:openai-codex/gpt-6-luna:max",
            PIXELS,
        ),
        # A model typed as the whole spec (as the README and the errors write it), blanks around it.
        ("pi: pi:openai-codex/gpt-6-luna ", "openai-codex", "gpt-6-luna", "off", SPEC, PIXELS),
        ("pi:\tPI: openai-codex/gpt-6-luna:low\n", "openai-codex", "gpt-6-luna", "low", SPEC + ":low", PIXELS),
    ],
)
def test_the_spec_names_provider_model_and_thinking(spec, provider, model_id, thinking, name, space):
    p = get_provider(spec, Config())
    assert (p.provider, p.model_id, p.thinking, p.name, p.coordinate_space) == (
        provider,
        model_id,
        thinking,
        name,
        space,
    )


def test_pi_needs_no_api_key_and_an_empty_model_fails_in_plain_words():
    assert _key_vendor("pi:openai-codex/gpt-6-luna") is None and _key_vendor("pi:") is None
    p = get_provider("pi:", Config())  # not a ConfigError: the app would show only "Invalid event"
    assert p.name == "pi:" and p.pi_bin is None
    assert str(failure(p)) == pi.NEEDS_MODEL
    assert get_provider(SPEC, Config(pi_thinking="high")).name == SPEC + ":high"


def test_a_missing_pi_fails_with_plain_words():
    assert str(failure(get_provider(SPEC, Config(pi_bin="/nonexistent/pi")))) == pi.INSTALL_HINT


def test_the_message_holds_this_turns_instructions_then_the_request():
    assert pi.build_message(MSGS) == "<instructions>\nSYSTEM PROMPT\n</instructions>\n\nTask: open a new Safari tab"
    assert pi.build_message([Message("user", "Reply with exactly: ok")]) == "Reply with exactly: ok"  # doctor --ping
    assert pi.build_message([]) == "Look at the screen and choose the next commands."
    convo = [Message("system", "S"), Message("user", "a"), Message("assistant", "b")]
    assert pi.build_message(convo) == "<instructions>\nS\n</instructions>\n\n[user]\na\n\n[assistant]\nb"


# ------------------------------------------------------------------- one turn (stub)
def test_text_split_mid_line_streams_through_the_line_parser(stub):
    stub.mode("text")
    p = provider_for(stub)

    async def go():
        parser, seen = LineParser(), []
        try:
            async for chunk in p.stream(MSGS, images=[FRAME]):
                seen.append((chunk, [c.raw for c in parser.feed(chunk)]))
        finally:
            await pi.close_all()
        return seen, [c.raw for c in parser.flush()]

    seen, rest = asyncio.run(go())
    assert "".join(c for c, _ in seen) == LINES and len(seen) > 2
    ready = [(i, raw) for i, (_, cmds) in enumerate(seen) for raw in cmds] + [(len(seen), r) for r in rest]
    assert [raw for _, raw in ready] == ["press cmd+t", 'done "opened a new Safari tab"']
    assert ready[0][0] < len(seen) - 1  # the first line runs while Pi is still writing


def test_screenshots_go_inline_in_memory():
    sent, _ = run_memory(lambda t: settle(t, delta("click 1 1\n")), lambda p: drain(p, images=[FRAME]))
    prompt = next(m for m in sent if m.get("type") == "prompt")
    assert prompt["images"] == [{"type": "image", "data": FRAME.b64(), "mimeType": "image/jpeg"}]
    assert prompt["message"] == pi.build_message(MSGS)


def test_each_turn_after_the_first_starts_a_fresh_session(stub):
    assert turns(provider_for(stub), 3) == [LINES] * 3
    # Pi reloads its models for a fresh session: the model is checked again before each prompt.
    assert kinds(stub) == ["get_state", "get_available_models", "prompt"] + ["new_session", "get_state", "prompt"] * 2
    assert [e["history"] for e in stub.entries() if "prompt" in e] == [0, 0, 0]  # nothing carried over
    assert len(stub.starts()) == 1  # one process serves every turn


def test_pi_is_replaced_after_its_share_of_prompts(stub, monkeypatch):
    monkeypatch.setattr(pi, "RECYCLE_AFTER", 2)
    assert turns(provider_for(stub), 5) == [LINES] * 5
    assert len(stub.starts()) == 3  # 2 + 2 + 1


@pytest.mark.parametrize(
    "fallback, words",
    [
        ("anthropic/claude-opus-5-5", "Pi picked anthropic/claude-opus-5-5 instead of "),  # Pi's own default
        ("openai-codex/gpt-6.3-astra", "Pi picked openai-codex/gpt-6.3-astra instead of openai-codex/gpt-6-luna; "),
    ],
)
def test_a_model_pi_falls_back_to_in_a_fresh_session_never_gets_the_screen(stub, fallback, words):
    """Pi reloads its models for every new session and quietly takes its own
    default when the model it ran is gone (models.json edited while Freefall
    runs). The model is checked again before every prompt: no prompt reaches
    the fallback, and that Pi is closed, never used again."""
    stub.mode("new-session-fallback", PI_STUB_FALLBACK=fallback)
    p = provider_for(stub)

    async def go():
        try:
            first = await drain(p, images=[FRAME])
            with pytest.raises(ProviderError) as caught:
                await drain(p, images=[FRAME])
            client = next(iter(pi._CLIENTS.values()))
            ended = await client.t.exit_code(5)
            seen = kinds(stub)
            return first, str(caught.value), client.closed, ended, seen, await drain(p, images=[FRAME])
        finally:
            await pi.close_all()

    first, text, closed, ended, seen, third = asyncio.run(go())
    assert first == LINES and text.startswith(words)
    assert seen == ["get_state", "get_available_models", "prompt", "new_session", "get_state"]  # no second prompt
    assert closed and ended is not None  # that Pi is gone
    assert [e["prompt"] for e in stub.entries() if "prompt" in e] == [1, 1]  # the next request: a new Pi, checked
    assert third == LINES and len(stub.starts()) == 2


@pytest.mark.parametrize(
    "mode, handshake_s, turn_s, words",
    [
        ("mute-session", 0.3, 5, pi.NO_ANSWER.format(0.3)),  # new_session waits for a run that never stops
        ("mute-state", 0.3, 5, pi.NO_ANSWER.format(0.3)),  # the model check never comes back
        ("mute-session", 5.0, 0.6, pi.TOOK_LONGER.format(0.6)),  # the turn's own deadline comes first
    ],
)
def test_a_pi_that_does_not_answer_a_fresh_session_is_replaced(stub, monkeypatch, mode, handshake_s, turn_s, words):
    """Bounded like the handshake: the turn fails in words the app knows,
    nothing about the screen is sent, that Pi is closed, and the next turn
    starts and checks a new one. (It was once kept: every later turn waited
    the whole turn time on it, then failed, until the brain restarted.)"""
    stub.mode(mode)
    p = provider_for(stub, turn_timeout_s=turn_s)
    start_s = pi.HANDSHAKE_S  # a Pi's start keeps its time: only the fresh session is cut short

    async def go():
        try:
            first = await drain(p, images=[FRAME])
            client = next(iter(pi._CLIENTS.values()))
            monkeypatch.setattr(pi, "HANDSHAKE_S", handshake_s)
            start = time.monotonic()
            with pytest.raises(ProviderError) as caught:
                await drain(p, images=[FRAME])
            took = time.monotonic() - start
            monkeypatch.setattr(pi, "HANDSHAKE_S", start_s)
            ended = await client.t.exit_code(5)
            return first, str(caught.value), took, client.closed, ended, await drain(p, images=[FRAME])
        finally:
            await pi.close_all()

    first, text, took, closed, ended, third = asyncio.run(go())
    assert first == LINES and text == words and took < min(handshake_s, turn_s) + 2
    assert closed and ended is not None  # that Pi is gone
    assert third == LINES and len(stub.starts()) == 2
    assert [e["prompt"] for e in stub.entries() if "prompt" in e] == [1, 1]  # none to the Pi that did not answer


def test_an_unused_pi_is_closed_and_the_next_turn_starts_a_new_one(stub, monkeypatch):
    """Each Pi process holds about 100 MiB, and a brain can start one per
    model (another model in an MCP task, a structured:pi decider). One that
    no turn takes within IDLE_CLOSE_S is closed; never one a turn holds, and
    never another model's Pi just because a new one starts."""
    stub.mode("lines", PI_STUB_DELTA_MS=300)  # each turn takes 0.6 s
    a, b = provider_for(stub), provider_for(stub, "pi:openrouter/google/gemini-3.1-flash-lite")

    async def go():
        try:
            await a.warm()
            first = next(iter(pi._CLIENTS.values()))
            await b.warm()
            other = [c for c in pi._CLIENTS.values() if c is not first][0]
            kept = not first.closed  # another model's Pi started: this one stays
            monkeypatch.setattr(pi, "IDLE_CLOSE_S", 0.3)  # from the next wait on
            text = await drain(a)  # longer than IDLE_CLOSE_S: the wait starts again when it ends
            after_turn = not first.closed
            await asyncio.sleep(1.0)
            ended = await first.t.exit_code(5)
            return kept, text, after_turn, first.closed, ended, other.closed, await drain(a)
        finally:
            await pi.close_all()

    kept, text, after_turn, closed, ended, other_closed, again = asyncio.run(go())
    assert kept and text == LINES and after_turn
    assert closed and ended is not None and not other_closed  # b still waits its own (long) time
    assert again == LINES and len(stub.starts()) == 3  # a, b, then a new one for a


def test_a_stop_during_pis_own_retry_ends_that_run_once(stub):
    """Esc twice while Pi's retried attempt streams stops that run, with one
    agent_settled as real Pi sends, so the next turns on the same Pi work.
    (The stub once took any abort in its retry modes for a stopped retry and
    streamed on, so a later turn read the end of that run.)"""
    lines = [f"wait 0.{i}" for i in range(6)] + ['done "ok"']
    stub.mode("retry-before-text", PI_STUB_RETRY_MS=50, PI_STUB_DELTA_MS=30, PI_STUB_LINES=json.dumps([lines]))
    p = provider_for(stub)

    async def go():
        try:
            gen = p.stream(MSGS)
            first = await gen.__anext__()
            await gen.aclose()  # Esc twice during Pi's retried attempt
            return first, [await drain(p) for _ in range(2)]
        finally:
            await pi.close_all()

    first, after = asyncio.run(go())
    assert first == "wait 0.0\n" and after == ["".join(line + "\n" for line in lines)] * 2
    assert len(stub.starts()) == 1 and "abort" in kinds(stub) and "abort_retry" not in kinds(stub)


def test_a_retry_fails_fast_and_keeps_its_status(stub):
    """Pi's own retry would write the reply again after a pause, and the
    lines of the failed attempt are not taken back: it is stopped at once and
    the brain's own one retry (status 429) decides."""
    stub.mode("retry")
    p = provider_for(stub)
    got: list[str] = []

    async def go():
        try:
            async for c in p.stream(MSGS):
                got.append(c)
        finally:
            await pi.close_all()

    start = time.monotonic()
    with pytest.raises(ProviderError) as caught:
        asyncio.run(go())
    assert time.monotonic() - start < 2  # Pi's first retry waits 2 s
    assert got == ["press cmd+t\n"]
    assert str(caught.value) == "Pi: 429: Rate limit reached (stub)" and caught.value.status == 429
    assert blip_delay(caught.value) is not None
    assert "abort_retry" in kinds(stub) and not any("attempt" in e for e in stub.entries())


def test_pis_own_retry_plans_the_turn_when_no_text_reached_the_brain(stub):
    """The server hangs up before any reply text: nothing was sent to the
    brain, so Pi's own retry is let run and its reply is the turn's reply."""
    stub.mode("retry-before-text", PI_STUB_RETRY_MS=100)
    assert collect(provider_for(stub)) == LINES
    assert "abort_retry" not in kinds(stub) and "abort" not in kinds(stub)
    assert [e for e in stub.entries() if "attempt" in e] == [{"attempt": 2}]


def requests(stub):
    """What reached the provider, per Pi process: 1, 2, ... for each."""
    return [e["request"] for e in stub.entries() if "request" in e]


def test_a_busy_server_before_any_text_is_left_to_the_brains_one_retry(stub):
    """A 429 or a 5xx has a status, and the brain retries those once itself:
    Pi's own retry is stopped at once, or both would run (each of Pi's 3
    retries again for the brain's one)."""
    stub.mode("retry-before-text", PI_STUB_ERROR=pi_stub_error(429), PI_STUB_FAILS=99)
    start = time.monotonic()
    error = failure(provider_for(stub))
    assert time.monotonic() - start < 2  # Pi's first retry waits 2 s
    assert str(error) == "Pi: 429: Rate limit reached (stub)" and error.status == 429 and blip_delay(error) == 1.0
    assert "abort_retry" in kinds(stub) and requests(stub) == [1]


@pytest.mark.parametrize(
    "error, fails, message, sent",
    [
        # A rate limit that lasts: the brain's one retry is the only one, so the provider gets 2 requests.
        (
            pi_stub_error(429),
            99,
            "Wait a minute or pick another model. (the model call failed after one retry: "
            "Pi: 429: Rate limit reached (stub))",
            [1, 2],
        ),
        (pi_stub_error(503), 99, "Try again in a minute or pick another model. (the model call failed", [1, 2]),
        # No status Pi's text starts with, but one the brain reads and retries: the brain's retry only.
        (
            "Could not refresh the sign-in: HTTP 503 from the server",
            99,
            "Try again in a minute or pick another model. (the model call failed after one retry: Pi: Could not",
            [1, 2],
        ),
        # A dropped connection with no status: Pi's own 3 retries, then no more from the brain.
        ("Connection error.: other side closed", 99, "Pi: Connection error.: other side closed", [1, 2, 3, 4]),
        ("Connection error.: other side closed", 1, None, [1, 2]),  # dropped once: Pi's retry is the reply
    ],
)
def test_retries_never_stack(stub, error, fails, message, sent):
    """The whole brain against a provider that keeps failing before any text."""
    stub.mode("retry-before-text", PI_STUB_ERROR=error, PI_STUB_FAILS=fails, PI_STUB_RETRY_MS=50)
    cfg = Config(provider=SPEC, decider="local", pi_bin=stub.exe, data_dir=str(stub.home / "data"))
    events = asyncio.run(hub_task(cfg))
    errors = [e["data"]["message"] for e in events if e["type"] == "error"]
    if message is None:
        assert errors == [] and [e["data"]["state"] for e in events if e["type"] == "task.updated"][-1] == "done"
    else:
        assert len(errors) == 1 and errors[0].startswith(f"Model call failed ({SPEC}): {message}"), errors
    assert requests(stub) == sent and len(stub.starts()) == 1


@pytest.mark.parametrize(
    "error, status, wait",
    [
        ("Connection error.: other side closed", 503, 2.0),  # no status: Pi judged it passing, and so does the brain
        ("OpenAI API error (503): busy", 503, 1.0),  # the status Pi wrote inside its text
    ],
)
def test_a_stopped_retry_still_gets_the_brains_one_retry(stub, error, status, wait):
    """Text had reached the brain, so Pi's retry is stopped; the failure still
    reads as a passing one (Pi was about to retry it), so the brain plans the
    turn once more after a short wait."""
    stub.mode("retry", PI_STUB_ERROR=error)
    p = provider_for(stub)
    got: list[str] = []

    async def go():
        try:
            async for c in p.stream(MSGS):
                got.append(c)
        finally:
            await pi.close_all()

    with pytest.raises(ProviderError) as caught:
        asyncio.run(go())
    assert got == ["press cmd+t\n"] and str(caught.value) == f"Pi: {error}"
    assert caught.value.status == status and blip_delay(caught.value) == wait
    assert "abort_retry" in kinds(stub) and not any("attempt" in e for e in stub.entries())


def test_a_retry_from_a_summary_of_the_turn_stops_the_step(stub):
    """Cut at the token limit, Pi summarizes the turn with another model call
    and plans it again from that summary (no auto_retry_start): the first
    attempt's lines would run twice, and the retry would not follow
    Freefall's instructions. The step stops; nothing of the retry passes."""
    stub.mode("compaction")
    p = provider_for(stub)
    got: list[str] = []

    async def go():
        try:
            with pytest.raises(ProviderError) as caught:
                async for c in p.stream(MSGS):
                    got.append(c)
            stub.mode("lines")
            return str(caught.value), await drain(p)
        finally:
            await pi.close_all()

    text, after = asyncio.run(go())
    assert text == pi.COMPACTED and got == ["press cmd+t\n"] and after == LINES
    assert not any("attempt" in e for e in stub.entries()) and "abort" in kinds(stub)
    assert len(stub.starts()) == 1  # the summary was stopped; the same Pi takes the next turn


@pytest.mark.parametrize("mode", ["tool", "tool-run", "extension-ui"])
def test_a_tool_or_a_dialog_stops_the_step_and_pi(stub, mode):
    stub.mode(mode)
    p = provider_for(stub)

    async def go():
        out = []
        try:
            for _ in range(2):  # the next turn reads to the end of the stopped one first
                with pytest.raises(ProviderError) as caught:
                    "".join([c async for c in p.stream(MSGS)])
                out.append(str(caught.value))
        finally:
            await pi.close_all()
        return out

    assert asyncio.run(go()) == [pi.TOOL_REFUSED] * 2
    assert kinds(stub).count("abort") == 2 and kinds(stub).count("new_session") == 1
    if mode == "extension-ui":
        answers = [e["ui_answer"] for e in stub.entries() if "ui_answer" in e]
        assert answers[0] == {"type": "extension_ui_response", "id": "ui-1", "cancelled": True}
    assert len(stub.starts()) == 1


def test_an_extensions_notice_does_not_stop_the_step(stub):
    """claude-bridge tells how much of the plan is used while it replies:
    nothing to answer, so the turn goes on and nothing is sent back."""
    stub.mode("extension-notice")
    assert collect(provider_for(stub)) == LINES
    assert not any("ui_answer" in e for e in stub.entries()) and "abort" not in kinds(stub)


def test_stopping_mid_turn_aborts_pi_and_the_next_turn_works(stub):
    stub.mode("lines", PI_STUB_DELTA_MS=400)
    p = provider_for(stub)

    async def go():
        try:
            gen = p.stream(MSGS)
            first = await gen.__anext__()
            task = asyncio.ensure_future(gen.__anext__())
            await asyncio.sleep(0.05)
            task.cancel()  # Esc twice
            with pytest.raises(asyncio.CancelledError):
                await task
            return first, "".join([c async for c in p.stream(MSGS)])
        finally:
            await pi.close_all()

    assert asyncio.run(go()) == ("press cmd+t\n", LINES)
    assert kinds(stub)[2:] == ["prompt", "abort", "new_session", "get_state", "prompt"]
    assert len(stub.starts()) == 1


def test_a_stop_as_a_refused_prompt_goes_out_does_not_hold_up_the_next_turn(stub, monkeypatch):
    """Pi refuses the prompt (no sign-in) and sends no events for it, but the
    turn was stopped as the prompt went out, so no one read the refusal: the
    next turn must not wait SETTLE_S for an end that never comes."""
    stub.mode("signed-out")
    monkeypatch.setattr(pi, "SETTLE_S", 10.0)
    real = pi.PiTransport.send
    stop: dict = {}

    async def send(self, msg):
        await real(self, msg)
        if msg.get("type") == "prompt" and "turn" in stop:
            stop.pop("turn").cancel()  # the brain stops the turn right after the prompt is written

    monkeypatch.setattr(pi.PiTransport, "send", send)
    p = provider_for(stub)

    async def go():
        try:
            await p.warm()
            turn = asyncio.ensure_future(drain(p))
            stop["turn"] = turn
            first = (await asyncio.gather(turn, return_exceptions=True))[0]
            start = time.monotonic()
            with pytest.raises(ProviderError) as caught:
                await drain(p)
            return first, time.monotonic() - start, str(caught.value)
        finally:
            await pi.close_all()

    first, took, text = asyncio.run(go())
    assert isinstance(first, asyncio.CancelledError)
    assert took < 3 and text == pi.signed_out_text("openai-codex")  # read on at once, on the same Pi
    assert len(stub.starts()) == 1


def test_a_stopped_turn_that_never_settles_replaces_the_process(stub, monkeypatch):
    stub.mode("hang", PI_STUB_SETTLE_MS=1500)
    monkeypatch.setattr(pi, "SETTLE_S", 0.3)
    p = provider_for(stub, turn_timeout_s=0.5)

    async def go():
        try:
            with pytest.raises(ProviderError, match="took longer"):
                "".join([c async for c in p.stream(MSGS)])
            stub.mode("lines")
            return "".join([c async for c in p.stream(MSGS)])
        finally:
            await pi.close_all()

    assert asyncio.run(go()) == LINES
    assert len(stub.starts()) == 2


def test_a_hung_turn_times_out_in_words_the_app_knows(stub):
    """ "took longer" is what the app reads as "The model took too long"."""
    stub.mode("hang")
    assert str(failure(provider_for(stub, turn_timeout_s=0.6))) == "the Pi turn took longer than 1 s"
    assert "abort" in kinds(stub)


def test_pi_stopping_mid_turn_says_why_and_the_next_turn_starts_a_new_one(stub):
    """And its pid is forgotten: the brain's exit handler signals every pid
    it still holds, and a dead Pi's pid may by then be another program's."""
    stub.mode("crash")
    p = provider_for(stub)
    before = set(chatgpt._LIVE_PIDS)

    async def go():
        try:
            with pytest.raises(ProviderError) as caught:
                "".join([c async for c in p.stream(MSGS)])
            stub.mode("lines")
            return str(caught.value), "".join([c async for c in p.stream(MSGS)])
        finally:
            await pi.close_all()

    text, after = asyncio.run(go())
    assert text == "Pi stopped: stub: Pi crashed on purpose" and after == LINES
    assert set(chatgpt._LIVE_PIDS) <= before


def test_no_node_reads_plainly(stub):
    stub.mode("node-missing")
    assert str(failure(provider_for(stub))) == pi.NODE_HINT


STACK = (
    "TypeError: x is not a function\n"
    "    at a (file:///p/a.js:1:1)\n"
    "    at b (file:///p/b.js:2:2)\n"
    "    at process.processTicksAndRejections (node:internal/process/task_queues:105:5)\n"
)


@pytest.mark.parametrize(
    "stderr, words, old",
    [
        # Node.js ends every uncaught error with a blank line and its version: never in the tail.
        (
            STACK + "\nNode.js v22.22.2\n",
            "at a (file:///p/a.js:1:1) | at b (file:///p/b.js:2:2) | "
            "at process.processTicksAndRejections (node:internal/process/task_queues:105:5)",
            False,
        ),
        (
            "Error: boom\n    at main (file:///x/cli.js:1:1)\n\nNode.js v22.22.2\n",
            "Error: boom | at main (file:///x/cli.js:1:1)",
            False,
        ),
        # A Node.js older than Pi needs.
        ("SyntaxError: Unexpected token '?'\n\nNode.js v20.11.1\n", "SyntaxError: Unexpected token '?'", True),
        ("x\n\nNode.js v22.18.3\n", "x", True),
        ("x\n\nNode.js v22.19.0\n", "x", False),
        ("x\n\nNode.js v24.0.0-nightly2026\n", "x", False),
        ("Node.js v20.0.0 is installed, Pi needs more\n", "Node.js v20.0.0 is installed, Pi needs more", False),
        ("a\nb\n\n\nc\n  d  \n", "b | c | d", False),
        ("stub: Pi crashed on purpose\n", "stub: Pi crashed on purpose", False),
        ("", "", False),
        ("y" * 1000 + "\n", "y" * 400, False),
    ],
)
def test_pis_last_words_leave_out_nodes_footer(stderr, words, old):
    """Pi's RPC mode catches no error, so Node.js writes its footer after
    every crash: the tail would always end in "Node.js v..." (and the app
    then said Node.js was missing); only a version older than Pi needs says
    so."""
    assert pi.last_words(stderr.splitlines()) == (words, old)


def test_a_crash_on_an_old_node_says_what_pi_needs(stub):
    stub.mode("crash", PI_STUB_ERROR="SyntaxError: Unexpected token '?'\n\nNode.js v20.11.1")
    assert str(failure(provider_for(stub))) == pi.NODE_HINT
    stub.mode("crash", PI_STUB_ERROR=STACK + "\nNode.js v22.22.2")
    assert str(failure(provider_for(stub))) == "Pi stopped: " + pi.last_words(STACK.splitlines())[0]


def test_a_pi_that_ends_on_its_own_while_idle_is_forgotten(stub):
    """Its pid is dropped as soon as it is reaped, with no turn to notice:
    the brain's exit handler signals every pid it still holds, and a dead
    Pi's pid may by then be another program's. A Pi the brain is still
    closing, or leaves running as it exits, stays in the list."""
    stub.mode("exit-idle")
    p = provider_for(stub)

    async def go():
        try:
            await p.warm()
            client = next(iter(pi._CLIENTS.values()))
            pid = client.t.proc.pid
            held = pid in chatgpt._LIVE_PIDS
            for _ in range(200):
                if pid not in chatgpt._LIVE_PIDS:
                    break
                await asyncio.sleep(0.025)
            gone = pid not in chatgpt._LIVE_PIDS
            shared = next(iter(pi._CLIENTS.values())) is client  # no turn or warm-up replaced it
            running = pi.PiTransport([sys.executable, "-c", "import sys; sys.stdin.read()"], "/", {})
            await running.start()
            running._exit_task.cancel()  # the brain's loop ends with this Pi still running
            await asyncio.sleep(0.05)
            kept = running.proc.pid in chatgpt._LIVE_PIDS
            await running.close()
            return held, gone, shared, client.t.proc.returncode, kept, running.proc.pid in chatgpt._LIVE_PIDS
        finally:
            await pi.close_all()

    held, gone, shared, code, kept, after_close = asyncio.run(go())
    assert held and gone and shared and code == 0
    assert kept and not after_close


def test_a_reply_cut_at_the_token_limit_is_marked(stub):
    stub.mode("length")
    p = provider_for(stub)
    assert collect(p) == LINES[:-8] and p.timing.truncated is True


@pytest.mark.parametrize(
    "answers, words",
    [
        ("anthropic/claude-opus-5-5", "Pi picked anthropic/claude-opus-5-5 instead of "),
        ("anthropic/gpt-6-luna", "Pi picked anthropic/gpt-6-luna instead of "),
        ("openai-codex/gpt-6.3-astra", "Pi picked openai-codex/gpt-6.3-astra instead of openai-codex/gpt-6-luna; "),
        ("openrouter/gpt-6-luna", "Pi picked openrouter/gpt-6-luna instead of openai-codex/gpt-6-luna; "),
    ],
)
def test_a_reply_from_another_model_closes_pi_for_good(stub, answers, words):
    """Pi names the model that answers as the reply starts (the model it was
    set to, never the provider's own name for it). Any other provider or
    model stops the step, and that Pi is closed, never asked again: the next
    request starts and checks a new one."""
    stub.mode("wrong-reply", PI_STUB_REPLY_FROM=answers)
    p = provider_for(stub)

    async def go():
        try:
            with pytest.raises(ProviderError) as caught:
                await drain(p)
            closed = next(iter(pi._CLIENTS.values())).closed
            stub.mode("lines")
            return str(caught.value), closed, await drain(p)
        finally:
            await pi.close_all()

    text, closed, after = asyncio.run(go())
    assert text.startswith(words) and closed and after == LINES
    assert "abort" in kinds(stub) and len(stub.starts()) == 2


@pytest.mark.parametrize(
    "mode, words, status",
    [
        ("error", "Pi: openai-codex refused the request (400): Invalid request (stub)", 400),
        ("usage-limit", "Your openai-codex plan's usage limit is reached (from Pi)", None),
    ],
)
def test_a_failed_reply_reads_plainly(stub, mode, words, status):
    stub.mode(mode)
    error = failure(provider_for(stub))
    assert str(error).startswith(words) and error.status == status


# ------------------------------------------------------------------------ error texts
@pytest.mark.parametrize(
    "raw, text, status",
    [
        (
            "No API key found for github-copilot.\n\nUse /login ... See:\n  /h/docs/providers.md",
            "Pi is not signed in",
            None,
        ),
        ('Authentication failed for "openai-codex". Credentials may have expired.', "Pi is not signed in", None),
        ('401: {"message":"Incorrect API key provided"}', "Pi is not signed in", None),
        ('401: {"message":"User not found."}', "Pi is not signed in", None),  # a 401 is a refused sign-in
        # A 401 wherever Pi writes it: "<X> API error (401): ..." (GitHub Copilot, Azure) and "... (401): ...".
        ("github-copilot API error (401): Bad credentials", "Pi is not signed in", None),
        ("Azure OpenAI API error (401): Access denied due to invalid subscription key.", "Pi is not signed in", None),
        ("openai API error (401): 401 status code (no body)", "Pi is not signed in", None),
        ("Gateway error (401): denied", "Pi is not signed in", None),
        ("401 Unauthorized", "Pi is not signed in", None),
        # With no status, the words decide.
        ("Unauthorized", "Pi is not signed in", None),
        (
            '{"error":{"code":400,"message":"API key not valid. Please pass a valid API key.","status":"INVALID"}}',
            "Pi is not signed in",
            None,
        ),
        ("No API key for provider: openrouter", "Pi is not signed in", None),
        ("No API key provided.", "Pi is not signed in", None),
        (
            "You didn't provide an API key. You need to provide it in an Authorization header.",
            "Pi is not signed in",
            None,
        ),
        ("Request failed with status code 401", "Pi is not signed in", None),
        ("HTTP 401 from the proxy", "Pi is not signed in", None),
        ("Your authentication token has expired.", "Pi is not signed in", None),
        ("Codex error: The usage limit has been reached", "Your p plan's usage limit is reached (from Pi).", None),
        ('{"error":{"code":"subscription_sharing_usage_limit_exceeded"}}', "Your p plan's usage limit", None),
        # A 403 is a sign-in to redo only in sign-in words; else, as any other refusal, the provider's,
        # with its status: a moderation flag, a model the plan lacks, a key that is fine but not allowed.
        ('403: {"message":"The security token included in the request is invalid."}', "Pi is not signed in", None),
        ('403: {"message":"Invalid API key"}', "Pi is not signed in", None),
        ('403: {"message":"Forbidden"}', "Pi: p refused the request (403): Forbidden", 403),
        ('403: {"message":"Unauthorized"}', "Pi: p refused the request (403): Unauthorized", 403),
        ("github-copilot API error (403): access denied", "Pi: p refused the request (403): github-copilot", 403),
        # The status wins over words: a 400 is a refusal even when it names a key.
        (
            '400: {"error":{"message":"API key not valid. Please pass a valid API key."}}',
            "Pi: p refused the request (400): API key not valid.",
            400,
        ),
        (
            '404: {"error":{"message":"No endpoints found for x."}}',
            "Pi: p refused the request (404): No endpoints",
            404,
        ),
        ('400: {"message":"Invalid value for max_tokens"}', "Pi: p refused the request (400): Invalid value", 400),
        ("Mistral API error (400): Invalid model", "Pi: p refused the request (400): Mistral API error (400)", 400),
        # A busy or failing server keeps its status, so the brain retries once; the body is reduced to its message.
        ('429: {"message":"Rate limit reached"}', "Pi: 429: Rate limit reached", 429),
        ('500: [{"error":{"message":"Internal error","code":500}}]', "Pi: 500: Internal error", 500),
        ('408: {"error":"timeout"}', 'Pi: 408: {"error":"timeout"}', 408),
        ("503 Service Unavailable", "Pi: 503 Service Unavailable", 503),
        ("OpenAI API error (503): busy", "Pi: OpenAI API error (503): busy", 503),
        ("Azure OpenAI error (502): bad gateway", "Pi: Azure OpenAI error (502): bad gateway", 502),
        # ... whatever its text says of keys: that is the server's trouble, not a sign-in to redo.
        (
            "500: Too many requests for this API key were unauthorized by the gateway (403 upstream)",
            "Pi: 500: Too many requests for this API key were unauthorized",
            500,
        ),
        ('429: {"message":"Too many requests with an invalid API key, HTTP 401 later"}', "Pi: 429: Too many", 429),
        ("OpenAI API error (503): your token has expired upstream", "Pi: OpenAI API error (503)", 503),
        # Digits that are not a status.
        ("Rate limit reached. Requested 1401. Retry in 403ms.", "Pi: Rate limit reached. Requested 1401.", None),
        ("Connection error.: other side closed", "Pi: Connection error.: other side closed", None),
        # Words near "token" that are not about a sign-in: not signed out, Pi is kept.
        ("SyntaxError: Invalid or unexpected token", "Pi: SyntaxError: Invalid or unexpected token", None),
        ("Request was aborted", "Pi: Request was aborted", None),
        (None, "Pi: the request failed with no reason given", None),
    ],
)
def test_pis_errors_map_to_plain_words(raw, text, status):
    error = pi.pi_error("p", raw)
    assert str(error).startswith(text) and error.status == status
    assert "/h/docs" not in str(error)
    assert pi.signed_out(raw) == str(error).startswith("Pi is not signed in")  # only those close Pi


def test_freefalls_pi_texts_never_read_as_a_key_to_re_enter():
    """The app reads "401", "403", "api key" or "unauthorized" in a model error
    as "re-enter the key in Settings". Pi's keys live in Pi."""
    ours = [
        pi.NEEDS_MODEL,
        pi.INSTALL_HINT,
        pi.NO_OWNERSHIP,
        pi.NODE_HINT,
        pi.SIGN_IN_HINT,
        pi.TOOL_REFUSED,
        pi.COMPACTED,
        pi.SECOND_REPLY,
        pi.NO_ANSWER.format(15),
        pi.TOOK_LONGER.format(90),
        pi.signed_out_text("openrouter"),
        pi.not_available("openai-codex", "gpt-nope"),
        pi.no_images("mockplan/planner-text"),
        pi.usage_limit("openai-codex"),
        str(pi.pi_error("openrouter", '401: {"message":"Incorrect API key provided"}')),
        str(pi.pi_error("openrouter", '403: {"message":"Invalid API key"}')),
        str(pi.pi_error("openrouter", "unauthorized")),
        str(pi.pi_error("openai-codex", "Codex error: The usage limit has been reached")),
    ]
    for text in ours:
        assert not any(w in text.lower() for w in ("401", "403", "api key", "unauthorized")), text


def test_a_key_or_an_id_a_provider_echoes_is_scrubbed_before_it_is_cut():
    """As the HTTP adapters do (_http._safe_error_text): the body is reduced to
    its message, then masked keys and random-looking ids are scrubbed, then
    it is cut, so nothing is left half visible."""
    org, project = "org-Xk2Lp9QwErT7yUiO3aSdFgHj", "proj_a8F3kQ9zLm2Xv7Rt1Wn5Yb4Pc"
    raw = f'400: {{"error":{{"message":"Organization {org} has no access to project {project}","code":400}}}}'
    text = str(pi.pi_error("openrouter", raw))
    assert org not in text and project not in text and text.startswith("Pi: openrouter refused the request (400): ")
    masked = str(pi.pi_error("openrouter", '429: {"message":"Rate limit for key gsk_ab12****************wxyz"}'))
    assert "****" not in masked and "wxyz" not in masked and masked.startswith("Pi: 429: Rate limit for key")
    long = str(pi.pi_error("p", "500: " + "word " * 100 + "sk-or-v1-" + "0a1b2c3d" * 8))
    assert len(long) <= len("Pi: 500: ") + 300 and "0a1b2c3d" not in long


# Each Pi failure as the app shows it, with the short label the app gives it
# (app/Tests reads the same file). Every pi: row's text must come from pi.py.
ERROR_CASES = json.loads((Path(__file__).parents[1] / "protocol" / "pi-error-cases.json").read_text(encoding="utf-8"))
PI_ROWS = [c for c in ERROR_CASES["cases"] if c["message"].startswith("Model call failed (pi:")]


def _call(source):
    """The first `pi_error('p', 'raw')` in `source` (a note may come before
    and after it) -> its arguments."""
    source = source[source.index("pi_error(") :]
    for end in range(len(source)):
        if source[end] == ")":
            try:
                node = ast.parse(source[: end + 1], mode="eval").body
            except SyntaxError:
                continue
            assert isinstance(node, ast.Call) and getattr(node.func, "id", "") == "pi_error", source
            return [ast.literal_eval(a) for a in node.args]
    raise AssertionError(f"no pi_error(...) call in {source!r}")


# Rows whose source names no pi_error(...) call: what Pi said.
RAW_ERRORS = {
    "brain loop: next_step(502) + retry; provider words must not pick a Pi label": (
        "openrouter",
        "502: upstream Node.js worker crashed, model not installed on this node",
    ),
}


def _after_one_retry(err):
    """What the brain loop says when the model call failed again after its
    one retry (brain/loop.py): the next step, then the error."""
    return f"{next_step(err)} (the model call failed after one retry: {error_text(err, limit=200)})"


def _crash_stderr(source):
    """What a Pi that dies mid-turn prints on stderr, as the row's source
    gives it (a Python literal), or its Node.js footer after a stack."""
    found = re.search(r"stderr ('(?:[^'\\]|\\.)*')", source)
    if found:
        return ast.literal_eval(found.group(1))
    footer = re.search(r"footer '([^']*)'", source)
    assert footer, source
    return f"Error: boom\n    at main (file:///x/cli.js:1:1)\n\n{footer.group(1)}\n"


def _handshake_error(stub, spec, mode="lines"):
    stub.mode(mode)

    async def go():
        try:
            with pytest.raises(ProviderError) as caught:
                await provider_for(stub, spec).warm()
            return str(caught.value)
        finally:
            await pi.close_all()

    return asyncio.run(go())


def _row_text(source, spec, stub):
    """The text pi.py (and the brain loop, for a step-led row) gives for the
    failure this row's `source` describes."""
    if source in ("NEEDS_MODEL", "INSTALL_HINT", "NODE_HINT", "TOOL_REFUSED"):
        return getattr(pi, source)
    if source.startswith("brain loop: "):
        return _after_one_retry(pi.pi_error(*RAW_ERRORS.get(source) or _call(source)))
    if source.startswith("pi_error("):
        return str(pi.pi_error(*_call(source)))
    if source.startswith("Pi exits mid-turn; "):
        stub.mode("crash", PI_STUB_ERROR=_crash_stderr(source))
        return str(failure(provider_for(stub, spec)))
    if source == "handshake: (openai-codex, gpt-nope) not in get_available_models":
        return _handshake_error(stub, spec, "unknown-model")
    if source in ("handshake: model input without image", "handshake: get_state model differs"):
        return _handshake_error(stub, spec)
    if source == "handshake timeout":
        return pi.NO_ANSWER.format(pi.HANDSHAKE_S)  # raised as such: test_a_pi_that_never_answers_...
    if source == "turn timeout (general rule)":
        return pi.TOOK_LONGER.format(pi.PiProvider().turn_timeout_s)  # test_a_hung_turn_times_out_...
    if source == "compaction retry":
        return pi.COMPACTED  # raised as such: test_a_retry_from_a_summary_of_the_turn_stops_the_step
    raise AssertionError(f"no pi.py source known for {source!r}: add one here")


@pytest.mark.parametrize("case", PI_ROWS, ids=lambda c: c["source"][:40])
def test_pi_failures_read_exactly_as_the_app_expects_them(stub, case):
    spec, _, text = case["message"].removeprefix("Model call failed (").partition("): ")
    name = get_provider(spec, Config(pi_bin=stub.exe)).name  # the brain names the failed model by it
    shown = _row_text(case["source"], spec, stub)
    assert shown == text
    result = SimpleNamespace(status="error", error=shown, failed_model=name)
    assert failure_message(result) == case["message"]


def test_every_pi_failure_the_app_labels_comes_from_pi_py():
    sources = {c["source"] for c in PI_ROWS}
    assert {"NEEDS_MODEL", "INSTALL_HINT", "NODE_HINT", "TOOL_REFUSED", "compaction retry"} <= sources
    assert len(PI_ROWS) >= 23
    assert sum(s.startswith("brain loop: ") for s in sources) >= 3
    assert sum(s.startswith("Pi exits mid-turn; ") for s in sources) >= 2


STEP_LED = [c for c in PI_ROWS if c["source"].startswith("brain loop: ")]


@pytest.mark.parametrize("case", STEP_LED, ids=lambda c: c["source"][:40])
def test_the_brain_loop_words_a_failure_after_its_retry_as_the_app_expects(stub, case):
    """The step-led rows as the whole brain writes them: the stub's provider
    fails the same way twice (the turn and the brain's one retry)."""
    spec = case["message"].removeprefix("Model call failed (").partition("): ")[0]
    stub.mode("error", PI_STUB_ERROR=(RAW_ERRORS.get(case["source"]) or _call(case["source"]))[1])
    cfg = Config(provider=spec, decider="local", pi_bin=stub.exe, data_dir=str(stub.home / "data"))
    events = asyncio.run(hub_task(cfg))
    assert [e["data"]["message"] for e in events if e["type"] == "error"] == [case["message"]]
    assert [e["request"] for e in stub.entries() if "request" in e] == [1, 2]  # the brain's one retry, no more


# --------------------------------------------------------------- in-memory transport
class MemoryPi(pi.Transport):
    """Pi on the other end of two queues, driven by a test coroutine."""

    def __init__(self):
        self.to_pi: asyncio.Queue = asyncio.Queue()
        self.from_pi: asyncio.Queue = asyncio.Queue()
        self.sent: list[dict] = []

    async def send(self, msg):
        self.send_nowait(msg)

    def send_nowait(self, msg):
        self.sent.append(msg)
        self.to_pi.put_nowait(msg)

    async def recv(self):
        return await self.from_pi.get()

    async def close(self):
        await self.from_pi.put(None)


def answer(msg, data=None):
    return {"id": msg["id"], "type": "response", "command": msg["type"], "success": True, "data": data}


async def settled_at_once(t: MemoryPi):
    await t.from_pi.put({"type": "agent_settled", "aborted": True})


async def fake_pi(t: MemoryPi, on_prompt, on_abort=settled_at_once):
    model = {"provider": "openai-codex", "id": "gpt-6-luna", "input": ["text", "image"]}
    while True:
        msg = await t.to_pi.get()
        kind = msg.get("type")
        if kind == "get_state":
            await t.from_pi.put(answer(msg, {"model": model}))
        elif kind == "get_available_models":
            await t.from_pi.put(answer(msg, {"models": [model]}))
        elif kind == "new_session":
            await t.from_pi.put(answer(msg, {"cancelled": False}))
        elif kind == "prompt":
            await t.from_pi.put(answer(msg, {"disposition": "started"}))
            await on_prompt(t)
        elif kind == "abort":
            await on_abort(t)


def run_memory(on_prompt, consume, on_abort=settled_at_once, transport=MemoryPi, **kw):
    async def go():
        t = transport()
        peer = asyncio.create_task(fake_pi(t, on_prompt, on_abort))
        p = pi.PiProvider(
            "openai-codex/gpt-6-luna", argv=["pi", "--mode", "rpc"], transport_factory=lambda argv: t, **kw
        )
        try:
            return t.sent, await consume(p)
        finally:
            peer.cancel()
            await pi.close_all()

    return asyncio.run(go())


def delta(text, kind="text_delta"):
    return {"type": "message_update", "assistantMessageEvent": {"type": kind, "contentIndex": 0, "delta": text}}


def reply(kind="message_end", stop="stop", provider="openai-codex", **extra):
    message = {"role": "assistant", "provider": provider, "model": "gpt-6-luna", "stopReason": stop, **extra}
    return {"type": kind, "message": message}


async def settle(t, *events):
    for ev in (reply("message_start", "pending"), *events, reply(), {"type": "agent_settled", "aborted": False}):
        await t.from_pi.put(ev)


async def drain(p, messages=MSGS, images=()):
    return "".join([c async for c in p.stream(messages, images=images)])


def test_only_text_deltas_are_the_reply():
    async def turn(t):
        await settle(
            t,
            {"type": "something_new"},
            delta("Let me think.", "thinking_delta"),
            {"type": "message_update", "assistantMessageEvent": {"type": "text_start", "contentIndex": 1}},
            delta("click 1 1\n"),
            {"type": "message_update", "assistantMessageEvent": {"type": "text_end", "content": "click 1 1\n"}},
        )

    _, text = run_memory(turn, drain)
    assert text == "click 1 1\n"


def test_a_shell_command_from_pi_stops_the_step():
    async def turn(t):
        await t.from_pi.put({"type": "bash_execution_update", "id": "x", "delta": "total 48\n"})

    sent, text = run_memory(turn, lambda p: refused(p))
    assert text == pi.TOOL_REFUSED and {"type": "abort"} in sent


async def refused(p):
    with pytest.raises(ProviderError) as caught:
        await drain(p)
    await asyncio.sleep(0)
    return str(caught.value)


def test_stopping_at_a_yield_aborts_pi_without_waiting():
    """The brain closes the stream (Esc twice): Pi is told to stop with a
    write that never waits, and the next turn reads past the stopped one."""

    async def turn(t):
        await t.from_pi.put(reply("message_start", "pending"))
        await t.from_pi.put(delta("click 1 1\n"))

    async def consume(p):
        gen = p.stream(MSGS)
        first = await gen.__anext__()
        await gen.aclose()
        client = next(iter(pi._CLIENTS.values()))
        return first, client.unsettled, client.lock.locked()

    sent, (first, unsettled, locked) = run_memory(turn, consume)
    assert first == "click 1 1\n" and unsettled is True and locked is False
    assert sent[-1] == {"type": "abort"}


def test_a_turn_stopped_while_it_waits_for_the_last_one_leaves_pi_free():
    """Esc twice, then again while the next request still waits for Pi to end
    the stopped reply: Pi must be free afterwards and the request after that
    must work. (The lock was once kept, and every later request waited the
    whole turn time, then failed, until the brain restarted.)"""
    released = asyncio.Event()
    prompts = []

    async def turn(t):
        prompts.append(1)
        if len(prompts) == 1:
            await t.from_pi.put(reply("message_start", "pending"))
            await t.from_pi.put(delta("click 1 1\n"))
        else:
            await settle(t, delta('done "ok"\n'))

    async def ends_late(t):  # a slow provider: Pi ends the stopped reply only later
        await released.wait()
        await t.from_pi.put({"type": "agent_settled", "aborted": True})

    async def consume(p):
        gen = p.stream(MSGS)
        first = await gen.__anext__()
        await gen.aclose()  # Esc twice
        client = next(iter(pi._CLIENTS.values()))
        second = asyncio.ensure_future(drain(p))
        for _ in range(20):
            await asyncio.sleep(0)
        waiting = client.unsettled and not second.done()
        second.cancel()  # stopped again while it waits for the stopped reply to end
        with pytest.raises(asyncio.CancelledError):
            await second
        free = not client.lock.locked()
        released.set()
        third = await drain(p)
        return first, waiting, free, third, client.lock.locked(), next(iter(pi._CLIENTS.values())) is client

    _, (first, waiting, free, third, locked, same) = run_memory(turn, consume, ends_late, turn_timeout_s=3)
    assert first == "click 1 1\n" and waiting and free
    assert third == 'done "ok"\n' and not locked and same


class StopAtPrompt(MemoryPi):
    """Stops the turn right after its prompt is written."""

    turn: asyncio.Future | None = None

    async def send(self, msg):
        await super().send(msg)
        if msg.get("type") == "prompt" and self.turn is not None:
            self.turn.cancel()
            self.turn = None


def test_a_reply_that_starts_after_its_stop_is_stopped_again(monkeypatch):
    """Pi drops an abort that arrives while the prompt is still starting, and
    the stopped reply then runs on at the provider. The next turn stops it
    again as soon as it sees it start, instead of waiting SETTLE_S and
    replacing Pi."""
    monkeypatch.setattr(pi, "SETTLE_S", 10.0)
    state = {"started": False, "running": False}

    async def turn(t):
        if state["started"]:
            await settle(t, delta('done "ok"\n'))

    async def abort(t):
        if not state["started"]:  # dropped: the run had not started; it starts now
            state.update(started=True, running=True)
            for ev in ({"type": "agent_start"}, {"type": "turn_start"}, reply("message_start", "pending")):
                await t.from_pi.put(ev)
            await t.from_pi.put(delta("click 1 1\n"))
        elif state["running"]:
            state["running"] = False
            await t.from_pi.put(reply("message_end", "aborted"))
            await t.from_pi.put({"type": "agent_settled", "aborted": True})
        # Nothing running: Pi answers the abort and does nothing.

    async def consume(p):
        await p.warm()
        t = next(iter(pi._CLIENTS.values())).t
        first = asyncio.ensure_future(drain(p))
        t.turn = first
        stopped = (await asyncio.gather(first, return_exceptions=True))[0]
        start = time.monotonic()
        text = await drain(p)
        return stopped, time.monotonic() - start, text

    sent, (stopped, took, text) = run_memory(turn, consume, abort, transport=StopAtPrompt)
    assert isinstance(stopped, asyncio.CancelledError) and took < 3 and text == 'done "ok"\n'
    assert [m["type"] for m in sent].count("abort") >= 2 and state == {"started": True, "running": False}


def test_a_second_reply_in_one_turn_stops_the_step():
    """Only Pi's own retry of a reply that sent nothing may follow a reply:
    anything else would run lines the turn did not plan."""

    async def turn(t):
        for ev in (
            reply("message_start", "pending"),
            delta("click 1 1\n"),
            reply("message_end", "stop"),
            reply("message_start", "pending"),
            delta("click 2 2\n"),
            reply("message_end", "stop"),
            {"type": "agent_settled", "aborted": False},
        ):
            await t.from_pi.put(ev)

    got: list[str] = []

    async def consume(p):
        with pytest.raises(ProviderError) as caught:
            async for chunk in p.stream(MSGS):
                got.append(chunk)
        return str(caught.value)

    sent, text = run_memory(turn, consume)
    assert text == pi.SECOND_REPLY and got == ["click 1 1\n"] and {"type": "abort"} in sent


@pytest.mark.parametrize(
    "events, fails",
    [
        ([{"type": "compaction_start", "reason": "threshold"}, {"type": "compaction_end", "willRetry": True}], True),
        ([{"type": "compaction_start", "reason": "overflow"}], True),
        # Compacting after a finished reply plans nothing again: the turn stands.
        ([{"type": "compaction_start", "reason": "threshold"}, {"type": "compaction_end", "willRetry": False}], False),
    ],
)
def test_only_a_compaction_that_plans_the_turn_again_stops_it(events, fails):
    async def turn(t):
        await t.from_pi.put(reply("message_start", "pending"))
        await t.from_pi.put(delta("click 1 1\n"))
        await t.from_pi.put(reply("message_end", "stop"))
        for ev in (*events, {"type": "agent_settled", "aborted": False}):
            await t.from_pi.put(ev)

    async def consume(p):
        try:
            return await drain(p)
        except ProviderError as e:
            return str(e)

    sent, text = run_memory(turn, consume)
    assert text == (pi.COMPACTED if fails else "click 1 1\n")
    assert ({"type": "abort"} in sent) is fails


def test_a_cancel_that_lands_as_an_event_arrives_still_cancels_the_turn():
    """As for Codex: on Python 3.11, asyncio.wait_for dropped a cancel that
    landed in the same loop step as the awaited message, and the brain then
    waited forever for a turn it had cancelled. The cancel must win."""
    got: list[str] = []
    outcome: dict = {}

    async def turn(t):
        await t.from_pi.put(delta('done "ok"\n'))

    async def consume(p):
        async def read():
            async for chunk in p.stream(MSGS):
                got.append(chunk)

        task = asyncio.create_task(read())
        while not got:
            await asyncio.sleep(0)
        for _ in range(5):
            await asyncio.sleep(0)  # the stream is back waiting for Pi's next event
        client = next(iter(pi._CLIENTS.values()))
        client.events.put_nowait({"type": "agent_settled", "aborted": False})
        assert task.cancel()
        try:
            await asyncio.wait_for(task, 5)
            outcome["result"] = "finished"
        except asyncio.CancelledError:
            outcome["result"] = "cancelled"

    run_memory(turn, consume)
    assert got == ['done "ok"\n'] and outcome["result"] == "cancelled"


# ------------------------------------------------------------------------------ warm
def test_warm_starts_and_checks_pi_and_sends_nothing_about_the_screen(stub):
    p = provider_for(stub)

    async def go():
        try:
            await p.warm()
            warmed = kinds(stub)
            return warmed, "".join([c async for c in p.stream(MSGS, images=[FRAME])])
        finally:
            await pi.close_all()

    warmed, text = asyncio.run(go())
    assert warmed == ["get_state", "get_available_models"] and text == LINES
    assert len(stub.starts()) == 1  # the turn used the warmed process


# ----------------------------------------------------------------------------- doctor
def test_doctor_reports_pi_by_category_only(stub):
    cfg = Config(provider="fake:demo", pi_bin=stub.exe)
    line, fix = pi_check(cfg)
    assert line == f"Pi CLI at {stub.exe}, signed in; use it with --provider pi:<provider>/<model>" and fix is None
    assert [e["argv"] for e in stub.entries()] == [["--list-models", "--offline", "--no-extensions", "--no-approve"]]
    selected = Config(provider=SPEC, pi_bin=stub.exe)
    assert pi_check(selected)[0].endswith("signed in; selected")
    stub.mode("none")
    line, fix = pi_check(selected)
    assert "not signed in to a model Freefall can use" in line
    assert fix and fix.endswith(pi.SIGN_IN_HINT)
    stub.mode("node-missing")
    line, fix = pi_check(selected)
    assert "sign-in state unknown" in line and pi.NODE_HINT in fix
    line, fix = pi_check(Config(provider=SPEC, pi_bin="/nonexistent/pi"))
    assert line.startswith("Pi CLI not found") and fix == pi.INSTALL_HINT
    assert pi_check(Config(provider="fake:demo", pi_bin="/nonexistent/pi"))[1] is None


@pytest.mark.parametrize(
    "spec, fix",
    [
        ("pi:openai-codex/gpt-6-luna", None),
        ("pi:pi:openai-codex/gpt-6-luna:low", None),
        ("pi:mockupper/mock-vision", None),  # Pi lists it as MockUpper
        ("pi:anthropic/claude-haiku-4-5", None),
        ("pi:pi:pi:anthropic/claude-haiku-4-5", pi.NEEDS_MODEL),  # one pi: is dropped, never two
        ("pi:", pi.NEEDS_MODEL),
        ("pi:openai-codex", pi.NEEDS_MODEL),
        ("pi:github-copilot/gpt-5", pi.not_available("github-copilot", "gpt-5")),  # Pi has no sign-in for it
        ("pi:openai-codex/gpt-nope", pi.not_available("openai-codex", "gpt-nope")),
        ("pi:openrouter/z-ai/glm-5.3:free", pi.no_images("openrouter/z-ai/glm-5.3:free")),
    ],
)
def test_doctor_checks_the_selected_pi_model_as_a_run_would(stub, spec, fix):
    """Not just "signed in": a selected model every run would refuse gets its
    fix, and only a usable one counts as a reachable model (", signed in;")."""
    line, got = pi_check(Config(provider=spec, pi_bin=stub.exe))
    assert got == fix
    assert (", signed in;" in line) is (fix is None), line
    assert [e["argv"] for e in stub.entries()] == [["--list-models", "--offline", "--no-extensions", "--no-approve"]]


def test_doctor_names_a_refused_pi_model_before_a_missing_pi():
    line, fix = pi_check(Config(provider="pi:openai-codex", pi_bin="/nonexistent/pi"))
    assert line.startswith("Pi CLI not found") and fix == pi.NEEDS_MODEL


@pytest.mark.parametrize(
    "mode, state",
    [
        ("lines", accounts.SIGNED_IN),
        ("anthropic-only", accounts.SIGNED_IN),
        ("none", accounts.SIGNED_OUT),
        ("garbage", accounts.UNKNOWN),
        ("node-missing", accounts.UNKNOWN),
    ],
)
def test_the_sign_in_probe_is_the_model_list_only(stub, mode, state):
    stub.mode(mode)
    cli = next(c for c in accounts.CLIS if c.id == "pi")
    assert accounts.probe(cli, stub.exe, {"HOME": str(stub.home), "PATH": "/usr/bin"}, stub.home) == state
    (run,) = stub.entries()
    assert run["argv"] == ["--list-models", "--offline", "--no-extensions", "--no-approve"] and run["offline"]


def test_the_model_table_keeps_only_models_freefall_would_use():
    table = (
        "provider      model                         context  max-out  thinking  images\n"
        "anthropic     claude-haiku-4-5              200K     64K      yes       yes   \n"
        "openai-codex  gpt-6-luna                    272K     128K     yes       yes   \n"
        "openrouter    anthropic/claude-haiku-5.5    200K     64K      yes       yes   \n"
        "openrouter    z-ai/glm-5.3:free             1.0M     943.7K   yes       no    \n"
        "claude-bridge claude-opus-5-5               1M       128K     yes       yes   \n"
        "MockUpper     mock-vision                   128K     4K       no        yes   \n"
        "Claude-Proxy  claude-opus-5-5               1M       128K     yes       yes   \n"
    )
    assert pi.usable_models(table) == [
        "anthropic/claude-haiku-4-5",
        "openai-codex/gpt-6-luna",
        "openrouter/anthropic/claude-haiku-5.5",
        "claude-bridge/claude-opus-5-5",
        "MockUpper/mock-vision",  # a custom provider's id as Pi prints it
        "Claude-Proxy/claude-opus-5-5",
    ]
    assert pi.has_table(table) and not pi.has_table("No models available. Use /login")


# ------------------------------------------------- end to end: brain -> dry-run action
async def hub_task(cfg, text="open a new Safari tab"):
    """One spoken-free task through the brain (Hub, unix socket), as the
    FixtureApp client: every command acknowledged, events until the task
    ends or fails."""
    hub = Hub(cfg)
    events = []
    try:
        with TemporaryDirectory(dir="/tmp") as tmp:
            async with (
                unix_serve(hub.websocket, tmp + "/ws"),
                unix_connect(tmp + "/ws", uri="ws://localhost/v1/session") as ws,
            ):
                await send(
                    ws,
                    "session.create",
                    mode="dry-run",
                    modes=["dry-run", "background", "drive"],
                    target_app="FixtureApp",
                )
                await ws.send(jpeg_frame())
                await send(ws, "input.text.append", text=text)
                async with asyncio.timeout(20):
                    while True:
                        ev = json.loads(await ws.recv())
                        events.append(ev)
                        d = ev["data"]
                        if ev["type"] == "computer.commands":
                            for c in d["cmds"]:
                                await send(
                                    ws,
                                    "computer.command.results",
                                    results=[dict(cmd_id=c["cmd_id"], at=1, ok=True)],
                                )
                        elif ev["type"] == "error":
                            break
                        elif ev["type"] == "task.updated" and d.get("state") in ("done", "stopped", "failed"):
                            break
    finally:
        await pi.close_all()
    return events


def test_open_a_new_safari_tab_reaches_a_dry_run_action_through_pi(stub):
    """Speech-free text task -> Freefall brain -> pi: provider -> stub Pi in RPC
    mode -> text lines -> LineParser -> safety gate -> dry-run command for the
    FixtureApp client, acknowledged, task done."""
    cfg = Config(provider=SPEC, decider="local", pi_bin=stub.exe, data_dir=str(stub.home / "data"))
    events = asyncio.run(hub_task(cfg))
    assert not [e for e in events if e["type"] == "error"]
    final = [e["data"] for e in events if e["type"] == "task.updated"][-1]
    assert final["state"] == "done", final
    cmds = [c for e in events if e["type"] == "computer.commands" for c in e["data"]["cmds"]]
    assert [c["line"] for c in cmds] == ["press cmd+t", 'done "opened a new Safari tab"']
    safety = [e["data"] for e in events if e["type"] == "computer.safety.finished"]
    assert safety and all(s["outcome"] == "allow" for s in safety)  # the same gate as every provider
    created = next(e["data"] for e in events if e["type"] == "session.created")
    assert created["provider"] == SPEC
    prompts = [m for m in stub.received() if m.get("type") == "prompt"]
    assert len(prompts) == 1 and len(prompts[0]["images"]) == 1  # the screenshot, never a file
    assert "<instructions>" in prompts[0]["message"] and "open a new Safari tab" in prompts[0]["message"]
    assert len(stub.starts()) == 1  # the warm-up started it; the task reused it


@pytest.mark.parametrize(
    "error, message",
    [
        # As protocol/pi-error-cases.json shows it: no advice to re-enter a key in Freefall (Pi keeps it).
        (
            '403: {"error":{"message":"Your input was flagged by moderation.","code":403}}',
            "Model call failed (pi:openai-codex/gpt-6-luna): Pi: openai-codex refused the request (403): "
            "Your input was flagged by moderation.",
        ),
        (
            '401: {"message":"API key expired.","code":401}',
            "Model call failed (pi:openai-codex/gpt-6-luna): " + pi.signed_out_text("openai-codex"),
        ),
        # A busy server: the brain plans the turn once more, then says what to do.
        (
            '429: {"message":"Rate limit reached"}',
            "Model call failed (pi:openai-codex/gpt-6-luna): Wait a minute or pick another model. "
            "(the model call failed after one retry: Pi: 429: Rate limit reached)",
        ),
    ],
)
def test_the_app_gets_a_pi_failure_in_these_words(stub, error, message):
    stub.mode("error", PI_STUB_ERROR=error)
    cfg = Config(provider=SPEC, decider="local", pi_bin=stub.exe, data_dir=str(stub.home / "data"))
    events = asyncio.run(hub_task(cfg))
    assert [e["data"]["message"] for e in events if e["type"] == "error"] == [message]
    assert "Re-enter the key" not in message


def test_a_refusal_through_pi_never_asks_to_re_enter_a_key_in_freefall():
    for raw in (
        '403: {"error":{"message":"Your input was flagged by moderation.","code":403}}',
        "Mistral API error (403): Forbidden",
        "Request failed: HTTP 403 from the proxy",
    ):
        step = next_step(pi.pi_error("openrouter", raw))
        assert step is None or "key" not in step.lower(), raw
    assert next_step(pi.from_pi("Pi stopped: HTTP 401 from the proxy")) is None
    assert next_step(ProviderError("HTTP 403 from api.openai.com: no")).startswith("Re-enter the key")  # others keep it
