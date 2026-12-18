"""The app's model choice against the user's config (public #1276): with a
minimal config.toml that names a model for the same local server, that model
is used, not the app's Local default. A model on another service does not
replace the app's choice, which decides the company the app names to the
user. A 404 names the model and the setting it came from."""

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from freefall.cli import build_parser, cmd_serve
from freefall.config import PI_COMPANIES, PI_UNKNOWN_COMPANY, _service, load_config, pi_recipient
from freefall.providers import _http
from freefall.providers.base import Message, ProviderError
from freefall.providers.openai_compatible import OpenAICompatibleProvider

APP_DEFAULT = "ollama:qwen2.5vl:7b"  # the app's Local default (BrainLaunch.swift)
MINIMAL = '[keys]\nollama = "OLLAMA_API_KEY"\n'


@pytest.fixture(autouse=True)
def _no_provider_env(monkeypatch):
    monkeypatch.delenv("FREEFALL_PROVIDER", raising=False)


def config_file(tmp_path, text):
    path = tmp_path / "config.toml"
    path.write_text(text)
    return path


def test_the_model_in_a_minimal_config_wins_over_the_app_default(tmp_path):
    path = config_file(tmp_path, 'provider = "ollama:Qwen3-VL-4B-Instruct-MLX-4bit"\n' + MINIMAL)
    cfg = load_config(path, app_provider=APP_DEFAULT)
    assert cfg.provider == "ollama:Qwen3-VL-4B-Instruct-MLX-4bit"
    assert "provider" in cfg.named
    assert cfg.provider_note == (
        "planner ollama:Qwen3-VL-4B-Instruct-MLX-4bit from your config file or environment, "
        "not the app's ollama:qwen2.5vl:7b"
    )


def test_a_config_without_a_provider_uses_the_app_choice(tmp_path):
    cfg = load_config(config_file(tmp_path, MINIMAL), app_provider=APP_DEFAULT)
    assert cfg.provider == APP_DEFAULT and not cfg.provider_note
    assert cfg.key_envs["ollama"] == ["OLLAMA_API_KEY"]


def test_the_environment_counts_as_the_users_choice(tmp_path, monkeypatch):
    monkeypatch.setenv("FREEFALL_PROVIDER", "ollama:llava:13b")
    cfg = load_config(config_file(tmp_path, MINIMAL), app_provider=APP_DEFAULT)
    assert cfg.provider == "ollama:llava:13b"


def test_a_config_model_on_another_service_does_not_replace_the_app_choice(tmp_path):
    """The app told the user which company gets the screen: it must not change behind it."""
    path = config_file(tmp_path, 'provider = "openrouter:google/gemini-3.1-flash-lite"\n')
    cfg = load_config(path, app_provider=APP_DEFAULT)
    assert cfg.provider == APP_DEFAULT
    assert "app chose ollama:qwen2.5vl:7b on another service" in cfg.provider_note
    assert "Settings > Models" in cfg.provider_note
    # The Demo model in the app stays the Demo model.
    assert load_config(path, app_provider="fake:demo").provider == "fake:demo"


def test_an_explicit_provider_flag_wins_over_both(tmp_path):
    path = config_file(tmp_path, 'provider = "ollama:a"\n')
    cfg = load_config(path, {"provider": "ollama:b"}, app_provider="ollama:c")
    assert cfg.provider == "ollama:b" and not cfg.provider_note


def test_serve_prints_which_model_it_uses(tmp_path, monkeypatch, capsys):
    path = config_file(tmp_path, 'provider = "ollama:Qwen3-VL-4B-Instruct-MLX-4bit"\n' + MINIMAL)

    async def fake_serve(host, port, cfg, *a, **kw):
        print(f"serving {cfg.provider}")

    monkeypatch.setattr("freefall.server.serve", fake_serve)
    args = build_parser().parse_args(["serve", "--config", str(path), "--app-provider", APP_DEFAULT])
    assert args.func(args) in (None, 0)
    out = capsys.readouterr().out
    assert "note: planner ollama:Qwen3-VL-4B-Instruct-MLX-4bit from your config file" in out
    assert "serving ollama:Qwen3-VL-4B-Instruct-MLX-4bit" in out
    assert cmd_serve is args.func


def test_a_404_names_the_model_and_where_it_is_set(monkeypatch):
    body = {"error": {"message": "Model 'qwen2.5vl:7b' not found. Available models: Qwen3-VL-4B-Instruct-MLX-4bit"}}

    async def run():
        transport = httpx.MockTransport(lambda r: httpx.Response(404, json=body))
        async with httpx.AsyncClient(transport=transport) as client:
            monkeypatch.setattr(_http, "client", lambda base_url: client)
            p = OpenAICompatibleProvider("qwen2.5vl:7b", None, "http://127.0.0.1:8000/v1", vendor="ollama")
            async for _ in p.stream([Message("user", "hi")]):
                pass

    with pytest.raises(ProviderError) as caught:
        asyncio.run(run())
    text = str(caught.value)
    assert text.startswith("HTTP 404 from 127.0.0.1: Model 'qwen2.5vl:7b' not found. Available models:")
    assert 'asked this server for the model "ollama:qwen2.5vl:7b", from the `provider` setting' in text
    assert 'provider = "ollama:<model name>"' in text and "Settings > Models" in text


def test_other_errors_get_no_model_hint(monkeypatch):
    async def run():
        transport = httpx.MockTransport(lambda r: httpx.Response(401, json={"error": {"message": "API key required"}}))
        async with httpx.AsyncClient(transport=transport) as client:
            monkeypatch.setattr(_http, "client", lambda base_url: client)
            p = OpenAICompatibleProvider("m", None, "http://127.0.0.1:8000/v1", vendor="ollama")
            async for _ in p.stream([Message("user", "hi")]):
                pass

    with pytest.raises(ProviderError) as caught:
        asyncio.run(run())
    assert "provider" not in str(caught.value)


@pytest.mark.parametrize(
    "app, config, wins",
    [
        # Self-hosted servers: the vendor is the server, so the config model wins.
        ("ollama:qwen2.5vl:7b", "ollama:llava:13b", True),
        ("lmstudio:a", "lmstudio:b", True),
        ("vllm:a", "vllm:b", True),
        ("openai-compatible:a", "openai-compatible:b", True),
        # A direct vendor is one company.
        ("anthropic:claude-haiku-5-5", "anthropic:claude-sonnet-5-5", True),
        # Routing vendors: the model company decides who gets the screen.
        ("openrouter:google/gemini-3.1-flash-lite", "openrouter:google/gemini-3.1-pro", True),
        ("openrouter:google/gemini-3.1-flash-lite", "openrouter:anthropic/claude-haiku-5.5", False),
        ("openrouter:Google/gemini-3.1-flash-lite", "openrouter:google/gemini-3.1-pro", True),
        ("vercel:openai/gpt-6-luna", "vercel:openai/gpt-6-terra", True),
        ("vercel:openai/gpt-6-luna", "vercel:xai/grok-5", False),
        ("openrouter:some-model", "openrouter:other-model", False),
        # Specs that wrap another spec compare what they wrap.
        ("structured:openrouter:google/a", "structured:openrouter:google/b", True),
        ("structured:openrouter:google/a", "structured:openrouter:anthropic/b", False),
        ("jev:openrouter:typesafe/jev-1.14", "typesafe:openrouter:typesafe/jev-1.15", True),
        ("jev:openrouter:typesafe/jev-1.14", "jev:openrouter:anthropic/x", False),
        ("jev:openrouter:typesafe/jev-1.14", "jev:jev-1.14", False),
        ("jev", "jev:jev-1.14", True),
        # Pi: the company is the one behind Pi's provider, and through a
        # provider that hosts other companies' models, the model's company too.
        ("pi:openai-codex/gpt-6-luna", "pi:openai-codex/gpt-6.1-terra", True),
        ("pi:openai-codex/gpt-6-luna", "pi:openai-codex/gpt-6-luna:high", True),
        ("pi:openai-codex/gpt-6-luna", "pi:anthropic/claude-opus-5-5", False),
        ("pi:openai-codex/gpt-6-luna", "pi:openrouter/openai/gpt-6-luna", False),
        ("pi:openai-codex/gpt-6-luna", "chatgpt:", False),
        ("pi:openai-codex/gpt-6-luna", "pi:", False),
        ("pi:openrouter/google/gemini-3.1-flash-lite", "pi:openrouter/google/gemini-3.1-pro:low", True),
        ("pi:openrouter/google/gemini-3.1-flash-lite", "pi:openrouter/anthropic/claude-haiku-5.5", False),
        # Copilot forwards a claude-... id to Anthropic and a gpt-... id to OpenAI.
        ("pi:github-copilot/gpt-5", "pi:github-copilot/claude-sonnet-4.5", False),
        ("pi:github-copilot/gpt-5", "pi:github-copilot/gpt-4.1", True),
        ("pi:openai-codex/gpt-6-luna", "pi:openai/gpt-6-terra", True),  # OpenAI either way
        ("pi:openrouter/~anthropic/claude-sonnet-latest", "pi:openrouter/anthropic/claude-x", True),
        ("openrouter:~anthropic/claude-sonnet-latest", "openrouter:anthropic/claude-haiku-5.5", True),
        ("openrouter:google/gemini-3.1-flash-lite", "pi:openrouter/google/gemini-3.1-flash-lite", False),
    ],
)
def test_the_config_wins_only_on_the_same_company(tmp_path, app, config, wins):
    """Through a router (OpenRouter, Vercel, a Pi provider that hosts other
    companies' models) or a wrapped spec, the same vendor is not the same company."""
    cfg = load_config(config_file(tmp_path, f'provider = "{config}"\n'), app_provider=app)
    assert cfg.provider == (config if wins else app)
    assert ("on another service" in cfg.provider_note) is not wins


# Who receives the screen for each pi: spec, as the app and the Linux client name it too.
DISCLOSURE_CASES = json.loads(
    (Path(__file__).parents[1] / "protocol" / "pi-disclosure-cases.json").read_text(encoding="utf-8")
)


@pytest.mark.parametrize("case", DISCLOSURE_CASES["cases"], ids=lambda c: repr(c["model"]))
def test_a_pi_spec_names_the_company_the_shared_cases_name(case):
    assert pi_recipient(case["model"]) == case["name"]


def test_two_pi_specs_are_one_service_exactly_when_they_are_named_the_same():
    """So a config file can switch the model only within the company the
    app named (public #1276), for every pair of the shared cases."""
    models = [c["model"] for c in DISCLOSURE_CASES["cases"]]
    for a in models:
        for b in models:
            same = _service("pi:" + a) == _service("pi:" + b)
            assert same == (pi_recipient(a) == pi_recipient(b)), (a, b)
    assert DISCLOSURE_CASES["unknown"] == PI_UNKNOWN_COMPANY
    assert len(PI_COMPANIES) == 44


def test_a_pi_spec_is_the_company_behind_its_pi_provider():
    assert _service("pi:openai-codex/gpt-6-luna") == ("pi", "OpenAI")
    assert _service("pi:openai-codex/gpt-6-luna:low") == ("pi", "OpenAI")
    assert _service("pi:openrouter/google/gemini-3.1-flash-lite") == ("pi", "OpenRouter (Google model)")
    assert _service("pi:OpenRouter/Google/gemini-3.1-flash-lite:high") == ("pi", "OpenRouter (Google model)")
    assert _service("pi:openrouter/some-model") == ("pi", "OpenRouter")
    assert _service("pi:groq/meta-llama/llama-4-scout") == ("pi", "Groq")  # one company, not a host of others
    assert _service("pi:") == _service("pi:gpt-6-luna") == _service("pi:openai-codex/") == ("pi", PI_UNKNOWN_COMPANY)
    assert _service("structured:pi:openai-codex/gpt-6-luna") == ("structured", "pi", "OpenAI")
    # Read as the brain reads it: only ASCII blanks are trimmed, so an id with
    # another control character is not taken for a known provider.
    assert _service("pi:\x1copenai-codex/gpt-6-luna") == ("pi", "\x1copenai-codex")
