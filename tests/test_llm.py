#!/usr/bin/env python3
"""Tests for the pyllmrouter integration layer (``apexmusic.llm.chat``) and the provider CLI wiring.

The provider backends themselves (Claude Agent SDK, Anthropic API, Gemini, Ollama, llama.cpp ...) are
tested in the ``pyllmrouter`` package; here we verify the application contract: defaults, precedence,
auto-detection only when nothing is set, and the CLI plumbing.
"""

import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from pyllmrouter import LLMError, NoProviderAvailableError, Provider, ProviderStatus, RouterChat
from pyllmrouter.providers import AnthropicChat, GeminiChat, OllamaChat
from typer.testing import CliRunner

from apexmusic import __main__ as cli
from apexmusic.constants import DEFAULT_CLAUDE_MODEL, DEFAULT_OLLAMA_MODEL
from apexmusic.llm.chat import APEX_DEFAULT_MODELS, AbstractChat, create_llm


def _only_available(*available: Provider):
    """Patch pyllmrouter's probe so exactly ``available`` providers look usable."""

    def probe(provider):
        from pyllmrouter import normalize_provider

        p = normalize_provider(provider)
        return ProviderStatus(p, p in available, "stub")

    return patch("pyllmrouter.registry.probe_provider", probe)


class TestApplicationDefaults:
    def test_default_models_cover_the_two_providers_with_app_defaults(self):
        assert APEX_DEFAULT_MODELS == {
            Provider.ANTHROPIC: DEFAULT_CLAUDE_MODEL,
            Provider.OLLAMA: DEFAULT_OLLAMA_MODEL,
        }

    def test_ollama_default_model_has_no_stray_whitespace(self):
        assert DEFAULT_OLLAMA_MODEL.strip() == DEFAULT_OLLAMA_MODEL

    def test_abstract_chat_is_the_pyllmrouter_base(self):
        from pyllmrouter import BaseChat

        assert AbstractChat is BaseChat


class TestExplicitProvider:
    def test_claude_alias_is_the_anthropic_api_with_the_app_model(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
        chat = create_llm("claude")
        assert isinstance(chat, AnthropicChat)
        assert chat.model == DEFAULT_CLAUDE_MODEL

    def test_ollama_with_the_app_model(self):
        chat = create_llm("ollama")
        assert isinstance(chat, OllamaChat)
        assert chat.model == DEFAULT_OLLAMA_MODEL

    def test_env_model_beats_the_app_default(self, monkeypatch):
        monkeypatch.setenv("OLLAMA_MODEL", "from-env")
        assert create_llm("ollama").model == "from-env"

    def test_explicit_model_beats_env(self, monkeypatch):
        monkeypatch.setenv("OLLAMA_MODEL", "from-env")
        assert create_llm("ollama", "explicit").model == "explicit"

    def test_blank_model_means_default(self):
        assert create_llm("ollama", "   ").model == DEFAULT_OLLAMA_MODEL

    def test_provider_without_app_default_uses_its_own(self, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "k")
        chat = create_llm("gemini")
        assert isinstance(chat, GeminiChat)
        assert chat.model == "gemini-3.5-flash"

    def test_provider_options_are_forwarded(self):
        chat = create_llm("ollama", base_url="http://box:1/")
        assert isinstance(chat, OllamaChat)
        assert chat.base_url == "http://box:1"

    def test_explicit_provider_is_never_probed(self):
        with patch("pyllmrouter.registry.probe_provider", side_effect=AssertionError("must not probe")):
            create_llm("ollama")

    def test_unknown_provider_is_an_error_not_a_fallback(self):
        with _only_available(Provider.OLLAMA), pytest.raises(LLMError, match="Unknown provider"):
            create_llm("openai")


class TestEnvironmentSelection:
    def test_llm_backend_env_is_honoured(self, monkeypatch):
        monkeypatch.setenv("LLM_BACKEND", "ollama")
        assert create_llm().provider is Provider.OLLAMA

    def test_explicit_provider_beats_llm_backend_env(self, monkeypatch):
        monkeypatch.setenv("LLM_BACKEND", "ollama")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
        assert create_llm("claude").provider is Provider.ANTHROPIC

    def test_llmrouter_provider_env_is_honoured(self, monkeypatch):
        monkeypatch.setenv("LLMROUTER_PROVIDER", "ollama")
        assert create_llm().provider is Provider.OLLAMA


class TestAutoDetection:
    def test_unset_provider_auto_detects_in_priority_order(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
        with _only_available(Provider.ANTHROPIC, Provider.OLLAMA):
            chat = create_llm()
        assert chat.provider is Provider.ANTHROPIC  # Claude API outranks local Ollama
        assert chat.model == DEFAULT_CLAUDE_MODEL

    def test_falls_through_to_local_ollama(self):
        with _only_available(Provider.OLLAMA):
            chat = create_llm("", "")
        assert chat.provider is Provider.OLLAMA
        assert chat.model == DEFAULT_OLLAMA_MODEL

    def test_nothing_available_is_a_clear_error(self):
        with _only_available(), pytest.raises(NoProviderAvailableError, match="claude-agent-token"):
            create_llm()


def _router_config(text: str) -> None:
    """Write the user's pyllmrouter configuration file (an empty folder of this test)."""
    Path(os.environ["LLMROUTER_CONFIG"]).write_text(text, encoding="utf-8")


def _candidate(chat: AbstractChat, provider: Provider) -> AbstractChat:
    """Return the chat a router uses for ``provider``, as if every provider were reachable."""
    assert isinstance(chat, RouterChat)
    with patch("pyllmrouter.router.probe_provider", lambda p: ProviderStatus(p, True, "stub")):
        return chat._chat_for(provider)


class TestWebSearch:
    """Prompts must not be sent to a search engine, or answered from one, unless the caller wants that."""

    def test_it_is_off_even_when_the_environment_turns_it_on(self, monkeypatch):
        monkeypatch.setenv("LLMROUTER_WEB_SEARCH", "1")
        assert create_llm("ollama").web_search is False

    def test_it_is_off_for_every_provider_of_a_quota_router(self, monkeypatch):
        monkeypatch.setenv("LLMROUTER_WEB_SEARCH", "1")
        monkeypatch.setenv("LLMROUTER_SWITCH_ON_QUOTA", "1")
        chat = create_llm("ollama")
        assert _candidate(chat, Provider.OLLAMA).web_search is False
        assert _candidate(chat, Provider.LLAMACPP).web_search is False

    @pytest.mark.parametrize("quota", ["0", "1"])
    @pytest.mark.parametrize(("value", "expected"), [(True, True), (None, True), (False, False)])
    def test_the_caller_can_turn_it_on_or_leave_it_to_the_user(self, monkeypatch, quota, value, expected):
        monkeypatch.setenv("LLMROUTER_WEB_SEARCH", "1")
        monkeypatch.setenv("LLMROUTER_SWITCH_ON_QUOTA", quota)
        chat = create_llm("ollama", web_search=value)
        if quota == "1":
            chat = _candidate(chat, Provider.OLLAMA)
        assert chat.web_search is expected


class TestFailoverRouter:
    @pytest.fixture
    def failover(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
        _router_config("[router]\nfailover = true\n")

    @pytest.mark.usefixtures("failover")
    def test_the_application_default_is_used(self):
        assert _candidate(create_llm(), Provider.ANTHROPIC).model == DEFAULT_CLAUDE_MODEL

    @pytest.mark.usefixtures("failover")
    def test_the_environment_model_beats_the_application_default(self, monkeypatch):
        monkeypatch.setenv("CLAUDE_MODEL", "from-env")
        chat = create_llm()
        assert _candidate(chat, Provider.ANTHROPIC).model == "from-env"
        assert _candidate(chat, Provider.OLLAMA).model == DEFAULT_OLLAMA_MODEL

    def test_the_configured_model_beats_the_application_default(self):
        _router_config('[router]\nfailover = true\n[capabilities.ollama]\nmodel = "from-file"\n')
        assert _candidate(create_llm(), Provider.OLLAMA).model == "from-file"

    @pytest.mark.usefixtures("failover")
    def test_a_model_without_a_provider_is_an_error_instead_of_being_ignored(self):
        with pytest.raises(LLMError, match="--provider"):
            create_llm(None, "my-model")

    @pytest.mark.usefixtures("failover")
    def test_a_model_with_a_provider_is_used(self, monkeypatch):
        assert create_llm("ollama", "m").model == "m"
        monkeypatch.setenv("LLMROUTER_PROVIDER", "ollama")
        assert create_llm(None, "m").model == "m"

    def test_a_quota_router_accepts_a_model(self, monkeypatch):
        monkeypatch.setenv("LLMROUTER_SWITCH_ON_QUOTA", "1")
        with _only_available(Provider.OLLAMA):
            assert _candidate(create_llm(None, "m"), Provider.OLLAMA).model == "m"


class TestCliWiring:
    def test_state_defaults_mean_auto_detect(self):
        assert not cli._State().provider
        assert not cli._State().model

    def test_get_llm_uses_cli_state(self, monkeypatch):
        monkeypatch.setattr(cli, "_state", cli._State(provider="ollama", model="m1"))
        chat = cli._get_llm()
        assert (chat.provider, chat.model) == (Provider.OLLAMA, "m1")

    def test_get_llm_arguments_override_state(self, monkeypatch):
        monkeypatch.setattr(cli, "_state", cli._State(provider="ollama", model="m1"))
        assert cli._get_llm("ollama", "m2").model == "m2"

    def test_providers_command_table(self):
        statuses = [
            ProviderStatus(Provider.ANTHROPIC, True, "key set"),
            ProviderStatus(Provider.OLLAMA, False, "down"),
        ]
        with (
            patch("pyllmrouter.probe_providers", return_value=statuses),
            patch("pyllmrouter.probe_embedders", return_value=[]),
        ):
            result = CliRunner().invoke(cli.app, ["providers"])
        assert result.exit_code == 0
        assert "1. [OK ] anthropic" in result.output
        assert "2. [-- ] ollama" in result.output

    def test_providers_command_json_and_exit_code_when_none_available(self):
        statuses = [ProviderStatus(Provider.OLLAMA, False, "down")]
        with (
            patch("pyllmrouter.probe_providers", return_value=statuses),
            patch("pyllmrouter.probe_embedders", return_value=[]),
        ):
            result = CliRunner().invoke(cli.app, ["providers", "--json"])
        assert result.exit_code == 1
        assert json.loads(result.output) == [{"provider": "ollama", "available": False, "detail": "down"}]

    def test_global_provider_option_defaults_to_unset_and_is_applied(self, monkeypatch):
        monkeypatch.setattr(cli, "_state", cli._State())
        seen = {}
        monkeypatch.setattr(cli, "_handle_providers", lambda **_kw: seen.update(state=cli._state) or 0)
        CliRunner().invoke(cli.app, ["providers"])
        assert not seen["state"].provider
        assert not seen["state"].model
        CliRunner().invoke(cli.app, ["--provider", "gemini", "--model", "g1", "providers"])
        assert (seen["state"].provider, seen["state"].model) == ("gemini", "g1")


class _FakeChat:
    def __init__(self, *, connected: bool, provider: Provider = Provider.OLLAMA, model: str = "m") -> None:
        self.provider, self.model, self._connected = provider, model, connected

    def verify_connection(self) -> bool:
        return self._connected


class TestChatHandler:
    def test_no_usable_provider_returns_1(self):
        with patch.object(cli, "_get_llm", side_effect=NoProviderAvailableError([])):
            assert cli._handle_chat() == 1

    def test_unreachable_ollama_prints_the_hint_and_returns_1(self, capsys):
        with patch.object(cli, "_get_llm", return_value=_FakeChat(connected=False, model="qwen")):
            assert cli._handle_chat("ollama", "qwen") == 1
        out = capsys.readouterr().out
        assert "ollama serve" in out
        assert "ollama pull qwen" in out

    def test_unreachable_other_provider_returns_1_without_ollama_hint(self, capsys):
        fake = _FakeChat(connected=False, provider=Provider.GEMINI, model="g")
        with patch.object(cli, "_get_llm", return_value=fake):
            assert cli._handle_chat("gemini") == 1
        assert "ollama serve" not in capsys.readouterr().out

    def test_connected_runs_the_loop(self):
        fake = _FakeChat(connected=True)
        with (
            patch.object(cli, "_get_llm", return_value=fake),
            patch.object(cli.typer, "prompt", return_value=""),
            patch.object(cli, "_chat_loop", return_value=0) as loop,
        ):
            assert cli._handle_chat() == 0
        loop.assert_called_once_with(fake, "")


class TestLyricsCommandsProviderPrecedence:
    """``lyrics`` and ``infer-lyrics``: command options, else the global --provider/--model, else unset."""

    @pytest.mark.parametrize(
        ("command", "handler"),
        [("lyrics", "_handle_new_lyrics_data"), ("infer-lyrics", "_handle_infer_lyrics")],
    )
    def test_nothing_set_means_auto_detection(self, monkeypatch, command, handler):
        monkeypatch.setattr(cli, "_state", cli._State())
        seen = {}
        monkeypatch.setattr(cli, handler, lambda **kw: seen.update(kw) or 0)
        assert CliRunner().invoke(cli.app, [command, "rain"]).exit_code == 0
        assert seen["backend"] is None  # unset -> create_llm auto-detects (no hard-coded "claude"/"ollama")
        assert seen["model"] is None

    @pytest.mark.parametrize(
        ("command", "handler"),
        [("lyrics", "_handle_new_lyrics_data"), ("infer-lyrics", "_handle_infer_lyrics")],
    )
    def test_global_provider_and_model_apply(self, monkeypatch, command, handler):
        seen = {}
        monkeypatch.setattr(cli, handler, lambda **kw: seen.update(kw) or 0)
        result = CliRunner().invoke(cli.app, ["--provider", "gemini", "--model", "g1", command, "rain"])
        assert result.exit_code == 0
        assert (seen["backend"], seen["model"]) == ("gemini", "g1")

    @pytest.mark.parametrize(
        ("command", "handler"),
        [("lyrics", "_handle_new_lyrics_data"), ("infer-lyrics", "_handle_infer_lyrics")],
    )
    def test_command_options_beat_global_options(self, monkeypatch, command, handler):
        seen = {}
        monkeypatch.setattr(cli, handler, lambda **kw: seen.update(kw) or 0)
        args = ["--provider", "gemini", "--model", "g1", command, "rain", "--backend", "ollama", "--model", "m2"]
        assert CliRunner().invoke(cli.app, args).exit_code == 0
        assert (seen["backend"], seen["model"]) == ("ollama", "m2")


class TestNewProviders:
    """The two providers added in pyllmrouter 0.3.0 resolve through the application layer."""

    def test_antigravity_and_its_agy_alias(self, monkeypatch):
        monkeypatch.setenv("AGY_CLI_PATH", sys.executable)  # any existing executable stands in for agy
        from pyllmrouter.providers import AntigravityChat

        for name in ("antigravity", "agy"):
            chat = create_llm(name)
            assert isinstance(chat, AntigravityChat)
            assert chat.provider is Provider.ANTIGRAVITY
            assert not chat.model  # no application default: the CLI's own default model

    def test_codex(self):
        from pyllmrouter.providers import CodexChat

        chat = create_llm("codex")
        assert isinstance(chat, CodexChat)
        assert chat.provider is Provider.CODEX

    def test_codex_comes_right_before_ollama_in_auto_detection(self):
        with _only_available(Provider.CODEX, Provider.OLLAMA):
            assert create_llm().provider is Provider.CODEX
        with _only_available(Provider.OLLAMA, Provider.LLAMACPP):
            assert create_llm().provider is Provider.OLLAMA

    def test_legacy_gemini_cli_name_still_resolves_to_antigravity(self, monkeypatch):
        monkeypatch.setenv("AGY_CLI_PATH", sys.executable)
        assert create_llm("gemini-cli").provider is Provider.ANTIGRAVITY
