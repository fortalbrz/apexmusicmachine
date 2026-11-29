#!/usr/bin/env python3
"""Unit tests for the chat module.

Tests for AbstractChat, OllamaChat, and ClaudeChat classes.
"""

from unittest.mock import Mock, patch

import pytest
import requests

from apexmusic.constants import DEFAULT_CLAUDE_MODEL, DEFAULT_OLLAMA_MODEL
from apexmusic.llm.chat import ClaudeChat, LLMError, OllamaChat


class TestAbstractChat:
    """Tests for AbstractChat base class."""

    def test_init(self):
        """Test AbstractChat initialization."""
        # Can't instantiate abstract class directly, so we test through subclass
        chat = OllamaChat()
        assert chat.conversation_history == []

    def test_reset_conversation(self):
        """Test resetting conversation history."""
        chat = OllamaChat()
        chat.conversation_history = [{"role": "user", "content": "test"}]
        chat.reset_conversation()
        assert chat.conversation_history == []

    def test_get_history(self):
        """Test getting conversation history."""
        chat = OllamaChat()
        chat.conversation_history = [{"role": "user", "content": "test"}]
        history = chat.get_history()
        assert history == [{"role": "user", "content": "test"}]
        # Verify it's a copy, not reference
        history.append({"role": "assistant", "content": "response"})
        assert len(chat.conversation_history) == 1

    def test_set_system_message_new(self):
        """Test setting system message when history is empty."""
        chat = OllamaChat()
        chat.set_system_message("You are helpful.")
        assert len(chat.conversation_history) == 1
        assert chat.conversation_history[0]["role"] == "system"
        assert chat.conversation_history[0]["content"] == "You are helpful."

    def test_set_system_message_replace(self):
        """Test replacing existing system message."""
        chat = OllamaChat()
        chat.conversation_history = [
            {"role": "system", "content": "Old system message"},
            {"role": "user", "content": "test"},
        ]
        chat.set_system_message("New system message")
        assert len(chat.conversation_history) == 2
        assert chat.conversation_history[0]["role"] == "system"
        assert chat.conversation_history[0]["content"] == "New system message"
        assert chat.conversation_history[1]["role"] == "user"


class TestOllamaChat:
    """Tests for OllamaChat class."""

    def test_init_defaults(self):
        """Test OllamaChat initialization with defaults."""
        chat = OllamaChat()
        assert chat.model == DEFAULT_OLLAMA_MODEL
        assert chat.base_url == "http://localhost:11434"
        assert chat.api_url == "http://localhost:11434/api/chat"

    def test_init_custom_values(self):
        """Test OllamaChat initialization with custom values."""
        chat = OllamaChat(model="llama2", base_url="http://127.0.0.1:8080")
        assert chat.model == "llama2"
        assert chat.base_url == "http://127.0.0.1:8080"
        assert chat.api_url == "http://127.0.0.1:8080/api/chat"

    def test_init_empty_model_defaults(self, monkeypatch):
        """Test that empty model name defaults to qwen2.5:14b."""
        monkeypatch.delenv("OLLAMA_MODEL", raising=False)
        chat = OllamaChat(model="", base_url="http://localhost:11434")
        assert chat.model == DEFAULT_OLLAMA_MODEL

    def test_init_none_model_defaults(self, monkeypatch):
        """Test that None model name defaults to qwen2.5:14b."""
        monkeypatch.delenv("OLLAMA_MODEL", raising=False)
        chat = OllamaChat(model=None, base_url="http://localhost:11434")
        assert chat.model == DEFAULT_OLLAMA_MODEL

    def test_verify_connection_success(self):
        """Test successful connection verification."""
        chat = OllamaChat()
        chat.client = Mock()
        chat.client.list.return_value = []

        assert chat._verify_connection() is True
        chat.client.list.assert_called_once()

    def test_verify_connection_failure(self):
        """Test failed connection verification."""
        chat = OllamaChat()
        chat.client = Mock()
        chat.client.list.side_effect = Exception("Connection error")

        assert chat._verify_connection() is False

    def test_chat_stream_success(self):
        """Test successful chat stream."""
        chat = OllamaChat()
        chat.client = Mock()
        chat.client.chat.return_value = [
            {"message": {"content": "Hello"}},
            {"message": {"content": " "}},
            {"message": {"content": "world"}},
        ]

        result = list(chat.chat_stream("Hi"))
        assert "".join(result) == "Hello world"
        assert len(chat.conversation_history) == 2
        assert chat.conversation_history[0]["role"] == "user"
        assert chat.conversation_history[1]["role"] == "assistant"

    def test_chat_stream_with_max_tokens(self):
        """Test chat stream with max_tokens parameter."""
        chat = OllamaChat()
        chat.client = Mock()
        chat.client.chat.return_value = [{"message": {"content": "test"}}]

        list(chat.chat_stream("test", max_tokens=100))

        call_args = chat.client.chat.call_args
        options = call_args[1]["options"]
        assert options["num_predict"] == 100

    def test_chat_non_streaming(self):
        """Test non-streaming chat method."""
        chat = OllamaChat()
        chat.client = Mock()
        chat.client.chat.return_value = [{"message": {"content": "response"}}]

        result = chat.chat("test message")
        assert result == "response"

    def test_chat_stream_request_exception(self):
        """Test chat stream with request exception."""
        chat = OllamaChat()
        chat.client = Mock()
        chat.client.chat.side_effect = Exception("Network error")

        with pytest.raises(LLMError, match="Error communicating with Ollama"):
            list(chat.chat_stream("test"))
        assert chat.conversation_history == []


class TestClaudeChat:
    """Tests for ClaudeChat class."""

    @patch.dict("os.environ", {"CLAUDE_TOKEN": "test-key"})
    def test_init_success(self):
        """Test ClaudeChat initialization with API key."""
        chat = ClaudeChat()
        assert chat.api_key == "test-key"
        assert chat.model == DEFAULT_CLAUDE_MODEL
        assert chat.api_url == "https://api.anthropic.com/v1/messages"

    @patch.dict("os.environ", {}, clear=True)
    def test_init_missing_api_key(self):
        """Test ClaudeChat initialization without API key."""
        with pytest.raises(ValueError, match="ANTHROPIC_API_KEY environment variable is not set"):
            ClaudeChat()

    @patch.dict("os.environ", {"CLAUDE_TOKEN": "test-key"})
    def test_init_custom_model(self):
        """Test ClaudeChat initialization with custom model."""
        chat = ClaudeChat(model="claude-3-opus-20240229")
        assert chat.model == "claude-3-opus-20240229"

    @patch.dict("os.environ", {"CLAUDE_TOKEN": "test-key"})
    @patch("requests.post")
    def test_verify_connection_success(self, mock_post):
        """Test successful Claude API connection verification."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_post.return_value = mock_response

        chat = ClaudeChat()
        assert chat._verify_connection() is True

    @patch.dict("os.environ", {"CLAUDE_TOKEN": "test-key"})
    @patch("requests.post")
    def test_verify_connection_failure(self, mock_post):
        """Test failed Claude API connection verification."""
        mock_post.side_effect = Exception("API error")

        chat = ClaudeChat()
        assert chat._verify_connection() is False

    @patch.dict("os.environ", {"CLAUDE_TOKEN": "test-key"})
    @patch("requests.post")
    def test_chat_stream_success(self, mock_post):
        """Test successful Claude chat stream."""
        chat = ClaudeChat()

        mock_response = Mock()
        mock_response.iter_lines.return_value = [
            b'data: {"delta": {"text": "Hello"}}',
            b'data: {"delta": {"text": " "}}',
            b'data: {"delta": {"text": "Claude"}}',
        ]
        mock_post.return_value = mock_response

        result = list(chat.chat_stream("Hi"))
        assert "".join(result) == "Hello Claude"
        assert len(chat.conversation_history) == 2
        assert chat.conversation_history[0]["role"] == "user"
        assert chat.conversation_history[1]["role"] == "assistant"

    @patch.dict("os.environ", {"CLAUDE_TOKEN": "test-key"})
    @patch("requests.post")
    def test_chat_stream_with_temperature(self, mock_post):
        """Test chat stream with temperature parameter."""
        chat = ClaudeChat()
        mock_response = Mock()
        mock_response.iter_lines.return_value = [b'data: {"delta": {"text": "test"}}']
        mock_post.return_value = mock_response

        list(chat.chat_stream("test", temperature=0.5))

        call_args = mock_post.call_args
        payload = call_args[1]["json"]
        assert abs(payload["temperature"] - 0.5) < 1e-9

    @patch.dict("os.environ", {"CLAUDE_TOKEN": "test-key"})
    @patch("requests.post")
    def test_chat_non_streaming(self, mock_post):
        """Test non-streaming Claude chat method."""
        chat = ClaudeChat()
        mock_response = Mock()
        mock_response.iter_lines.return_value = [b'data: {"delta": {"text": "response"}}']
        mock_post.return_value = mock_response

        result = chat.chat("test message")
        assert result == "response"

    @patch.dict("os.environ", {"CLAUDE_TOKEN": "test-key"})
    def test_init_empty_model_defaults_to_sonnet(self):
        """Test that an empty model falls back to the default Claude model."""
        chat = ClaudeChat(model="")
        assert chat.model == DEFAULT_CLAUDE_MODEL

    @patch.dict("os.environ", {"CLAUDE_TOKEN": "test-key"})
    def test_parse_sse_line_none(self):
        """Test _parse_sse_line with None input returns empty string."""
        assert ClaudeChat._parse_sse_line(None) == ""

    @patch.dict("os.environ", {"CLAUDE_TOKEN": "test-key"})
    def test_parse_sse_line_invalid_json(self):
        """Test _parse_sse_line with invalid JSON returns empty string."""
        assert ClaudeChat._parse_sse_line(b"data: {invalid json}") == ""

    @patch.dict("os.environ", {"CLAUDE_TOKEN": "test-key"})
    @patch("requests.post")
    def test_chat_stream_connection_error(self, mock_post):
        """Test chat stream when request raises RequestException."""
        mock_post.side_effect = requests.exceptions.RequestException("Network error")
        chat = ClaudeChat()
        with pytest.raises(LLMError, match="Error communicating with Claude API"):
            list(chat.chat_stream("test"))
        assert chat.conversation_history == []

    @patch.dict("os.environ", {"CLAUDE_TOKEN": "test-key"})
    @patch("requests.post")
    def test_chat_stream_http_error_includes_api_message(self, mock_post):
        """The API's error message (e.g. low credit balance) must reach the caller."""
        response = requests.models.Response()
        response.status_code = 400
        response._content = (
            b'{"type":"error","error":{"type":"invalid_request_error","message":"Your credit balance is too low"}}'
        )
        mock_post.return_value = response
        chat = ClaudeChat()
        with pytest.raises(LLMError, match="credit balance is too low"):
            chat.chat("test")

    @patch.dict("os.environ", {"CLAUDE_TOKEN": "test-key"})
    @patch("requests.post")
    def test_chat_stream_http_error_non_json_body(self, mock_post):
        """A non-JSON error body falls back to the raw response text."""
        response = requests.models.Response()
        response.status_code = 502
        response._content = b"Bad Gateway"
        mock_post.return_value = response
        chat = ClaudeChat()
        with pytest.raises(LLMError, match="Bad Gateway"):
            chat.chat("test")


class TestOllamaChatBaseUrl:
    def test_init_empty_base_url_defaults(self, monkeypatch):
        """Test that empty base_url defaults to server constant."""
        from apexmusic.constants import DEFAULT_OLLAMA_SERVER

        monkeypatch.delenv("OLLAMA_SERVER", raising=False)
        chat = OllamaChat(base_url="")
        assert chat.base_url == DEFAULT_OLLAMA_SERVER
