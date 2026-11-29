#!/usr/bin/env python3
"""Interactive chat interface for language models via Ollama or Claude API.

_ __ ____  _   _ ___ _  ___
| '_ ` _  || | | / __| |/ __|
| | | | | || |_| |__ | | (__
|_| |_| |_||___,_|___/_| ___|

Apex Music Machine package

This module provides interfaces for chatting with various language models:
- Ollama-hosted models (local)
- Claude API (remote)

Both implementations maintain conversation history and support streaming responses.

@author: Jorge Albuquerque
@email: sonoriabr@gmail.com
"""

import json
import os
import warnings
from abc import ABC, abstractmethod
from collections.abc import Generator

import ollama
import requests

from apexmusic.constants import DEFAULT_CLAUDE_MODEL, DEFAULT_OLLAMA_MODEL, DEFAULT_OLLAMA_SERVER

warnings.filterwarnings("ignore")


class LLMError(RuntimeError):
    """Raised when a chat backend fails to produce a response.

    Callers can rely on this instead of mistaking an error message for model output.
    """


class AbstractChat(ABC):
    """Abstract base class for chat interfaces.

    Defines the interface for different chat implementations (Ollama, Claude, etc.).
    All subclasses must implement these methods.
    """

    def __init__(self) -> None:
        """Initialize the chat interface."""
        self.conversation_history: list[dict[str, str]] = []

    @abstractmethod
    def _verify_connection(self) -> bool:
        """Verify connection to the chat service.

        Returns:
            bool: True if connection successful, False otherwise.
        """

    @abstractmethod
    def chat_stream(
        self, user_message: str, temperature: float = 0.7, max_tokens: int | None = None
    ) -> Generator[str, None, None]:
        """Send message and stream response tokens.

        Args:
            user_message: User's input message.
            temperature: Sampling temperature (0.0 to 2.0). Default 0.7.
            max_tokens: Maximum tokens in response. None for no limit.

        Yields:
            str: Individual response tokens as they arrive.
        """

    @abstractmethod
    def chat(self, user_message: str, temperature: float = 0.7, max_tokens: int | None = None) -> str:
        """Send message and get complete response (non-streaming).

        Args:
            user_message: User's input message.
            temperature: Sampling temperature (0.0 to 2.0). Default 0.7.
            max_tokens: Maximum tokens in response. None for no limit.

        Returns:
            str: Complete response from the model.
        """

    def reset_conversation(self) -> None:
        """Clear conversation history."""
        self.conversation_history = []

    def get_history(self) -> list[dict[str, str]]:
        """Get conversation history.

        Returns:
            List[Dict[str, str]]: Copy of conversation history.
        """
        return self.conversation_history.copy()

    def set_system_message(self, system_message: str) -> None:
        """Set or update system message.

        Args:
            system_message: System prompt to guide model behavior.
        """
        # Remove existing system message if present
        if self.conversation_history and self.conversation_history[0]["role"] == "system":
            self.conversation_history.pop(0)

        # Add new system message at beginning
        self.conversation_history.insert(0, {"role": "system", "content": system_message})


class OllamaChat(AbstractChat):
    """Chat interface for Ollama-hosted language models.

    This class handles conversation management, API communication, and
    response streaming for Ollama-hosted models running locally.
    Uses the official ollama Python package for client communication.

    Attributes:
        model (str): Name of the model to use (default: "qwen").
        base_url (str): Base URL for Ollama API (default: "http://localhost:11434").
        client (ollama.Client): Ollama client with 20-minute timeout.
        conversation_history (List[Dict[str, str]]): Chat history with role and content.
    """

    def __init__(self, model: str | None = DEFAULT_OLLAMA_MODEL, base_url: str | None = DEFAULT_OLLAMA_SERVER) -> None:
        """Initialize the Ollama chat interface.

        Args:
            model: Name of the Ollama model to use.
            base_url: Base URL for the Ollama API endpoint.
        """
        super().__init__()
        if model in {"", None}:
            model = os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
        if base_url in {"", None}:
            base_url = os.getenv("OLLAMA_SERVER", DEFAULT_OLLAMA_SERVER)

        self.model = model
        self.base_url = base_url
        self.api_url = f"{self.base_url}/api/chat"
        self.client = ollama.Client(host=base_url, timeout=1200)

    def _verify_connection(self) -> bool:
        """Verify connection to Ollama server.

        Returns:
            bool: True if connection successful, False otherwise.
        """
        try:
            self.client.list()
            return True
        except Exception:
            return False

    def chat_stream(
        self, user_message: str, temperature: float = 0.7, max_tokens: int | None = None
    ) -> Generator[str, None, None]:
        """Send message and stream response tokens.

        Args:
            user_message: User's input message.
            temperature: Sampling temperature (0.0 to 2.0). Default 0.7.
            max_tokens: Maximum tokens in response. None for no limit.

        Yields:
            str: Individual response tokens as they arrive.
        """
        # Add user message to history
        self.conversation_history.append({"role": "user", "content": user_message})

        # Prepare request options
        options = {
            "temperature": temperature,
        }

        if max_tokens:
            options["num_predict"] = max_tokens

        # Stream response
        full_response = ""
        try:
            response = self.client.chat(
                model=self.model, messages=self.conversation_history, stream=True, options=options
            )

            for chunk in response:
                if "message" in chunk:
                    token = chunk["message"].get("content", "")
                    full_response += token
                    yield token

        except Exception as e:
            self.conversation_history.pop()
            raise LLMError(f"Error communicating with Ollama: {e!s}") from e

        # Add assistant response to history
        self.conversation_history.append({"role": "assistant", "content": full_response})

    def chat(self, user_message: str, temperature: float = 0.7, max_tokens: int | None = None) -> str:
        """Send message and get complete response (non-streaming).

        Args:
            user_message: User's input message.
            temperature: Sampling temperature (0.0 to 2.0). Default 0.7.
            max_tokens: Maximum tokens in response. None for no limit.

        Returns:
            str: Complete response from the model.
        """
        return "".join(self.chat_stream(user_message, temperature, max_tokens))


class ClaudeChat(AbstractChat):
    """Chat interface for Claude API.

    This class handles conversation management and communication with
    the Claude API using the API token from the ANTHROPIC_API_KEY environment variable.

    Attributes:
        api_key (str): Claude API key from ANTHROPIC_API_KEY environment variable.
        model (str): Claude model to use (default: ``DEFAULT_CLAUDE_MODEL``).
        conversation_history (List[Dict[str, str]]): Chat history with role and content.
    """

    def __init__(self, model: str = DEFAULT_CLAUDE_MODEL) -> None:
        """Initialize the Claude chat interface.

        Args:
            model: Claude model to use.

        Raises:
            ValueError: If ANTHROPIC_API_KEY environment variable is not set.
        """
        super().__init__()
        self.api_key = os.getenv("ANTHROPIC_API_KEY") or os.getenv("CLAUDE_TOKEN")
        if not self.api_key:
            raise ValueError("ANTHROPIC_API_KEY environment variable is not set")

        if model in {"", None}:
            model = DEFAULT_CLAUDE_MODEL
        self.model = model
        self.api_url = "https://api.anthropic.com/v1/messages"

    @staticmethod
    def _parse_sse_line(line: bytes | None) -> str:
        """Parse a single server-sent event line from the Claude API.

        Args:
            line: Raw bytes line from the response stream.

        Returns:
            str: Extracted token text, or empty string if line is not a data event.
        """
        if not line:
            return ""
        try:
            if line.startswith(b"data: "):
                data = json.loads(line[6:])
                if "delta" in data and "text" in data["delta"]:
                    return data["delta"]["text"]
        except json.JSONDecodeError:
            pass
        return ""

    @staticmethod
    def _error_detail(error: requests.exceptions.RequestException) -> str:
        """Describe a request failure, including the API's own error message.

        ``raise_for_status`` drops the response body, which is where Anthropic
        explains the failure (e.g. low credit balance, invalid model).

        Args:
            error: The exception raised by ``requests``.

        Returns:
            str: ``str(error)`` followed by the API error message when available.
        """
        response = getattr(error, "response", None)
        if response is None:
            return str(error)
        try:
            message = response.json()["error"]["message"]
        except (ValueError, KeyError, TypeError):
            message = (response.text or "").strip()
        return f"{error!s} - {message}" if message else str(error)

    def _verify_connection(self) -> bool:
        """Verify connection to Claude API.

        Returns:
            bool: True if API key is valid and connection successful, False otherwise.
        """
        if not self.api_key:
            return False

        try:
            # Make a minimal request to verify connection
            headers = {
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            }
            payload = {
                "model": self.model,
                "max_tokens": 10,
                "messages": [{"role": "user", "content": "test"}],
            }
            response = requests.post(self.api_url, json=payload, headers=headers, timeout=5)
            return response.status_code == 200
        except Exception:
            return False

    def chat_stream(
        self, user_message: str, temperature: float = 0.7, max_tokens: int | None = 1024
    ) -> Generator[str, None, None]:
        """Send message and stream response tokens.

        Args:
            user_message: User's input message.
            temperature: Sampling temperature (0.0 to 2.0). Default 0.7.
            max_tokens: Maximum tokens in response. Default 1024.

        Yields:
            str: Individual response tokens as they arrive.
        """
        # Add user message to history
        self.conversation_history.append({"role": "user", "content": user_message})

        # Prepare headers
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }

        # Prepare request payload
        payload = {
            "model": self.model,
            "max_tokens": max_tokens or 1024,
            "messages": self.conversation_history,
            "stream": True,
            "temperature": temperature,
        }

        # Stream response
        full_response = ""
        try:
            response = requests.post(self.api_url, json=payload, headers=headers, stream=True, timeout=120)
            response.raise_for_status()

            for line in response.iter_lines():
                token = self._parse_sse_line(line)
                if token:
                    full_response += token
                    yield token

        except requests.exceptions.RequestException as e:
            self.conversation_history.pop()
            raise LLMError(f"Error communicating with Claude API: {self._error_detail(e)}") from e

        # Add assistant response to history
        self.conversation_history.append({"role": "assistant", "content": full_response})

    def chat(self, user_message: str, temperature: float = 0.7, max_tokens: int | None = 1024) -> str:
        """Send message and get complete response (non-streaming).

        Args:
            user_message: User's input message.
            temperature: Sampling temperature (0.0 to 2.0). Default 0.7.
            max_tokens: Maximum tokens in response. Default 1024.

        Returns:
            str: Complete response from the model.
        """
        return "".join(self.chat_stream(user_message, temperature, max_tokens))
