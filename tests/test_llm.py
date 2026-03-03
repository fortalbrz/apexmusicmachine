#!/usr/bin/env python3
"""
 _ __ ___   _   _ ___ _  ___ 
| '_ ` _  || | | / __| |/ __|
| | | | | || |_| |__ | | (__ 
|_| |_| |_||___,_|___/_| ___|


Unit tests for the chat module.

Tests for AbstractChat, OllamaChat, and ClaudeChat classes.
"""
import pytest
import json
from unittest.mock import Mock, patch, MagicMock
from typing import Generator
from apexmusic.llm.chat import AbstractChat, OllamaChat, ClaudeChat
from build.lib.apexmusic.constants import DEFAULT_OLLAMA_MODEL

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
            {"role": "user", "content": "test"}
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
    
    def test_init_empty_model_defaults(self):
        """Test that empty model name defaults to qwen2.5:14b."""
        chat = OllamaChat(model="", base_url="http://localhost:11434")
        assert chat.model == DEFAULT_OLLAMA_MODEL
    
    def test_init_none_model_defaults(self):
        """Test that None model name defaults to qwen2.5:14b."""
        chat = OllamaChat(model=None, base_url="http://localhost:11434")
        assert chat.model == DEFAULT_OLLAMA_MODEL
    
    @patch('requests.get')
    def test_verify_connection_success(self, mock_get):
        """Test successful connection verification."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_get.return_value = mock_response
        
        chat = OllamaChat()
        assert chat._verify_connection() is True
        mock_get.assert_called_once_with("http://localhost:11434/api/tags", timeout=5)
    
    @patch('requests.get')
    def test_verify_connection_failure(self, mock_get):
        """Test failed connection verification."""
        mock_get.side_effect = Exception("Connection error")
        
        chat = OllamaChat()
        assert chat._verify_connection() is False
    
    @patch('requests.post')
    def test_chat_stream_success(self, mock_post):
        """Test successful chat stream."""
        chat = OllamaChat()
        
        # Mock streaming response
        mock_response = Mock()
        mock_response.iter_lines.return_value = [
            b'{"message": {"content": "Hello"}}',
            b'{"message": {"content": " "}}',
            b'{"message": {"content": "world"}}',
        ]
        mock_post.return_value = mock_response
        
        result = list(chat.chat_stream("Hi"))
        assert "".join(result) == "Hello world"
        assert len(chat.conversation_history) == 2
        assert chat.conversation_history[0]["role"] == "user"
        assert chat.conversation_history[1]["role"] == "assistant"
    
    @patch('requests.post')
    def test_chat_stream_with_max_tokens(self, mock_post):
        """Test chat stream with max_tokens parameter."""
        chat = OllamaChat()
        mock_response = Mock()
        mock_response.iter_lines.return_value = [b'{"message": {"content": "test"}}']
        mock_post.return_value = mock_response
        
        list(chat.chat_stream("test", max_tokens=100))
        
        call_args = mock_post.call_args
        payload = call_args[1]['json']
        assert payload['options']['num_predict'] == 100
    
    @patch('requests.post')
    def test_chat_non_streaming(self, mock_post):
        """Test non-streaming chat method."""
        chat = OllamaChat()
        mock_response = Mock()
        mock_response.iter_lines.return_value = [b'{"message": {"content": "response"}}']
        mock_post.return_value = mock_response
        
        result = chat.chat("test message")
        assert result == "response"
    
    @patch('requests.post')
    def test_chat_stream_request_exception(self, mock_post):
        """Test chat stream with request exception."""
        chat = OllamaChat()
        mock_post.side_effect = Exception("Network error")
        
        result = list(chat.chat_stream("test"))
        assert len(result) > 0
        assert "Error communicating with Ollama" in result[0]


class TestClaudeChat:
    """Tests for ClaudeChat class."""
    
    @patch.dict('os.environ', {'CLAUDE_TOKEN': 'test-key'})
    def test_init_success(self):
        """Test ClaudeChat initialization with API key."""
        chat = ClaudeChat()
        assert chat.api_key == "test-key"
        assert chat.model == "claude-3-5-sonnet-20241022"
        assert chat.api_url == "https://api.anthropic.com/v1/messages"
    
    @patch.dict('os.environ', {}, clear=True)
    def test_init_missing_api_key(self):
        """Test ClaudeChat initialization without API key."""
        with pytest.raises(ValueError, match="CLAUDE_TOKEN environment variable is not set"):
            ClaudeChat()
    
    @patch.dict('os.environ', {'CLAUDE_TOKEN': 'test-key'})
    def test_init_custom_model(self):
        """Test ClaudeChat initialization with custom model."""
        chat = ClaudeChat(model="claude-3-opus-20240229")
        assert chat.model == "claude-3-opus-20240229"
    
    @patch.dict('os.environ', {'CLAUDE_TOKEN': 'test-key'})
    @patch('requests.post')
    def test_verify_connection_success(self, mock_post):
        """Test successful Claude API connection verification."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_post.return_value = mock_response
        
        chat = ClaudeChat()
        assert chat._verify_connection() is True
    
    @patch.dict('os.environ', {'CLAUDE_TOKEN': 'test-key'})
    @patch('requests.post')
    def test_verify_connection_failure(self, mock_post):
        """Test failed Claude API connection verification."""
        mock_post.side_effect = Exception("API error")
        
        chat = ClaudeChat()
        assert chat._verify_connection() is False
    
    @patch.dict('os.environ', {'CLAUDE_TOKEN': 'test-key'})
    @patch('requests.post')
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
    
    @patch.dict('os.environ', {'CLAUDE_TOKEN': 'test-key'})
    @patch('requests.post')
    def test_chat_stream_with_temperature(self, mock_post):
        """Test chat stream with temperature parameter."""
        chat = ClaudeChat()
        mock_response = Mock()
        mock_response.iter_lines.return_value = [b'data: {"delta": {"text": "test"}}']
        mock_post.return_value = mock_response
        
        list(chat.chat_stream("test", temperature=0.5))
        
        call_args = mock_post.call_args
        payload = call_args[1]['json']
        assert payload['temperature'] == 0.5
    
    @patch.dict('os.environ', {'CLAUDE_TOKEN': 'test-key'})
    @patch('requests.post')
    def test_chat_non_streaming(self, mock_post):
        """Test non-streaming Claude chat method."""
        chat = ClaudeChat()
        mock_response = Mock()
        mock_response.iter_lines.return_value = [b'data: {"delta": {"text": "response"}}']
        mock_post.return_value = mock_response
        
        result = chat.chat("test message")
        assert result == "response"