#!/usr/bin/env python3
"""
 _ __ ____  _   _ ___ _  ___ 
| '_ ` _  || | | / __| |/ __|
| | | | | || |_| |__ | | (__ 
|_| |_| |_||___,_|___/_| ___|

Apex Music Machine package  

Interactive chat interface for language models via Ollama or Claude API.

This module provides interfaces for chatting with various language models:
- Ollama-hosted models (local)
- Claude API (remote)

Both implementations maintain conversation history and support streaming responses.

@author: Jorge Albuquerque 
@email: sonoriabr@gmail.com
"""
import warnings
warnings.filterwarnings("ignore")

import ollama
import json
import os
from abc import ABC, abstractmethod
from typing import List, Dict, Optional, Generator

from apexmusic.constants import DEFAULT_OLLAMA_MODEL, DEFAULT_OLLAMA_SERVER

class AbstractChat(ABC):
    """
    Abstract base class for chat interfaces.
    
    Defines the interface for different chat implementations (Ollama, Claude, etc.).
    All subclasses must implement these methods.
    """
    
    def __init__(self) -> None:
        """Initialize the chat interface."""
        self.conversation_history: List[Dict[str, str]] = []
    
    @abstractmethod
    def _verify_connection(self) -> bool:
        """Verify connection to the chat service.
        
        Returns:
            bool: True if connection successful, False otherwise.
        """
        pass
    
    @abstractmethod
    def chat_stream(
        self, 
        user_message: str,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None
    ) -> Generator[str, None, None]:
        """Send message and stream response tokens.
        
        Args:
            user_message: User's input message.
            temperature: Sampling temperature (0.0 to 2.0). Default 0.7.
            max_tokens: Maximum tokens in response. None for no limit.
            
        Yields:
            str: Individual response tokens as they arrive.
        """
        pass
    
    @abstractmethod
    def chat(
        self, 
        user_message: str,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None
    ) -> str:
        """Send message and get complete response (non-streaming).
        
        Args:
            user_message: User's input message.
            temperature: Sampling temperature (0.0 to 2.0). Default 0.7.
            max_tokens: Maximum tokens in response. None for no limit.
            
        Returns:
            str: Complete response from the model.
        """
        pass
    
    def reset_conversation(self) -> None:
        """Clear conversation history."""
        self.conversation_history = []
        
    def get_history(self) -> List[Dict[str, str]]:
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
        self.conversation_history.insert(0, {
            "role": "system",
            "content": system_message
        })


class OllamaChat(AbstractChat):
    """
    Chat interface for Ollama-hosted language models.
    
    This class handles conversation management, API communication, and
    response streaming for Ollama-hosted models running locally.
    Uses the official ollama Python package for client communication.
    
    Attributes:
        model (str): Name of the model to use (default: "qwen").
        base_url (str): Base URL for Ollama API (default: "http://localhost:11434").
        client (ollama.Client): Ollama client with 20-minute timeout.
        conversation_history (List[Dict[str, str]]): Chat history with role and content.
    """
    
    def __init__(
        self, 
        model: str = DEFAULT_OLLAMA_MODEL, 
        base_url: str = DEFAULT_OLLAMA_SERVER
    ) -> None:
        """Initialize the Ollama chat interface.
        
        Args:
            model: Name of the Ollama model to use.
            base_url: Base URL for the Ollama API endpoint.
        """
        super().__init__()
        if model in ('', None): 
            model =  os.getenv('OLLAMA_MODEL', DEFAULT_OLLAMA_MODEL)
        if base_url in ('', None):
            base_url = os.getenv('OLLAMA_SERVER', DEFAULT_OLLAMA_SERVER)
        
        self.model = model
        self.base_url = base_url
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
        self, 
        user_message: str,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None
    ) -> Generator[str, None, None]:
        """Send message and stream response tokens.
        
        Args:
            user_message: User's input message.
            temperature: Sampling temperature (0.0 to 2.0). Default 0.7.
            max_tokens: Maximum tokens in response. None for no limit.
            
        Yields:
            str: Individual response tokens as they arrive.
            
        Raises:
            Exception: If API request fails.
        """
        # Add user message to history
        self.conversation_history.append({
            "role": "user",
            "content": user_message
        })
        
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
                model=self.model,
                messages=self.conversation_history,
                stream=True,
                options=options
            )
            
            for chunk in response:
                if "message" in chunk:
                    token = chunk["message"].get("content", "")
                    full_response += token
                    yield token
                        
        except Exception as e:
            error_msg = f"\nError communicating with Ollama: {str(e)}"
            yield error_msg
            return
        
        # Add assistant response to history
        self.conversation_history.append({
            "role": "assistant",
            "content": full_response
        })
    
    def chat(
        self, 
        user_message: str,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None
    ) -> str:
        """Send message and get complete response (non-streaming).
        
        Args:
            user_message: User's input message.
            temperature: Sampling temperature (0.0 to 2.0). Default 0.7.
            max_tokens: Maximum tokens in response. None for no limit.
            
        Returns:
            str: Complete response from the model.
            
        Raises:
            Exception: If API request fails.
        """
        return "".join(self.chat_stream(user_message, temperature, max_tokens))


class ClaudeChat(AbstractChat):
    """
    Chat interface for Claude API.
    
    This class handles conversation management and communication with
    the Claude API using the API token from the CLAUDE_TOKEN environment variable.
    
    Attributes:
        api_key (str): Claude API key from CLAUDE_TOKEN environment variable.
        model (str): Claude model to use (default: "claude-3-5-sonnet-20241022").
        conversation_history (List[Dict[str, str]]): Chat history with role and content.
    """
    
    def __init__(self, model: str = "claude-3-5-sonnet-20241022") -> None:
        """Initialize the Claude chat interface.
        
        Args:
            model: Claude model to use.
            
        Raises:
            ValueError: If CLAUDE_TOKEN environment variable is not set.
        """
        super().__init__()
        self.api_key = os.getenv("CLAUDE_TOKEN")
        if not self.api_key:
            raise ValueError("CLAUDE_TOKEN environment variable is not set")
        
        if model in ('', None): 
            model = "claude-3-5-sonnet-20241022"
        self.model = model
        self.api_url = "https://api.anthropic.com/v1/messages"
    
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
                "content-type": "application/json"
            }
            payload = {
                "model": self.model,
                "max_tokens": 10,
                "messages": [{"role": "user", "content": "test"}]
            }
            response = requests.post(
                self.api_url,
                json=payload,
                headers=headers,
                timeout=5
            )
            return response.status_code == 200
        except requests.exceptions.RequestException:
            return False
    
    def chat_stream(
        self, 
        user_message: str,
        temperature: float = 0.7,
        max_tokens: Optional[int] = 1024
    ) -> Generator[str, None, None]:
        """Send message and stream response tokens.
        
        Args:
            user_message: User's input message.
            temperature: Sampling temperature (0.0 to 2.0). Default 0.7.
            max_tokens: Maximum tokens in response. Default 1024.
            
        Yields:
            str: Individual response tokens as they arrive.
            
        Raises:
            requests.exceptions.RequestException: If API request fails.
        """
        # Add user message to history
        self.conversation_history.append({
            "role": "user",
            "content": user_message
        })
        
        # Prepare headers
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json"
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
            response = requests.post(
                self.api_url,
                json=payload,
                headers=headers,
                stream=True,
                timeout=120
            )
            response.raise_for_status()
            
            for line in response.iter_lines():
                if line:
                    try:
                        # Claude uses server-sent events format
                        if line.startswith(b"data: "):
                            data = json.loads(line[6:])
                            if "delta" in data and "text" in data["delta"]:
                                token = data["delta"]["text"]
                                full_response += token
                                yield token
                    except json.JSONDecodeError:
                        # Skip malformed JSON lines
                        pass
                        
        except requests.exceptions.RequestException as e:
            error_msg = f"\nError communicating with Claude API: {str(e)}"
            yield error_msg
            return
        
        # Add assistant response to history
        self.conversation_history.append({
            "role": "assistant",
            "content": full_response
        })
    
    def chat(
        self, 
        user_message: str,
        temperature: float = 0.7,
        max_tokens: Optional[int] = 1024
    ) -> str:
        """Send message and get complete response (non-streaming).
        
        Args:
            user_message: User's input message.
            temperature: Sampling temperature (0.0 to 2.0). Default 0.7.
            max_tokens: Maximum tokens in response. Default 1024.
            
        Returns:
            str: Complete response from the model.
            
        Raises:
            requests.exceptions.RequestException: If API request fails.
        """
        return "".join(self.chat_stream(user_message, temperature, max_tokens))


# def main() -> None:
#     """
#     Run interactive chat session
    
#     This function provides a command-line interface for chatting with the model.
#     Type 'quit', 'exit', or 'bye' to end the session.
#     Type 'reset' to clear conversation history.
#     Type 'history' to view conversation history.
#     """
#     print("Qwen2.5:14b Chat Interface (via Ollama)")
    
#     # Initialize chat
#     chat = OllamaChat(model="qwen2.5:14b")
    
#     # Verify connection
#     print("\nVerifying connection to Ollama...", end=" ")
#     if not chat._verify_connection():
#         print("❌ FAILED")
#         print("\nError: Cannot connect to Ollama server.")
#         print("Please ensure Ollama is running with: ollama serve")
#         print("And that qwen2.5:14b is installed with: ollama pull qwen2.5:14b")
#         sys.exit(1)
#     print("✓ Connected")
    
#     # Optional: Set system message
#     system_prompt = input("\nEnter system prompt (or press Enter to skip): ").strip()
#     if system_prompt:
#         chat.set_system_message(system_prompt)
#         print("✓ System prompt set")
    
#     print("\nChat started! Type 'quit' to exit, 'reset' to clear history.")
#     print("=" * 70)
    
#     # Main chat loop
#     while True:
#         try:
#             # Get user input
#             user_input = input("\n👤 You: ").strip()
            
#             if not user_input:
#                 continue
            
#             # Handle special commands
#             if user_input.lower() in ['quit', 'exit', 'bye']:
#                 print("\nGoodbye! 👋")
#                 break
            
#             if user_input.lower() == 'reset':
#                 chat.reset_conversation()
#                 if system_prompt:
#                     chat.set_system_message(system_prompt)
#                 print("✓ Conversation history cleared.")
#                 continue
            
#             if user_input.lower() == 'history':
#                 print("\n--- Conversation History ---")
#                 for i, msg in enumerate(chat.get_history(), 1):
#                     print(f"\n{i}. [{msg['role'].upper()}]")
#                     print(msg['content'])
#                 print("\n--- End of History ---")
#                 continue
            
#             # Get and stream response
#             print("\n🤖 Qwen: ", end="", flush=True)
#             for token in chat.chat_stream(user_input):
#                 print(token, end="", flush=True)
#             print()  # New line after response
            
#         except KeyboardInterrupt:
#             print("\n\nInterrupted. Type 'quit' to exit or continue chatting.")
#             continue
#         except Exception as e:
#             print(f"\n❌ Error: {str(e)}")
#             continue
    