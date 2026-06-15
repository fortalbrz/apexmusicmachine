#!/usr/bin/env python3
"""
 _ __ ___   _   _ ___ _  ___ 
| '_ ` _  || | | / __| |/ __|
| | | | | || |_| |__ | | (__ 
|_| |_| |_||___,_|___/_| ___|


Apex Music Machine - Command line interface

@author: Jorge Albuquerque 
@email: sonoriabr@gmail.com
"""
import warnings
warnings.filterwarnings("ignore")
import logging
import argparse
import sys
from typing import Optional, List
from datetime import timedelta
from apexmusic.constants import DEFAULT_OLLAMA_MODEL

logger = logging.getLogger(__name__)

__all__ = ["main"]

def create_parser() -> argparse.ArgumentParser:
    """Create and configure the argument parser."""
    parser = argparse.ArgumentParser(
        prog="apexmusic",
        description="Apex Music Machine - IA Music with Soul",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  apexmusic chat
  apexmusic video
  apexmusic --version
        """,
    )

    parser.add_argument(
        "--version",
        action="version",
        version="%(prog)s 0.1.0",
        help="Show program version and exit",
    )

    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose output",
    )

    parser.add_argument(
        "--provider",
        type=str,
        choices=["ollama", "claude"],
        default="ollama",
        help="AI provider to use (default: ollama)",
    )

    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_OLLAMA_MODEL,
        help=f"AI model to use (default: {DEFAULT_OLLAMA_MODEL})",
    )

    subparsers = parser.add_subparsers(
        title="commands",
        description="Available commands",
        dest="command",
        help="Command to execute",
    )

    # Chat command
    subparsers.add_parser(
        "chat",
        help="Chat with the AI assistant",
    )
    
    # Test command
    subparsers.add_parser(
        "test",
        help="Run system tests",
    )

    # Make video command
    video_parser = subparsers.add_parser(
        "video",
        help="Create a music video from a music file",
    )

    # Make video command
    subparsers.add_parser(
        "bots",
        help="Create bots that open browser instances to specified URLs",
    )
   
    video_parser.add_argument(
        "-f", "--file",
        type=str,
        default="",
        help="Music file to create video from",
    )

    video_parser.add_argument(
        "--info",
        type=str,
        default="",
        help="Song info file (json) to use for video creation",
    )

    video_parser.add_argument(
        "--lyrics",
        type=str,
        default="",
        help="Lyrics file to use for video creation (optional)",
    )

    return parser


def _get_llm_provider_by_name(name: str, model: str = ''):
    """Get the LLM provider class by name."""    
    match name:
        case "claude":
            from apexmusic.llm.chat import ClaudeChat
            return ClaudeChat(model=model)
        case _:
            from apexmusic.llm.chat import OllamaChat
            return OllamaChat(model=model)
        

def _handle_chat(provider: str = "ollama", model: str = "qwen2.5:14b", verbose: bool = False) -> int:
    """
    Handle the chat command - initialize and manage OllamaChat session.
    
    Args:
        provider: AI provider to use (default: ollama)
        verbose: Enable verbose logging output
                
    Returns:
        Exit code (0 for success, non-zero for error)
    """
    if verbose:
        print("Apex Music Machine - AI Chat Assistant")
    
    # Initialize chat
    from apexmusic.llm.chat import AbstractChat
    chat: AbstractChat = _get_llm_provider_by_name(provider, model)
    
    # Verify connection
    print(f"Verifying connection to {provider}...")
    if not chat._verify_connection():
        logger.error(f"FAILED: Cannot connect to {provider} server.")
        match provider:
            case "ollama":
                print("Please ensure Ollama is running with: ollama serve")
                print(f"And that {model} is installed with: ollama pull {model}")
        return 1
    if verbose:
        print("Connected.")
    
    # Optional: Set system message
    system_prompt = input("\nEnter system prompt (or press Enter to skip): ").strip()
    if system_prompt:
        chat.set_system_message(system_prompt)
        if verbose:
            print("System prompt set.")
    
    if verbose:
        print("\nChat started! Type 'quit' to exit, 'reset' to clear history, or 'history' to view conversation.")
        print("=" * 70)
    
    # Main chat loop
    while True:
        try:
            # Get user input
            user_input = input("\nYou: ").strip()            
            if not user_input:
                continue
            
            # Handle special commands
            match user_input.lower():                
                case 'quit' | 'exit' | 'bye' | 'goodbye' | 'q':
                    print("\nGoodbye!")    
                    return 0
            
                case 'reset':   
                    chat.reset_conversation()
                    if system_prompt:
                        chat.set_system_message(system_prompt)
                    print("Conversation history cleared.")
                    continue
            
                case 'history':
                    print("\n--- Conversation History ---")
                    history = chat.get_history()
                    if not history:
                        print("(empty)")
                    else:
                        for i, msg in enumerate(history, 1):
                            print(f"\n{i}. [{msg['role'].upper()}]")
                            content = msg['content'][:100] + "..." if len(msg['content']) > 100 else msg['content']
                            print(content)
                    print("\n--- End of History ---")
                    continue
            
            # Get and stream response
            #logger.info(f"User message: {user_input}")            
            print("\nAssistant: ", end="", flush=True)

            for token in chat.chat_stream(user_input):
                print(token, end="", flush=True)

            print("\n", flush=True)  # Ensure final newline after response
            
        except KeyboardInterrupt:
            logger.warning("Interrupted. Type 'quit' to exit or continue chatting.")
            continue
        except Exception as e:
            logger.error(f"Error: {str(e)}")
            if verbose:
                logger.exception("Chat error occurred")
            continue


def _handle_video(filename: str, lyrics_file: str = '', provider: str = '', model: str = '', verbose: bool = False) -> int:
    """
    Handle the video command - create a music video from a music file.
    
    Args:
        filename: Path to the music file
        provider: AI provider to use (default: ollama)
        verbose: Enable verbose logging output
    """
    import json
    from apexmusic.llm.chat import AbstractChat
    from apexmusic.processing.video import MusicVideoGenerator        

    def parse_mmss_to_timedelta(time_string):
        """ Parses a time string in "mm:ss" format to a timedelta object. """
        try:
            minutes, seconds = map(float, time_string.split(':'))
            return timedelta(minutes=minutes, seconds=seconds)
        except ValueError:
            raise ValueError("Invalid time format. Expected 'mm:ss'")

    try:
        with open(filename, 'r') as file:
            song_info = json.load(file)            
    except FileNotFoundError:
        logger.error("Error: The file 'data.json' was not found.")
        return 1
    except json.JSONDecodeError:
        logger.error("Error: Failed to decode JSON from the file.")
        return 1

    #try:
    if True:
        llm: AbstractChat = _get_llm_provider_by_name(provider, model)
        engine = MusicVideoGenerator(llm_service=llm, artist_name="Apex Music Machine")

        clip_description: str = song_info.get("clip_description", "")
        song_title: str = song_info.get("song_title", "untitled")
        lyrics: str = song_info.get("lyrics", "")
        duration: timedelta = parse_mmss_to_timedelta(song_info.get("duration", "4:00"))
        prompt: str = song_info.get("prompt", "")
        language: str = song_info.get("language", "portuguese")
        
        if lyrics_file not in ("", None):
            try:
                with open(lyrics_file, 'r') as lf:
                    lyrics = lf.read()
            except Exception as e:
                logger.error(f"Error reading lyrics file: {str(e)}")
                return 1
            
        if isinstance(lyrics, list):
            lyrics = "\n".join(lyrics)

        engine.run(clip_description, \
            song_title=song_title, lyrics=lyrics, duration=duration, prompt=prompt, language=language)
        
    # except Exception as e:
    #     logger.error(f"Error initializing video generator: {str(e)}")
    #     return 1
    
    return 0


def _handle_bots(verbose: bool = False, urls_file: str = '') -> int:
    """
    Handle the bots command - manage AI bots.

    Args:
        verbose: Enable verbose logging output
        urls_file: Path to the file containing URLs for the bots
    """
    if verbose:  
        print("Apex Music Machine - Starting AI Bots")
    
    # Read the bots file and extract URLs
    bots_file = urls_file if urls_file else r"D:\dev\git\apexmusicmachine\docs\bots.txt"
    
    try:
        with open(bots_file, 'r') as f:
            lines = f.readlines()
        
        # Extract all lines starting with "http"
        urls = [line.strip() for line in lines if line.strip().startswith("http")]
        
        if not urls:
            logger.error("No URLs found in bots file")
            return 1
        
        if verbose:
            print(f"Found {len(urls)} URLs")
        

        # urls = urls[0:1]

        # Create BrowserBot instance and run
        from apexmusic.processing.bots import BrowserBot
        bot = BrowserBot(use_selenium=False, 
                         max_parallel_instances=10,
                         whatchdog_timer=5*60, 
                         minimize_windows=True)
        bot.open_browsers(urls, num_instances=1, duration_seconds=290)
        bot.wait_for_completion()
        bot.close_all()
        
        if verbose:
            print("Bot operation completed")
        
        return 0
    
    except FileNotFoundError:
        logger.error(f"Bots file not found: {bots_file}")
        return 1
    except Exception as e:
        logger.error(f"Error in bot operation: {str(e)}")
        return 1


def _handle_test(verbose: bool = False) -> int:
    """
    Handle the test command - check if the system is working properly.
    
    Args:
        verbose: Enable verbose logging output
    """  
    if verbose:  
        print("Apex Music Machine - System Test")
        
    # Test 1: GPU setup verification
    if verbose:  
        print("\n1. Checking GPU setup...")
    try:
        import cupy as cp
        import numpy as np
        gpu_array = cp.sum(cp.asarray(np.arange(10)))
        cpu_array = cp.asnumpy(gpu_array)
        assert(cpu_array == 45), "GPU computation did not return expected result"
        logger.info("GPU verification passed!")
    except Exception as e:
        logger.error(f"GPU verification failed: {str(e)}")

    # Test 2: Ollama server connection
    if verbose:
        print("\n2. Checking Ollama server...")
    try:
        from src.apexmusic.llm.chat import OllamaChat
        chat = OllamaChat(model="qwen2.5:14b")
        if chat._verify_connection():
            logger.info("Ollama server is running and accessible!")
        else:
            logger.error("Cannot connect to Ollama server. Please ensure Ollama is running with: ollama serve")
    except Exception as e:
        logger.error(f"Ollama check failed: {str(e)}")
    
    if verbose:
        print("\nSystem test completed.")        
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    """
    Main entry point for the apexmusic CLI.

    Args:
        argv: Command line arguments (defaults to sys.argv[1:])

    Returns:
        Exit code (0 for success, non-zero for error)
    """        
    parser = create_parser()
    args = parser.parse_args(argv)

    # Print verbose header if requested
    if args.verbose:
        from . import __version__
        print(f"\nApex Music Machine v{__version__}\n")
        print("-" * 80)
        logging.basicConfig(level=logging.INFO)
        #format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",        
    else:
        logging.basicConfig(level=logging.WARNING)
    
    # Handle subcommands
    match args.command:
        case "chat":
            return _handle_chat(provider=args.provider, model=args.model, verbose=args.verbose)

        case "video":
            return _handle_video(filename=args.info, lyrics_file=args.lyrics, provider=args.provider, model=args.model, verbose=args.verbose)
            
        case "test":
            return _handle_test(args.verbose)
        
        case "bots":
            return _handle_bots(args.verbose)

        case _:
            parser.print_help()
            return 0            
        

if __name__ == "__main__":
    sys.exit(main())
