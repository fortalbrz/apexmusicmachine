"""Browser automation module for opening and managing multiple browser instances."""

import time
import threading
import subprocess
import webbrowser
import sys
import json
import os
from typing import List, Optional, Union
from pathlib import Path


class BrowserBot:
    """
    A class to manage multiple browser instances opening URLs in parallel.
    
    Opens and manages multiple browser windows with URL loading, parallel instance limiting,
    Spotify single-instance enforcement, process monitoring, and automatic closure.
    
    Supports both Selenium WebDriver (for advanced control) and system default browser
    (for lightweight operation with automatic fallback).
    
    Example:
        >>> bot = BrowserBot(max_parallel_instances=10, minimize_windows=True)
        >>> bot.open_browsers(urls=['https://example.com', 'https://youtube.com'],
        ...                   num_instances=5, duration_seconds=300)
        >>> bot.wait_for_completion()
    """
    
    def __init__(self, **kwargs):
        """
        Initialize the BrowserBot.
        
        Keyword Arguments:
            use_selenium (bool): Whether to use Selenium for browser automation.
                If True and Selenium is not available, falls back to webbrowser.
                Defaults to True.
            max_parallel_instances (int): Maximum number of parallel browser instances to open.
                0 (default) means no limit. Defaults to 0.
            minimize_windows (bool): Whether to minimize browser windows after opening.
                Defaults to False.
            chrome_path (str, optional): Path to Chrome executable (Windows). If None, tries default paths
                or uses 'start' command. Example: r'C:\Program Files\Google\Chrome\Application\chrome.exe'
                Defaults to None.
            enable_browser_monitor (bool): Whether to monitor browser processes and report closes.
                Defaults to False.
            watchdog_timer (int): Time in seconds after first browser opens to kill all browsers.
                0 (default) means no timer. Defaults to 0.
        """
        self.use_selenium = kwargs.get('use_selenium', False)
        self.max_parallel_instances = kwargs.get('max_parallel_instances', 0)
        self.minimize_windows = kwargs.get('minimize_windows', True)
        self.chrome_path = kwargs.get('chrome_path', None)
        self.enable_browser_monitor = kwargs.get('enable_browser_monitor', False)
        self.watchdog_timer = kwargs.get('watchdog_timer', 0)
        self.browser_instances: List = []
        self.processes: List[subprocess.Popen] = []
        self.threads: List[threading.Thread] = []
        
        # Track active browser instances with timestamps
        # Used for parallel instance limiting since webbrowser processes exit immediately
        self._active_browsers: List[float] = []  # List of timestamps when each browser was opened
        self._active_browsers_lock = threading.Lock()
        self._first_browser_open_time: Optional[float] = None  # Time when first browser opened
        
        # Spotify single instance lock
        self._spotify_active_event = threading.Event()
        self._spotify_active_event.set()  # Initially, no Spotify is active
        
        # Try to import Selenium if requested
        self.selenium_available = False
        if self.use_selenium:
            try:
                from selenium import webdriver
                from selenium.webdriver.common.by import By
                self.webdriver = webdriver
                self.By = By
                self.selenium_available = True
            except ImportError:
                print("Selenium not installed. Install with: pip install selenium")
                print("Falling back to webbrowser module...")
    
    def open_browsers(
        self, 
        urls: Union[str, List[str]], 
        num_instances: int = 1,
        duration_seconds: int = 60,
        auto_close: bool = True
    ) -> None:
        """
        Open multiple browser instances with specified URLs.
        
        Opens num_instances browser windows for each URL in parallel.
        Total browsers opened = len(urls) x num_instances.
        
        Args:
            urls (str or list): A single URL or list of URLs to open.
                Examples: 'https://www.youtube.com/watch?v=...' or 
                ['https://url1.com', 'https://url2.com']
            num_instances (int): Number of browser instances to open for each URL.
                Defaults to 1.
            duration_seconds (int): Time in seconds before auto-closing browsers.
                Defaults to 60.
            auto_close (bool): Whether to automatically close after duration_seconds.
                Defaults to True.
                
        Raises:
            ValueError: If urls is empty or num_instances < 1.
        """
        # Normalize urls to always be a list
        url_list = [urls] if isinstance(urls, str) else urls
        
        if not url_list:
            raise ValueError("urls must not be empty")
        
        if num_instances < 1:
            raise ValueError("num_instances must be at least 1")
        
        # Open num_instances for each URL
        total_instances = len(url_list) * num_instances
        print(f"Opening {total_instances} browser instances ({len(url_list)} URLs x {num_instances} instances)")
        
        for i in range(num_instances):
            for url in url_list:            
                # Check if watchdog timer has been exceeded
                if self._check_watchdog_timer():
                    print(f"[Watchdog Timer] Exceeded {self.watchdog_timer}s limit, killing all browsers")
                    self.close_all(force=True)
                    return
                
                # Wait if we've reached the max parallel instances limit (applies to ALL browsers)
                if self.max_parallel_instances > 0:
                    while self._count_active_browsers() >= self.max_parallel_instances:
                        time.sleep(0.1)  # Check every 100ms if a browser has finished
                        if self._check_watchdog_timer():
                            print(f"[Watchdog Timer] Exceeded {self.watchdog_timer}s limit, killing all browsers")
                            self.close_all(force=True)
                            return
                
                # For Spotify URLs, ensure only one Spotify instance at a time
                if "spotify.com" in url:
                    print(f"[Spotify] Waiting for previous Spotify instance to close before opening instance {i + 1}...")
                    self._spotify_active_event.wait()  # Wait if another Spotify is active
                    self._spotify_active_event.clear()  # Mark as active
                
                if self.selenium_available:
                    self._open_browser_selenium_process(url, i)
                else:
                    self._open_browser_webbrowser_process(url, i)
        
        if auto_close:
            close_thread = threading.Thread(
                target=self._auto_close,
                args=(duration_seconds,),
                daemon=False
            )
            close_thread.start()
            self.threads.append(close_thread)
    
    def _count_active_browsers(self) -> int:
        """
        Count currently active browser instances.
        
        Removes stale entries older than 10 seconds grace period.
        
        Returns:
            int: Number of active browsers.
        """
        current_time = time.time()
        with self._active_browsers_lock:
            # Clean up stale entries (older than ~10 seconds grace period)
            self._active_browsers = [t for t in self._active_browsers if current_time - t < 10]
            return len(self._active_browsers)
    
    def _check_watchdog_timer(self) -> bool:
        """
        Check if watchdog_timer has been exceeded.
        
        Returns:
            bool: True if timer exceeded and all browsers should be killed, False otherwise.
        """
        if self.watchdog_timer <= 0 or self._first_browser_open_time is None:
            return False
        
        elapsed = time.time() - self._first_browser_open_time
        return elapsed > self.watchdog_timer
    
    def _register_active_browser(self) -> None:
        """Register a newly opened browser as active."""
        with self._active_browsers_lock:
            # Record the time of the first browser opening
            if not self._active_browsers and self.watchdog_timer > 0:
                self._first_browser_open_time = time.time()
            self._active_browsers.append(time.time())
    
    def _open_browser_selenium_process(self, url: str, instance_id: int) -> None:
        """
        Open a browser instance using Selenium WebDriver.
        
        Launches a new Selenium WebDriver instance in a separate thread,
        handles YouTube/Spotify-specific controls, and manages playback.
        
        Args:
            url (str): The URL to navigate to.
            instance_id (int): ID for tracking this instance.
        """
        def run_selenium_in_process(url: str, instance_id: int) -> None:
            """Run Selenium browser in a separate process."""
            try:
                from selenium import webdriver
                from selenium.webdriver.common.by import By
                
                # You can customize the browser (Chrome, Firefox, Edge, etc.)
                # This example uses Chrome - adjust as needed
                options = webdriver.ChromeOptions()
                # Uncomment for headless mode:
                # options.add_argument('--headless')
                
                driver = webdriver.Chrome(options=options)
                driver.get(url)
                
                # Wait for page to load
                time.sleep(3)
                
                # Minimize window if configured
                if self.minimize_windows:
                    try:
                        driver.minimize_window()
                    except Exception as e:
                        print(f"[Selenium] Could not minimize window: {e}")
                
                if url.startswith("https://youtu.be/"):
                    url = url.replace("https://youtu.be/", "https://www.youtube.com/watch?v=")

                # Handle YouTube videos
                if "youtube.com" in url:
                    try:
                        # Use JavaScript to directly interact with YouTube player controls
                        driver.execute_script("""
                            // Find and click the mute button
                            const muteBtn = document.querySelector('.ytp-mute-button') ||
                                           document.querySelector('[aria-label*="Mute"]') ||
                                           document.querySelector('[title*="Mute"]');
                            if (muteBtn) {
                                muteBtn.click();
                            }
                            
                            // Find and click the play button
                            const playBtn = document.querySelector('.ytp-play-button') ||
                                           document.querySelector('[aria-label*="Play"]') ||
                                           document.querySelector('[title*="Play"]');
                            if (playBtn && playBtn.getAttribute('aria-pressed') !== 'true') {
                                playBtn.click();
                            }
                        """)
                        print(f"[Selenium] YouTube playback started (muted)")
                        time.sleep(0.5)
                    except Exception as e:
                        print(f"[Selenium] Error controlling YouTube: {e}")
                
                # Handle Spotify music
                elif "spotify.com" in url:
                    try:
                        # Try to click play button
                        driver.execute_script("""
                            const playBtn = document.querySelector('[data-testid="play"]') || 
                                           document.querySelector('button[aria-label="Play"]') ||
                                           document.querySelector('[data-testid="playerPlayPauseButton"]');
                            if (playBtn) playBtn.click();
                        """)
                        time.sleep(1)
                        # Set volume to 0 (mute)
                        driver.execute_script("""
                            const volumeSlider = document.querySelector('[data-testid="volume-slider"]');
                            if (volumeSlider) {
                                volumeSlider.value = 0;
                                volumeSlider.dispatchEvent(new Event('input', { bubbles: true }));
                                volumeSlider.dispatchEvent(new Event('change', { bubbles: true }));
                            }
                        """)
                        print(f"[Selenium] Spotify playback started (muted)")
                        time.sleep(0.5)
                    except Exception as e:
                        print(f"[Selenium] Error controlling Spotify: {e}")
                
                print(f"[Selenium] Opened browser instance {instance_id + 1} with {url}")
                # Keep the browser open until closed externally
                while True:
                    time.sleep(1)
                    
            except Exception as e:
                print(f"[Selenium] Error opening browser {instance_id}: {e}")
            finally:
                try:
                    driver.quit()
                except:
                    pass
                if self.enable_browser_monitor:
                    print(f"[Monitor] Browser instance {instance_id + 1} closed unexpectedly")
                # If it was Spotify, release the lock
                if "spotify.com" in url:
                    self._spotify_active_event.set()
                    print(f"[Spotify] Instance {instance_id + 1} closed, next Spotify instance can now open")

        # Start the Selenium browser in a separate process via a thread
        thread = threading.Thread(
            target=run_selenium_in_process,
            args=(url, instance_id),
            daemon=False
        )
        thread.start()
        self.threads.append(thread)
        
        # Register this browser as active for parallel limit tracking
        self._register_active_browser()
        
        # Simulate process tracking by wrapping in a dummy process object
        # Create a simple namespace to track the thread as a process
        class ThreadProcess:
            def __init__(self, thread):
                self.thread = thread
            def poll(self):
                return None if self.thread.is_alive() else 0
        
        self.processes.append(ThreadProcess(thread))
    
    def _open_browser_webbrowser_process(self, url: str, instance_id: int) -> None:
        """
        Open a browser instance using system default browser launcher.
        
        Launches a completely independent browser process using platform-specific
        methods (Chrome direct path, 'start' command on Windows, or xdg-open/open on Unix).
        The launcher process exits immediately while the browser window remains open.
        
        Args:
            url (str): The URL to navigate to.
            instance_id (int): ID for tracking this instance.
        """
        try:
            import sys
            import os
            
            # Launch browser in a new independent process
            if sys.platform == 'win32':
                # On Windows, try multiple approaches
                process = self._launch_chrome_windows(url)
            else:
                # On Linux/Mac, use 'xdg-open' or 'open' command
                cmd = 'open' if sys.platform == 'darwin' else 'xdg-open'
                process = subprocess.Popen(
                    [cmd, url],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL
                )
            
            self.processes.append(process)
            print(f"[Webbrowser] Opened browser instance {instance_id + 1} (PID: {process.pid}) with {url}")
            
            # Register this browser as active for parallel limit tracking
            self._register_active_browser()
            
            # Note: Webbrowser processes are designed to launch and exit immediately,
            # leaving the actual browser window running independently.
            # Therefore, we do NOT monitor them - monitoring would show false "closed unexpectedly" messages.
            
        except Exception as e:
            print(f"[Webbrowser] Error opening browser {instance_id}: {e}")
    
    def _launch_chrome_windows(self, url: str) -> subprocess.Popen:
        """
        Launch Chrome on Windows using direct path or system fallback.
        
        Attempts to launch Chrome via direct executable path (with minimize flag if configured),
        then falls back to 'cmd /c start' command if direct paths are not found.
        
        Args:
            url (str): The URL to navigate to.
            
        Returns:
            subprocess.Popen: Process handle for the launched browser.
        """
        # List of common Chrome paths on Windows
        default_chrome_paths = [
            self.chrome_path,  # User-provided path
            r'C:\Program Files\Google\Chrome\Application\chrome.exe',
            r'C:\Program Files (x86)\Google\Chrome\Application\chrome.exe',
        ]
        
        # Try to launch using direct Chrome path
        for chrome_path in default_chrome_paths:
            if chrome_path and os.path.exists(chrome_path):
                try:
                    # https://peter.sh/experiments/chromium-command-line-switches/
                    args = [chrome_path, '--new-window', '--mute-audio']
                    # Add minimize flag if configured
                    if self.minimize_windows:
                        args.append('--window-position=0,0')
                        args.append('--window-size=10,10')
                    args.append(url)
                    
                    process = subprocess.Popen(
                        args,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL
                    )
                    print(f"[Webbrowser] Launched Chrome via direct path: {chrome_path}")
                    return process
                except Exception as e:
                    print(f"[Webbrowser] Failed to launch Chrome via {chrome_path}: {e}")
                    continue
        
        # Fallback to 'start' command
        print(f"[Webbrowser] Falling back to 'start' command")
        cmd_args = ['cmd', '/c', 'start']
        # Add minimize flag if configured
        if self.minimize_windows:
            cmd_args.append('/min')
        cmd_args.append(url)
        
        process = subprocess.Popen(
            cmd_args,
            shell=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
        return process
    
    def _monitor_browser_process(self, process: subprocess.Popen, instance_id: int, url: str) -> None:
        """
        Monitor a browser process and notify when it closes.
        
        Waits for the specified browser process to exit and logs the closure if monitoring
        is enabled. Also releases Spotify locks if applicable.
        
        Args:
            process (subprocess.Popen): The process to monitor.
            instance_id (int): ID of the browser instance.
            url (str): URL that was opened in the browser.
        """
        try:
            exit_code = process.wait()  # Block until process exits
            if self.enable_browser_monitor:
                print(f"[Monitor] Browser instance {instance_id + 1} (PID: {process.pid}) closed unexpectedly (exit code: {exit_code})")
            
            # If it was Spotify, release the lock
            if "spotify.com" in url:
                self._spotify_active_event.set()
                print(f"[Spotify] Instance {instance_id + 1} closed, next Spotify instance can now open")
                
        except Exception as e:
            if self.enable_browser_monitor:
                print(f"[Monitor] Error monitoring browser instance {instance_id + 1}: {e}")
    
    def _auto_close(self, duration_seconds: int) -> None:
        """
        Close all browser instances after specified duration.
        
        Args:
            duration_seconds (int): Time to wait before closing all browsers.
        """
        print(f"Closing browsers in {duration_seconds} seconds...")
        time.sleep(duration_seconds)
        self.close_all(force=True)
    
    def close_all(self, force: bool = False) -> None:
        """
        Close all open browser instances and terminate all processes.
        
        Args:
            force (bool): If True, forcefully kills all browser processes on the system,
                regardless of whether they were created by this class. Defaults to False.
        
        When force=False: Only closes browsers created by this class.
        When force=True: Closes this class's browsers plus all system browser processes
            (Chrome, Firefox, Safari, Edge, Opera).
        """
        # Close Selenium instances
        for driver in self.browser_instances:
            try:
                driver.quit()
                print("Closed Selenium browser instance")
            except Exception as e:
                print(f"Error closing Selenium browser: {e}")
        
        self.browser_instances.clear()
        
        # Terminate all processes
        for process in self.processes:
            try:
                if hasattr(process, 'terminate'):
                    process.terminate()
                    process.wait(timeout=5)
                elif hasattr(process, 'thread'):
                    # For ThreadProcess wrappers, just wait for thread to finish
                    process.thread.join(timeout=5)
            except Exception as e:
                print(f"Error terminating process: {e}")
        
        self.processes.clear()
        
        # If force is True, kill all browser processes on the system
        if force:
            self._force_kill_all_browsers()
        
        # Clear active browsers tracking
        with self._active_browsers_lock:
            self._active_browsers.clear()
        
        print(f"All browser instances and processes closed")
    
    def _force_kill_all_browsers(self) -> None:
        """
        Forcefully kill all browser processes on the system.
        
        Uses system commands (taskkill on Windows, pkill on Unix) to terminate
        all instances of common browsers (Chrome, Firefox, Safari, Edge, Opera).
        """
        #browser_processes = ['chrome', 'firefox', 'safari', 'msedge', 'opera']
        browser_processes = ['chrome']
        
        try:
            if sys.platform == 'win32':
                # Windows: use taskkill command
                for browser in browser_processes:
                    try:
                        subprocess.run(
                            ['taskkill', '/IM', f'{browser}.exe', '/F'],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL
                        )
                        print(f"[Force Kill] Terminated {browser}.exe")
                    except Exception:
                        pass
            else:
                # Linux/Mac: use pkill command
                for browser in browser_processes:
                    try:
                        subprocess.run(
                            ['pkill', '-9', browser],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL
                        )
                        print(f"[Force Kill] Terminated {browser}")
                    except Exception:
                        pass
        except Exception as e:
            print(f"Error during force kill: {e}")
    
    def close_specific(self, instance_id: int) -> None:
        """
        Close a specific browser instance by ID.
        
        Args:
            instance_id (int): Index of the instance to close (0-based).
        """
        if 0 <= instance_id < len(self.browser_instances):
            try:
                self.browser_instances[instance_id].quit()
                del self.browser_instances[instance_id]
                print(f"Closed browser instance {instance_id}")
            except Exception as e:
                print(f"Error closing browser {instance_id}: {e}")
        else:
            print(f"Instance {instance_id} not found")
    
    def wait_for_completion(self) -> None:
        """
        Wait for all background browser threads to complete.
        
        Blocks until all browser instances have been closed or terminated.
        """
        for thread in self.threads:
            thread.join()

    def get_num_open_browsers(self) -> int:
        """
        Get the number of currently open Selenium browser instances.
        
        Returns:
            int: Number of active Selenium browser instances.
        """
        return len(self.browser_instances)


# Example usage
if __name__ == "__main__":
    # Example 1: Single URL with multiple instances
    print("Example 1: Opening 3 browser instances for a single URL")
    bot = BrowserBot(use_selenium=True)
    bot.open_browsers(
        urls="https://www.youtube.com",
        num_instances=3,
        duration_seconds=30,
        auto_close=True
    )
    bot.wait_for_completion()
    
    # Example 2: Multiple URLs with multiple instances (parallel)
    print("\nExample 2: Opening 2 instances for each of 3 URLs (6 total browsers)")
    bot2 = BrowserBot(use_selenium=True)
    bot2.open_browsers(
        urls=[
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            "https://www.youtube.com",
            "https://www.youtube.com/results?search_query=music"
        ],
        num_instances=2,
        duration_seconds=30,
        auto_close=True
    )
    bot2.wait_for_completion()
    
    # Example 3: Multiple URLs without auto-close
    print("\nExample 3: Opening browsers manually and closing after delay")
    bot3 = BrowserBot(use_selenium=True)
    bot3.open_browsers(
        urls=["https://www.youtube.com", "https://www.youtube.com/trending"],
        num_instances=1,
        auto_close=False
    )
    time.sleep(10)  # Wait 10 seconds
    bot3.close_all()
