"""Browser automation module for opening and managing multiple browser instances."""

import logging
import subprocess  # noqa: S404
import sys
import threading
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_WATCHDOG_MSG = "[Watchdog Timer] Exceeded %ss limit, killing all browsers"


class BrowserBot:
    """A class to manage multiple browser instances opening URLs in parallel.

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

    def __init__(self, **kwargs) -> None:  # noqa: D417
        r"""Initialize the BrowserBot.

        Args:
            use_selenium (bool): Whether to use Selenium for browser automation.
                If True and Selenium is not available, falls back to webbrowser.
                Defaults to True.
            max_parallel_instances (int): Maximum number of parallel browser instances to open.
                0 (default) means no limit. Defaults to 0.
            minimize_windows (bool): Whether to minimize browser windows after opening.
                Defaults to False.
            chrome_path (str, optional): Path to Chrome executable (Windows).
                If None, tries default paths or uses 'start' command.
                Example: r'C:\Program Files\Google\Chrome\Application\chrome.exe'
                Defaults to None.
            enable_browser_monitor (bool): Whether to monitor browser processes and report closes.
                Defaults to False.
            watchdog_timer (int): Time in seconds after first browser opens to kill all browsers.
                0 (default) means no timer. Defaults to 0.
        """
        self.use_selenium = kwargs.get("use_selenium", False)
        self.max_parallel_instances = kwargs.get("max_parallel_instances", 0)
        self.minimize_windows = kwargs.get("minimize_windows", True)
        self.chrome_path = kwargs.get("chrome_path")
        self.enable_browser_monitor = kwargs.get("enable_browser_monitor", False)
        self.watchdog_timer = kwargs.get("watchdog_timer", 0)
        self.browser_instances: list = []
        self.processes: list = []
        self.threads: list[threading.Thread] = []

        # Track active browser instances with timestamps
        # Used for parallel instance limiting since webbrowser processes exit immediately
        self._active_browsers: list[float] = []  # List of timestamps when each browser was opened
        self._active_browsers_lock = threading.Lock()
        self._first_browser_open_time: float | None = None  # Time when first browser opened

        # Spotify single instance lock
        self._spotify_active_event = threading.Event()
        self._spotify_active_event.set()  # Initially, no Spotify is active

        # Try to import Selenium if requested
        self.selenium_available = False
        if self.use_selenium:
            try:
                from selenium import webdriver  # type: ignore[import-untyped]
                from selenium.webdriver.common.by import By  # type: ignore[import-untyped]

                self.webdriver = webdriver
                self.By = By
                self.selenium_available = True
            except ImportError:
                logger.warning("Selenium not installed. Install with: pip install selenium")
                logger.warning("Falling back to webbrowser module...")

    def open_browsers(
        self,
        urls: str | list[str],
        num_instances: int = 1,
        duration_seconds: int = 60,
        auto_close: bool = True,
    ) -> None:
        """Open multiple browser instances with specified URLs.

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
        logger.info(
            "Opening %d browser instances (%d URLs x %d instances)",
            total_instances,
            len(url_list),
            num_instances,
        )

        for i in range(num_instances):
            for url in url_list:
                # Check if watchdog timer has been exceeded
                if self._check_watchdog_timer():
                    logger.warning(_WATCHDOG_MSG, self.watchdog_timer)
                    self.close_all(force=True)
                    return

                # Wait if we've reached the max parallel instances limit (applies to ALL browsers)
                if self.max_parallel_instances > 0:
                    while self._count_active_browsers() >= self.max_parallel_instances:
                        time.sleep(0.1)  # Check every 100ms if a browser has finished
                        if self._check_watchdog_timer():
                            logger.warning(_WATCHDOG_MSG, self.watchdog_timer)
                            self.close_all(force=True)
                            return

                # For Spotify URLs, ensure only one Spotify instance at a time
                if "spotify.com" in url:
                    logger.info(
                        "[Spotify] Waiting for previous Spotify instance to close before opening instance %d...",
                        i + 1,
                    )
                    self._spotify_active_event.wait()  # Wait if another Spotify is active
                    self._spotify_active_event.clear()  # Mark as active

                if self.selenium_available:
                    self._open_browser_selenium_process(url, i)
                else:
                    self._open_browser_webbrowser_process(url, i)

        if auto_close:
            close_thread = threading.Thread(target=self._auto_close, args=(duration_seconds,), daemon=False)
            close_thread.start()
            self.threads.append(close_thread)

    def _count_active_browsers(self) -> int:
        """Count currently active browser instances.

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
        """Check if watchdog_timer has been exceeded.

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

    def _handle_youtube_controls(self, driver) -> None:
        """Execute JavaScript to mute and play a YouTube video.

        Args:
            driver: Selenium WebDriver instance.
        """
        try:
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
            logger.info("[Selenium] YouTube playback started (muted)")
            time.sleep(0.5)
        except Exception as e:
            logger.warning("[Selenium] Error controlling YouTube: %s", e)

    def _play_in_selenium(self, driver: Any, url: str, instance_id: int) -> None:
        """Open the URL in a Selenium browser, start playback, and keep it open until it is closed externally.

        Args:
            driver: The Selenium WebDriver.
            url (str): The URL to navigate to.
            instance_id (int): ID for tracking this instance.
        """
        driver.get(url)

        # Wait for page to load
        time.sleep(3)

        # Minimize window if configured
        if self.minimize_windows:
            try:
                driver.minimize_window()
            except Exception as e:
                logger.warning("[Selenium] Could not minimize window: %s", e)

        if url.startswith("https://youtu.be/"):
            url_nav = url.replace("https://youtu.be/", "https://www.youtube.com/watch?v=")
        else:
            url_nav = url

        # Handle YouTube videos
        if "youtube.com" in url_nav:
            self._handle_youtube_controls(driver)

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
                    const volumeSlider = document.querySelector(
                        '[data-testid="volume-slider"]'
                    );
                    if (volumeSlider) {
                        volumeSlider.value = 0;
                        volumeSlider.dispatchEvent(new Event('input', { bubbles: true }));
                        volumeSlider.dispatchEvent(new Event('change', { bubbles: true }));
                    }
                """)
                logger.info("[Selenium] Spotify playback started (muted)")
                time.sleep(0.5)
            except Exception as e:
                logger.warning("[Selenium] Error controlling Spotify: %s", e)

        logger.info("[Selenium] Opened browser instance %d with %s", instance_id + 1, url)
        # Keep the browser open until closed externally
        while True:
            time.sleep(1)

    def _open_browser_selenium_process(self, url: str, instance_id: int) -> None:
        """Open a browser instance using Selenium WebDriver.

        Launches a new Selenium WebDriver instance in a separate thread,
        handles YouTube/Spotify-specific controls, and manages playback.

        Args:
            url (str): The URL to navigate to.
            instance_id (int): ID for tracking this instance.
        """

        def run_selenium_in_process(url: str, instance_id: int) -> None:
            """Run Selenium browser in a separate process."""
            driver = None
            try:
                from selenium import webdriver  # type: ignore[import-untyped]

                options = webdriver.ChromeOptions()

                driver = webdriver.Chrome(options=options)
                self._play_in_selenium(driver, url, instance_id)

            except Exception as e:
                logger.warning("[Selenium] Error opening browser %d: %s", instance_id, e)
            finally:
                try:
                    if driver is not None:
                        driver.quit()
                except Exception:
                    pass
                if self.enable_browser_monitor:
                    logger.info("[Monitor] Browser instance %d closed unexpectedly", instance_id + 1)
                # If it was Spotify, release the lock
                if "spotify.com" in url:
                    self._spotify_active_event.set()
                    logger.info(
                        "[Spotify] Instance %d closed, next Spotify instance can now open",
                        instance_id + 1,
                    )

        # Start the Selenium browser in a separate process via a thread
        thread = threading.Thread(target=run_selenium_in_process, args=(url, instance_id), daemon=False)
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

    def _launch_default_browser(self, url: str) -> subprocess.Popen:
        """Launch the browser of the operating system in a new independent process.

        Args:
            url (str): The URL to open.

        Returns:
            subprocess.Popen: The launcher process.
        """
        # Launch browser in a new independent process
        if sys.platform == "win32":
            # On Windows, try multiple approaches
            return self._launch_chrome_windows(url)
        # On Linux/Mac, use 'xdg-open' or 'open' command
        cmd = "open" if sys.platform == "darwin" else "xdg-open"
        return subprocess.Popen(  # noqa: S603
            [cmd, url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )

    def _open_browser_webbrowser_process(self, url: str, instance_id: int) -> None:
        """Open a browser instance using system default browser launcher.

        Launches a completely independent browser process using platform-specific
        methods (Chrome direct path, 'start' command on Windows, or xdg-open/open on Unix).
        The launcher process exits immediately while the browser window remains open.

        Args:
            url (str): The URL to navigate to.
            instance_id (int): ID for tracking this instance.
        """
        try:
            process = self._launch_default_browser(url)
            self.processes.append(process)
            logger.info(
                "[Webbrowser] Opened browser instance %d (PID: %d) with %s",
                instance_id + 1,
                process.pid,
                url,
            )

            # Register this browser as active for parallel limit tracking
            self._register_active_browser()

            # Note: Webbrowser processes are designed to launch and exit immediately,
            # leaving the actual browser window running independently.
            # Therefore, we do NOT monitor them - monitoring would show false
            # "closed unexpectedly" messages.

        except Exception as e:
            logger.warning("[Webbrowser] Error opening browser %d: %s", instance_id, e)

    def _chrome_arguments(self, chrome_path: str, url: str) -> list[str]:
        """Build the Chrome command line.

        Args:
            chrome_path (str): Path of chrome.exe.
            url (str): The URL to open.

        Returns:
            list[str]: Program and arguments.
        """
        # https://peter.sh/experiments/chromium-command-line-switches/
        args = [chrome_path, "--new-window", "--mute-audio"]
        # Add minimize flag if configured
        if self.minimize_windows:
            args.append("--window-position=0,0")
            args.append("--window-size=10,10")
        args.append(url)
        return args

    def _launch_chrome_windows(self, url: str) -> subprocess.Popen:
        """Launch Chrome on Windows using direct path or system fallback.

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
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        ]

        # Try to launch using direct Chrome path
        for chrome_path in default_chrome_paths:
            if chrome_path and Path(chrome_path).exists():
                try:
                    process = subprocess.Popen(  # noqa: S603
                        self._chrome_arguments(chrome_path, url), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                    )
                    logger.info("[Webbrowser] Launched Chrome via direct path: %s", chrome_path)
                    return process
                except Exception as e:
                    logger.warning("[Webbrowser] Failed to launch Chrome via %s: %s", chrome_path, e)
                    continue

        # Fallback to 'start' command
        logger.info("[Webbrowser] Falling back to 'start' command")
        cmd_args = ["cmd", "/c", "start"]
        # Add minimize flag if configured
        if self.minimize_windows:
            cmd_args.append("/min")
        cmd_args.append(url)

        process = subprocess.Popen(  # noqa: S603
            cmd_args, shell=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        return process

    def _release_spotify(self, url: str, instance_id: int) -> None:
        """Let the next Spotify instance open when this one was Spotify.

        Args:
            url (str): URL that was opened in the browser.
            instance_id (int): ID of the browser instance.
        """
        # If it was Spotify, release the lock
        if "spotify.com" in url:
            self._spotify_active_event.set()
            logger.info(
                "[Spotify] Instance %d closed, next Spotify instance can now open",
                instance_id + 1,
            )

    def _monitor_browser_process(self, process: subprocess.Popen, instance_id: int, url: str) -> None:
        """Monitor a browser process and notify when it closes.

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
                logger.info(
                    "[Monitor] Browser instance %d (PID: %d) closed unexpectedly (exit code: %d)",
                    instance_id + 1,
                    process.pid,
                    exit_code,
                )

            self._release_spotify(url, instance_id)

        except Exception as e:
            if self.enable_browser_monitor:
                logger.warning("[Monitor] Error monitoring browser instance %d: %s", instance_id + 1, e)

    def _auto_close(self, duration_seconds: int) -> None:
        """Close all browser instances after specified duration.

        Args:
            duration_seconds (int): Time to wait before closing all browsers.
        """
        logger.info("Closing browsers in %d seconds...", duration_seconds)
        time.sleep(duration_seconds)
        self.close_all(force=True)

    def close_all(self, force: bool = False) -> None:
        """Close all open browser instances and terminate all processes.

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
                logger.info("Closed Selenium browser instance")
            except Exception as e:
                logger.warning("Error closing Selenium browser: %s", e)

        self.browser_instances.clear()

        # Terminate all processes
        for process in self.processes:
            try:
                if hasattr(process, "terminate"):
                    process.terminate()
                    process.wait(timeout=5)
                elif hasattr(process, "thread"):
                    # For ThreadProcess wrappers, just wait for thread to finish
                    process.thread.join(timeout=5)
            except Exception as e:
                logger.warning("Error terminating process: %s", e)

        self.processes.clear()

        # If force is True, kill all browser processes on the system
        if force:
            self._force_kill_all_browsers()

        # Clear active browsers tracking
        with self._active_browsers_lock:
            self._active_browsers.clear()

        logger.info("All browser instances and processes closed")

    def _force_kill_all_browsers(self) -> None:
        """Forcefully kill all browser processes on the system.

        Uses system commands (taskkill on Windows, pkill on Unix) to terminate
        all instances of common browsers (Chrome, Firefox, Safari, Edge, Opera).
        """
        browser_processes = ["chrome"]

        for browser in browser_processes:
            if sys.platform == "win32":
                # Windows: use taskkill command
                name, command = f"{browser}.exe", ["taskkill", "/IM", f"{browser}.exe", "/F"]
            else:
                # Linux/Mac: use pkill command
                name, command = browser, ["pkill", "-9", browser]
            try:
                subprocess.run(  # noqa: S603
                    command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False
                )
                logger.info("[Force Kill] Terminated %s", name)
            except Exception:
                pass

    def close_specific(self, instance_id: int) -> None:
        """Close a specific browser instance by ID.

        Args:
            instance_id (int): Index of the instance to close (0-based).
        """
        if 0 <= instance_id < len(self.browser_instances):
            try:
                self.browser_instances[instance_id].quit()
                del self.browser_instances[instance_id]
                logger.info("Closed browser instance %d", instance_id)
            except Exception as e:
                logger.warning("Error closing browser %d: %s", instance_id, e)
        else:
            logger.warning("Instance %d not found", instance_id)

    def wait_for_completion(self) -> None:
        """Wait for all background browser threads to complete.

        Blocks until all browser instances have been closed or terminated.
        """
        for thread in self.threads:
            thread.join()

    def get_num_open_browsers(self) -> int:
        """Get the number of currently open Selenium browser instances.

        Returns:
            int: Number of active Selenium browser instances.
        """
        return len(self.browser_instances)


# Example usage
if __name__ == "__main__":
    # Example 1: Single URL with multiple instances
    logger.info("Example 1: Opening 3 browser instances for a single URL")
    bot = BrowserBot(use_selenium=True)
    bot.open_browsers(urls="https://www.youtube.com", num_instances=3, duration_seconds=30, auto_close=True)
    bot.wait_for_completion()

    # Example 2: Multiple URLs with multiple instances (parallel)
    logger.info("Example 2: Opening 2 instances for each of 3 URLs (6 total browsers)")
    bot2 = BrowserBot(use_selenium=True)
    bot2.open_browsers(
        urls=[
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            "https://www.youtube.com",
            "https://www.youtube.com/results?search_query=music",
        ],
        num_instances=2,
        duration_seconds=30,
        auto_close=True,
    )
    bot2.wait_for_completion()

    # Example 3: Multiple URLs without auto-close
    logger.info("Example 3: Opening browsers manually and closing after delay")
    bot3 = BrowserBot(use_selenium=True)
    bot3.open_browsers(
        urls=["https://www.youtube.com", "https://www.youtube.com/trending"],
        num_instances=1,
        auto_close=False,
    )
    time.sleep(10)  # Wait 10 seconds
    bot3.close_all()
