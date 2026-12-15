"""Show a store: in an app window, a browser tab, or a Jupyter notebook (PLAN D5, D9).

``zs.view("site.zarr")`` starts a local server (:func:`zarrscape.serve`) and opens the viewer:

- in an **app window**: Chrome, Edge, Chromium or Brave in app mode (a window without tabs or an address bar), with
  its own small browser profile in zarrscape's cache folder, so it never mixes with your own browsing and closing it
  stops the server;
- in a **browser tab** when no such browser is installed, or with ``window="tab"``;
- **inside a notebook** with ``inline=True``.
"""

import contextlib
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any

from zarrscape.examples import cache_folder
from zarrscape.server import Server, serve

LOG = logging.getLogger("zarrscape")
WINDOW_SIZE = (1280, 860)  # the app window's first size, in pixels
INLINE_HEIGHT = 600  # the notebook frame's height, in pixels
WAIT_STEP = 0.25  # seconds between checks while waiting
# app-mode browsers, best first: Windows (under Program Files or the user's local programs), macOS (.app bundles),
# then commands on Linux (and anywhere else)
WINDOWS_BROWSERS = (
    "Google/Chrome/Application/chrome.exe",
    "Microsoft/Edge/Application/msedge.exe",
    "Chromium/Application/chrome.exe",
    "BraveSoftware/Brave-Browser/Application/brave.exe",
)
WINDOWS_ROOTS = ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA")
MAC_APPLICATION_FOLDERS = (Path("/Applications"), Path.home() / "Applications")
MAC_BROWSERS = (
    "Google Chrome.app/Contents/MacOS/Google Chrome",
    "Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    "Chromium.app/Contents/MacOS/Chromium",
    "Brave Browser.app/Contents/MacOS/Brave Browser",
)
BROWSER_COMMANDS = (
    "google-chrome",
    "google-chrome-stable",
    "microsoft-edge",
    "microsoft-edge-stable",
    "chromium",
    "chromium-browser",
    "brave-browser",
)
PROFILE_LOCKS = ("lockfile", "SingletonLock")  # what Chrome-like browsers leave in a profile while it is open


def view(
    store: Any,
    *,
    window: str = "app",
    inline: bool = False,
    port: int | None = None,
    block: bool | None = None,
) -> Any:
    """Show a store in the viewer.

    Parameters
    ----------
    store : str, Path, Store
        A store's folder (or :class:`~zarrscape.Store`), or a store's URL (``http://`` or ``https://``).
    window : {"app", "tab"}, default "app"
        "app" opens an app window (Chrome, Edge, Chromium or Brave in app mode), or a tab if none is installed;
        "tab" opens a tab of your default browser.
    inline : bool, default False
        Show the viewer inside a Jupyter notebook cell instead (needs IPython); no window opens.
    port : int, optional
        The local server's port; default: any free one.
    block : bool, optional
        Wait until the window is closed (or Ctrl+C), then stop the server. Default: wait when run as a script,
        return at once in an interactive session or a notebook (the server then keeps running in the background;
        an app window still stops it when closed).

    Returns
    -------
    Server or IPython.display.IFrame
        The server (``.view_url``, ``.close()``); with ``inline``, the notebook frame (its ``.server`` is the server).

    Raises
    ------
    ValueError
        For a ``window`` other than "app" or "tab", a folder that isn't a store, or ``inline`` without IPython.

    Examples
    --------
    >>> zs.view("site.zarr")  # doctest: +SKIP
    >>> zs.view("https://example.org/site.zarr", window="tab")  # doctest: +SKIP
    """
    if window not in ("app", "tab"):
        raise ValueError(f"window must be 'app' or 'tab', got {window!r}")
    if inline:
        try:
            from IPython.display import IFrame
        except ImportError as error:
            raise ValueError("inline=True shows the viewer in a Jupyter notebook and needs IPython") from error
        server = serve(store, port=port)
        frame = IFrame(server.view_url, width="100%", height=INLINE_HEIGHT)
        frame.server = server
        return frame
    server = serve(store, port=port)
    browser = find_app_browser() if window == "app" else None
    process = None
    if browser is not None:
        process = _open_app_window(browser, server.view_url)
        # closing the window stops the server, whether or not anything waits for it
        threading.Thread(target=_close_when_done, args=(process, server), name="zarrscape-window", daemon=True).start()
    else:
        if window == "app":
            LOG.info("no Chrome, Edge, Chromium or Brave found: opening a browser tab instead")
        webbrowser.open(server.view_url)
    LOG.info("zarrscape is showing %s at %s", store, server.view_url)
    if block is None:
        block = not _interactive()
    if block:
        _wait(server, process)
    return server


def find_app_browser() -> Path | None:
    """Find a browser with an app mode: Chrome, then Edge, then Chromium, then Brave (None if none is installed).

    Looks in the usual install places on Windows (Program Files, the user's local programs) and macOS
    (Applications), and for the usual commands on Linux.
    """
    for candidate in _browser_candidates():
        if candidate.is_file():
            return candidate
    return None


def _browser_candidates() -> list[Path]:
    """List the places a browser with an app mode may be, best first, for this system."""
    if sys.platform == "win32":
        roots = [Path(os.environ[name]) for name in WINDOWS_ROOTS if os.environ.get(name)]
        return [root / relative for relative in WINDOWS_BROWSERS for root in roots]
    if sys.platform == "darwin":
        return [root / relative for relative in MAC_BROWSERS for root in MAC_APPLICATION_FOLDERS]
    found = [shutil.which(command) for command in BROWSER_COMMANDS]
    return [Path(path) for path in found if path is not None]


def _open_app_window(browser: Path, url: str) -> subprocess.Popen[bytes]:
    """Open the viewer in an app window with its own profile; the process ends when the window is closed."""
    profile = _free_profile()
    command = [
        str(browser),
        f"--app={url}",
        f"--user-data-dir={profile}",
        f"--window-size={WINDOW_SIZE[0]},{WINDOW_SIZE[1]}",
        "--no-first-run",
        "--no-default-browser-check",
    ]
    return subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _free_profile() -> Path:
    """Choose a browser profile for the app window that no open window is using.

    A profile in use would hand the new window to the browser already running it, and then closing the window
    couldn't be noticed: so a second window at the same time gets a second profile.
    """
    folder = cache_folder() / "app-window"
    number = 1
    while _profile_in_use(folder):
        number += 1
        folder = cache_folder() / f"app-window-{number}"
    return folder


def _profile_in_use(folder: Path) -> bool:
    """Whether a browser has a profile open (its lock is there and, on Windows, can't be removed)."""
    for name in PROFILE_LOCKS:
        lock = folder / name
        if not os.path.lexists(lock):
            continue
        if sys.platform != "win32":
            return True
        try:
            lock.unlink()  # a running browser holds its lockfile open, so only a stale one can be removed
        except OSError:
            return True
    return False


def _close_when_done(process: subprocess.Popen[bytes], server: Server) -> None:
    """Stop the server once the app window's browser has ended."""
    process.wait()
    server.close()


def _wait(server: Server, process: subprocess.Popen[bytes] | None) -> None:
    """Wait until the app window is closed (or, for a tab, until Ctrl+C), then stop the server."""
    try:
        while not server.closed and (process is None or process.poll() is None):
            _pause()
    except KeyboardInterrupt:
        LOG.info("stopped with Ctrl+C")
    finally:
        if process is not None and process.poll() is None:
            with contextlib.suppress(OSError):
                process.terminate()
        server.close()


def _pause() -> None:
    """Wait a moment between checks (short, so Ctrl+C stops it at once)."""
    time.sleep(WAIT_STEP)


def _interactive() -> bool:
    """Whether Python runs interactively: a prompt (``python -i``, the REPL) or IPython / Jupyter."""
    if hasattr(sys, "ps1") or sys.flags.interactive:
        return True
    ipython = sys.modules.get("IPython")
    get_ipython = getattr(ipython, "get_ipython", None)
    return get_ipython is not None and get_ipython() is not None
