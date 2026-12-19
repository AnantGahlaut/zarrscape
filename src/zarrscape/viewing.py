"""Show a store: in an app window, a browser tab, or a Jupyter notebook.

``zs.view("site.zarr")`` starts a local server (:func:`zarrscape.serve`) and opens the viewer:

- in an **app window**: Chrome, Edge, Chromium or Brave in app mode (a window without tabs or an address bar), with
  its own small browser profile in zarrscape's cache folder, so it never mixes with your own browsing;
- in a **browser tab** when no such browser is installed, or with ``window="tab"``;
- **inside a notebook** with ``inline=True``.

Each viewer page keeps a small connection to the server open; once every page has been closed for a few seconds
(a reload reconnects sooner), the window counts as closed: its browser is ended (on macOS it would keep running
without windows) and the server stops.
"""

import contextlib
import logging
import math
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
import warnings
import webbrowser
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

from zarrscape.examples import cache_folder
from zarrscape.server import Server, serve
from zarrscape.store import Store

LOG = logging.getLogger("zarrscape")
WINDOW_SIZE = (1280, 860)  # the app window's first size, in pixels
INLINE_HEIGHT = 600  # the notebook frame's height, in pixels
WAIT_STEP = 0.25  # seconds between checks while waiting
CLOSED_AFTER = 5.0  # seconds without any viewer page before the view counts as closed (a reload reconnects sooner)
START_TIMEOUT = 30.0  # seconds a browser that has already ended gets for its page to appear (it may have handed off)
PROFILE_LOCK = "zarrscape-window.lock"  # held by zarrscape while a window uses the profile
SHADINGS = ("soft", "strong", "flat", "sun")
MAX_MAPS = 4  # linked maps at once
TILES = 2048  # tiles the viewer holds on the GPU by default, if the GPU allows (each 256 x 256 int16: 128 KiB)
TILES_RANGE = (64, 2048)  # what tiles= may be (WebGL2 guarantees fewer; the viewer uses what the GPU allows)
TILE_BYTES = 256 * 256 * 2
# app-mode browsers, best first: Windows (under Program Files or the user's local programs), macOS (.app bundles),
# then commands on Linux (and anywhere else)
WINDOWS_BROWSERS = (
    "Google/Chrome/Application/chrome.exe",
    "Microsoft/Edge/Application/msedge.exe",
    "Chromium/Application/chrome.exe",
    "BraveSoftware/Brave-Browser/Application/brave.exe",
)
WINDOWS_ROOTS = ("PROGRAMW6432", "PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA")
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


def view(
    store: Any,
    *,
    layer: str | None = None,
    layers: list[str] | None = None,
    shading: str | None = None,
    sun: tuple[float, float] | None = None,
    light: float | None = None,
    exaggeration: float | None = None,
    resolution: float | None = None,
    detail: float | None = None,
    tiles: int | None = None,
    menu: bool | None = None,
    legend: bool = True,
    info: bool = True,
    scale: bool = True,
    north: bool = True,
    window: str = "app",
    inline: bool = False,
    port: int | None = None,
    block: bool | None = None,
) -> Any:
    """Show a store in the viewer.

    What is shown is chosen here, in code; the options travel in the viewer page's address.

    Parameters
    ----------
    store : str, Path, Store
        A store's folder (or :class:`~zarrscape.Store`), or a store's URL (``http://`` or ``https://``).
    layer : str, optional
        The layer draped on the terrain: its name (the latest date of a layer with dates), ``"name@YYYY-MM-DD"``, or
        ``"name:view"`` for a band layer's view or band (e.g. ``"naip:true colour"``). Default: the first layer
        after the terrain.
    layers : list of str, optional
        Up to 4 layers (each as for ``layer``) shown as linked maps that share one camera: side by side, or in a
        2 x 2 grid. Not together with ``layer``.
    shading : {"soft", "strong", "flat", "sun"}, optional
        "soft" (the default: bright, slight shadows), "strong" (deeper shadows), "flat" (the colours exactly) or
        "sun" (light from ``sun``).
    sun : (float, float), optional
        The sun's direction (degrees clockwise from north) and height (degrees above the horizon); implies
        ``shading="sun"``.
    light : float, optional
        The sun's strength, 0 to 1 (shading "sun").
    exaggeration : float, optional
        How much heights are stretched; default: more for flatter sites.
    resolution : float, optional
        A forced cell size in metres. The nearest tiles get it first, as many as the viewer holds (``tiles``); the
        rest are coarser. A warning says how many tiles the whole store needs at that size when it's more.
    detail : float, optional
        How fine the drawn cells are next to the screen: 1 (the default) draws about one data cell per screen point
        (CSS pixel; on a 2x screen a cell spans about 2 x 2 device pixels), using the store's coarser levels when
        zoomed out; 2 draws them twice as fine (sharper, more tiles); 0.5 half as fine (lighter on a slow computer).
        Zoomed in, every value is exact either way; ``resolution`` forces one cell size instead.
    tiles : int, optional
        How many tiles the viewer holds on the GPU, 64 to 2048 (default 2048, 256 MiB; each tile takes 128 KiB);
        fewer when the GPU allows fewer. More tiles keep more of a large view sharp.
    menu : bool, optional
        Show each map's layer name at its top-right (default: shown); a click opens a drop-down to show another layer
        there, add one as a linked map (up to 4) or close the map. False hides them (each map's text then names its
        layer).
    legend, info, scale, north : bool, default True
        Show each map's colour bar, each map's text (layer, date, cell size), the scale bar, the north arrow.
    window : {"app", "tab"}, default "app"
        "app" opens an app window (Chrome, Edge, Chromium or Brave in app mode), or a tab if none can be started;
        "tab" opens a tab of your default browser.
    inline : bool, default False
        Show the viewer inside a Jupyter notebook cell instead (needs IPython); no window opens.
    port : int, optional
        The local server's port; default: any free one.
    block : bool, optional
        Wait until the view is closed (every viewer page closed, or Ctrl+C), then return. Default: wait when run as
        a script, return at once in an interactive session or a notebook. Either way the server stops once every
        viewer page has been closed.

    Returns
    -------
    Server or IPython.display.IFrame
        The server (``.view_url``, ``.close()``); with ``inline``, the notebook frame (its ``.server`` is the server).

    Raises
    ------
    ValueError
        For an option the store doesn't have (an unknown layer, date or view, naming the choices) or out of range,
        a ``window`` other than "app" or "tab", a folder that isn't a store, a port that can't be used, or
        ``inline`` without IPython.
    KeyboardInterrupt
        After Ctrl+C while waiting (the window and the server are stopped first).

    Examples
    --------
    >>> zs.view("site.zarr")  # doctest: +SKIP
    >>> zs.view("banner.zarr", layer="naip:true colour", shading="strong")  # doctest: +SKIP
    >>> zs.view("https://example.org/site.zarr", window="tab")  # doctest: +SKIP
    """
    if window not in ("app", "tab"):
        raise ValueError(f"window must be 'app' or 'tab', got {window!r}")
    options = view_options(
        store,
        layer=layer,
        layers=layers,
        shading=shading,
        sun=sun,
        light=light,
        exaggeration=exaggeration,
        resolution=resolution,
        detail=detail,
        tiles=tiles,
        menu=menu,
        legend=legend,
        info=info,
        scale=scale,
        north=north,
    )
    if inline:
        try:
            from IPython.display import IFrame
        except ImportError as error:
            raise ValueError("inline=True shows the viewer in a Jupyter notebook and needs IPython") from error
        server = serve(store, port=port)
        frame: Any = IFrame(_address(server, options), width="100%", height=INLINE_HEIGHT)
        frame.server = server
        return frame
    server = serve(store, port=port)
    process, reservation = _open_window(window, _address(server, options))
    threading.Thread(target=_watch, args=(server, process, reservation), name="zarrscape-view", daemon=True).start()
    LOG.info("zarrscape is showing %s at %s", store, server.view_url)
    if block is None:
        block = not _interactive()
    if block:
        try:
            while not server.closed:
                _pause()
        except KeyboardInterrupt:
            _end(server, process, reservation)
            raise
    return server


def view_options(
    store: Any,
    *,
    layer: str | None = None,
    layers: list[str] | None = None,
    shading: str | None = None,
    sun: tuple[float, float] | None = None,
    light: float | None = None,
    exaggeration: float | None = None,
    resolution: float | None = None,
    detail: float | None = None,
    tiles: int | None = None,
    menu: bool | None = None,
    legend: bool = True,
    info: bool = True,
    scale: bool = True,
    north: bool = True,
) -> dict[str, Any]:
    """Check the viewer options against the store and write them as the page's address parts (see :func:`view`).

    Raises
    ------
    ValueError
        For an unknown layer, date or view (naming the choices), ``layer`` with ``layers``, more than 4 layers, an
        unknown shading, or a number out of range.

    Warns
    -----
    UserWarning
        When a forced ``resolution`` needs more tiles for the whole store than the viewer holds.

    Examples
    --------
    >>> view_options("https://example.org/site.zarr", shading="sun", sun=(225, 30), light=0.9)
    {'shading': 'sun', 'sun': '225,30', 'light': '0.9'}
    """
    options: dict[str, Any] = {}
    if layer is not None and layers is not None:
        raise ValueError("choose one map with layer=, or linked maps with layers=, not both")
    if layers is not None:
        chosen = [layers] if isinstance(layers, str) else list(layers)
        if not 1 <= len(chosen) <= MAX_MAPS:
            raise ValueError(f"layers takes 1 to {MAX_MAPS} layers (linked maps); got {len(chosen)}")
        options["layer"] = [_choose_layer(store, entry) for entry in chosen]
    if layer is not None:
        options["layer"] = _choose_layer(store, layer)
    if shading is not None and shading not in SHADINGS:
        raise ValueError(f"shading must be one of {', '.join(SHADINGS)}; got {shading!r}")
    if sun is not None:
        direction, height = (float(value) for value in sun)
        if not math.isfinite(direction):
            raise ValueError(f"the sun's direction must be a number of degrees; got {direction!r}")
        if not 0 <= height <= 90:
            raise ValueError(f"the sun's height is 0 to 90 degrees above the horizon; got {height:g}")
        options["shading"] = shading or "sun"
        options["sun"] = f"{direction % 360:g},{height:g}"
    elif shading is not None:
        options["shading"] = shading
    if light is not None:
        if not 0 <= light <= 1:
            raise ValueError(f"light is the sun's strength, 0 to 1; got {light:g}")
        options["light"] = f"{light:g}"
    for name, value in (("exaggeration", exaggeration), ("resolution", resolution), ("detail", detail)):
        if value is not None:
            if not (value > 0 and math.isfinite(value)):
                raise ValueError(f"{name} must be a positive number; got {value!r}")
            options[name] = f"{float(value):g}"
    if tiles is not None:
        if isinstance(tiles, bool) or not isinstance(tiles, int) or not TILES_RANGE[0] <= tiles <= TILES_RANGE[1]:
            raise ValueError(f"tiles must be a whole number from {TILES_RANGE[0]} to {TILES_RANGE[1]}; got {tiles!r}")
        options["tiles"] = str(tiles)
    if resolution is not None and not (isinstance(store, str) and "://" in store):
        _warn_if_many_tiles(store, options.get("layer"), float(resolution), tiles or TILES)
    if menu is not None:
        options["menu"] = "1" if menu else "0"
    # shown unless asked otherwise: only a "0" goes in the address
    for name, shown in (("legend", legend), ("info", info), ("scale", scale), ("north", north)):
        if not shown:
            options[name] = "0"
    return options


def tiles_needed(store: Any, layers: str | list[str] | None, cell: float) -> int:
    """How many tiles the whole store needs at a cell size: the ground's and each map's colour bands' (an estimate).

    Each layer uses its coarsest level that is at least as fine as ``cell`` (its finest if none is).

    Examples
    --------
    >>> import tempfile
    >>> import numpy as np
    >>> from zarrscape.grid import Grid
    >>> grid = Grid(32611, (1.0, 0.0, 600000.0, 0.0, -1.0, 5000000.0), (1000, 1000))
    >>> store = Store.create(tempfile.mkdtemp() + "/site.zarr", base=(np.zeros((1000, 1000)), grid))
    >>> tiles_needed(store, None, 1.0), tiles_needed(store, None, 4.0)
    (16, 1)
    """
    description = store if isinstance(store, Store) else Store.open(store)
    by_key = {entry["key"]: entry for entry in description.layers}
    chosen = [layers] if isinstance(layers, str) else list(layers or [])
    if not chosen:
        others = [entry["key"] for entry in description.layers if entry["key"] != description.ground]
        chosen = others[:1] or [description.layers[0]["key"]]
    sources: dict[tuple[str, str], dict[str, Any]] = {}
    if description.ground is not None:
        sources[(description.ground, "")] = by_key[description.ground]
    for choice in chosen:
        key, _, view_name = choice.partition(":")
        entry = by_key[key]
        for band in _bands_shown(entry, view_name):
            sources[(key, band)] = entry
    total = 0
    for entry in sources.values():
        levels = entry["levels"]
        fine_enough = [level for level in levels if level["cell"] <= cell * (1 + 1e-9)]
        level = fine_enough[-1] if fine_enough else levels[0]
        rows, cols = level["shape"]
        total += -(-rows // 256) * -(-cols // 256)
    return total


def _bands_shown(entry: dict[str, Any], view_name: str) -> list[str]:
    """List the bands a layer's view shows ("" for a layer without bands)."""
    if not entry.get("bands"):
        return [""]
    views = entry.get("views") or {}
    if view_name in views:
        return list(views[view_name]["bands"])
    if view_name:
        return [view_name]  # a single band
    first = next(iter(views.values()), None)
    return list(first["bands"]) if first else [entry["bands"][0]["name"]]


def _warn_if_many_tiles(store: Any, layers: str | list[str] | None, cell: float, held: int) -> None:
    needed = tiles_needed(store, layers, cell)
    if needed > held:
        warnings.warn(
            f"resolution={cell:g} needs about {needed:,} tiles ({needed * TILE_BYTES / 1e9:.1f} GB) for the whole "
            f"store; the viewer holds {held:,} at a time (tiles=), so the nearest get {cell:g} m cells and the "
            f"rest are coarser",
            UserWarning,
            stacklevel=3,
        )


def _choose_layer(store: Any, choice: str) -> str:
    """Find a layer (and view) in a local store, or take a remote store's at its word; the key the viewer reads."""
    if isinstance(store, str) and "://" in store:
        return choice  # a remote store's layers are only known to the viewer, which reports an unknown one
    description = store if isinstance(store, Store) else Store.open(store)
    name, _, view_name = choice.partition(":")
    layers = description.layers
    found = next((entry for entry in layers if entry["key"] == name), None)
    if found is None:
        dated = [entry for entry in layers if entry["name"] == name]
        if not dated:
            keys = ", ".join(entry["key"] for entry in layers)
            raise ValueError(f"the store has no layer {name!r}; its layers are {keys}")
        found = max(dated, key=lambda entry: entry["date"] or "")  # the latest date
    if not view_name:
        return str(found["key"])
    if not found.get("bands"):
        raise ValueError(f"layer {found['key']!r} has no views or bands to choose (it has one band)")
    views = list((found.get("views") or {}).keys())
    bands = [band["name"] for band in found["bands"]]
    if view_name not in views and view_name not in bands:
        raise ValueError(
            f"layer {found['key']!r} has no view or band {view_name!r}; views: {', '.join(views) or 'none'}; "
            f"bands: {', '.join(bands)}"
        )
    return f"{found['key']}:{view_name}"


def _address(server: Server, options: dict[str, Any]) -> str:
    """Give the viewer's address with the options added (linked maps: one ``layer=`` part per map)."""
    if not options:
        return server.view_url
    return server.view_url + "&" + urllib.parse.urlencode(options, doseq=True, quote_via=urllib.parse.quote)


def find_app_browser() -> Path | None:
    """Find a browser with an app mode: Chrome, then Edge, then Chromium, then Brave.

    Looks in the usual install places on Windows (Program Files, the user's local programs) and macOS
    (Applications), and for the usual commands on Linux (leaving out snap packages, which can't use zarrscape's
    browser profile).

    Returns
    -------
    Path or None
        The browser's program, or None if none is installed.

    Examples
    --------
    >>> find_app_browser()  # doctest: +SKIP
    WindowsPath('C:/Program Files/Google/Chrome/Application/chrome.exe')
    """
    for candidate in _browser_candidates():
        if candidate.is_file():
            return candidate
    return None


def _browser_candidates() -> list[Path]:
    """List the places a browser with an app mode may be, best first, for this system."""
    if sys.platform == "win32":
        roots: list[Path] = []
        for name in WINDOWS_ROOTS:
            if os.environ.get(name) and Path(os.environ[name]) not in roots:
                roots.append(Path(os.environ[name]))
        return [root / relative for relative in WINDOWS_BROWSERS for root in roots]
    if sys.platform == "darwin":
        return [root / relative for relative in MAC_BROWSERS for root in MAC_APPLICATION_FOLDERS]
    found = [shutil.which(command) for command in BROWSER_COMMANDS]
    return [Path(path) for path in found if path is not None and not _is_snap(Path(path))]


def _is_snap(path: Path) -> bool:
    """Whether a program is a snap package (its sandbox can't reach a profile in a hidden cache folder)."""
    return path.as_posix().startswith("/snap/") or path.resolve().as_posix().startswith("/snap/")


@dataclass
class _Reservation:
    """A browser profile zarrscape is using for one window: its folder, and the lock file held open meanwhile."""

    folder: Path
    lock: IO[bytes]

    def release(self) -> None:
        """Let other windows use the profile again."""
        with contextlib.suppress(OSError):
            self.lock.close()
            if sys.platform == "win32":
                (self.folder / PROFILE_LOCK).unlink()


def _open_window(window: str, url: str) -> tuple[subprocess.Popen[bytes] | None, _Reservation | None]:
    """Open an app window if asked and possible (its own profile), else a browser tab; give the window's process."""
    browser = find_app_browser() if window == "app" else None
    if browser is not None:
        reservation = _reserve_profile()
        try:
            return _open_app_window(browser, url, reservation.folder), reservation
        except OSError as error:
            reservation.release()
            warnings.warn(f"couldn't start {browser} ({error}); opening a browser tab instead", stacklevel=3)
    elif window == "app":
        LOG.info("no Chrome, Edge, Chromium or Brave found: opening a browser tab instead")
    if not webbrowser.open(url):
        warnings.warn(f"couldn't open a browser: open {url} yourself", stacklevel=3)
    return None, None


def _open_app_window(browser: Path, url: str, profile: Path) -> subprocess.Popen[bytes]:
    """Open the viewer in an app window that uses ``profile``."""
    command = [
        str(browser),
        f"--app={url}",
        f"--user-data-dir={profile}",
        f"--window-size={WINDOW_SIZE[0]},{WINDOW_SIZE[1]}",
        "--no-first-run",
        "--no-default-browser-check",
    ]
    return subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _reserve_profile() -> _Reservation:
    """Choose a browser profile no other window is using, and hold it.

    A profile already open in a browser would hand the new window to that browser, and ending one window would end
    both: so each window gets its own (``app-window``, ``app-window-2``, ...), held from before its browser starts.
    """
    number = 1
    while True:
        folder = cache_folder() / ("app-window" if number == 1 else f"app-window-{number}")
        if not _browser_has_it(folder):
            lock = _take_lock(folder / PROFILE_LOCK)
            if lock is not None:
                return _Reservation(folder, lock)
        number += 1


def _take_lock(path: Path) -> IO[bytes] | None:
    """Take a profile's zarrscape lock (held while the file stays open), or None if another window holds it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        # Windows can't remove a file that is open: a lock left by a window that ended can be removed, a held one not
        try:
            path.unlink(missing_ok=True)
            return path.open("xb")
        except OSError:
            return None
    import fcntl

    lock = path.open("ab")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        lock.close()
        return None
    return lock


def _browser_has_it(folder: Path) -> bool:
    """Whether a browser has a profile open: its lock is there and isn't left over from a browser that ended."""
    lockfile = folder / "lockfile"  # Windows: held open by the browser, so it can't be removed while it runs
    if lockfile.exists():
        try:
            lockfile.unlink()
        except OSError:
            return True
    singleton = folder / "SingletonLock"  # macOS and Linux: a link naming "<computer>-<process id>"
    if os.path.lexists(singleton):
        if _running_here(os.readlink(singleton)):
            return True
        with contextlib.suppress(OSError):
            singleton.unlink()
    return False


def _running_here(owner: str) -> bool:
    """Whether a "<computer>-<process id>" lock names a process still running on this computer (unsure = yes)."""
    computer, _, number = owner.rpartition("-")
    if computer != socket.gethostname() or not number.isdigit() or sys.platform == "win32":
        return True
    try:
        os.kill(int(number), 0)  # signal 0 only asks whether the process exists
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return True


def _watch(server: Server, process: subprocess.Popen[bytes] | None, reservation: _Reservation | None) -> None:
    """Stop the view once every viewer page has closed, or when a window's browser ended without showing one."""
    started = time.monotonic()
    try:
        while not server.closed:
            if server.ever_viewed:
                if server.unviewed_for() >= CLOSED_AFTER:
                    break  # every page closed (and none came back): the window or tab was closed
            elif process is not None and process.poll() is not None and time.monotonic() - started >= START_TIMEOUT:
                LOG.warning("the app window's browser ended without showing the viewer; the server is stopped")
                break
            time.sleep(WAIT_STEP)
    finally:
        _end(server, process, reservation)


def _end(server: Server, process: subprocess.Popen[bytes] | None, reservation: _Reservation | None) -> None:
    """End a view: the window's browser (its own profile, so nothing else), the server, and the profile hold."""
    if process is not None and process.poll() is None:
        with contextlib.suppress(OSError):
            process.terminate()
    server.close()
    if reservation is not None:
        reservation.release()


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
