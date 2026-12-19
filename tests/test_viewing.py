"""zs.view: an app window with its own profile, a tab, or a notebook frame; it ends when its pages close."""

import http.client
import os
import socket
import subprocess
import sys
import threading
import time
import types
import urllib.parse
import warnings
from pathlib import Path

import numpy as np
import pytest

from zarrscape import viewing as view_module
from zarrscape.grid import Grid
from zarrscape.server import serve
from zarrscape.store import Store
from zarrscape.viewing import find_app_browser, view


@pytest.fixture
def store(tmp_path):
    grid = Grid(32611, (10.0, 0.0, 600000.0, 0.0, -10.0, 5000000.0), (100, 90))
    return Store.create(tmp_path / "site.zarr", base=(np.full((100, 90), 2000.0), grid))


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    """Profiles go to a test folder; a closed view is noticed quickly."""
    folder = tmp_path / "cache"
    monkeypatch.setenv("ZARRSCAPE_CACHE", str(folder))
    monkeypatch.setattr(view_module, "CLOSED_AFTER", 0.3)
    monkeypatch.setattr(view_module, "START_TIMEOUT", 0.3)
    monkeypatch.setattr(view_module, "WAIT_STEP", 0.02)
    return folder


class FakeBrowser:
    """Stands in for the app window's browser process: running until terminated (or ended from the start)."""

    def __init__(self, command, ended=False):
        self.command = command
        self.ended = ended
        self.terminated = False

    def poll(self):
        return 0 if self.ended else None

    def terminate(self):
        self.terminated = True
        self.ended = True

    @property
    def url(self):
        return next(part for part in self.command if part.startswith("--app=")).removeprefix("--app=")


@pytest.fixture
def windows(monkeypatch):
    """Record every app window opened, and pretend Chrome is installed."""
    opened = []
    ends_at_once = []

    def popen(command, **options):
        opened.append(FakeBrowser(command, ended=bool(ends_at_once)))
        return opened[-1]

    monkeypatch.setattr(view_module.subprocess, "Popen", popen)
    monkeypatch.setattr(view_module, "find_app_browser", lambda: Path("chrome"))
    return opened, ends_at_once


@pytest.fixture
def tabs(monkeypatch):
    opened = []

    def open_tab(url):
        opened.append(url)
        return True

    monkeypatch.setattr(view_module.webbrowser, "open", open_tab)
    return opened


class Page:
    """A viewer page: it keeps the presence connection open until it is closed, as the real page does."""

    def __init__(self, url):
        address = urllib.parse.urlsplit(url)
        self.connection = http.client.HTTPConnection(address.hostname, address.port, timeout=5)
        self.connection.request("GET", "/_zarrscape/presence")
        self.response = self.connection.getresponse()
        self.response.fp.readline()

    def close(self):
        self.response.close()
        self.connection.close()


def wait_until(condition, seconds=5.0):
    end = time.monotonic() + seconds
    while not condition() and time.monotonic() < end:
        time.sleep(0.02)
    return condition()


def test_an_app_window_has_its_own_profile_and_closing_it_ends_the_view(store, cache, windows, tabs):
    opened, _ = windows
    server = view(store.path, block=False)
    assert not server.closed and not tabs
    command = opened[0].command
    assert command[0] == "chrome" and f"--app={server.view_url}" in command
    assert f"--user-data-dir={cache / 'app-window'}" in command
    page = Page(server.view_url)
    assert wait_until(lambda: server.viewers == 1)
    page.close()  # the user closes the window
    assert wait_until(lambda: server.closed)
    # its browser is ended too (on macOS it would keep running without windows), and the profile is free again
    assert opened[0].terminated
    assert view_module._reserve_profile().folder == cache / "app-window"


def test_a_reload_doesnt_end_the_view(store, windows, monkeypatch):
    monkeypatch.setattr(view_module, "CLOSED_AFTER", 1.0)
    server = view(store.path, block=False)
    first = Page(server.view_url)
    first.close()
    second = Page(server.view_url)  # the page reloads at once
    time.sleep(1.5)
    assert not server.closed
    second.close()
    assert wait_until(lambda: server.closed)


def test_a_script_waits_until_the_window_is_closed(store, windows):
    opened, _ = windows
    shown = []
    script = threading.Thread(target=lambda: shown.append(view(store.path, block=True)))
    script.start()
    assert wait_until(lambda: bool(opened))
    page = Page(opened[0].url)
    time.sleep(0.5)
    assert script.is_alive()  # still waiting while the window is open
    page.close()
    script.join(timeout=5)
    assert not script.is_alive() and shown[0].closed


def test_a_browser_that_hands_its_window_on_or_never_shows_it(store, windows, caplog):
    _, ends_at_once = windows
    ends_at_once.append(True)  # the process ends at once, as when another browser takes the window
    server = view(store.path, block=False)
    page = Page(server.view_url)  # but the page appears
    time.sleep(0.6)
    assert not server.closed
    page.close()
    assert wait_until(lambda: server.closed)
    server = view(store.path, block=False)  # ends at once and no page ever appears
    assert wait_until(lambda: server.closed)
    assert "ended without showing the viewer" in caplog.text


def test_ctrl_c_ends_the_view_and_the_script(store, windows, tabs, monkeypatch):
    opened, _ = windows

    def ctrl_c():
        raise KeyboardInterrupt

    monkeypatch.setattr(view_module, "_pause", ctrl_c)
    with pytest.raises(KeyboardInterrupt):
        view(store.path, window="tab", block=True)
    with pytest.raises(OSError):
        Page(tabs[0])  # the server is gone
    with pytest.raises(KeyboardInterrupt):
        view(store.path, block=True)
    assert opened[0].terminated


def test_a_tab_opens_when_asked_when_no_app_browser_is_installed_or_when_it_cant_start(store, cache, tabs, monkeypatch):
    server = view(store.path, window="tab", block=False)
    assert tabs == [server.view_url]
    server.close()
    monkeypatch.setattr(view_module, "find_app_browser", lambda: None)
    server = view(store.path, block=False)
    assert tabs[-1] == server.view_url
    server.close()

    def broken(command, **options):
        raise OSError("not a program")

    monkeypatch.setattr(view_module, "find_app_browser", lambda: Path("broken.exe"))
    monkeypatch.setattr(view_module.subprocess, "Popen", broken)
    with pytest.warns(UserWarning, match="couldn't start broken.exe .* opening a browser tab instead"):
        server = view(store.path, block=False)
    assert tabs[-1] == server.view_url
    assert view_module._reserve_profile().folder == cache / "app-window"  # the profile was let go
    server.close()
    with pytest.raises(ValueError, match="window must be 'app' or 'tab'"):
        view(store.path, window="fullscreen")


def test_without_any_browser_the_address_is_given(store, monkeypatch):
    monkeypatch.setattr(view_module.webbrowser, "open", lambda url: False)
    with pytest.warns(UserWarning, match="couldn't open a browser: open http://127.0.0.1:\\d+/\\?store=") as warned:
        server = view(store.path, window="tab", block=False)
    assert server.view_url in str(warned[0].message)
    server.close()


def test_a_remote_store_is_shown_from_its_own_address(tabs):
    server = view("https://example.org/site.zarr", window="tab", block=False)
    assert tabs == [server.view_url] and server.view_url.endswith("?store=https://example.org/site.zarr/")
    server.close()


def test_a_notebook_gets_a_frame_and_without_ipython_a_clear_error(store, monkeypatch):
    class IFrame:
        def __init__(self, src, width, height):
            self.src, self.width, self.height = src, width, height

    display = types.ModuleType("IPython.display")
    display.IFrame = IFrame
    monkeypatch.setitem(sys.modules, "IPython", types.ModuleType("IPython"))
    monkeypatch.setitem(sys.modules, "IPython.display", display)
    frame = view(store.path, inline=True)
    assert frame.src == frame.server.view_url and frame.width == "100%"
    assert not frame.server.closed
    frame.server.close()
    monkeypatch.setitem(sys.modules, "IPython.display", None)  # IPython isn't installed
    with pytest.raises(ValueError, match="needs IPython"):
        view(store.path, inline=True)


def test_python_knows_when_it_runs_interactively(monkeypatch):
    assert not view_module._interactive()  # pytest is not a prompt
    monkeypatch.setattr(sys, "ps1", ">>> ", raising=False)
    assert view_module._interactive()
    monkeypatch.delattr(sys, "ps1")
    ipython = types.ModuleType("IPython")
    ipython.get_ipython = lambda: object()  # a running IPython or Jupyter kernel
    monkeypatch.setitem(sys.modules, "IPython", ipython)
    assert view_module._interactive()


@pytest.mark.parametrize("system", ["win32", "darwin", "linux"])
def test_the_app_browser_is_found_in_the_usual_places_best_first(system, tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", system)
    if system == "win32":
        program_files, local = tmp_path / "Program Files", tmp_path / "Local"
        roots = {"PROGRAMW6432": program_files, "PROGRAMFILES": tmp_path / "x86", "LOCALAPPDATA": local}
        monkeypatch.delenv("PROGRAMFILES(X86)", raising=False)
        for name, folder in roots.items():
            monkeypatch.setenv(name, str(folder))
        edge = program_files / "Microsoft/Edge/Application/msedge.exe"  # found through ProgramW6432 (32-bit Python)
        chrome = local / "Google/Chrome/Application/chrome.exe"
    elif system == "darwin":
        monkeypatch.setattr(view_module, "MAC_APPLICATION_FOLDERS", (tmp_path / "Applications",))
        edge = tmp_path / "Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"
        chrome = tmp_path / "Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    else:
        installed = {"chromium": "/snap/bin/chromium"}  # a snap can't use the profile: never picked
        monkeypatch.setattr(view_module.shutil, "which", installed.get)
        edge, chrome = tmp_path / "bin/microsoft-edge", tmp_path / "bin/google-chrome"
    assert find_app_browser() is None
    for browser in (edge, chrome):
        browser.parent.mkdir(parents=True, exist_ok=True)
        browser.write_text("")
        if system == "linux":
            installed[browser.name] = str(browser)
        assert find_app_browser() == browser  # Edge alone, then Chrome first once both are there


def test_each_window_reserves_its_own_profile(cache):
    first = view_module._reserve_profile()
    second = view_module._reserve_profile()  # at once, before any browser has started
    assert (first.folder, second.folder) == (cache / "app-window", cache / "app-window-2")
    first.release()
    third = view_module._reserve_profile()
    assert third.folder == cache / "app-window"
    second.release()
    third.release()


def test_a_profile_a_browser_has_open_is_skipped_and_a_stale_lock_is_cleared(cache):
    first = cache / "app-window"
    first.mkdir(parents=True)
    if sys.platform == "win32":
        lock = first / "lockfile"
        lock.write_text("")
        with lock.open("rb"):  # a running browser holds its lockfile open
            assert view_module._browser_has_it(first)
            assert view_module._reserve_profile().folder == cache / "app-window-2"
        # a lockfile left by a browser that ended is cleared
        assert not view_module._browser_has_it(first) and not lock.exists()
    else:
        singleton = first / "SingletonLock"
        singleton.symlink_to(f"{socket.gethostname()}-{os.getpid()}")  # a browser that is running here
        assert view_module._browser_has_it(first)
        singleton.unlink()
        finished = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"], capture_output=True)
        singleton.symlink_to(f"{socket.gethostname()}-{int(finished.stdout)}")  # a browser that has ended
        assert not view_module._browser_has_it(first) and not os.path.lexists(singleton)


def test_a_real_browser_opens_the_served_viewer_and_reads_the_store(store, tmp_path):
    # drawing itself is checked in Chrome by tests/viewer/check_engine.js (CI's viewer job)
    browser = find_app_browser()
    if browser is None:
        pytest.skip("no Chrome, Edge, Chromium or Brave on this machine")
    server = serve(store)
    asked = []
    find = server._http.find
    server._http.find = lambda path: asked.append(path) or find(path)  # note what the page asks for
    chrome = subprocess.Popen(
        [
            str(browser),
            "--headless=new",
            "--enable-unsafe-swiftshader",  # software WebGL where there is no GPU
            f"--user-data-dir={tmp_path / 'profile'}",
            "--virtual-time-budget=10000",
            "--dump-dom",
            server.view_url,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),  # no console window on Windows
    )
    try:
        # the page and its code load, it opens its presence connection and reads the store's description
        assert wait_until(lambda: server.ever_viewed and "store/zarrscape.json" in asked, seconds=60)
    finally:
        server.close()
        chrome.kill()
        chrome.wait(timeout=30)
    assert "" in asked and "main.js" in asked and "engine.js" in asked  # the page, and its modules


def test_what_to_show_is_chosen_in_code_and_checked_against_the_store(store, tabs):
    grid = store.grid
    store.add_layer("snow", np.full((100, 90), 1.0), date="2021-01-01")
    store.add_layer("snow", np.full((100, 90), 2.0), date="2021-03-01")
    bands = [(np.full((100, 90), value), grid) for value in (10.0, 20.0, 30.0)]
    store.add_layer("image", bands, kind="bands", band_names=["red", "green", "blue"])

    def shown(**options):
        server = view(store.path, window="tab", block=False, **options)
        server.close()
        return urllib.parse.parse_qs(urllib.parse.urlsplit(tabs[-1]).query)

    assert shown(layer="snow")["layer"] == ["snow@2021-03-01"]  # a name alone: its latest date
    assert shown(layer="snow@2021-01-01")["layer"] == ["snow@2021-01-01"]
    assert shown(layer="image:true colour")["layer"] == ["image:true colour"]
    assert shown(layer="image:green")["layer"] == ["image:green"]  # a single band
    chosen = shown(shading="strong", exaggeration=2.5, detail=2)
    assert chosen["shading"] == ["strong"] and chosen["exaggeration"] == ["2.5"] and chosen["detail"] == ["2"]
    chosen = shown(sun=(225, 30), light=0.8)
    assert chosen["shading"] == ["sun"] and chosen["sun"] == ["225,30"] and chosen["light"] == ["0.8"]
    assert "layer" not in shown()  # nothing chosen: the viewer's defaults
    for options, message in (
        ({"layer": "nope"}, "no layer 'nope'; its layers are base, snow@2021-01-01, snow@2021-03-01, image"),
        ({"layer": "image:pink"}, "no view or band 'pink'; views: true colour; bands: red, green, blue"),
        ({"layer": "snow:anything"}, "has no views or bands to choose"),
        ({"shading": "dark"}, "shading must be one of soft, strong, flat, sun"),
        ({"light": 2}, "light is the sun's strength, 0 to 1"),
        ({"sun": (90, 120)}, "the sun's height is 0 to 90 degrees"),
        ({"exaggeration": 0}, "exaggeration must be a positive number"),
        ({"detail": -1}, "detail must be a positive number"),
        ({"resolution": float("inf")}, "resolution must be a positive number"),
        ({"exaggeration": float("nan")}, "exaggeration must be a positive number"),
        ({"sun": (float("nan"), 30)}, "the sun's direction must be a number of degrees"),
    ):
        with pytest.raises(ValueError, match=message):
            view(store.path, window="tab", block=False, **options)


def test_linked_maps_and_what_the_screen_shows_are_chosen_in_code(store, tabs):
    store.add_layer("snow", np.full((100, 90), 1.0), date="2021-01-01")

    def shown(**options):
        server = view(store.path, window="tab", block=False, **options)
        server.close()
        return urllib.parse.parse_qs(urllib.parse.urlsplit(tabs[-1]).query)

    assert shown(layers=["snow", "base"])["layer"] == ["snow@2021-01-01", "base"]  # one part per linked map
    chosen = shown(menu=False, legend=False, scale=False)
    assert chosen["menu"] == ["0"] and chosen["legend"] == ["0"] and chosen["scale"] == ["0"]
    assert "info" not in chosen and "north" not in chosen  # shown by default: nothing to say
    assert shown(menu=True)["menu"] == ["1"]
    with pytest.raises(ValueError, match="not both"):
        view(store.path, window="tab", block=False, layer="snow", layers=["base"])
    with pytest.raises(ValueError, match="1 to 4 layers"):
        view(store.path, window="tab", block=False, layers=["snow"] * 5)
    assert "lonlat" in store._description["base"]  # the readout's longitude and latitude table


def test_a_forced_resolution_warns_when_the_store_needs_more_tiles_than_the_viewer_holds(tmp_path, tabs):
    grid = Grid(32611, (1.0, 0.0, 600000.0, 0.0, -1.0, 5000000.0), (2000, 2000))
    store = Store.create(tmp_path / "big.zarr", base=(np.zeros((2000, 2000)), grid))
    bands = [(np.full((2000, 2000), value), grid) for value in (0.1, 0.2, 0.3)]
    store.add_layer("image", bands, kind="bands", band_names=["red", "green", "blue"])
    # 1 m: 8 x 8 tiles of the ground, and of each of the 3 bands of the true colours
    assert view_module.tiles_needed(store, "image:true colour", 1.0) == 4 * 64
    assert view_module.tiles_needed(store, "image:green", 1.0) == 2 * 64
    assert view_module.tiles_needed(store, None, 2.0) == 4 * 16  # the first layer after the ground, its first view
    assert view_module.tiles_needed(store, ["base", "image:red"], 0.5) == 2 * 64  # the finest there is
    with pytest.warns(UserWarning, match=r"needs about 256 tiles \(0.0 GB\) for the whole store; the viewer holds 128"):
        server = view(store.path, window="tab", block=False, layer="image:true colour", resolution=1.0, tiles=128)
        server.close()
    assert urllib.parse.parse_qs(urllib.parse.urlsplit(tabs[-1]).query)["tiles"] == ["128"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the default pool (2048 tiles) holds it: no warning
        view(store.path, window="tab", block=False, layer="image:true colour", resolution=1.0).close()
    for wrong in (10, 5000, 1.5, True):
        with pytest.raises(ValueError, match="tiles must be a whole number from 64 to 2048"):
            view(store.path, window="tab", block=False, tiles=wrong)
