"""zs.view (WP6): an app window with its own profile, a tab, or a notebook frame."""

import subprocess
import sys
import threading
import time
import types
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


@pytest.fixture
def cache(tmp_path, monkeypatch):
    folder = tmp_path / "cache"
    monkeypatch.setenv("ZARRSCAPE_CACHE", str(folder))
    return folder


class FakeWindow:
    """Stands in for the browser process: it 'closes' when the test says so."""

    def __init__(self, command, **options):
        self.command = command
        self.closed = threading.Event()
        self.terminated = False

    def wait(self):
        self.closed.wait()
        return 0

    def poll(self):
        return 0 if self.closed.is_set() else None

    def terminate(self):
        self.terminated = True
        self.closed.set()


@pytest.fixture
def windows(monkeypatch):
    """Record every app window opened, and pretend Chrome is installed."""
    opened = []

    def popen(command, **options):
        opened.append(FakeWindow(command, **options))
        return opened[-1]

    monkeypatch.setattr(view_module.subprocess, "Popen", popen)
    monkeypatch.setattr(view_module, "find_app_browser", lambda: Path("chrome"))
    return opened


@pytest.fixture
def tabs(monkeypatch):
    opened = []
    monkeypatch.setattr(view_module.webbrowser, "open", opened.append)
    return opened


def wait_until(condition, seconds=5.0):
    end = time.perf_counter() + seconds
    while not condition() and time.perf_counter() < end:
        time.sleep(0.02)
    return condition()


def test_an_app_window_has_its_own_profile_and_closing_it_stops_the_server(store, cache, windows, tabs):
    server = view(store.path, block=False)
    assert not server.closed and not tabs
    command = windows[0].command
    assert command[0] == "chrome" and f"--app={server.view_url}" in command
    assert f"--user-data-dir={cache / 'app-window'}" in command
    windows[0].closed.set()  # the user closes the window
    assert wait_until(lambda: server.closed)


def test_a_script_waits_for_the_window_to_close(store, cache, windows):
    threading.Timer(0.3, lambda: windows[0].closed.set()).start()
    server = view(store.path, block=True)
    assert server.closed and not windows[0].terminated


def test_ctrl_c_stops_a_tab_and_closes_an_app_window(store, cache, windows, tabs, monkeypatch):
    def ctrl_c():
        raise KeyboardInterrupt

    monkeypatch.setattr(view_module, "_pause", ctrl_c)
    server = view(store.path, window="tab", block=True)
    assert server.closed and tabs == [server.view_url]
    server = view(store.path, block=True)
    assert server.closed and windows[0].terminated


def test_a_tab_opens_when_asked_or_when_no_app_browser_is_installed(store, cache, tabs, monkeypatch):
    server = view(store.path, window="tab", block=False)
    assert tabs == [server.view_url]
    server.close()
    monkeypatch.setattr(view_module, "find_app_browser", lambda: None)
    server = view(store.path, block=False)
    assert tabs[-1] == server.view_url
    server.close()
    with pytest.raises(ValueError, match="window must be 'app' or 'tab'"):
        view(store.path, window="fullscreen")


def test_a_remote_store_is_shown_from_its_own_address(cache, tabs):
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
        for name, folder in (
            ("PROGRAMFILES", program_files),
            ("PROGRAMFILES(X86)", tmp_path / "x86"),
            ("LOCALAPPDATA", local),
        ):
            monkeypatch.setenv(name, str(folder))
        edge = program_files / "Microsoft/Edge/Application/msedge.exe"
        chrome = local / "Google/Chrome/Application/chrome.exe"
    elif system == "darwin":
        monkeypatch.setattr(view_module, "MAC_APPLICATION_FOLDERS", (tmp_path / "Applications",))
        edge = tmp_path / "Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"
        chrome = tmp_path / "Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    else:
        installed = {}
        monkeypatch.setattr(view_module.shutil, "which", installed.get)
        edge, chrome = tmp_path / "bin/microsoft-edge", tmp_path / "bin/google-chrome"
    assert find_app_browser() is None
    for browser in (edge, chrome):
        browser.parent.mkdir(parents=True, exist_ok=True)
        browser.write_text("")
        if system == "linux":
            installed[browser.name] = str(browser)
        assert find_app_browser() == browser  # Edge alone, then Chrome first once both are there


def test_a_second_window_gets_a_second_profile_while_the_first_is_open(cache, monkeypatch):
    first = cache / "app-window"
    first.mkdir(parents=True)
    lock = first / "lockfile"
    lock.write_text("")
    if sys.platform == "win32":
        # a running browser holds its lockfile open, so it can't be removed; a stale one can
        assert view_module._free_profile() == first and not lock.exists()
        lock.write_text("")
        with lock.open("rb"):
            assert view_module._free_profile() == cache / "app-window-2"
    else:
        assert view_module._free_profile() == cache / "app-window-2"
        lock.unlink()
        (first / "SingletonLock").symlink_to("somewhere-1234")  # a dangling link, as Chrome makes
        assert view_module._free_profile() == cache / "app-window-2"
        (first / "SingletonLock").unlink()
        assert view_module._free_profile() == first


def test_the_viewer_page_reads_the_store_in_a_real_browser(store, tmp_path):
    browser = find_app_browser()
    if browser is None:
        pytest.skip("no Chrome, Edge, Chromium or Brave on this machine")
    store.add_layer("snow", np.full((100, 90), 1.5), date="2021-03-15")
    with serve(store) as server:
        finished = subprocess.run(
            [
                str(browser),
                "--headless=new",
                "--disable-gpu",
                f"--user-data-dir={tmp_path / 'profile'}",
                "--virtual-time-budget=10000",  # let the page's fetches finish before the page is read
                "--dump-dom",
                server.view_url,
            ],
            capture_output=True,
            text=True,
            timeout=120,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),  # no console window on Windows
        )
    page = finished.stdout
    assert 'data-ready="true"' in page, page[-2000:]
    assert ">snow@2021-03-15<" in page and ">base<" in page
