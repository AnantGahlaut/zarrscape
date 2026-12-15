"""The local server (WP6): a store and the viewer, answered as cloud storage answers."""

import http.client
import socket
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

import zarrscape
from zarrscape import server as server_module
from zarrscape.grid import Grid
from zarrscape.server import Server, parse_range, serve
from zarrscape.store import Store


@pytest.fixture
def store(tmp_path):
    rows, cols = np.mgrid[0:300, 0:260]
    grid = Grid(32611, (10.0, 0.0, 600000.0, 0.0, -10.0, 5000000.0), (300, 260))
    return Store.create(tmp_path / "site.zarr", base=(2000.0 + np.sin(rows / 9.0) * cols, grid), title="Test site")


def fetch(url, path, headers=None, method="GET"):
    """Send one request with the path exactly as given (no clean-up), and return (status, headers, body)."""
    address = urllib.parse.urlsplit(url)
    connection = http.client.HTTPConnection(address.hostname, address.port, timeout=10)
    try:
        connection.request(method, path, headers=headers or {})
        response = connection.getresponse()
        return response.status, dict(response.getheaders()), response.read()
    finally:
        connection.close()


def biggest_file(folder):
    return max((path for path in folder.rglob("*") if path.is_file()), key=lambda path: path.stat().st_size)


def test_a_store_and_the_viewer_are_served_together(store):
    with serve(store.path) as server:
        assert server.url.startswith("http://127.0.0.1:")
        assert server.store_url == f"{server.url}/store/"
        assert server.view_url == f"{server.url}/?store={server.store_url}"
        status, headers, body = fetch(server.url, "/")
        assert status == 200 and headers["Content-Type"] == "text/html; charset=utf-8"
        assert body == (server_module.VIEWER_FOLDER / "index.html").read_bytes()
        status, headers, body = fetch(server.url, "/store/zarrscape.json?v=12345")
        assert status == 200 and headers["Content-Type"] == "application/json"
        assert body == (store.path / "zarrscape.json").read_bytes()
        assert headers["Access-Control-Allow-Origin"] == "*" and headers["Cache-Control"] == "no-cache"


def test_byte_ranges_are_answered_like_cloud_storage(store):
    shard = biggest_file(store.path)
    data = shard.read_bytes()
    length = len(data)
    path = "/store/" + shard.relative_to(store.path).as_posix()
    with serve(store.path) as server:
        status, headers, body = fetch(server.url, path, {"Range": "bytes=0-99"})
        assert status == 206 and body == data[:100] and headers["Content-Range"] == f"bytes 0-99/{length}"
        status, headers, body = fetch(server.url, path, {"Range": "bytes=100-199"})
        assert status == 206 and body == data[100:200]
        # the last N bytes: how the viewer reads a shard's index
        status, headers, body = fetch(server.url, path, {"Range": "bytes=-20"})
        assert (
            status == 206
            and body == data[-20:]
            and headers["Content-Range"] == f"bytes {length - 20}-{length - 1}/{length}"
        )
        status, headers, body = fetch(server.url, path, {"Range": f"bytes={length}-"})
        assert status == 416 and headers["Content-Range"] == f"bytes */{length}" and body == b""
        for whole in (None, "bytes=0-1,5-9", "pages=1"):  # no range, several ranges, nonsense: the whole file
            status, headers, body = fetch(server.url, path, {"Range": whole} if whole else None)
            assert status == 200 and body == data and headers["Accept-Ranges"] == "bytes"
        status, headers, body = fetch(server.url, path, method="HEAD")
        assert status == 200 and headers["Content-Length"] == str(length) and body == b""
        status, headers, _ = fetch(server.url, path, method="OPTIONS")
        assert status == 204 and "Range" in headers["Access-Control-Allow-Headers"]


def test_only_the_stores_and_the_viewers_own_files_are_served(store, tmp_path):
    (tmp_path / "secret.txt").write_text("not for the web")
    with serve(store.path) as server:
        for sneaky in (
            "/store/../secret.txt",
            "/store/%2e%2e/secret.txt",
            "/store/..%2fsecret.txt",
            "/store/..%5csecret.txt",
            "/..%2f..%2fsecret.txt",
            "/store/" + str(tmp_path / "secret.txt"),
            "/C:%5cWindows%5cwin.ini",
            "/store/base",  # a folder, not a file
            "/store/no-such-file",
            "/no-such-file.js",
        ):
            status, _, body = fetch(server.url, sneaky)
            assert status == 404 and b"not for the web" not in body, sneaky


def test_a_remote_store_is_read_from_its_own_address(store):
    with serve("https://example.org/data/site.zarr") as server:
        assert server.store_url == "https://example.org/data/site.zarr/"
        assert server.view_url == f"{server.url}/?store=https://example.org/data/site.zarr/"
        assert fetch(server.url, "/")[0] == 200  # the viewer
        assert fetch(server.url, "/store/zarrscape.json")[0] == 404  # nothing local


def test_a_store_object_on_a_chosen_port(store):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    with serve(store, port=port) as server:
        assert server.url == f"http://127.0.0.1:{port}"
        assert fetch(server.url, "/store/zarrscape.json")[0] == 200


def test_a_folder_that_isnt_a_store_is_refused(tmp_path):
    with pytest.raises(ValueError, match="isn't a zarrscape store"):
        serve(tmp_path)


def test_closing_stops_the_server(store):
    server = serve(store.path)
    assert "running" in repr(server)
    server.close()
    server.close()  # a second time does nothing
    assert server.closed and "stopped" in repr(server)
    with pytest.raises(OSError):
        fetch(server.url, "/")


def test_big_files_are_sent_in_parts_and_many_requests_at_once_are_answered(store, monkeypatch):
    monkeypatch.setattr(server_module, "READ_SIZE", 1000)  # every shard now goes out in many parts
    shard = biggest_file(store.path)
    data = shard.read_bytes()
    path = "/store/" + shard.relative_to(store.path).as_posix()
    with serve(store.path) as server:

        def one(start):
            return fetch(server.url, path, {"Range": f"bytes={start}-{start + 4999}"})[2] == data[start : start + 5000]

        with ThreadPoolExecutor(max_workers=16) as pool:
            assert all(pool.map(one, range(0, len(data) - 5000, 997)))


def test_the_viewer_is_served_from_the_installed_package():
    assert Path(zarrscape.__file__).parent / "viewer" == server_module.VIEWER_FOLDER
    assert (server_module.VIEWER_FOLDER / "index.html").is_file()


def test_ranges_of_an_empty_file_cant_be_met():
    assert parse_range("bytes=-10", 0) is None and parse_range("bytes=0-", 0) is None
    assert parse_range(None, 0) == (0, 0, False)


def test_any_finder_can_be_served():
    documents = {"hello.txt": server_module.bytes_document(b"hello world", "text/plain")}
    with Server(documents.get) as server:
        assert server.store_url is None and server.view_url == server.url + "/"
        status, headers, body = fetch(server.url, "/hello.txt", {"Range": "bytes=6-"})
        assert status == 206 and body == b"world" and headers["Content-Type"] == "text/plain"
