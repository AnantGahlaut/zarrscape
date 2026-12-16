"""The local server: a store and the viewer, answered as cloud storage answers."""

import http.client
import socket
import struct
import sys
import time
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
        assert headers["Cache-Control"] == "no-cache"
        assert "Access-Control-Allow-Origin" not in headers  # the viewer and the store share one address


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
        assert "Content-Length" not in headers  # a 204 has no body and says nothing of its length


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


def test_closing_stops_the_server_and_every_open_connection(store):
    server = serve(store.path)
    assert "running" in repr(server)
    kept_alive = http.client.HTTPConnection("127.0.0.1", int(server.url.rsplit(":", 1)[1]), timeout=5)
    kept_alive.request("GET", "/store/zarrscape.json")
    assert kept_alive.getresponse().read()
    server.close()
    server.close()  # a second time does nothing
    assert server.closed and "stopped" in repr(server)
    with pytest.raises(OSError):
        fetch(server.url, "/")
    # a connection kept open from before gets no more answers
    with pytest.raises((OSError, http.client.HTTPException)):
        kept_alive.request("GET", "/store/zarrscape.json")
        kept_alive.getresponse().read()
    kept_alive.close()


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


def test_viewer_pages_are_counted_while_they_are_open(store):
    with serve(store.path) as server:
        assert server.viewers == 0 and not server.ever_viewed and server.unviewed_for() == 0
        address = urllib.parse.urlsplit(server.url)
        page = http.client.HTTPConnection(address.hostname, address.port, timeout=5)
        page.request("GET", "/_zarrscape/presence")
        response = page.getresponse()
        assert response.status == 200 and response.getheader("Content-Type") == "text/event-stream"
        assert response.fp.readline() == b": here\n"
        assert server.viewers == 1 and server.ever_viewed
        response.close()  # the page is closed (the response holds the connection too)
        page.close()
        deadline = time.monotonic() + 10
        while (server.viewers or server.unviewed_for() == 0) and time.monotonic() < deadline:
            time.sleep(0.05)  # the clock may not have ticked yet (it moves in ~15 ms steps on Windows)
        assert server.viewers == 0 and server.unviewed_for() > 0


def test_a_busy_port_is_refused_with_advice(store):
    with serve(store.path) as first:
        port = int(first.url.rsplit(":", 1)[1])
        with pytest.raises(ValueError, match=f"port {port} can't be used"):
            serve(store.path, port=port)
        assert fetch(first.url, "/store/zarrscape.json")[0] == 200


def test_only_requests_addressed_to_this_computer_are_answered(store):
    with serve(store.path) as server:
        port = server.url.rsplit(":", 1)[1]
        assert fetch(server.url, "/", {"Host": f"localhost:{port}"})[0] == 200
        assert fetch(server.url, "/", {"Host": f"evil.example:{port}"})[0] == 403  # e.g. DNS rebinding


def test_odd_requests_get_answers_and_nothing_is_printed(store, capfd):
    with serve(store.path) as server:
        assert fetch(server.url, "/store/a%00b")[0] == 404
        digits = "9" * 5000
        status, _, body = fetch(server.url, "/store/zarrscape.json", {"Range": f"bytes={digits}-"})
        assert status == 200 and body == (store.path / "zarrscape.json").read_bytes()  # ignored, as HTTP allows
        # a page that leaves in the middle of a download
        shard = biggest_file(store.path)
        address = urllib.parse.urlsplit(server.url)
        for _ in range(3):
            with socket.create_connection((address.hostname, address.port)) as leaving:
                leaving.sendall(
                    f"GET /store/{shard.relative_to(store.path).as_posix()} HTTP/1.1\r\nHost: 127.0.0.1:{address.port}"
                    "\r\n\r\n".encode()
                )
                leaving.recv(10)
                leaving.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))  # reset
        assert fetch(server.url, "/store/zarrscape.json")[0] == 200
    captured = capfd.readouterr()
    assert captured.out == "" and captured.err == ""


def test_a_file_that_shrinks_while_it_is_sent_ends_the_connection_at_once():
    def shrinking(path):
        if path != "shard":
            return None
        return server_module.Document(1000, "application/octet-stream", lambda start, stop: iter([b"x" * 400]))

    with Server(shrinking) as server:
        address = urllib.parse.urlsplit(server.url)
        connection = http.client.HTTPConnection(address.hostname, address.port, timeout=30)
        connection.request("GET", "/shard")
        started = time.monotonic()
        with pytest.raises(http.client.IncompleteRead):
            connection.getresponse().read()
        assert time.monotonic() - started < 5  # not left waiting for bytes that never come
        connection.close()


def test_a_link_inside_the_store_that_points_out_of_it_is_refused(store, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("SECRET-OUTSIDE")
    link = store.path / "link"
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(outside), str(link))  # a junction needs no special rights
    else:
        link.symlink_to(outside, target_is_directory=True)
    with serve(store.path) as server:
        status, _, body = fetch(server.url, "/store/link/secret.txt")
        assert status == 404 and b"SECRET" not in body


def test_only_http_store_addresses_are_read(store):
    with serve("HTTPS://example.org/site.zarr") as server:
        assert server.store_url == "HTTPS://example.org/site.zarr/"
    with pytest.raises(ValueError, match="over http"):
        serve("s3://bucket/site.zarr")
