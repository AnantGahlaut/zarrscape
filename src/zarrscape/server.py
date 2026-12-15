"""A small web server on this computer: a store and the viewer, answered as cloud storage answers (PLAN D9).

It sends byte ranges (``206`` with ``Content-Range``), allows pages from other addresses (CORS) and stays quiet, so
the viewer reads a local store exactly as it reads one on S3 or GitHub Pages. It listens only on 127.0.0.1, and only
the store's and the viewer's own files can be fetched (``../`` and the like are refused).

- :func:`serve` serves a store (a folder, a :class:`~zarrscape.Store`, or a store's URL) with the packaged viewer.
- :class:`Server` is the running server: ``.url``, ``.view_url``, ``.close()``, or a ``with`` block.
- The same request handling serves the giant test scene (:func:`zarrscape.examples.giant_scene_server`), whose
  files are made on request.
"""

import mimetypes
import re
import threading
import urllib.parse
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from zarrscape.store import DESCRIPTION_FILE, Store

VIEWER_FOLDER = Path(__file__).parent / "viewer"  # the viewer's files, shipped inside the package
STORE_PATH = "store"  # where a local store is served: http://127.0.0.1:<port>/store/...
READ_SIZE = 1 << 20  # files are sent in parts of 1 MB, so a big shard never sits in memory whole
CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json",
    ".md": "text/markdown; charset=utf-8",
}


@dataclass
class Document:
    """Something the server can send: its length in bytes, its content type, and its bytes as parts.

    ``parts(start, stop)`` gives bytes ``start`` to ``stop`` (one or more pieces), so a range of a big file or of a
    shard made on request is sent without making the whole thing.
    """

    length: int
    content_type: str
    parts: Callable[[int, int], Iterator[bytes]]


Finder = Callable[[str], Document | None]  # a URL path (without the leading "/" or the query) -> what it holds


class Server:
    """A running local server (see :func:`serve`): stop it with :meth:`close` or a ``with`` block.

    Attributes
    ----------
    url : str
        The server's address, e.g. ``http://127.0.0.1:53211``.
    store_url : str or None
        The store's address as the viewer reads it: on this server, or a remote store's own URL.
    """

    def __init__(self, find: Finder, port: int | None = None, store_url: str | None = None) -> None:
        """Start serving what ``find`` gives on 127.0.0.1 (``port`` None or 0 = any free port), in the background.

        ``store_url`` is the store's address; a relative one (e.g. "store/") is taken from the server's own address.
        """
        self._http = _HTTPServer(("127.0.0.1", port or 0), _Requests)
        self._http.find = find
        self.url = f"http://127.0.0.1:{self._http.server_address[1]}"
        self.store_url = None if store_url is None else urllib.parse.urljoin(self.url + "/", store_url)
        self._thread = threading.Thread(target=self._http.serve_forever, name="zarrscape-server", daemon=True)
        self._thread.start()
        self._closed = False
        self._close_lock = threading.Lock()

    @property
    def view_url(self) -> str:
        """The viewer's address, showing the store: ``<url>/?store=<store_url>``."""
        if self.store_url is None:
            return self.url + "/"
        return f"{self.url}/?store={urllib.parse.quote(self.store_url, safe=':/')}"

    @property
    def closed(self) -> bool:
        """Whether the server has been stopped."""
        return self._closed

    def close(self) -> None:
        """Stop the server (calling it again does nothing)."""
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
            self._http.shutdown()
            self._http.server_close()
            self._thread.join()

    def __enter__(self) -> "Server":
        """Use the server in a ``with`` block."""
        return self

    def __exit__(self, *details: object) -> None:
        """Stop the server at the end of a ``with`` block."""
        self.close()

    def __repr__(self) -> str:
        """Show the address and whether it is running."""
        return f"<zarrscape Server {self.url} ({'stopped' if self._closed else 'running'})>"


def serve(store: Any, *, port: int | None = None) -> Server:
    """Serve a store and the viewer on this computer, in the background.

    Parameters
    ----------
    store : str, Path, Store
        A store's folder (or :class:`~zarrscape.Store`), served at ``/store/``; or a store's URL (``http://`` or
        ``https://``), which the viewer reads directly, so only the viewer is served.
    port : int, optional
        The port on 127.0.0.1; default: any free one.

    Returns
    -------
    Server
        The running server: open ``.view_url`` in a browser; ``.close()`` stops it.

    Raises
    ------
    ValueError
        If a folder isn't a zarrscape store (it has no ``zarrscape.json``).

    Examples
    --------
    >>> with serve("site.zarr") as server:  # doctest: +SKIP
    ...     print(server.view_url)
    http://127.0.0.1:53211/?store=http://127.0.0.1:53211/store/
    """
    if isinstance(store, str) and re.match(r"https?://", store):
        return Server(_files_finder(None), port, store_url=store.rstrip("/") + "/")
    folder = Path(store.path if isinstance(store, Store) else store).resolve()
    if not (folder / DESCRIPTION_FILE).is_file():
        raise ValueError(
            f"{folder} isn't a zarrscape store (it has no {DESCRIPTION_FILE}); build one with Store.create"
        )
    return Server(_files_finder(folder), port, store_url=f"{STORE_PATH}/")


def file_document(path: Path) -> Document:
    """Make a :class:`Document` of a file, read part by part when it is sent."""
    length = path.stat().st_size

    def parts(start: int, stop: int) -> Iterator[bytes]:
        with path.open("rb") as handle:
            handle.seek(start)
            left = stop - start
            while left > 0:
                part = handle.read(min(READ_SIZE, left))
                if not part:
                    return
                left -= len(part)
                yield part

    return Document(length, content_type(path.name), parts)


def bytes_document(data: bytes, kind: str) -> Document:
    """Make a :class:`Document` of bytes already in memory."""

    def parts(start: int, stop: int) -> Iterator[bytes]:
        yield data[start:stop]

    return Document(len(data), kind, parts)


def content_type(name: str) -> str:
    """Choose a file's content type from its name; files without a known suffix (shards, chunks) are binary.

    Examples
    --------
    >>> content_type("index.html"), content_type("zarr.json"), content_type("0")
    ('text/html; charset=utf-8', 'application/json', 'application/octet-stream')
    """
    suffix = Path(name).suffix.lower()
    if suffix in CONTENT_TYPES:
        return CONTENT_TYPES[suffix]
    guessed, _ = mimetypes.guess_type(name)
    return guessed or "application/octet-stream"


def parse_range(header: str | None, length: int) -> tuple[int, int, bool] | None:
    """Read an HTTP Range header as (start, stop, is it a range), or None when the range can't be met (416).

    One byte range (``bytes=a-b``, ``bytes=a-`` or ``bytes=-n``) is served; any other header (several ranges, or
    one that doesn't parse) is ignored and the whole file is sent, as HTTP allows and S3 does.

    Examples
    --------
    >>> parse_range("bytes=-10", 100), parse_range("bytes=5-", 100), parse_range("pages=1", 100)
    ((90, 100, True), (5, 100, True), (0, 100, False))
    """
    if header is None:
        return 0, length, False
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", header.strip())
    if match is None or not (match.group(1) or match.group(2)):
        return 0, length, False
    if not match.group(1):
        suffix = int(match.group(2))
        return None if suffix == 0 or length == 0 else (max(0, length - suffix), length, True)
    start = int(match.group(1))
    if match.group(2) and int(match.group(2)) < start:
        return 0, length, False
    if start >= length:
        return None
    stop = min(int(match.group(2)) + 1, length) if match.group(2) else length
    return start, stop, True


def _files_finder(store_folder: Path | None) -> Finder:
    """Find files: the store's under ``store/`` (if there is a local store), the viewer's everywhere else.

    A path that would leave its folder (``..``, an absolute path, a drive) finds nothing.
    """

    def find(path: str) -> Document | None:
        if path == STORE_PATH or path.startswith(STORE_PATH + "/"):
            if store_folder is None:
                return None
            return _file_inside(store_folder, path[len(STORE_PATH) :].strip("/"))
        return _file_inside(VIEWER_FOLDER, path or "index.html")

    return find


def _file_inside(folder: Path, relative: str) -> Document | None:
    """Give the file at ``relative`` inside ``folder``, or None if it isn't a file there (or would leave it)."""
    parts = relative.split("/")
    if any(part in ("", ".", "..") or ":" in part or "\\" in part for part in parts):
        return None
    path = folder.joinpath(*parts)
    try:
        inside = path.resolve().is_relative_to(folder.resolve())
    except OSError:
        return None
    if not inside or not path.is_file():
        return None
    return file_document(path)


class _HTTPServer(ThreadingHTTPServer):
    """The HTTP server, holding the function that says what each path holds."""

    daemon_threads = True  # a request still open never keeps Python from exiting
    find: Finder


class _Requests(BaseHTTPRequestHandler):
    """Answers GET, HEAD and OPTIONS with byte ranges and CORS, as cloud storage does."""

    server: _HTTPServer
    protocol_version = "HTTP/1.1"  # keeps connections open between requests, as a viewer wants

    def do_GET(self) -> None:  # noqa: N802 (the name http.server calls)
        """Send a file, or the requested range of it."""
        self._answer(send_body=True)

    def do_HEAD(self) -> None:  # noqa: N802 (the name http.server calls)
        """Send a file's headers only."""
        self._answer(send_body=False)

    def do_OPTIONS(self) -> None:  # noqa: N802 (the name http.server calls)
        """Allow a page on another address to ask for ranges."""
        self.send_response(204)
        self._shared_headers()
        self.send_header("Access-Control-Allow-Methods", "GET, HEAD, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Range")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, format: str, *arguments: object) -> None:  # noqa: A002 (http.server's name)
        """Stay quiet (no line per request)."""

    def _answer(self, send_body: bool) -> None:
        """Find what the path holds, apply any range, and send it."""
        path = urllib.parse.unquote(urllib.parse.urlsplit(self.path).path).lstrip("/")
        document = self.server.find(path)
        if document is None:
            self.send_response(404)
            self._shared_headers()
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        wanted = parse_range(self.headers.get("Range"), document.length)
        if wanted is None:
            self.send_response(416)
            self._shared_headers()
            self.send_header("Content-Range", f"bytes */{document.length}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        start, stop, partial = wanted
        self.send_response(206 if partial else 200)
        self._shared_headers()
        self.send_header("Content-Type", document.content_type)
        self.send_header("Content-Length", str(stop - start))
        if partial:
            self.send_header("Content-Range", f"bytes {start}-{stop - 1}/{document.length}")
        self.end_headers()
        if send_body:
            for part in document.parts(start, stop):
                self.wfile.write(part)

    def _shared_headers(self) -> None:
        """Headers every answer has: byte ranges, no caching (a rebuilt store is seen at once), CORS."""
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Expose-Headers", "Content-Range, Content-Length, Accept-Ranges")
