"""A small web server on this computer: a store and the viewer, answered as cloud storage answers.

It sends byte ranges (``206`` with ``Content-Range``) and stays quiet, so the viewer reads a local store exactly as
it reads one on S3 or GitHub Pages. It listens only on 127.0.0.1, answers only requests addressed to 127.0.0.1 or
localhost, and serves only the store's and the viewer's own files (``../``, links out of the store and the like are
refused).

- :func:`serve` serves a store (a folder, a :class:`~zarrscape.Store`, or a store's URL) with the packaged viewer.
- :class:`Server` is the running server: ``.url``, ``.view_url``, ``.viewers``, ``.close()``, or a ``with`` block.
- Viewer pages keep one small connection open (``/_zarrscape/presence``), so the server knows when every page is
  closed (:func:`zarrscape.view` then stops it).
- The same request handling serves the giant test scene (:func:`zarrscape.examples.giant_scene_server`), whose
  files are made on request and which allows pages from other addresses (CORS).
"""

import contextlib
import logging
import mimetypes
import re
import select
import socket
import sys
import threading
import time
import urllib.parse
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from zarrscape.store import DESCRIPTION_FILE, Store

LOG = logging.getLogger("zarrscape")
VIEWER_FOLDER = Path(__file__).parent / "viewer"  # the viewer's files, shipped inside the package
STORE_PATH = "store"  # where a local store is served: http://127.0.0.1:<port>/store/...
PRESENCE_PATH = "_zarrscape/presence"  # the connection each open viewer page keeps (server-sent events)
PRESENCE_BEAT = 5.0  # seconds between the small messages that keep a presence connection open
READ_SIZE = 1 << 20  # files are sent in parts of 1 MB, so a big shard never sits in memory whole
IDLE_TIMEOUT = 60.0  # seconds a kept-alive connection may wait for its next request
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

    Examples
    --------
    >>> document = bytes_document(b"hello", "text/plain")
    >>> document.length, b"".join(document.parts(1, 3))
    (5, b'el')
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

    Examples
    --------
    >>> with Server({"hi.txt": bytes_document(b"hi", "text/plain")}.get) as server:
    ...     server.url.startswith("http://127.0.0.1:"), server.viewers
    (True, 0)
    """

    def __init__(
        self, find: Finder, port: int | None = None, store_url: str | None = None, *, cors: bool = False
    ) -> None:
        """Start serving what ``find`` gives on 127.0.0.1 (``port`` None or 0 = any free port), in the background.

        ``store_url`` is the store's address; a relative one (e.g. "store/") is taken from the server's own address.
        ``cors`` lets pages from other addresses read it (only the giant test scene needs that).

        Raises
        ------
        ValueError
            If the port is in use or not allowed.
        """
        try:
            self._http = _HTTPServer(("127.0.0.1", port or 0), _Requests)
        except OSError as error:
            raise ValueError(
                f"port {port} can't be used ({error}); choose another, or leave port out for a free one"
            ) from error
        self._http.find = find
        self._http.cors = cors
        self.url = f"http://127.0.0.1:{self._http.server_address[1]}"
        self._http.hosts = {f"127.0.0.1:{self._http.server_address[1]}", f"localhost:{self._http.server_address[1]}"}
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

    @property
    def viewers(self) -> int:
        """How many viewer pages are open on this server now."""
        return self._http.presence.count

    @property
    def ever_viewed(self) -> bool:
        """Whether a viewer page has opened since the server started."""
        return self._http.presence.ever

    def unviewed_for(self) -> float:
        """Seconds since the last viewer page closed (0 while one is open, or if none has opened yet).

        Examples
        --------
        >>> import tempfile
        >>> import numpy as np
        >>> from zarrscape import Grid, Store
        >>> grid = Grid(32611, (10.0, 0.0, 600000.0, 0.0, -10.0, 5000000.0), (100, 90))
        >>> store = Store.create(tempfile.mkdtemp() + "/site.zarr", (np.full((100, 90), 2000.0), grid))
        >>> server = serve(store)
        >>> server.unviewed_for()  # no viewer page has opened yet
        0.0
        >>> server.close()
        """
        presence = self._http.presence
        if presence.count or not presence.ever:
            return 0.0
        return time.monotonic() - presence.last_left

    def close(self) -> None:
        """Stop the server, ending every open connection (calling it again does nothing).

        Examples
        --------
        >>> import tempfile
        >>> import numpy as np
        >>> from zarrscape import Grid, Store
        >>> grid = Grid(32611, (10.0, 0.0, 600000.0, 0.0, -10.0, 5000000.0), (100, 90))
        >>> store = Store.create(tempfile.mkdtemp() + "/site.zarr", (np.full((100, 90), 2000.0), grid))
        >>> server = serve(store)
        >>> server.close()
        >>> server.closed
        True
        """
        with self._close_lock:
            if self._closed:
                return
            self._http.stopping.set()  # presence connections end their loops
            self._http.shutdown()  # no new connections
            self._http.end_connections()  # open ones (kept-alive, presence) end now
            self._http.server_close()
            self._thread.join()
            self._closed = True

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
        A store's folder (or :class:`~zarrscape.Store`), served at ``/store/``; or a store's ``http://`` or
        ``https://`` URL, which the viewer reads directly (the store's host must allow it, with CORS), so only the
        viewer is served.
    port : int, optional
        The port on 127.0.0.1; default: any free one.

    Returns
    -------
    Server
        The running server: open ``.view_url`` in a browser; ``.close()`` stops it.

    Raises
    ------
    ValueError
        If a folder isn't a zarrscape store (it has no ``zarrscape.json``), a URL isn't http(s), or the port can't
        be used.

    Examples
    --------
    >>> with serve("site.zarr") as server:  # doctest: +SKIP
    ...     print(server.view_url)
    http://127.0.0.1:53211/?store=http://127.0.0.1:53211/store/
    """
    if isinstance(store, str) and "://" in store:
        if not re.match(r"https?://", store, flags=re.IGNORECASE):
            raise ValueError(f"the viewer reads stores over http(s); give the store's https:// address, not {store}")
        return Server(_files_finder(None), port, store_url=store.rstrip("/") + "/")
    folder = Path(store.path if isinstance(store, Store) else store).resolve()
    if not (folder / DESCRIPTION_FILE).is_file():
        raise ValueError(
            f"{folder} isn't a zarrscape store (it has no {DESCRIPTION_FILE}); build one with Store.create"
        )
    return Server(_files_finder(folder), port, store_url=f"{STORE_PATH}/")


def file_document(path: Path) -> Document:
    """Make a :class:`Document` of a file, read part by part when it is sent.

    Returns
    -------
    Document
        Its length is the file's size now; the bytes are read when the document is sent.

    Examples
    --------
    >>> import tempfile, pathlib
    >>> path = pathlib.Path(tempfile.mkdtemp()) / "a.json"
    >>> _ = path.write_bytes(b"{}")
    >>> file_document(path).length, file_document(path).content_type
    (2, 'application/json')
    """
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
    """Make a :class:`Document` of bytes already in memory.

    Returns
    -------
    Document

    Examples
    --------
    >>> bytes_document(b"abc", "text/plain").length
    3
    """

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
    match = re.fullmatch(r"bytes=(\d{0,18})-(\d{0,18})", header.strip())  # 18 digits: far beyond any file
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

    A path that would leave its folder (``..``, an absolute path, a drive, a link out of the folder) finds nothing.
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
    if any(part in ("", ".", "..") or ":" in part or "\\" in part or "\0" in part for part in parts):
        return None
    path = folder.joinpath(*parts)
    try:
        # resolving follows links: a link (or junction) inside the folder that points out of it is refused
        inside = path.resolve().is_relative_to(folder.resolve())
        if not inside or not path.is_file():
            return None
        return file_document(path)
    except (OSError, ValueError):
        return None


@dataclass
class _Presence:
    """The viewer pages open on a server: how many now, whether any ever was, and when the last one left."""

    count: int = 0
    ever: bool = False
    last_left: float = 0.0


class _HTTPServer(ThreadingHTTPServer):
    """The HTTP server: what each path holds, the open connections (so closing ends them) and the viewer pages."""

    daemon_threads = True  # a request still open never keeps Python from exiting
    # on Windows, reusing an address lets a second server share a busy port (and steal its requests): never there
    allow_reuse_address = sys.platform != "win32"
    find: Finder
    cors: bool
    hosts: set[str]

    def __init__(self, address: tuple[str, int], handler: type[BaseHTTPRequestHandler]) -> None:
        """Listen on ``address``."""
        self.connections: set[socket.socket] = set()
        self.connections_lock = threading.Lock()
        self.presence = _Presence()
        self.presence_lock = threading.Lock()
        self.stopping = threading.Event()
        super().__init__(address, handler)

    def process_request(self, request: Any, client_address: Any) -> None:
        """Note each connection, so :meth:`end_connections` can end it."""
        with self.connections_lock:
            self.connections.add(request)
        super().process_request(request, client_address)

    def shutdown_request(self, request: Any) -> None:
        """Forget a connection once it is done."""
        with self.connections_lock:
            self.connections.discard(request)
        super().shutdown_request(request)

    def end_connections(self) -> None:
        """End every open connection at once (a kept-alive one would otherwise go on answering)."""
        with self.connections_lock:
            open_now = list(self.connections)
        for connection in open_now:
            with contextlib.suppress(OSError):  # already gone
                connection.shutdown(socket.SHUT_RDWR)

    def handle_error(self, request: Any, client_address: Any) -> None:
        """Stay quiet: a page that leaves or cancels a download is normal; anything else goes to the debug log."""
        error = sys.exc_info()[1]
        if isinstance(error, ConnectionError | TimeoutError):
            return
        LOG.debug("zarrscape server: a request failed", exc_info=True)


class _Requests(BaseHTTPRequestHandler):
    """Answers GET, HEAD and OPTIONS with byte ranges, as cloud storage does."""

    server: _HTTPServer
    protocol_version = "HTTP/1.1"  # keeps connections open between requests, as a viewer wants
    timeout = IDLE_TIMEOUT  # a kept-alive connection with nothing more to ask is closed after a while

    def do_GET(self) -> None:  # noqa: N802 (the name http.server calls)
        """Send a file, or the requested range of it."""
        if self._allowed():
            if self._path() == PRESENCE_PATH:
                self._presence()
            else:
                self._answer(send_body=True)

    def do_HEAD(self) -> None:  # noqa: N802 (the name http.server calls)
        """Send a file's headers only."""
        if self._allowed():
            self._answer(send_body=False)

    def do_OPTIONS(self) -> None:  # noqa: N802 (the name http.server calls)
        """Answer a page on another address asking whether it may read with ranges."""
        if not self._allowed():
            return
        self.send_response(204)
        self._shared_headers()
        self.send_header("Access-Control-Allow-Methods", "GET, HEAD, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Range")
        self.end_headers()

    def log_message(self, format: str, *arguments: object) -> None:  # noqa: A002 (http.server's name)
        """Stay quiet (no line per request)."""

    def _path(self) -> str:
        """Give the request's path, decoded, without the leading "/" or the query."""
        return urllib.parse.unquote(urllib.parse.urlsplit(self.path).path).lstrip("/")

    def _allowed(self) -> bool:
        """Answer only requests addressed to this computer by name (a page can't reach it through another name)."""
        if self.headers.get("Host", "") in self.server.hosts:
            return True
        self._empty(403)
        return False

    def _answer(self, send_body: bool) -> None:
        """Find what the path holds, apply any range, and send it."""
        document = self.server.find(self._path())
        if document is None:
            self._empty(404)
            return
        wanted = parse_range(self.headers.get("Range"), document.length)
        if wanted is None:
            self._empty(416, {"Content-Range": f"bytes */{document.length}"})
            return
        start, stop, partial = wanted
        self.send_response(206 if partial else 200)
        self._shared_headers()
        self.send_header("Content-Type", document.content_type)
        self.send_header("Content-Length", str(stop - start))
        if partial:
            self.send_header("Content-Range", f"bytes {start}-{stop - 1}/{document.length}")
        self.end_headers()
        if not send_body:
            return
        sent = 0
        for part in document.parts(start, stop):
            self.wfile.write(part)
            sent += len(part)
        if sent != stop - start:
            # the file changed while it was sent (e.g. a store rebuilt): close, so the page sees the error at once
            self.close_connection = True

    def _presence(self) -> None:
        """Hold a viewer page's presence connection open until the page closes or the server stops."""
        self.close_connection = True  # an event stream has no length: the connection ends with it
        self.send_response(200)
        self._shared_headers()
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        presence = self.server.presence
        with self.server.presence_lock:
            presence.count += 1
            presence.ever = True
        try:
            while not self.server.stopping.is_set():
                self.wfile.write(b": here\n\n")  # a comment: keeps the connection open through proxies and sleep
                self.wfile.flush()
                # a page never sends anything here: the connection turns readable only when the page hangs up (or
                # the server ends it), and reading then gives nothing
                readable, _, _ = select.select([self.connection], [], [], PRESENCE_BEAT)
                if readable and not self.connection.recv(1024):
                    break
        except OSError:
            pass  # the page closed
        finally:
            with self.server.presence_lock:
                presence.count -= 1
                presence.last_left = time.monotonic()

    def _empty(self, status: int, headers: dict[str, str] | None = None) -> None:
        """Answer with a status and no body."""
        self.send_response(status)
        self._shared_headers()
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _shared_headers(self) -> None:
        """Headers every answer has: byte ranges, no caching (a rebuilt store is seen at once), and CORS if allowed."""
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-cache")
        if self.server.cors:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Expose-Headers", "Content-Range, Content-Length, Accept-Ranges")
