import subprocess
import sys

import pytest

# a file server answering HTTP range requests, as cloud storage does (GDAL reads COGs this way); it runs in its own
# process, because GDAL waits for the network while holding Python's lock
RANGE_SERVER = """
import http.server
import os
import sys


class RangeRequests(http.server.SimpleHTTPRequestHandler):
    def send_head(self):
        path = self.translate_path(self.path)
        if not os.path.isfile(path):
            self.send_error(404)
            return None
        size = os.path.getsize(path)
        handle = open(path, "rb")
        wanted = self.headers.get("Range")
        if wanted is None:
            self.send_response(200)
            self.send_header("Content-Length", str(size))
            self.end_headers()
            return handle
        first, last = wanted.replace("bytes=", "").split("-")
        start = int(first)
        stop = min(int(last) if last else size - 1, size - 1)
        handle.seek(start)
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {start}-{stop}/{size}")
        self.send_header("Content-Length", str(stop - start + 1))
        self.end_headers()
        data = handle.read(stop - start + 1)
        handle.close()
        self.wfile.write(data)
        return None

    def log_message(self, *arguments):
        pass


os.chdir(sys.argv[1])
server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), RangeRequests)
print(server.server_address[1], flush=True)
server.serve_forever()
"""


@pytest.fixture
def file_server(tmp_path):
    """Start range-request file servers for folders; returns a function giving a folder's address."""
    running = []

    def serve(folder):
        script = tmp_path / "range_server.py"
        script.write_text(RANGE_SERVER)
        server = subprocess.Popen([sys.executable, str(script), str(folder)], stdout=subprocess.PIPE, text=True)
        running.append(server)
        port = int(server.stdout.readline())
        return f"http://127.0.0.1:{port}"

    yield serve
    for server in running:
        server.kill()
        server.wait()


@pytest.fixture
def read_twice(monkeypatch):
    """Build as for a layer too big to keep its scanned blocks: level 0 reads the source again (PLAN D32).

    Tests that make a source read fail part-way through writing need it: a kept layer isn't read again.
    """
    import zarrscape.store

    monkeypatch.setattr(zarrscape.store, "KEEP_SCAN_BYTES", 0)
