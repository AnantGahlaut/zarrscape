import http.server
import json
import shutil
import sys
import threading
import urllib.parse
import urllib.request
from functools import partial

import numpy as np
import pytest

import zarrscape as zs
import zarrscape.publishing as publishing
from zarrscape.grid import Grid
from zarrscape.publishing import NO_JEKYLL, PAGE_FILE, VIEWER_SUFFIXES, publish
from zarrscape.server import VIEWER_FOLDER
from zarrscape.store import BUILD_FOLDER, Store


@pytest.fixture
def store(tmp_path):
    grid = Grid(32611, (10.0, 0.0, 600000.0, 0.0, -10.0, 5000000.0), (100, 90))
    site = Store.create(tmp_path / "site.zarr", base=(np.linspace(2000.0, 2100.0, 9000).reshape(100, 90), grid))
    site.add_layer("snow", np.linspace(0.0, 2.0, 9000).reshape(100, 90), units="m")
    return site


def address_of(folder):
    page = json.loads((folder / PAGE_FILE).read_text(encoding="utf-8"))
    return urllib.parse.parse_qs(page["address"])


def files_in(folder):
    return {path.relative_to(folder).as_posix(): path.read_bytes() for path in folder.rglob("*") if path.is_file()}


def test_a_published_folder_holds_the_viewer_the_store_and_what_to_show(store, tmp_path):
    folder = publish(store, tmp_path / "page", layer="snow", shading="flat")
    viewer_files = {path.name for path in VIEWER_FOLDER.iterdir() if path.suffix in VIEWER_SUFFIXES}
    assert "index.html" in viewer_files and "main.js" in viewer_files
    assert viewer_files <= {path.name for path in folder.iterdir()}
    assert not (folder / "README.md").exists()  # the viewer's notes stay in the package
    assert (folder / NO_JEKYLL).is_file()
    assert files_in(folder / "site.zarr") == files_in(store.path)  # the store, byte for byte
    assert address_of(folder) == {"store": ["site.zarr"], "layer": ["snow"], "shading": ["flat"]}
    assert zs.publish is publish


def test_a_hosted_store_is_linked_not_copied(store, tmp_path):
    folder = publish(store, tmp_path / "page", store_url="https://bucket.example.org/site.zarr")
    assert not (folder / "site.zarr").exists()
    assert address_of(folder) == {"store": ["https://bucket.example.org/site.zarr"]}
    remote = publish("https://example.org/other.zarr", tmp_path / "remote", layer="anything")
    assert address_of(remote) == {"store": ["https://example.org/other.zarr"], "layer": ["anything"]}
    with pytest.raises(ValueError, match="linked already"):
        publish("https://example.org/other.zarr", tmp_path / "both", store_url="https://example.org/x.zarr")


def test_nothing_is_written_for_an_unknown_layer_or_a_store_with_problems(store, tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="no layer 'snowfall'"):
        publish(store, tmp_path / "page", layer="snowfall")
    assert not (tmp_path / "page").exists()
    monkeypatch.setattr(Store, "validate", lambda self: ["a shard is missing"])
    with pytest.raises(ValueError, match="a shard is missing"):
        publish(store, tmp_path / "page")
    assert not (tmp_path / "page").exists()


def test_an_earlier_publish_is_replaced_only_when_asked_and_other_files_are_kept(store, tmp_path):
    folder = tmp_path / "page"
    (folder / ".git").mkdir(parents=True)
    (folder / ".git" / "config").write_text("kept")
    (folder / "README.md").write_text("kept")
    publish(store, folder, layer="snow")
    with pytest.raises(FileExistsError, match="overwrite=True"):
        publish(store, folder)
    assert address_of(folder)["layer"] == ["snow"]  # unchanged
    publish(store, folder, overwrite=True, shading="strong")
    assert address_of(folder) == {"store": ["site.zarr"], "shading": ["strong"]}
    assert (folder / ".git" / "config").read_text() == "kept"
    assert (folder / "README.md").read_text() == "kept"


def test_files_publish_did_not_write_are_never_replaced(store, tmp_path):
    folder = tmp_path / "page"
    folder.mkdir()
    (folder / "index.html").write_text("someone's own page")
    for overwrite in (False, True):
        with pytest.raises(FileExistsError, match="didn't write"):
            publish(store, folder, overwrite=overwrite)
    assert (folder / "index.html").read_text() == "someone's own page"
    assert not (folder / "site.zarr").exists()


def test_an_edited_page_file_cannot_make_an_overwrite_remove_other_things(store, tmp_path):
    folder = publish(store, tmp_path / "page")
    (folder / ".git").mkdir()
    (folder / ".git" / "config").write_text("kept")
    (folder / "notes.txt").write_text("kept")
    page = json.loads((folder / PAGE_FILE).read_text(encoding="utf-8"))
    page["files"] += [".git", "notes.txt", "../outside", "C:/Windows", 7, None, ["index.html"]]
    (folder / PAGE_FILE).write_text(json.dumps(page), encoding="utf-8")
    publish(store, folder, overwrite=True)
    assert (folder / ".git" / "config").read_text() == "kept"
    assert (folder / "notes.txt").read_text() == "kept"


def test_a_renamed_store_replaces_the_earlier_one(store, tmp_path):
    folder = publish(store, tmp_path / "page")
    renamed = Store.open(store.path.rename(tmp_path / "renamed.zarr"))
    publish(renamed, folder, overwrite=True)
    assert not (folder / "site.zarr").exists()
    assert Store.open(folder / "renamed.zarr").validate() == []


def test_unfinished_builds_stay_behind(store, tmp_path):
    (store.path / BUILD_FOLDER).mkdir()
    (store.path / BUILD_FOLDER / "progress.json").write_text("{}")
    folder = publish(store, tmp_path / "page")
    assert not (folder / "site.zarr" / BUILD_FOLDER).exists()


def test_a_store_over_github_pages_limits_is_published_with_a_warning(store, tmp_path, monkeypatch):
    monkeypatch.setattr(publishing, "PAGES_SITE_LIMIT", 1000)
    monkeypatch.setattr(publishing, "PAGES_FILE_LIMIT", 100)
    with pytest.warns(UserWarning) as caught:
        publish(store, tmp_path / "page")
    messages = [str(warning.message) for warning in caught]
    assert any("up to 1 GB" in message and "store_url=" in message for message in messages)
    assert any("over 100 MB" in message for message in messages)


def test_a_plain_web_server_without_byte_ranges_serves_the_page(store, tmp_path):
    folder = publish(store, tmp_path / "page", layer="snow")
    handler = partial(http.server.SimpleHTTPRequestHandler, directory=str(folder))
    handler.log_message = lambda *arguments: None
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}/"
        with urllib.request.urlopen(base) as response:
            assert b'src="main.js"' in response.read()
        with urllib.request.urlopen(base + PAGE_FILE) as response:
            assert urllib.parse.parse_qs(json.loads(response.read())["address"])["layer"] == ["snow"]
        with urllib.request.urlopen(base + "site.zarr/zarrscape.json") as response:
            assert json.loads(response.read())["layers"][1]["key"] == "snow"
    finally:
        server.shutdown()
        server.server_close()


def test_the_store_being_published_is_never_removed_even_when_it_is_the_earlier_copy(store, tmp_path):
    folder = publish(store, tmp_path / "page")
    copy = Store.open(folder / "site.zarr")
    for store_url in (None, "https://example.org/site.zarr"):
        with pytest.raises(ValueError, match="earlier publish's copy"):
            publish(copy, folder, overwrite=True, store_url=store_url)
        assert copy.validate() == []  # all still there
    assert (folder / PAGE_FILE).is_file() and (folder / "index.html").is_file()  # nothing was removed


def test_a_folder_inside_the_store_is_refused(store):
    with pytest.raises(ValueError, match="inside the store"):
        publish(store, store.path / "web")
    assert not (store.path / "web").exists()


def test_a_publish_that_failed_part_way_can_be_replaced(store, tmp_path, monkeypatch):
    def full_disk(*arguments, **keywords):
        raise OSError("no space left on the device")

    monkeypatch.setattr(shutil, "copytree", full_disk)
    with pytest.raises(OSError, match="no space"):
        publish(store, tmp_path / "page")
    monkeypatch.undo()
    folder = publish(store, tmp_path / "page", overwrite=True)
    assert Store.open(folder / "site.zarr").validate() == []


@pytest.mark.skipif(sys.platform != "win32", reason="junctions are Windows folder links")
def test_a_junction_is_never_followed_or_replaced(store, tmp_path):
    import _winapi

    folder = publish(store, tmp_path / "page")
    shutil.rmtree(folder / "site.zarr")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "zarrscape.json").write_text("{}")
    (outside / "kept.txt").write_text("kept")
    _winapi.CreateJunction(str(outside), str(folder / "site.zarr"))
    with pytest.raises(FileExistsError, match="didn't write"):
        publish(store, folder, overwrite=True)
    assert (outside / "kept.txt").read_text() == "kept"
    assert (folder / PAGE_FILE).is_file() and (folder / "index.html").is_file()  # nothing was removed


def test_a_store_given_as_dot_is_named_by_its_folder(store, tmp_path, monkeypatch):
    monkeypatch.chdir(store.path)
    folder = publish(".", tmp_path / "page")
    assert (folder / "site.zarr" / "zarrscape.json").is_file()
    assert address_of(folder)["store"] == ["site.zarr"]


def test_a_store_named_like_a_viewer_file_in_any_case_is_refused(store, tmp_path):
    renamed = Store.open(store.path.rename(tmp_path / "Index.HTML"))
    with pytest.raises(ValueError, match="viewer's files"):
        publish(renamed, tmp_path / "page")
    assert not (tmp_path / "page").exists()


def test_a_store_name_with_url_characters_is_escaped_in_the_address(store, tmp_path):
    renamed = Store.open(store.path.rename(tmp_path / "50% snow #2.zarr"))
    folder = publish(renamed, tmp_path / "page")
    reference = address_of(folder)["store"][0]  # what the page reads from its address
    assert reference == "50%25%20snow%20%232.zarr"  # a URL path: "#" isn't a fragment, "%" isn't an escape
    assert urllib.parse.unquote(reference) == "50% snow #2.zarr"
    assert (folder / "50% snow #2.zarr" / "zarrscape.json").is_file()
