"""Serve what the viewer checks need, and say what the tiles should hold (run by the check_*.js scripts).

Starts the giant test scene and a small store (terrain, a layer with explicit levels, a band layer), and the viewer
for each, and the small store published (zs.publish) on a plain file server that ignores byte ranges; with
``--synthetic`` also the synthetic example site; with ``--pictures`` the stores whose pictures check_pictures.js
knows exactly (a tilted plane, a flat map); with ``--store PATH`` a store of one's own, with its finest layer and a
place near its middle where that layer has data (for check_engine.js's camera path). Prints one line of JSON (the
addresses and, for a few tiles, what Python reads there), then serves until its input closes: when the check ends,
however it ends (even killed), its end of the pipe closes. The check also tells it, line by line, the processes it
started ("watch <pid>", "unwatch <pid>"); those still watched are ended then too, so no browser is left running
after a check.
"""

import contextlib
import http.server
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
from functools import partial
from pathlib import Path

import numpy as np
import zarr
from pyproj import Transformer

import zarrscape as zs
from zarrscape.examples import giant_scene_server, synthetic
from zarrscape.grid import Grid
from zarrscape.pyramid import NO_DATA, TILE_SIZE


def summary(codes):
    """What the checks compare: the sum of the codes, the no-data count and a few cells."""
    codes = np.asarray(codes, dtype=np.int64)
    return {
        "sum": int(codes.sum()),
        "no_data": int((codes == NO_DATA).sum()),
        "cells": [int(codes[0, 0]), int(codes[17, 200]), int(codes[255, 255])],
    }


def store_tile(store, entry, row, col, band=None):
    """One tile of a store's level as Python reads it, padded to 256 x 256 with no data."""
    array = zarr.open_array(store.path / entry["path"], mode="r")
    window = (slice(row * TILE_SIZE, (row + 1) * TILE_SIZE), slice(col * TILE_SIZE, (col + 1) * TILE_SIZE))
    values = np.asarray(array[(band, *window)] if band is not None else array[window])
    tile = np.full((TILE_SIZE, TILE_SIZE), NO_DATA, dtype=np.int16)
    tile[: values.shape[0], : values.shape[1]] = values
    return tile


def small_store(folder):
    """A 700 x 600 store: terrain, snow with explicit levels, a 3-band image, and counts kept exactly as int64."""
    rows, cols = np.mgrid[0:700, 0:600]
    grid = Grid(32611, (10.0, 0.0, 600000.0, 0.0, -10.0, 5000000.0), (700, 600))
    terrain = 2000.0 + 300.0 * np.sin(cols / 90.0) * np.cos(rows / 70.0)
    terrain[650:, 550:] = np.nan
    store = zs.Store.create(Path(folder) / "small.zarr", base=(terrain, grid), title="Viewer check", tiles_per_shard=2)
    store.add_layer("snow", (np.where(terrain > 2100, 1.5, 0.2), grid), levels=[10, 30, 50])
    bands = [(1000.0 + rows, grid), (2000.0 + cols, grid), (3000.0 + rows + cols, grid)]
    store.add_layer("image", bands, kind="bands", band_names=["red", "green", "blue"])
    counts = (rows.astype(np.int64) * 600 + cols) * 1_000_003 + 2**40  # beyond float32, and int64 in its precise copy
    store.add_layer("counts", (counts, grid))
    return store


PLANE_CELLS = 2048  # 1 m cells


def plane_store(folder):
    """A tilted plane at 1 m (2,048 m across, rising 0.3 m per metre east and 0.2 m per metre north) for checking
    the picture: two small holes (2 x 2 cells between the mesh's points, 1 cell on one), one colour everywhere, a
    layer with one level only, and 3 m layers over the top-left 1,200 m with stripes 81 m wide (whole cells at
    every level): one band, three bands (true colours, a normalised difference with 0 + 0 cells), classes."""
    rows, cols = np.mgrid[0:PLANE_CELLS, 0:PLANE_CELLS]
    grid = Grid(32611, (1.0, 0.0, 600000.0, 0.0, -1.0, 5000000.0), (PLANE_CELLS, PLANE_CELLS))
    terrain = 1000.0 + 0.3 * cols + 0.2 * (PLANE_CELLS - 1 - rows)
    terrain[1601:1603, 1601:1603] = np.nan
    terrain[1640, 1640] = np.nan
    store = zs.Store.create(Path(folder) / "plane.zarr", base=(terrain, grid), title="Plane")
    everywhere = np.full((PLANE_CELLS, PLANE_CELLS), 1.0)
    store.add_layer("flat", (everywhere, grid), range=(0.0, 2.0))
    store.add_layer("single", (everywhere, grid), range=(0.0, 2.0), levels=[1.0])
    small = Grid(32611, (3.0, 0.0, 600000.0, 0.0, -3.0, 5000000.0), (400, 400))
    rows3, cols3 = np.mgrid[0:400, 0:400]
    across = (np.floor((cols3 + 0.5) * 3.0 / 81.0) % 2).astype(float)  # by east
    down = (np.floor((rows3 + 0.5) * 3.0 / 81.0) % 2).astype(float)  # by south
    coarse = {"levels": [3, 9, 27], "resolution": "native"}
    store.add_layer("stripes", (across, small), range=(0.0, 1.0), **coarse)
    store.add_layer(
        "img",
        [(across, small), (down, small), (np.full((400, 400), 0.5), small)],
        kind="bands",
        band_names=["red", "green", "blue"],
        views={"true colour": ["red", "green", "blue"], "nd": ["red", "green"]},
        range=(0.0, 1.0),
        **coarse,
    )
    store.add_layer(
        "classes",
        (10.0 + across + 2.0 * down, small),
        kind="categorical",
        classes={10: ("a", "#ff0000"), 11: ("b", "#00ff00"), 12: ("c", "#0000ff"), 13: ("d", "#ffffff")},
        **coarse,
    )
    return store


EDGE_CENTRE = 512.0  # the island's middle, metres east and south
EDGE_RADIUS = 400.0  # its mean radius; it wobbles 40 m either way


def edge_store(folder):
    """An island of data with a wobbly edge in a 1,024 m square at 1 m (no data outside): a dome, lowest at its edge,
    so from outside nothing of it shows below its near edge. A small spot in the far corner is 500 m lower, so the
    store's lowest height is far below the island's edge (anything hanging from the edge would show)."""
    rows, cols = np.mgrid[0:1024, 0:1024]
    east = cols + 0.5 - EDGE_CENTRE
    south = rows + 0.5 - EDGE_CENTRE
    distance = np.hypot(east, south)
    radius = EDGE_RADIUS + 40.0 * np.sin(5.0 * np.arctan2(south, east))
    terrain = 2100.0 - 0.0005 * distance**2 + 3.0 * np.sin(cols / 23.0)
    terrain[distance >= radius] = np.nan
    terrain[:8, -8:] = 1500.0
    grid = Grid(32611, (1.0, 0.0, 600000.0, 0.0, -1.0, 5000000.0), (1024, 1024))
    return zs.Store.create(Path(folder) / "edge.zarr", base=(terrain, grid), title="Island")


def hills_store(folder):
    """Smooth hills at 1 m, 2,048 m across (no data missing), with a layer of one colour: big enough that near and
    far patches are drawn at different levels, so the joins between patches (at one level and between levels) can
    be checked, and with nothing but the shading changing from pixel to pixel."""
    rows, cols = np.mgrid[0:2048, 0:2048]
    terrain = 2000.0 + 30.0 * np.sin(cols / 150.0) * np.cos(rows / 190.0) + 6.0 * np.sin(cols / 61.0 + rows / 83.0)
    grid = Grid(32611, (1.0, 0.0, 600000.0, 0.0, -1.0, 5000000.0), (2048, 2048))
    store = zs.Store.create(Path(folder) / "hills.zarr", base=(terrain, grid), title="Hills")
    store.add_layer("flat", (np.full((2048, 2048), 1.0), grid), range=(0.0, 2.0))  # one colour: only shading shows
    return store


def flat_map_store(folder):
    """Snow depth with no terrain (``base_kind="continuous"``: the store says it has no ground), 6 km at 10 m."""
    rows, cols = np.mgrid[0:600, 0:600]
    grid = Grid(32611, (10.0, 0.0, 600000.0, 0.0, -10.0, 5000000.0), (600, 600))
    depth = 1.0 + 0.8 * np.sin(cols / 40.0) * np.cos(rows / 30.0)
    return zs.Store.create(Path(folder) / "flat_map.zarr", base=(depth, grid), base_kind="continuous", title="Flat map")


READOUT_CELLS = ((1000, 1000), (612, 1388))  # (row, col) of 2 m cells of the synthetic site whose values are checked


def readout_values(site):
    """What the tap readout must show at a few cells of the synthetic site, from Python: the precise values (and how
    Python prints them), the band layer's values, its index, and the place's longitude and latitude."""
    transform = Transformer.from_crs(site.grid.crs, "EPSG:4326", always_xy=True)
    cells = []
    for row, col in READOUT_CELLS:
        image_row, image_col = row // 5, col // 5  # the image's 10 m cell
        bands = [float(site.read("image", band=name)[image_row, image_col]) for name in ("red", "green", "blue", "nir")]
        red, nir = bands[0], bands[3]
        x = site.grid.transform[2] + (col + 0.5) * 2.0
        y = site.grid.transform[5] - (row + 0.5) * 2.0
        lon, lat = transform.transform(x, y)
        cells.append(
            {
                "east": (col + 0.5) * 2.0,
                "south": (row + 0.5) * 2.0,
                "snow": float(site.read("snow@2021-03-15", precise=True)[row, col]),
                "snow_text": str(site.read("snow@2021-03-15", precise=True)[row, col]),
                "height": float(site.read("base", precise=True)[row, col]),
                "landcover": int(site.read("landcover")[row, col]),
                "bands": bands,
                "index": (nir - red) / (nir + red),
                "lon": lon,
                "lat": lat,
            }
        )
    return cells


def serve_until_the_check_ends():
    """Wait until the check closes our input (it ended, or was killed); the processes it still asked us to watch."""
    watched = set()
    for line in sys.stdin:
        command, _, pid = line.strip().partition(" ")
        if command == "watch":
            watched.add(int(pid))
        elif command == "unwatch":
            watched.discard(int(pid))
    return watched


def end_processes(pids):
    """End processes (and their children: a browser's own processes) that a check left running."""
    for pid in pids:
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                capture_output=True,
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        else:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(pid, signal.SIGKILL)  # the browser was started as its own process group


class QuietFiles(http.server.SimpleHTTPRequestHandler):
    """Python's plain file server, as a simple static host: whole files only (no byte ranges), nothing logged."""

    def log_message(self, *arguments):
        pass


def published_server(store, folder):
    """Publish a store (showing its "snow" layer) and serve the folder as a simple static host; the server."""
    page = zs.publish(store, Path(folder) / "published", layer="snow")
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), partial(QuietFiles, directory=str(page)))
    threading.Thread(target=server.serve_forever, name="published", daemon=True).start()
    return server


def given_store_plan(store):
    """A store's finest one-band layer on top of the base (the base itself when there is none) and the place with data
    nearest its middle, as metres east and south of the base's north-west corner (the viewer's coordinates)."""
    layers = [layer for layer in store.layers if layer["kind"] != "bands" and layer["key"] != store.ground]
    layers = layers or [layer for layer in store.layers if layer["key"] == store.ground]
    finest = min(layers, key=lambda layer: layer["levels"][0]["cell"])
    layer_grid = Grid.from_json(finest["grid"])
    rows, cols = layer_grid.shape
    middle_row = rows // 2
    middle_col = cols // 2
    reach = 500  # cells around the middle searched for data
    top = max(0, middle_row - reach)
    left = max(0, middle_col - reach)
    values = store.read(finest["key"], window=(slice(top, middle_row + reach), slice(left, middle_col + reach)))
    found_rows, found_cols = np.nonzero(np.isfinite(values))
    if found_rows.size == 0:
        raise ValueError(f"{finest['key']} has no data within {reach} cells of its middle")
    distances = (found_rows + top - middle_row) ** 2 + (found_cols + left - middle_col) ** 2
    nearest = int(np.argmin(distances))
    x, y = layer_grid.to_xy(found_rows[nearest] + top, found_cols[nearest] + left)
    base_west, _, _, base_north = store.grid.bounds
    return {
        "layer": finest["key"],
        "cell": finest["levels"][0]["cell"],
        "target": [float(x[()] - base_west), float(base_north - y[()])],
    }


def main():
    folder = tempfile.mkdtemp()
    store = small_store(folder)
    giant = giant_scene_server()
    viewers = {"giant": zs.serve(giant.url)}
    readouts = []
    if "--synthetic" in sys.argv:
        site = synthetic(Path(folder) / "synthetic.zarr")
        viewers["synthetic"] = zs.serve(site)
        readouts = readout_values(site)
    given = None
    if "--store" in sys.argv:
        given_store = zs.Store.open(sys.argv[sys.argv.index("--store") + 1])
        viewers["given"] = zs.serve(given_store)
        given = given_store_plan(given_store)
    if "--pictures" in sys.argv:
        viewers["plane"] = zs.serve(plane_store(folder))
        viewers["flat_map"] = zs.serve(flat_map_store(folder))
        viewers["edge"] = zs.serve(edge_store(folder))
        viewers["hills"] = zs.serve(hills_store(folder))
    published = published_server(store, folder)
    with zs.serve(store) as served:
        viewers["store"] = served
        layers = {layer["key"]: layer for layer in store.layers}
        expected = {
            "giant": [
                {
                    "layer": "base",
                    "level": level,
                    "row": row,
                    "col": col,
                    **summary(giant.tile("base", level, row, col)),
                }
                for level, row, col in ((19, 0, 0), (10, 300, 301), (0, 123456, 234567))
            ],
            "store": [
                {
                    "layer": key,
                    "level": level,
                    "row": row,
                    "col": col,
                    **summary(store_tile(store, layers[key]["levels"][level], row, col)),
                }
                for key, level, row, col in (("base", 0, 0, 0), ("base", 0, 2, 2), ("base", 1, 1, 1), ("snow", 1, 0, 0))
            ]
            + [
                {
                    "layer": "image",
                    "level": 0,
                    "row": 1,
                    "col": 1,
                    "band": band,
                    **summary(store_tile(store, layers["image"]["levels"][0], 1, 1, band)),
                }
                for band in (0, 2)
            ],
        }
        precise = zarr.open_array(store.path / layers["counts"]["precise"]["path"], mode="r")
        expected["precise"] = {
            "layer": "counts",
            "dtype": str(precise.dtype),
            "cells": {
                f"{row},{col}": str(precise[row, col]) for row, col in ((0, 0), (17, 200), (255, 255), (300, 400))
            },
        }
        views = {name: viewer.view_url for name, viewer in viewers.items()}
        views["published"] = f"http://127.0.0.1:{published.server_address[1]}/"
        line = json.dumps(
            {
                "giant": giant.url,
                "store": served.store_url,
                "views": views,
                "expected": expected,
                "readouts": readouts,
                "given": given,
            }
        )
        sys.stdout.write(line + "\n")
        sys.stdout.flush()
        watched = serve_until_the_check_ends()
    for name, viewer in viewers.items():
        if name != "store":
            viewer.close()
    giant.close()
    published.shutdown()
    published.server_close()
    end_processes(watched)


if __name__ == "__main__":
    main()
