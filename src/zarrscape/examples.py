"""Examples: a synthetic site to try zarrscape with nothing to download, and a giant test scene made on request.

- :func:`synthetic` builds a 4 km x 4 km site at 2 m: terrain, snow depth on three dates, a "model" of it and the
  model's error, and land cover (PLAN D26).
- :func:`giant_scene_server` serves a 1,000 km x 1,000 km scene at 1 cm (20 pyramid levels) in the exact store
  format, making every tile when it is asked for: a test tool for the viewer's tile engine.
- :func:`banner_summit` builds Banner Summit, Idaho, from public LiDAR and satellite data (PLAN D27).
"""

import functools
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import sys
import threading
import urllib.request
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import google_crc32c
import numpy as np
import zarr
from numpy.typing import NDArray
from zarr.codecs import GzipCodec
from zarr.core.buffer import default_buffer_prototype

from zarrscape import __version__
from zarrscape.grid import Grid
from zarrscape.pyramid import NO_DATA, TILE_SIZE, level_shapes, pack
from zarrscape.readers import MappedRaster, layer_grid, open_file
from zarrscape.store import DESCRIPTION_FILE, FORMAT_VERSION, Store

# the synthetic site: made up, at real UTM 11N coordinates in the mountains of central Idaho
SYNTHETIC_CRS = 32611
SYNTHETIC_CELL = 2.0
SYNTHETIC_CELLS = 2000  # per side: 4 km at 2 m
SYNTHETIC_CORNER = (600000.0, 4904000.0)  # top-left (x, y)
SYNTHETIC_DATES = ("2021-01-15", "2021-02-15", "2021-03-15")
SYNTHETIC_SEED = 2026
SNOW_STEP = 0.01  # store snow to the centimetre: plenty for a demo, and the tiles compress well
LAKE = (800.0, 3200.0, 260.0)
# the made-up values are kept to 1/1024 m (about 1 mm): exact in binary, so the full-precision copies compress well
VALUE_GRAIN = 1 / 1024  # a small lake: centre x and y from the top-left corner, and radius (m)
# land cover classes: value -> (name, colour)
LAND_COVER: dict[float, tuple[str, str]] = {
    1: ("Water", "#4f81bd"),
    2: ("Meadow", "#c3d69b"),
    3: ("Shrub", "#d8b365"),
    4: ("Forest", "#2d6a2d"),
    5: ("Rock", "#9e9e9e"),
}


def synthetic(path: str | Path, *, overwrite: bool = False, workers: int | None = None) -> Store:
    """Build the synthetic example site: a made-up 4 km x 4 km mountain at 2 m, the same every time.

    Layers: ``base`` (terrain), ``snow`` on three dates (deeper higher up and on north-facing slopes, growing
    through the season), ``model`` (a smoother, slightly biased model of the March snow), ``model_error`` (model -
    observed) and ``landcover`` (5 classes). The terrain and the March snow keep full-precision copies.

    Parameters
    ----------
    path : str or Path
        Where to write the store.
    overwrite : bool, default False
        Replace an existing store at ``path``.
    workers : int, optional
        As in :meth:`zarrscape.Store.add_layer`.

    Returns
    -------
    Store
    """
    random = np.random.default_rng(SYNTHETIC_SEED)
    left, top = SYNTHETIC_CORNER
    grid = Grid(
        SYNTHETIC_CRS,
        (SYNTHETIC_CELL, 0.0, left, 0.0, -SYNTHETIC_CELL, top),
        (SYNTHETIC_CELLS, SYNTHETIC_CELLS),
    )
    terrain, water = _synthetic_terrain(random)
    slope, northness = _slope_and_northness(terrain)
    land_cover = _land_cover(terrain, slope, water, random)
    snow_by_date = _snow(terrain, slope, northness, water, random)
    march = snow_by_date[-1]
    model = (_smooth(np.nan_to_num(march), radius=25) + 0.1).astype("float32")
    model[water] = np.nan
    store = Store.create(
        path,
        (terrain, grid),
        title="Synthetic site",
        vertical_units="m",
        label="Elevation",
        overwrite=overwrite,
        workers=workers,
    )
    for snow_date, snow in zip(SYNTHETIC_DATES, snow_by_date, strict=True):
        store.add_layer(
            "snow",
            snow,
            date=snow_date,
            units="m",
            label="Snow depth",
            precision=SNOW_STEP,
            precise=snow_date == SYNTHETIC_DATES[-1],
            workers=workers,
        )
    store.add_layer(
        "model",
        model,
        units="m",
        label="Modelled snow depth (Mar)",
        precision=SNOW_STEP,
        precise=False,
        workers=workers,
    )
    store.add_layer(
        "model_error",
        (model - march).astype("float32"),
        kind="difference",
        units="m",
        label="Model error (Mar)",
        precision=SNOW_STEP,
        precise=False,
        workers=workers,
    )
    store.add_layer(
        "landcover", land_cover, kind="categorical", classes=LAND_COVER, label="Land cover", workers=workers
    )
    return store


def _synthetic_terrain(random: np.random.Generator) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    """Make the terrain (metres): a tilted plain, a few Gaussian hills, gentle roughness, and a small lake.

    Returns the heights and where the lake is (its surface is flat).
    """
    centres = (np.arange(SYNTHETIC_CELLS) + 0.5) * SYNTHETIC_CELL
    x = centres[np.newaxis, :]
    y = centres[:, np.newaxis]
    heights = 2200.0 + 0.04 * x + 0.02 * y
    for _ in range(7):
        peak_x, peak_y = random.uniform(300.0, 3700.0, size=2)
        height = random.uniform(120.0, 450.0)
        width = random.uniform(450.0, 1200.0)
        heights = heights + height * np.exp(-((x - peak_x) ** 2 + (y - peak_y) ** 2) / (2 * width**2))
    roughness = _smooth(random.normal(0.0, 1.0, (SYNTHETIC_CELLS, SYNTHETIC_CELLS)), radius=12)
    heights = heights + 1.5 * roughness / roughness.std()
    # a bowl with a flat lake surface in it
    lake_x, lake_y, lake_radius = LAKE
    distance = np.hypot(x - lake_x, y - lake_y)
    heights = heights - 45.0 * np.exp(-((distance / lake_radius) ** 2))
    water = distance < lake_radius
    lake_level = float(np.quantile(heights[water], 0.6))
    water = water & (heights <= lake_level)
    heights = np.where(water, lake_level, heights)
    terrain: NDArray[np.float32] = _to_grain(heights)
    return terrain, water


def _slope_and_northness(terrain: NDArray[np.float32]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Find each cell's slope (radians) and how much it faces north (-1 south to 1 north)."""
    # rows run south, so the change going north is minus the change along the rows
    change_along_rows, change_east = np.gradient(terrain.astype(np.float64), SYNTHETIC_CELL)
    change_north = -change_along_rows
    steepness = np.hypot(change_east, change_north)
    slope = np.arctan(steepness)
    # a slope faces the way it goes down: north when the ground drops towards the north
    northness = np.where(steepness > 0, -change_north / np.maximum(steepness, 1e-12), 0.0)
    return slope, northness


def _land_cover(
    terrain: NDArray[np.float32], slope: NDArray[np.float64], water: NDArray[np.bool_], random: np.random.Generator
) -> NDArray[np.uint8]:
    """Make 5 land-cover classes from elevation and slope (with some patchiness)."""
    low, middle, high = np.quantile(terrain, [0.05, 0.45, 0.9])
    patches = _smooth(random.normal(0.0, 1.0, terrain.shape), radius=20)
    patches = patches / patches.std()
    classes = np.full(terrain.shape, 3, dtype="uint8")  # shrub
    classes[(terrain < middle) & (slope < math.radians(12)) & (patches < 0.3)] = 2  # meadow
    classes[(terrain > low) & (terrain < high) & (slope < math.radians(32)) & (patches > -0.2)] = 4  # forest
    classes[(terrain > high) | (slope > math.radians(38))] = 5  # rock
    classes[water] = 1
    return classes


def _snow(
    terrain: NDArray[np.float32],
    slope: NDArray[np.float64],
    northness: NDArray[np.float64],
    water: NDArray[np.bool_],
    random: np.random.Generator,
) -> list[NDArray[np.float32]]:
    """Make snow depth (m) on each date: deeper higher up and on north-facing slopes, thinner on steep ground."""
    height_share = (terrain - terrain.min()) / (terrain.max() - terrain.min())
    drifts = _smooth(random.normal(0.0, 1.0, terrain.shape), radius=10)
    drifts = drifts / drifts.std()
    march = 0.4 + 2.0 * height_share + 0.45 * northness * np.sin(slope) * 3 - 0.8 * (slope / (math.pi / 2)) ** 2
    march = np.clip(march + 0.12 * drifts, 0.0, None)
    by_date = []
    for share in (0.45, 0.75, 1.0):
        depth = _to_grain(march * share)
        depth[water] = np.nan
        by_date.append(depth)
    return by_date


def _to_grain(values: NDArray[np.float64]) -> NDArray[np.float32]:
    """Round values to ``VALUE_GRAIN`` and keep them as float32 (exactly)."""
    rounded: NDArray[np.float32] = (np.round(values / VALUE_GRAIN) * VALUE_GRAIN).astype("float32")
    return rounded


def _smooth(values: NDArray[np.float64], radius: int) -> NDArray[np.float64]:
    """Average each cell with its neighbours within ``radius`` cells (a box blur; edges use the cells that exist)."""
    smoothed = values.astype(np.float64)
    for axis in (0, 1):
        totals = np.cumsum(np.pad(smoothed, [(1, 0) if index == axis else (0, 0) for index in (0, 1)]), axis=axis)
        size = smoothed.shape[axis]
        upper = np.minimum(np.arange(size) + radius + 1, size)
        lower = np.maximum(np.arange(size) - radius, 0)
        counts = (upper - lower).astype(np.float64)
        if axis == 0:
            smoothed = (totals[upper, :] - totals[lower, :]) / counts[:, np.newaxis]
        else:
            smoothed = (totals[:, upper] - totals[:, lower]) / counts[np.newaxis, :]
    return smoothed


# ---------------------------------------------------------------------- the giant test scene
GIANT_CRS = 32611
GIANT_CELL = 0.01  # 1 cm
GIANT_CELLS = 100_000_000  # per side: 1,000 km
GIANT_CORNER = (100_000.0, 5_500_000.0)  # top-left (x, y)
GIANT_TILES_PER_SHARD = 64
GIANT_SHARD = GIANT_TILES_PER_SHARD * TILE_SIZE
EMPTY_ENTRY = 2**64 - 1  # a sharding-index entry for a tile that isn't stored
# gzip level 0 stores bytes as they are, so every 256 x 256 int16 tile is exactly this long: a shard's index is
# arithmetic, and no tile has to be made to answer it
TILE_BYTES = len(gzip.compress(bytes(TILE_SIZE * TILE_SIZE * 2), compresslevel=0, mtime=0))
INDEX_BYTES = GIANT_TILES_PER_SHARD * GIANT_TILES_PER_SHARD * 16 + 4
# terrain waves from 200 km down to 5 cm: (wavelength, amplitude) in metres, so every zoom level has detail
TERRAIN_WAVES = tuple((200_000.0 / 4**number, 600.0 * (0.25**number) ** 0.7) for number in range(12))
GIANT_LAYERS = {
    # each layer: its kind, label, units, int16 scale and offset, colour map and colour range
    "base": ("terrain", "Elevation", "m", 0.1, 2000.0, "terrain", [1100.0, 2900.0]),
    "pattern": ("continuous", "Level and tiles", None, 0.01, 0.0, "viridis", [-1.0, 20.0]),
}


class GiantScene:
    """A local HTTP server for a 1,000 km x 1,000 km scene at 1 cm, made on request (see :func:`giant_scene_server`).

    Use it as a context manager, or call :meth:`close` when done.
    """

    def __init__(self, port: int = 0) -> None:
        """Start serving on ``127.0.0.1`` (port 0 = any free port) in a background thread."""
        self.grid = Grid(
            GIANT_CRS,
            (GIANT_CELL, 0.0, GIANT_CORNER[0], 0.0, -GIANT_CELL, GIANT_CORNER[1]),
            (GIANT_CELLS, GIANT_CELLS),
        )
        self.shapes = level_shapes(self.grid.shape)
        self.documents = self._documents()
        scene = self

        class Handler(_GiantSceneRequests):
            giant = scene

        self._server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    @property
    def url(self) -> str:
        """The scene's address, e.g. ``http://127.0.0.1:53211``."""
        return f"http://127.0.0.1:{self._server.server_address[1]}"

    def close(self) -> None:
        """Stop the server."""
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()

    def __enter__(self) -> "GiantScene":
        """Use the scene in a ``with`` block."""
        return self

    def __exit__(self, *details: object) -> None:
        """Stop the server at the end of a ``with`` block."""
        self.close()

    # ---- what the scene holds
    def tile(self, key: str, level: int, tile_row: int, tile_col: int) -> NDArray[np.int16]:
        """Make one 256 x 256 tile's int16 codes (cells beyond the level's edge are no data)."""
        rows, cols = self.shapes[level]
        cell = GIANT_CELL * 2**level
        row_numbers = tile_row * TILE_SIZE + np.arange(TILE_SIZE)
        col_numbers = tile_col * TILE_SIZE + np.arange(TILE_SIZE)
        kind, _, _, scale, offset, _, _ = GIANT_LAYERS[key]
        if key == "base":
            # each wave is a product of a function of x and one of y, so a tile is a sum of outer products
            x = GIANT_CORNER[0] + (col_numbers + 0.5) * cell
            y = GIANT_CORNER[1] - (row_numbers + 0.5) * cell
            values = np.full((TILE_SIZE, TILE_SIZE), offset)
            for number, (wavelength, amplitude) in enumerate(TERRAIN_WAVES):
                if wavelength < 4 * cell:
                    break  # waves finer than this level's cells would only add noise
                along_x = np.sin(2 * math.pi * x / wavelength + number)
                along_y = np.cos(2 * math.pi * y / (1.3 * wavelength) + 2 * number)
                values = values + amplitude * along_y[:, np.newaxis] * along_x[np.newaxis, :]
        else:
            # the level, plus 0.5 on every other tile, with -1 along each tile's edges
            values = np.full((TILE_SIZE, TILE_SIZE), level + 0.5 * ((tile_row + tile_col) % 2))
            values[[0, -1], :] = -1.0
            values[:, [0, -1]] = -1.0
        outside = (row_numbers[:, np.newaxis] >= rows) | (col_numbers[np.newaxis, :] >= cols)
        values = np.where(outside, np.nan, values)
        return pack(values, scale, offset)

    def shard_layout(self, level: int, shard_row: int, shard_col: int) -> tuple[int, int] | None:
        """Give how many tile rows and columns a shard holds (they are stored row by row), or None for no shard."""
        rows, cols = self.shapes[level]
        tile_rows = math.ceil(rows / TILE_SIZE) - shard_row * GIANT_TILES_PER_SHARD
        tile_cols = math.ceil(cols / TILE_SIZE) - shard_col * GIANT_TILES_PER_SHARD
        if shard_row < 0 or shard_col < 0 or tile_rows <= 0 or tile_cols <= 0:
            return None
        return min(tile_rows, GIANT_TILES_PER_SHARD), min(tile_cols, GIANT_TILES_PER_SHARD)

    def shard_index(self, tile_rows: int, tile_cols: int) -> bytes:
        """Make a shard's index: (offset, nbytes) per tile in C order, then its crc32c."""
        entries = np.full((GIANT_TILES_PER_SHARD, GIANT_TILES_PER_SHARD, 2), EMPTY_ENTRY, dtype="<u8")
        positions = np.arange(tile_rows * tile_cols, dtype="<u8").reshape(tile_rows, tile_cols)
        entries[:tile_rows, :tile_cols, 0] = positions * TILE_BYTES
        entries[:tile_rows, :tile_cols, 1] = TILE_BYTES
        index = entries.tobytes()
        return index + int(google_crc32c.value(index)).to_bytes(4, "little")

    def shard_bytes(self, key: str, level: int, shard_row: int, shard_col: int, start: int, stop: int) -> bytes:
        """Make bytes ``start`` to ``stop`` of a shard file (only the tiles they touch are made)."""
        layout = self.shard_layout(level, shard_row, shard_col)
        if layout is None:
            return b""
        tile_rows, tile_cols = layout
        tiles_length = tile_rows * tile_cols * TILE_BYTES
        parts = []
        position = start
        while position < stop:
            if position >= tiles_length:
                index = self.shard_index(tile_rows, tile_cols)
                parts.append(index[position - tiles_length : stop - tiles_length])
                break
            slot = position // TILE_BYTES
            tile = self.tile(
                key,
                level,
                shard_row * GIANT_TILES_PER_SHARD + slot // tile_cols,
                shard_col * GIANT_TILES_PER_SHARD + slot % tile_cols,
            )
            encoded = gzip.compress(tile.astype("<i2").tobytes(), compresslevel=0, mtime=0)
            part = encoded[position - slot * TILE_BYTES : min(stop - slot * TILE_BYTES, TILE_BYTES)]
            parts.append(part)
            position += len(part)
        return b"".join(parts)

    def shard_length(self, level: int, shard_row: int, shard_col: int) -> int | None:
        """Give a shard file's length in bytes, or None for no shard."""
        layout = self.shard_layout(level, shard_row, shard_col)
        if layout is None:
            return None
        return layout[0] * layout[1] * TILE_BYTES + INDEX_BYTES

    def _documents(self) -> dict[str, bytes]:
        """Make the small files: zarrscape.json and the Zarr metadata (each array's from zarr-python itself)."""
        documents: dict[str, bytes] = {}
        group = json.dumps({"zarr_format": 3, "node_type": "group", "attributes": {}}).encode()
        documents["zarr.json"] = group
        layers = []
        for key, (kind, label, units, scale, offset, colormap, colour_range) in GIANT_LAYERS.items():
            documents[f"{key}/zarr.json"] = group
            levels = []
            for number, shape in enumerate(self.shapes):
                cell = GIANT_CELL * 2**number
                array = zarr.create_array(
                    store=zarr.storage.MemoryStore(),
                    shape=shape,
                    dtype="int16",
                    chunks=(TILE_SIZE, TILE_SIZE),
                    shards=(GIANT_SHARD, GIANT_SHARD),
                    compressors=GzipCodec(level=0),
                    fill_value=NO_DATA,
                    dimension_names=(f"y{number}", f"x{number}"),
                    attributes={"scale_factor": scale, "add_offset": offset, "cell": cell},
                )
                metadata = array.metadata.to_buffer_dict(default_buffer_prototype())["zarr.json"].to_bytes()
                documents[f"{key}/{number}/zarr.json"] = metadata
                levels.append({"path": f"{key}/{number}", "cell": cell, "shape": list(shape)})
            layers.append(
                {
                    "key": key,
                    "name": key,
                    "date": None,
                    "kind": kind,
                    "label": label,
                    "units": units,
                    "scale_factor": scale,
                    "add_offset": offset,
                    "colormap": colormap,
                    "range": colour_range,
                    "stats": {"p2": colour_range[0], "p98": colour_range[1], "min": None, "max": None},
                    "classes": None,
                    "grid": self.grid.to_json(),
                    "factor_to_base": "1",
                    "recipe": {"source": "made on request by zarrscape.examples.giant_scene_server"},
                    "levels": levels,
                    "precise": None,
                }
            )
        grid_json = self.grid.to_json()
        description = {
            "zarrscape_format": FORMAT_VERSION,
            "build": "giant-scene",
            "title": "Giant test scene (1,000 km at 1 cm, made on request)",
            "crs": {"epsg": grid_json["epsg"], "wkt": grid_json["crs_wkt"]},
            "base": {"transform": list(self.grid.transform), "shape": list(self.grid.shape), "grid": grid_json},
            "ground": "base",
            "tile_size": TILE_SIZE,
            "tiles_per_shard": GIANT_TILES_PER_SHARD,
            "compression_level": 0,
            "layers": layers,
        }
        documents[DESCRIPTION_FILE] = json.dumps(description, indent=1, allow_nan=False).encode()
        return documents


class _GiantSceneRequests(BaseHTTPRequestHandler):
    """Answers requests for the giant scene's files, with HTTP range requests (as cloud storage does)."""

    giant: GiantScene

    def do_GET(self) -> None:  # noqa: N802 (the name http.server calls)
        """Send a file, or the requested range of it."""
        self._answer(send_body=True)

    def do_HEAD(self) -> None:  # noqa: N802 (the name http.server calls)
        """Send a file's headers only."""
        self._answer(send_body=False)

    def do_OPTIONS(self) -> None:  # noqa: N802 (the name http.server calls)
        """Allow a browser on another address to ask for ranges."""
        self.send_response(204)
        self._shared_headers()
        self.send_header("Access-Control-Allow-Methods", "GET, HEAD, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Range")
        self.end_headers()

    def log_message(self, format: str, *arguments: object) -> None:  # noqa: A002 (http.server's name)
        """Stay quiet (no line per request)."""

    def _answer(self, send_body: bool) -> None:
        """Find the file, apply any range, and send it."""
        path = self.path.split("?")[0].strip("/")
        document = self.giant.documents.get(path)
        shard = _parse_shard(path, self.giant)
        make_bytes: Callable[[int, int], bytes]
        if document is not None:
            length = len(document)
            make_bytes = _slicer(document)
        elif shard is not None:
            key, level, shard_row, shard_col = shard
            shard_length = self.giant.shard_length(level, shard_row, shard_col)
            if shard_length is None:
                self._not_found()
                return
            length = shard_length
            make_bytes = functools.partial(self.giant.shard_bytes, key, level, shard_row, shard_col)
        else:
            self._not_found()
            return
        wanted = _parse_range(self.headers.get("Range"), length)
        if wanted is None:
            self.send_response(416)
            self._shared_headers()
            self.send_header("Content-Range", f"bytes */{length}")
            self.end_headers()
            return
        start, stop = wanted
        partial = self.headers.get("Range") is not None
        self.send_response(206 if partial else 200)
        self._shared_headers()
        self.send_header("Content-Type", "application/json" if path.endswith(".json") else "application/octet-stream")
        self.send_header("Content-Length", str(stop - start))
        if partial:
            self.send_header("Content-Range", f"bytes {start}-{stop - 1}/{length}")
        self.end_headers()
        if send_body:
            self.wfile.write(make_bytes(start, stop))

    def _shared_headers(self) -> None:
        """Headers every answer has: byte ranges, and access for pages served from another address."""
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Expose-Headers", "Content-Range, Content-Length, Accept-Ranges")

    def _not_found(self) -> None:
        """Answer 404 (a missing shard means no data, as in a real store)."""
        self.send_response(404)
        self._shared_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()


def giant_scene_server(port: int = 0) -> GiantScene:
    """Serve a 1,000 km x 1,000 km scene at 1 cm, made on request: a test tool for the viewer's tile engine.

    The scene is 100,000,000 cells on a side with 20 pyramid levels, far too big to store; every tile is made when
    it is asked for, from its level and position. It is served in the exact store format (``zarrscape.json``, Zarr
    metadata, sharding indexes and gzip tiles, with HTTP range requests). Two layers: ``base`` (terrain: waves from
    200 km down to 5 cm, so every zoom level has detail) and ``pattern`` (each tile shows its level, with every other
    tile raised by 0.5 and its edges at -1, so tile placement can be checked).

    Parameters
    ----------
    port : int, default 0
        The port on 127.0.0.1; 0 picks a free one.

    Returns
    -------
    GiantScene
        The running server: ``.url`` is its address; ``.close()`` (or a ``with`` block) stops it.
    """
    return GiantScene(port)


def _slicer(document: bytes) -> Callable[[int, int], bytes]:
    """Make a function giving bytes ``start`` to ``stop`` of a document."""

    def part(start: int, stop: int) -> bytes:
        return document[start:stop]

    return part


def _parse_shard(path: str, giant: GiantScene) -> tuple[str, int, int, int] | None:
    """Read a shard path ``<layer>/<level>/c/<row>/<col>``; None for anything else."""
    parts = path.split("/")
    if len(parts) != 5 or parts[0] not in GIANT_LAYERS or parts[2] != "c":
        return None
    if not all(part.isdigit() for part in (parts[1], parts[3], parts[4])):
        return None
    level = int(parts[1])
    if level >= len(giant.shapes):
        return None
    return parts[0], level, int(parts[3]), int(parts[4])


def _parse_range(header: str | None, length: int) -> tuple[int, int] | None:
    """Read one HTTP byte range (``bytes=a-b``, ``bytes=a-`` or ``bytes=-n``) as (start, stop); None if invalid."""
    if header is None:
        return 0, length
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", header.strip())
    if match is None or (not match.group(1) and not match.group(2)):
        return None
    if not match.group(1):
        return max(0, length - int(match.group(2))), length
    start = int(match.group(1))
    stop = min(int(match.group(2)) + 1, length) if match.group(2) else length
    if start >= length or stop <= start:
        return None
    return start, stop


# ---------------------------------------------------------------------- Banner Summit, Idaho
# a small bundle of public data, attached to a GitHub Release (PLAN D27); its README lists the sources and citations
BANNER_RELEASE = "https://github.com/AnantGahlaut/snow-depth-agu2026/releases/download/banner-summit-data-v1/"
BANNER_FILES = {
    "banner_summit_dem_3m_dm.tif": "49fce9a2df70a55a5f13feeec277125f7d65ba8c6b6d30e4b46556166dfd4862",
    "banner_summit_snow_depth_2021-03-15_3m_mm.tif": "89f856e84ebb756c0e0e8d347324100291633c43938226beaf06bfd918607284",
    "banner_summit_landsat8_2021-03-16_30m.tif": "01e6ce056e4c613a2440372bc4ff977d861e5f20de3dfb4faf206e19cfdd28a6",
    "banner_summit_naip_2021_nir_3m.tif": "660f1ac71e3c7bf8b6a04e31cb0569712a409ea83ddd365a1f176c0aecff3bf9",
    "banner_summit_naip_2021_rgb_3m.tif": "8ef8580cc2023bb5e079f04782daf54872993225fddaa4c7bd8427c3c971015e",
}
BANNER_FOLDER = "banner_summit_v1"
# Sentinel-2, 14 March 2021 (one day before the LiDAR flight), read straight from the public archive on AWS
BANNER_SENTINEL_2 = (
    "https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/11/T/PK/2021/3/S2A_11TPK_20210314_1_L2A/"
)
BANNER_SNOW_LEVELS = [3, 6, 15, 30, 60, 99]  # the AGU page's levels for the 3 m LiDAR
LANDSAT_SCALE = 0.0000275  # Landsat Collection 2 surface reflectance = value x scale + offset
LANDSAT_OFFSET = -0.2
SENTINEL_SCALE = 0.0001  # Sentinel-2 L2A surface reflectance = value x scale (2021 scenes have no offset)


def banner_summit(
    path: str | Path,
    *,
    data_folder: str | Path | None = None,
    sentinel: bool = True,
    overwrite: bool = False,
    workers: int | None = None,
) -> Store:
    """Build Banner Summit, Idaho: LiDAR terrain and snow depth with satellite snow maps (PLAN D27, D28).

    Layers:

    - ``base``: bare-earth elevation from airborne LiDAR, 3 m;
    - ``snow_depth@2021-03-15``: LiDAR snow depth, 3 m, with levels 3 / 6 / 15 / 30 / 60 / 99 m;
    - ``snow_index_landsat8@2021-03-16``: the normalised difference snow index (NDSI), 30 m;
    - ``near_infrared_naip``: NAIP aerial near-infrared, September 2021, 3 m;
    - with ``sentinel``: ``snow_index_sentinel2@2021-03-14`` and ``near_infrared_sentinel2@2021-03-14``, 9 m.

    The bundle (about 90 MB) is downloaded once into zarrscape's cache folder (see :func:`download_banner_data`);
    Sentinel-2 is read from the public archive on AWS, only the window over Banner.

    Parameters
    ----------
    path : str or Path
        Where to write the store.
    data_folder : str or Path, optional
        A folder that already holds the bundle's files; default: download them (once).
    sentinel : bool, default True
        Add the Sentinel-2 layers (needs the internet).
    overwrite : bool, default False
        Replace an existing store at ``path``.
    workers : int, optional
        As in :meth:`zarrscape.Store.add_layer`.

    Returns
    -------
    Store
    """
    folder = Path(data_folder) if data_folder is not None else download_banner_data()
    store = Store.create(
        path,
        folder / "banner_summit_dem_3m_dm.tif",
        title="Banner Summit, Idaho",
        label="Elevation (LiDAR)",
        # the files hold whole decimetres and millimetres, which the display tiles keep exactly: no copy needed
        precise=False,
        overwrite=overwrite,
        workers=workers,
    )
    store.add_layer(
        "snow_depth",
        folder / "banner_summit_snow_depth_2021-03-15_3m_mm.tif",
        date="2021-03-15",
        scale=0.001,
        units="m",
        precision=0.001,
        levels=BANNER_SNOW_LEVELS,
        label="Snow depth (LiDAR)",
        precise=False,
        workers=workers,
    )
    landsat = folder / "banner_summit_landsat8_2021-03-16_30m.tif"
    snow_index, grid = _snow_index(store.grid, (landsat, 2), (landsat, 5), LANDSAT_SCALE, LANDSAT_OFFSET)
    _add_snow_index(store, "snow_index_landsat8", "2021-03-16", "Snow index (Landsat 8)", snow_index, grid, workers)
    store.add_layer(
        "near_infrared_naip",
        folder / "banner_summit_naip_2021_nir_3m.tif",
        units="0-255",
        precision=1,
        colormap="greys",
        label="Near-infrared (NAIP, Sep 2021)",
        precise=False,
        workers=workers,
    )
    if sentinel:
        snow_index, grid = _snow_index(
            store.grid, (BANNER_SENTINEL_2 + "B03.tif", 1), (BANNER_SENTINEL_2 + "B11.tif", 1), SENTINEL_SCALE, 0.0
        )
        _add_snow_index(
            store, "snow_index_sentinel2", "2021-03-14", "Snow index (Sentinel-2)", snow_index, grid, workers
        )
        store.add_layer(
            "near_infrared_sentinel2",
            BANNER_SENTINEL_2 + "B08.tif",
            date="2021-03-14",
            resolution="native",
            scale=SENTINEL_SCALE,
            units="reflectance",
            precision=0.0001,
            colormap="greys",
            label="Near-infrared (Sentinel-2)",
            precise=False,
            workers=workers,
        )
    return store


def _snow_index(
    base: Grid,
    green: tuple[str | Path, int],
    shortwave_infrared: tuple[str | Path, int],
    scale: float,
    offset: float,
) -> tuple[NDArray[np.float64], Grid]:
    """Compute the snow index NDSI = (green - SWIR) / (green + SWIR) of reflectances, on the base at its "native" cells.

    Snow is bright in green and dark in shortwave infrared, so NDSI above about 0.4 means snow. Cells where either
    reflectance isn't positive have no index.
    """
    rasters = [open_file(source, band=band) for source, band in (green, shortwave_infrared)]
    try:
        grid, _ = layer_grid(rasters[0], base, resolution="native")
        # averaged onto the grid: no data (0 in these files) becomes NaN
        reflectances = [MappedRaster(raster, grid, "average")[:, :] * scale + offset for raster in rasters]
    finally:
        for raster in rasters:
            raster.close()
    green_reflectance, infrared_reflectance = reflectances
    # only where both reflectances are positive (very dark cells can come out slightly below 0): then it is -1 to 1
    measurable = (green_reflectance > 0) & (infrared_reflectance > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = (green_reflectance - infrared_reflectance) / (green_reflectance + infrared_reflectance)
    snow_index = np.where(measurable, ratio, np.nan)
    return snow_index, grid


def _add_snow_index(
    store: Store, key: str, day: str, label: str, values: NDArray[np.float64], grid: Grid, workers: int | None
) -> None:
    """Add a snow-index layer on its own grid (which already lines up with the base)."""
    store.add_layer(
        key,
        (values, grid),
        date=day,
        resolution="native",
        units="NDSI",
        precision=0.001,
        range=(-1.0, 1.0),
        colormap="greys",
        label=label,
        precise=False,
        workers=workers,
    )


def download_banner_data(cache: str | Path | None = None) -> Path:
    """Download the Banner Summit bundle once (about 90 MB) and return its folder.

    Files already there with the right SHA-256 checksum are kept, so this is quick after the first time. Each file
    is downloaded to a ``.part`` file and renamed only once its checksum matches.

    Parameters
    ----------
    cache : str or Path, optional
        Where to keep it; default: the ``ZARRSCAPE_CACHE`` environment variable, else the system's cache folder.

    Raises
    ------
    ValueError
        If a downloaded file doesn't match its checksum.
    """
    folder = (Path(cache) if cache is not None else cache_folder()) / BANNER_FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    opener = urllib.request.build_opener()
    for name, checksum in BANNER_FILES.items():
        target = folder / name
        if target.is_file() and _sha256(target) == checksum:
            continue
        partial = target.with_name(name + ".part")
        request = urllib.request.Request(BANNER_RELEASE + name, headers={"User-Agent": f"zarrscape/{__version__}"})
        with opener.open(request, timeout=60) as answer, partial.open("wb") as file:
            shutil.copyfileobj(answer, file, length=1 << 20)
        if _sha256(partial) != checksum:
            partial.unlink()
            raise ValueError(f"{name} from {BANNER_RELEASE} doesn't match its checksum; try again")
        os.replace(partial, target)
    return folder


def cache_folder() -> Path:
    """Find zarrscape's cache folder: ``ZARRSCAPE_CACHE`` if set, else the system's usual place for caches."""
    chosen = os.environ.get("ZARRSCAPE_CACHE")
    if chosen:
        return Path(chosen)
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "zarrscape" / "Cache"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "zarrscape"
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "zarrscape"


def _sha256(path: Path) -> str:
    """Compute a file's SHA-256 checksum."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()
