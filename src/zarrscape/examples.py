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
import tempfile
import threading
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import google_crc32c
import numpy as np
import rasterio.errors
import zarr
from numpy.typing import NDArray
from zarr.codecs import GzipCodec
from zarr.core.buffer import default_buffer_prototype

from zarrscape import __version__
from zarrscape.grid import Grid
from zarrscape.kinds import kind_info
from zarrscape.pyramid import NO_DATA, TILE_SIZE, level_shapes, pack
from zarrscape.readers import MappedRaster, choose_resampling, layer_grid, open_file, source_cell
from zarrscape.store import DESCRIPTION_FILE, FORMAT_VERSION, Store

# the synthetic site: made up, at real UTM 11N coordinates in the mountains of central Idaho
SYNTHETIC_CRS = 32611
SYNTHETIC_CELL = 2.0
SYNTHETIC_CELLS = 2000  # per side: 4 km at 2 m
SYNTHETIC_CORNER = (600000.0, 4904000.0)  # top-left (x, y)
SYNTHETIC_DATES = ("2021-01-15", "2021-02-15", "2021-03-15")
SYNTHETIC_SEED = 2026
SNOW_STEP = 0.01  # store snow to the centimetre: plenty for a demo, and the tiles compress well
# a small lake at the flattest place: the water's radius and the radius of its shore (m)
LAKE_RADII = (180.0, 420.0)
# the made-up values are kept to 1/1024 m (about 1 mm): exact in binary, so the full-precision copies compress well
VALUE_GRAIN = 1 / 1024
# March snow depth (m): a base, more higher up and on north-facing slopes, less on steep ground
SNOW_BASE = 0.4
SNOW_PER_HEIGHT_SHARE = 2.0  # from the lowest to the highest ground
SNOW_NORTH_FACING = 1.35  # times northness x sin(slope): about +-1 m on steep north / south faces
SNOW_LOST_ON_STEEP = 0.8  # times (slope / 90 degrees) squared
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
    observed) and ``landcover`` (5 classes). The terrain and the March snow keep full-precision copies (PLAN D26).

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

    Examples
    --------
    >>> import tempfile
    >>> site = synthetic(tempfile.mkdtemp() + "/site.zarr")  # doctest: +SKIP
    >>> [layer["key"] for layer in site.layers][:2]  # doctest: +SKIP
    ['base', 'snow@2021-01-15']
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
        "landcover",
        land_cover,
        kind="categorical",
        classes=LAND_COVER,
        label="Land cover",
        precise=False,
        workers=workers,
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
        # a round hill is the product of a bump across and a bump down: cheap to make
        across = np.exp(-((x - peak_x) ** 2) / (2 * width**2))
        down = np.exp(-((y - peak_y) ** 2) / (2 * width**2))
        heights = heights + height * (down * across)
    roughness = _smooth(random.normal(0.0, 1.0, (SYNTHETIC_CELLS, SYNTHETIC_CELLS)), radius=12)
    heights = heights + 1.5 * roughness / roughness.std()
    # a lake just below the lowest ground around it; its shore rises smoothly to the terrain, so the ground only
    # ever goes up from the water (no walls)
    water_radius, shore_radius = LAKE_RADII
    lake_x, lake_y = _flattest_place(heights, shore_radius)
    distance = np.hypot(x - lake_x, y - lake_y)
    near = distance < shore_radius
    lake_level = float(heights[near].min()) - 2.0
    share = np.clip((distance - water_radius) / (shore_radius - water_radius), 0.0, 1.0)
    share = share * share * (3 - 2 * share)  # a smooth step: flat at the water, flat where it meets the terrain
    heights = np.where(near, lake_level + (heights - lake_level) * share, heights)
    water = distance < water_radius
    terrain: NDArray[np.float32] = _to_grain(heights)
    return terrain, water


def _flattest_place(heights: NDArray[np.float64], radius: float) -> tuple[float, float]:
    """Find the flattest place: the centre (x, y from the top-left corner, in m) of the least varied square.

    The square has side 2 x ``radius``; a lake there has a gentle shore.
    """
    every = 4  # look at every 4th cell: plenty to compare places
    coarse = heights[::every, ::every]
    half = int(radius / (SYNTHETIC_CELL * every))
    best_spread = math.inf
    best_centre = (0, 0)
    for row in range(half, coarse.shape[0] - half, half // 2):
        for col in range(half, coarse.shape[1] - half, half // 2):
            square = coarse[row - half : row + half, col - half : col + half]
            spread = float(square.max() - square.min())
            if spread < best_spread:
                best_spread = spread
                best_centre = (row, col)
    row, col = best_centre
    return (col * every + 0.5) * SYNTHETIC_CELL, (row * every + 0.5) * SYNTHETIC_CELL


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
    march = (
        SNOW_BASE
        + SNOW_PER_HEIGHT_SHARE * height_share
        + SNOW_NORTH_FACING * northness * np.sin(slope)
        - SNOW_LOST_ON_STEEP * (slope / (math.pi / 2)) ** 2
    )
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
    smoothed = np.asarray(values, dtype=np.float64)
    for axis in (0, 1):
        smoothed = np.moveaxis(_smooth_along_first_axis(np.moveaxis(smoothed, axis, 0), radius), 0, axis)
    return np.ascontiguousarray(smoothed)


def _smooth_along_first_axis(values: NDArray[np.float64], radius: int) -> NDArray[np.float64]:
    """Average each cell with the cells within ``radius`` places before and after it along the first axis."""
    size = values.shape[0]
    totals = np.zeros((size + 1, *values.shape[1:]))
    np.cumsum(values, axis=0, out=totals[1:])
    averaged = np.empty(values.shape)
    window = 2 * radius + 1
    # away from the edges every window is whole: one subtraction of running totals
    averaged[radius : size - radius] = (totals[window:] - totals[: size + 1 - window]) / window
    for position in [*range(radius), *range(size - radius, size)]:
        upper = min(position + radius + 1, size)
        lower = max(position - radius, 0)
        averaged[position] = (totals[upper] - totals[lower]) / (upper - lower)
    return averaged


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
# each wave half as high as the one before, so even the 5 cm waves (10 cm high) are 5 storage steps tall
TERRAIN_WAVES = tuple((200_000.0 / 4**number, 200.0 * 0.5**number) for number in range(12))
GIANT_LAYERS = {
    # each layer: its kind, label, units, int16 scale and offset, colour map and colour range
    "base": ("terrain", "Elevation", "m", 0.02, 2000.0, "terrain", [1600.0, 2400.0]),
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
                # waves fade out smoothly as they become too fine for this level's cells (as an average would
                # smooth them), so a tile and its finer children look alike
                fade = min(1.0, max(0.0, (wavelength / cell - 2.0) / 6.0))
                if fade == 0.0:
                    break
                along_x = np.sin(2 * math.pi * x / wavelength + number)
                along_y = np.cos(2 * math.pi * y / (1.3 * wavelength) + 2 * number)
                values = values + fade * amplitude * along_y[:, np.newaxis] * along_x[np.newaxis, :]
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
        return b"".join(self.shard_parts(key, level, shard_row, shard_col, start, stop))

    def shard_parts(
        self, key: str, level: int, shard_row: int, shard_col: int, start: int, stop: int
    ) -> Iterator[bytes]:
        """Make bytes ``start`` to ``stop`` of a shard file one tile at a time (a whole shard is hundreds of MB)."""
        layout = self.shard_layout(level, shard_row, shard_col)
        if layout is None:
            return
        tile_rows, tile_cols = layout
        tiles_length = tile_rows * tile_cols * TILE_BYTES
        position = start
        while position < stop:
            if position >= tiles_length:
                index = self.shard_index(tile_rows, tile_cols)
                yield index[position - tiles_length : stop - tiles_length]
                return
            slot = position // TILE_BYTES
            tile = self.tile(
                key,
                level,
                shard_row * GIANT_TILES_PER_SHARD + slot // tile_cols,
                shard_col * GIANT_TILES_PER_SHARD + slot % tile_cols,
            )
            encoded = gzip.compress(tile.astype("<i2").tobytes(), compresslevel=0, mtime=0)
            part = encoded[position - slot * TILE_BYTES : min(stop - slot * TILE_BYTES, TILE_BYTES)]
            yield part
            position += len(part)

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
                    "stats": {
                        "p2": colour_range[0],
                        "p98": colour_range[1],
                        "min": None,
                        "max": None,
                        "valid_fraction": 1.0,
                    },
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
    protocol_version = "HTTP/1.1"  # keeps connections open between requests, as a viewer wants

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
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, format: str, *arguments: object) -> None:  # noqa: A002 (http.server's name)
        """Stay quiet (no line per request)."""

    def _answer(self, send_body: bool) -> None:
        """Find the file, apply any range, and send it."""
        path = self.path.split("?")[0].strip("/")
        document = self.giant.documents.get(path)
        shard = _parse_shard(path, self.giant)
        make_parts: Callable[[int, int], Iterator[bytes]]
        if document is not None:
            length = len(document)
            make_parts = _slicer(document)
        elif shard is not None:
            key, level, shard_row, shard_col = shard
            shard_length = self.giant.shard_length(level, shard_row, shard_col)
            if shard_length is None:
                self._not_found()
                return
            length = shard_length
            make_parts = functools.partial(self.giant.shard_parts, key, level, shard_row, shard_col)
        else:
            self._not_found()
            return
        wanted = _parse_range(self.headers.get("Range"), length)
        if wanted is None:
            self.send_response(416)
            self._shared_headers()
            self.send_header("Content-Range", f"bytes */{length}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        start, stop, partial = wanted
        self.send_response(206 if partial else 200)
        self._shared_headers()
        self.send_header("Content-Type", "application/json" if path.endswith(".json") else "application/octet-stream")
        self.send_header("Content-Length", str(stop - start))
        if partial:
            self.send_header("Content-Range", f"bytes {start}-{stop - 1}/{length}")
        self.end_headers()
        if send_body:
            for part in make_parts(start, stop):
                self.wfile.write(part)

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
    200 km down to 5 cm, each fading in smoothly as the cells get fine enough, so every zoom level has detail) and
    ``pattern`` (each tile shows its level, with every other tile raised by 0.5 and its edges at -1, so tile
    placement can be checked).

    Parameters
    ----------
    port : int, default 0
        The port on 127.0.0.1; 0 picks a free one.

    Returns
    -------
    GiantScene
        The running server: ``.url`` is its address; ``.close()`` (or a ``with`` block) stops it.

    Examples
    --------
    >>> with giant_scene_server() as scene:
    ...     len(scene.shapes), scene.url.startswith("http://127.0.0.1:")
    (20, True)
    """
    return GiantScene(port)


def _slicer(document: bytes) -> Callable[[int, int], Iterator[bytes]]:
    """Make a function giving bytes ``start`` to ``stop`` of a document (as one part)."""

    def parts(start: int, stop: int) -> Iterator[bytes]:
        yield document[start:stop]

    return parts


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


def _parse_range(header: str | None, length: int) -> tuple[int, int, bool] | None:
    """Read an HTTP Range header as (start, stop, is it a range), or None when the range can't be met (416).

    One byte range (``bytes=a-b``, ``bytes=a-`` or ``bytes=-n``) is served; any other header (several ranges, or
    one that doesn't parse) is ignored and the whole file is sent, as HTTP allows and S3 does.

    Examples
    --------
    >>> _parse_range("bytes=-10", 100), _parse_range("bytes=5-", 100), _parse_range("pages=1", 100)
    ((90, 100, True), (5, 100, True), (0, 100, False))
    """
    if header is None:
        return 0, length, False
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", header.strip())
    if match is None or not (match.group(1) or match.group(2)):
        return 0, length, False
    if not match.group(1):
        suffix = int(match.group(2))
        return None if suffix == 0 else (max(0, length - suffix), length, True)
    start = int(match.group(1))
    if match.group(2) and int(match.group(2)) < start:
        return 0, length, False
    if start >= length:
        return None
    stop = min(int(match.group(2)) + 1, length) if match.group(2) else length
    return start, stop, True


# ---------------------------------------------------------------------- Banner Summit, Idaho
# a small bundle of public data, attached to a GitHub Release (PLAN D27); its README lists the sources and citations
BANNER_RELEASE = "https://github.com/AnantGahlaut/snow-depth-agu2026/releases/download/banner-summit-data-v1/"
BANNER_FILES = {
    "banner_summit_dem_3m_dm.tif": "49fce9a2df70a55a5f13feeec277125f7d65ba8c6b6d30e4b46556166dfd4862",
    "banner_summit_snow_depth_2021-03-15_3m_mm.tif": "89f856e84ebb756c0e0e8d347324100291633c43938226beaf06bfd918607284",
    "banner_summit_landsat8_2021-03-16_30m.tif": "01e6ce056e4c613a2440372bc4ff977d861e5f20de3dfb4faf206e19cfdd28a6",
    "banner_summit_naip_2021_nir_3m.tif": "1fc118169f95667acf030148325989206f3eb11bf07c873e6a2d6453dba677be",
}  # the bundle's true-colour NAIP file is for 0.2's RGB layers, so it isn't downloaded yet
BANNER_FOLDER = "banner_summit_v1"
BANNER_TITLE = "Banner Summit, Idaho"
# Sentinel-2, 14 March 2021 (one day before the LiDAR flight), read straight from the public archive on AWS
BANNER_SENTINEL_2 = (
    "https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/11/T/PK/2021/3/S2A_11TPK_20210314_1_L2A/"
)
BANNER_SNOW_LEVELS = [3, 6, 15, 30, 60, 99]  # the AGU page's levels for the 3 m LiDAR
LANDSAT_SCALE = 0.0000275  # Landsat Collection 2 surface reflectance = value x scale + offset
LANDSAT_OFFSET = -0.2
# Sentinel-2 L2A surface reflectance = value x scale: the archive's copy of this scene already has the -0.1 offset
# of newer processing applied (over snow its shortwave infrared values are mostly below 1,000)
SENTINEL_SCALE = 0.0001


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

    The bundle's files (about 90 MB) are downloaded once into zarrscape's cache folder (see
    :func:`download_banner_data`); Sentinel-2 is read from the public archive on AWS, only the window over Banner.

    Parameters
    ----------
    path : str or Path
        Where to write the store.
    data_folder : str or Path, optional
        A folder that already holds the bundle's files; default: download them (once).
    sentinel : bool, default True
        Add the Sentinel-2 layers (needs the internet; checked before anything is built).
    overwrite : bool, default False
        Replace an existing store at ``path``. Without it, a Banner store built part-way (e.g. stopped by the
        internet) is finished; anything else at ``path`` is an error.
    workers : int, optional
        As in :meth:`zarrscape.Store.add_layer`.

    Returns
    -------
    Store

    Raises
    ------
    ValueError
        If Sentinel-2 or the bundle can't be downloaded (with what to do), or ``path`` holds something else.

    Examples
    --------
    The first run downloads about 90 MB:

    >>> banner = banner_summit("banner.zarr")  # doctest: +SKIP
    >>> banner.describe()  # doctest: +SKIP
    """
    store = _unfinished_banner(Path(path)) if not overwrite else None
    if sentinel:
        _check_sentinel()
    folder = Path(data_folder) if data_folder is not None else download_banner_data()
    if store is None:
        store = Store.create(
            path,
            folder / "banner_summit_dem_3m_dm.tif",
            title=BANNER_TITLE,
            label="Elevation (LiDAR)",
            # the files hold whole decimetres and millimetres, which the display tiles keep exactly: no copy needed
            precise=False,
            overwrite=overwrite,
            workers=workers,
        )
    built = {layer["key"] for layer in store.layers}
    if "snow_depth@2021-03-15" not in built:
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
    if "snow_index_landsat8@2021-03-16" not in built:
        landsat = folder / "banner_summit_landsat8_2021-03-16_30m.tif"
        snow_index, grid = _snow_index(store.grid, (landsat, 2), (landsat, 5), LANDSAT_SCALE, LANDSAT_OFFSET)
        _add_snow_index(store, "snow_index_landsat8", "2021-03-16", "Snow index (Landsat 8)", snow_index, grid, workers)
    if "near_infrared_naip" not in built:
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
        try:
            _add_sentinel(store, built, workers)
        except rasterio.errors.RasterioIOError as error:
            raise ValueError(
                f"Sentinel-2 stopped answering part-way ({error}); every other layer is built: run banner_summit "
                "again to finish, or pass sentinel=False"
            ) from error
    return store


def _unfinished_banner(path: Path) -> Store | None:
    """Open a Banner store built part-way, to finish it; None when there is none (or it is something else)."""
    if not (path / DESCRIPTION_FILE).is_file():
        return None
    store = Store.open(path)
    finished_base = any(layer["key"] == "base" for layer in store.layers)
    if store.title != BANNER_TITLE or not finished_base:
        return None  # Store.create then finishes an unfinished base, or refuses to replace something else
    return store


def _check_sentinel() -> None:
    """Check Sentinel-2 can be read before anything is built.

    Raises
    ------
    ValueError
        If the archive can't be reached, suggesting ``sentinel=False``.
    """
    try:
        open_file(BANNER_SENTINEL_2 + "B03.tif").close()
    except rasterio.errors.RasterioIOError as error:
        raise ValueError(
            f"Sentinel-2 can't be read from {BANNER_SENTINEL_2} ({error}); check the internet connection, or pass "
            "sentinel=False to build Banner without it"
        ) from error


def _add_sentinel(store: Store, built: set[str], workers: int | None) -> None:
    """Add the Sentinel-2 snow index and near-infrared layers (whichever aren't built yet)."""
    if "snow_index_sentinel2@2021-03-14" not in built:
        snow_index, grid = _snow_index(
            store.grid, (BANNER_SENTINEL_2 + "B03.tif", 1), (BANNER_SENTINEL_2 + "B11.tif", 1), SENTINEL_SCALE, 0.0
        )
        _add_snow_index(
            store, "snow_index_sentinel2", "2021-03-14", "Snow index (Sentinel-2)", snow_index, grid, workers
        )
    if "near_infrared_sentinel2@2021-03-14" not in built:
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


def _snow_index(
    base: Grid,
    green: tuple[str | Path, int],
    shortwave_infrared: tuple[str | Path, int],
    scale: float,
    offset: float,
) -> tuple[NDArray[np.float64], Grid]:
    """Compute the snow index NDSI = (green - SWIR) / (green + SWIR) of reflectances, on the base at its "native" cells.

    Snow is bright in green and dark in shortwave infrared, so NDSI above about 0.4 means snow. Cells whose green
    reflectance isn't positive have no index. Each band is averaged onto the cells when they are coarser than the
    band's own, and interpolated (bilinear) when finer.
    """
    rasters = [open_file(source, band=band) for source, band in (green, shortwave_infrared)]
    try:
        grid, _ = layer_grid(rasters[0], base, resolution="native")
        reflectances = []
        for raster in rasters:
            # no data (0 in these files) becomes NaN
            method, _ = choose_resampling("auto", kind_info("continuous"), source_cell(raster, grid.crs), grid.cell[0])
            reflectances.append(MappedRaster(raster, grid, method)[:, :] * scale + offset)
    finally:
        for raster in rasters:
            raster.close()
    green_reflectance, infrared_reflectance = reflectances
    # over deep snow the shortwave infrared can come out a little below 0 (the index is then just over 1): keep those
    # cells, clipped to 1; only a green reflectance that isn't positive gives no index
    measurable = (green_reflectance > 0) & (green_reflectance + infrared_reflectance > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = (green_reflectance - infrared_reflectance) / (green_reflectance + infrared_reflectance)
    snow_index = np.where(measurable, np.clip(ratio, -1.0, 1.0), np.nan)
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
        If a file can't be downloaded or doesn't match its checksum.

    Examples
    --------
    >>> folder = download_banner_data()  # about 90 MB the first time  # doctest: +SKIP
    """
    folder = (Path(cache) if cache is not None else cache_folder()) / BANNER_FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    opener = urllib.request.build_opener()
    for name, checksum in BANNER_FILES.items():
        target = folder / name
        if target.is_file() and _sha256(target) == checksum:
            continue
        # each download has its own temporary file, so two at once never write into the same one
        handle, temporary_name = tempfile.mkstemp(dir=folder, prefix=name + ".", suffix=".part")
        temporary = Path(temporary_name)
        request = urllib.request.Request(BANNER_RELEASE + name, headers={"User-Agent": f"zarrscape/{__version__}"})
        try:
            with os.fdopen(handle, "wb") as file, opener.open(request, timeout=60) as answer:
                shutil.copyfileobj(answer, file, length=1 << 20)
            if _sha256(temporary) != checksum:
                raise ValueError(f"{name} from {BANNER_RELEASE} doesn't match its checksum; try again")
            try:
                os.replace(temporary, target)
            except PermissionError:
                # another download of the same file got there first (Windows won't replace a file in use)
                if not (target.is_file() and _sha256(target) == checksum):
                    raise
        except (urllib.error.URLError, TimeoutError) as error:
            raise ValueError(
                f"couldn't download {name} from {BANNER_RELEASE} ({error}); check the internet connection, or pass "
                "data_folder= with the files"
            ) from error
        finally:
            temporary.unlink(missing_ok=True)
    return folder


def cache_folder() -> Path:
    """Find zarrscape's cache folder: ``ZARRSCAPE_CACHE`` if set, else the system's usual place for caches.

    Examples
    --------
    >>> cache_folder().name in ("zarrscape", "Cache") or "ZARRSCAPE_CACHE" in os.environ
    True
    """
    chosen = _absolute_folder("ZARRSCAPE_CACHE")
    if chosen is not None:
        return chosen
    if sys.platform == "win32":
        local = _absolute_folder("LOCALAPPDATA") or Path.home() / "AppData" / "Local"
        return local / "zarrscape" / "Cache"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "zarrscape"
    return (_absolute_folder("XDG_CACHE_HOME") or Path.home() / ".cache") / "zarrscape"


def _absolute_folder(variable: str) -> Path | None:
    """Read a folder from an environment variable; None if it is unset, empty or relative (never the current folder)."""
    value = os.environ.get(variable, "")
    if not value or not Path(value).is_absolute():
        return None
    return Path(value)


def _sha256(path: Path) -> str:
    """Compute a file's SHA-256 checksum."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()
