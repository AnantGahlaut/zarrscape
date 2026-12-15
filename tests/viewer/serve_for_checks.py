"""Serve what the viewer checks need, and say what the tiles should hold (run by the check_*.js scripts).

Starts the giant test scene and a small store (terrain, a layer with explicit levels, a band layer), and the viewer
for each; with ``--synthetic`` also the synthetic example site. Prints one line of JSON (the addresses and, for a few
tiles, what Python reads there), then serves until its input closes.
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import zarr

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
    """A 700 x 600 store: terrain, snow with explicit levels, a 3-band image."""
    rows, cols = np.mgrid[0:700, 0:600]
    grid = Grid(32611, (10.0, 0.0, 600000.0, 0.0, -10.0, 5000000.0), (700, 600))
    terrain = 2000.0 + 300.0 * np.sin(cols / 90.0) * np.cos(rows / 70.0)
    terrain[650:, 550:] = np.nan
    store = zs.Store.create(Path(folder) / "small.zarr", base=(terrain, grid), title="Viewer check", tiles_per_shard=2)
    store.add_layer("snow", (np.where(terrain > 2100, 1.5, 0.2), grid), levels=[10, 30, 50])
    bands = [(1000.0 + rows, grid), (2000.0 + cols, grid), (3000.0 + rows + cols, grid)]
    store.add_layer("image", bands, kind="bands", band_names=["red", "green", "blue"])
    return store


def main():
    folder = tempfile.mkdtemp()
    store = small_store(folder)
    giant = giant_scene_server()
    viewers = {"giant": zs.serve(giant.url)}
    if "--synthetic" in sys.argv:
        viewers["synthetic"] = zs.serve(synthetic(Path(folder) / "synthetic.zarr"))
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
        views = {name: viewer.view_url for name, viewer in viewers.items()}
        line = json.dumps({"giant": giant.url, "store": served.store_url, "views": views, "expected": expected})
        sys.stdout.write(line + "\n")
        sys.stdout.flush()
        sys.stdin.read()  # serve until the check closes our input
    for name, viewer in viewers.items():
        if name != "store":
            viewer.close()
    giant.close()


if __name__ == "__main__":
    main()
