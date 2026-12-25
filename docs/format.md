# The zarrscape store format (version 0.1)

A zarrscape store is a folder: a [Zarr v3](https://zarr-specs.readthedocs.io/en/latest/v3/core/index.html) group
whose arrays use the sharding codec. Any Zarr v3 reader (zarr-python 3, xarray) opens it. One small extra file,
`zarrscape.json`, describes everything the viewer needs, so the viewer reads that file and then only tiles.

This page is enough to read a store without zarrscape; the code under [Reading a tile by hand](#reading-a-tile-by-hand)
is run by the package's tests against a real store.

The format may still change before 1.0. zarrscape opens only stores of its own format version; after a change, a store is
built again from its sources.

## Layout

```
site.zarr/
  zarr.json                  the root group (with Zarr's consolidated metadata: every array, for Zarr readers)
  zarrscape.json             the description (below)
  base/                      the base layer: the grid every other layer lines up with
    zarr.json
    0/  1/  2/ ...           its levels: 0 the finest, each next one coarser
    precise/                 optional: level 0 in the source's own type (float32, float64, int64, ...)
  snow@2021-03-15/           a layer with a date: "<name>@<YYYY-MM-DD>"
  landcover/                 a layer without one: "<name>"
```

Each level is a Zarr array, `<layer>/<level>/`, with its metadata in `zarr.json` and its data in shard files under
`c/`. A folder starting with `_` (`_build/`, `_rebuild/`) holds a build in progress and is not part of the store.

## zarrscape.json

| Field | Meaning |
| --- | --- |
| `zarrscape_format` | `"0.1"`, this format. A reader refuses other versions. |
| `build` | Changes every time the store is written (`YYYYMMDD-HHMMSS.ffffff`); viewers add it to addresses so caches never mix two builds. |
| `title` | The store's title, or null. |
| `crs` | `epsg` (or null) and `wkt`: the store's projected CRS, in metres. |
| `base` | The base grid: `transform` (the GDAL / affine six numbers `a, b, c, d, e, f`: cell width, 0, west edge, 0, minus cell height, north edge), `shape` (`[rows, cols]`), `grid` (the same with the CRS), and `lonlat` (longitude and latitude at 17 x 17 points from the north-west to the south-east corner, row by row, for showing a place's coordinates). |
| `ground` | The key of the layer that is the 3D terrain, or null for a flat map. |
| `tile_size` | 256: tiles are 256 x 256 cells. |
| `tiles_per_shard` | The largest shard side, in tiles (each level gives its own, below). |
| `compression_level` | The gzip level of the tiles. |
| `layers` | The layers, base first (below). |

Each layer:

| Field | Meaning |
| --- | --- |
| `key` | Its folder: `name` or `name@YYYY-MM-DD`. |
| `name`, `date`, `label`, `units` | Its name, date (or null), what to call it, its units. |
| `kind` | `terrain`, `continuous`, `difference`, `coherence`, `fraction`, `phase`, `categorical` or `bands`. |
| `grid` | The layer's grid (`epsg`, `transform`, `shape`): it lines up with the base, its cell a whole multiple or fraction of the base's (`factor_to_base`, e.g. `"3"` or `"1/2"`). |
| `levels` | One entry per level: `path` (the array), `cell` (metres), `shape` (`[rows, cols]`), `tiles_per_shard`. Every level starts at the layer grid's north-west corner. |
| `scale_factor`, `add_offset` | How codes become values (below). Band layers keep these per band, in `bands`. |
| `precise` | null, or the full-precision copy of level 0: `path`, `dtype`, `cell`, `shape`, `tiles_per_shard`, `nodata` (an integer type's no-data value, or null). |
| `stats` | `min`, `max` (exact), `p2`, `p98` (2nd and 98th percentiles, from a sample), `valid_fraction` (cells with data). |
| `colormap`, `range` | The colour scale and the values at its two ends. |
| `classes` | Categorical layers: `[{value, name, color}]`. |
| `bands`, `views` | Band layers: one entry per band (`name`, `scale_factor`, `add_offset`, `stats`, `range`) and named ways to show them (`{"true colour": {"type": "rgb", "bands": ["red", "green", "blue"]}}`; types `band`, `normalized_difference`, `rgb`). |
| `recipe` | How it was built (its source and choices), so it can be rebuilt. |

## Arrays

- **Codes.** Every level is `int16`. A value is `code * scale_factor + add_offset`; the code `-32768` (the fill
  value) means no data. A level's `zarr.json` repeats `scale_factor`, `add_offset`, `_FillValue` (-32768) and
  `cell` in its attributes, so CF-aware readers such as xarray decode the values and mask no data themselves.
- **Band layers** keep a step per band: their levels' attributes hold `band_names`, `band_scale_factors` and
  `band_add_offsets` (the same as the layer's `bands` entries), and band `b`'s value is
  `code * band_scale_factors[b] + band_add_offsets[b]`. CF has no per-band scale, so xarray gives a band layer's
  codes (as floats, no data masked); decode them with those lists.
- **Shape and dimensions.** `[rows, cols]`, row 0 the northern edge, with dimension names `y<level>` and `x<level>`.
  A band layer's levels are `[bands, rows, cols]` (dimension names `band`, `y<level>`, `x<level>`).
- **Levels.** Level 0 is the layer's own cells. By default each next level has cells twice as wide; a layer can
  instead list its levels' cell sizes (e.g. 3, 6, 15, 30, 60 and 99 m). A level's value is the coarsening (mean,
  median, mode, ...) of the full-precision values beneath it, never of rounded codes. A level's grid is the layer's
  grid with the level's cell.
- **Precise copy.** `precise/` holds level 0 in the source's own type. Floating types use NaN for no data; integer
  types use the layer's `precise.nodata`, also written as the array's `_FillValue` (or have none: every value is
  data, zeros included).

## Shards and tiles

Every array has chunks (tiles) of 256 x 256 cells (`1 x 256 x 256` for band layers), stored with Zarr's
`sharding_indexed` codec: a shard file holds `tiles_per_shard x tiles_per_shard` tiles.

- **Shard file:** `<path>/c/<shard row>/<shard col>` (band layers: `<path>/c/<band>/<shard row>/<shard col>`), where
  shard row = tile row // `tiles_per_shard`. A shard with no data at all is not written: a missing shard means no
  data.
- **Tile bytes:** gzip of the 256 x 256 codes as little-endian int16 in row order (`bytes` then `gzip` codecs). Tiles
  at the right and bottom edges are full size; the part beyond the array's shape holds the fill value.
- **Index:** at the end of the shard. For each tile of the shard, in row order: `offset` and `nbytes`, each a
  little-endian uint64; then a 4-byte CRC32C checksum of those entries. An entry of `2**64 - 1` (both numbers) is a
  tile that isn't stored (all no data). The index is `tiles_per_shard ** 2 * 16 + 4` bytes long.

To read one tile over the web, fetch the index with an HTTP range request for the shard's last
`tiles_per_shard ** 2 * 16 + 4` bytes, then the tile's own bytes with a second range request. A host that ignores
ranges sends the whole shard; the same bytes are in it.

## Reading a tile by hand

With only the Python standard library and NumPy:

```python
import gzip
import json
import struct
from pathlib import Path

import numpy as np

EMPTY = 2**64 - 1


def read_tile(store, key, level, tile_row, tile_col):
    """Values of one 256 x 256 tile of a one-band layer (NaN = no data), or None when it isn't stored."""
    store = Path(store)
    description = json.loads((store / "zarrscape.json").read_text(encoding="utf-8"))
    layer = next(entry for entry in description["layers"] if entry["key"] == key)
    found = layer["levels"][level]
    per_shard = found["tiles_per_shard"]
    shard_file = store / found["path"] / "c" / str(tile_row // per_shard) / str(tile_col // per_shard)
    if not shard_file.exists():
        return None  # no shard: no data
    shard = shard_file.read_bytes()
    index = shard[-(per_shard * per_shard * 16 + 4) : -4]
    entry = (tile_row % per_shard) * per_shard + tile_col % per_shard
    offset, nbytes = struct.unpack("<QQ", index[entry * 16 : entry * 16 + 16])
    if offset == EMPTY:
        return None  # the tile isn't stored: no data
    codes = np.frombuffer(gzip.decompress(shard[offset : offset + nbytes]), dtype="<i2").reshape(256, 256)
    values = codes * layer["scale_factor"] + layer["add_offset"]
    return np.where(codes == -32768, np.nan, values)
```

The cell at row `r`, column `c` of a level is in tile `(r // 256, c // 256)`, at `(r % 256, c % 256)`; its centre is
at `west + (c + 0.5) * cell`, `north - (r + 0.5) * cell` (the layer grid's `transform` gives `west` and `north`).

## Reading with Zarr or xarray

```python
import xarray

snow = xarray.open_zarr("site.zarr", group="snow@2021-03-15", consolidated=False)
level_0 = snow["0"]          # decoded with scale_factor and add_offset; NaN where there is no data
```

zarr-python (`zarr.open_group("site.zarr")["snow@2021-03-15/0"]`) gives the int16 codes. For a band layer, xarray
gives codes too; decode each band with its `band_scale_factors` and `band_add_offsets` (see [Arrays](#arrays)).
