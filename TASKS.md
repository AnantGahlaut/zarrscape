# zarrscape v0.1: work packages for agents

The design and the reasons are in `PLAN.md`; the rules are in `CLAUDE.md`. This file says **what to build, in
what order, and how to know it's done**. Status: ⬜ not started · 🟨 in progress (date) · ✅ done (date) · ⛔ blocked
(see QUESTIONS.md).

Target: v0.1.0 ready to release around **Jan 5, 2027**. Anant checks in at the milestones (M1–M5).

---

## A. Interfaces (fixed: every WP builds against these)

If a WP finds one of these unworkable, write it in QUESTIONS.md. Don't change it quietly: other WPs depend on it.

### A1. `zarrscape.Grid` (`src/zarrscape/grid.py`)

```python
@dataclass(frozen=True)
class Grid:
    crs: pyproj.CRS                                   # constructor also accepts an EPSG int, "EPSG:32611" or WKT
    transform: tuple[float, float, float, float, float, float]   # affine (a, b, c, d, e, f), rasterio order; north-up only
                                                      # (b = d = 0, a > 0, e < 0), else ValueError (PLAN D18)
    shape: tuple[int, int]                            # (rows, cols)

    @classmethod
    def from_raster(cls, path: str | Path) -> "Grid"     # any file or URL GDAL opens; pixels aren't read
    @classmethod
    def from_bounds(cls, crs, bounds: tuple[float, float, float, float], cell: float) -> "Grid"   # corners snapped to cell
    @staticmethod
    def utm_crs(lon: float, lat: float) -> pyproj.CRS                     # the local UTM zone (north or south)
    cell: tuple[float, float]                         # property: (dx, dy) in CRS units, both positive
    bounds: tuple[float, float, float, float]         # property: (xmin, ymin, xmax, ymax)
    def scaled(self, factor: int | Fraction) -> "Grid"    # same origin; cell x factor (factor 2 = coarser, 1/2 = finer)
    def level(self, n: int) -> "Grid"                 # scaled(2 ** n)
    def aligned(self, other: "Grid") -> bool          # same CRS + origin, and cell ratio an integer or 1/integer
    def to_xy(self, rows, cols) -> tuple[np.ndarray, np.ndarray]          # cell centres
    def to_rowcol(self, x, y) -> tuple[np.ndarray, np.ndarray]           # also for points outside (rows may be < 0)
    def contains(self, x, y) -> np.ndarray                               # True where a point falls inside the grid
    def factor_to(self, other: "Grid") -> Fraction                       # other's cells line up with self.scaled(factor)'s
                                                                         # (shapes may differ); ValueError if not
    metres_per_unit: float | None                     # property: 1.0 for metres, 0.3048... for feet, None for degrees
    is_geographic: bool                               # property: True for latitude / longitude grids
    def to_json(self) -> dict                         # {"crs_wkt", "epsg" (or None), "transform", "shape"}
    @classmethod
    def from_json(cls, d: dict) -> "Grid"
```

### A2. `zarrscape.Store` (`src/zarrscape/store.py`): see PLAN.md section 1b for what each choice means

```python
class Store:
    @classmethod
    def create(cls, path, base, *, base_kind="terrain", crs="auto", resolution="native", bounds=None,
               bounds_crs="store", resampling="auto", band=1, nodata="file", units="file", vertical_units="file",
               scale=1.0, offset=0.0, title=None, overwrite=False, tiles_per_shard=64, compression_level=1,
               precision="auto", precise=True, transform=None, label=None, workers=None) -> "Store"
        # base: anything add_layer takes that has a CRS. Writes the base as a layer named "base" and, when
        # base_kind == "terrain", sets it as the ground. Rerunning an unfinished create finishes it.
    @classmethod
    def open(cls, path) -> "Store"
    def add_layer(self, key, source, *, kind="continuous", resolution="base", resampling="auto", coarsen="auto",
                  levels="auto", classes=None, colormap=None, range=None, date=None, band=1, bands="all",
                  band_names=None, views=None, nodata="file", units="file", vertical_units="file", scale=1.0,
                  offset=0.0, precision="auto", precise=None, transform=None, label=None, workers=None,
                  resume=True) -> None
        # source: a path / URL GDAL can open, a Zarr array path ("data.zarr/sst"), a zarr.Array, an xarray DataArray
        # (2D, with a CRS), or (array, Grid); an array without a CRS must have the base's shape.
        # kind="bands" (PLAN D29): a multi-band file / URL (bands="all" or e.g. [4, 3, 2]), a 3D DataArray, or a list
        # of single-band sources (paths, URLs, (path, band), (array, Grid), 2D DataArrays), each mapped with its own
        # resampling; band_names default to the file's band descriptions / file names / band coordinate.
        # precision: "auto" or the int16 step to use (e.g. 0.01).
        # precise: keep a full-precision copy of level 0 in the source's own dtype (PLAN D14); default: yes, except
        # band layers, whose copy (if asked for) is float64 with NaN for no data
        # views (band layers): {name: [band names]}: 1 = a band, 2 = normalised difference, 3 = RGB; default "true
        # colour" when bands are named red, green and blue (any band can always be shown on its own)
        # levels: "auto" or explicit cell sizes, e.g. [3, 6, 15, 30, 60, 99] (whole multiples of the first)
    def set_ground(self, key) -> None
    def rebuild(self, resolution=None, *, workers=None, sources=None, transforms=None, changes=None) -> None
        # every layer from its recipe, beside the store, then swapped in; sources / transforms = {key: ...} for
        # what a recipe can't keep (arrays, functions)
    def rebuild_layer(self, key, *, workers=None, resume=True, **changes) -> None   # one layer, changed choices
    def remove_layer(self, key) -> None
    def describe(self) -> str                                         # readable table
    def read(self, key, level=0, window=None, precise=False, band=None) -> np.ndarray
        # NaN = no data; precise=True reads the full-precision copy (its own dtype, level 0); a band layer gives
        # (band, rows, cols), or one band with band= (a name or a number from 0)
    def validate(self) -> list[str]                                   # problems found (empty list = valid)
    # properties: path, grid (the base grid), ground, layers (list of layer dicts as in A3), build
```
- The base is always projected and in metres (PLAN D18): `crs="auto"` = local UTM; a feet-based CRS for the base is a
  `ValueError`; sources in feet or degrees are reprojected onto it.
- `resolution`: `"native"`, `"base"`, metres (float), or a string factor (`"2x"` = coarser, `"1/2"` = finer).
- `bounds_crs`: `"store"`, `"lonlat"` or any EPSG / WKT (PLAN D23).
- `vertical_units`: terrain only; `"file"` (the band's unit tag, then the vertical CRS; an error if neither says and the
  map is in feet, PLAN D21), `"m"`, `"ft"`, `"us-ft"`, ...
- `resampling`: `"auto"` or any `rasterio.enums.Resampling` name, or `"phase-mean"`.
- `coarsen`: `"auto"`, `"mean"`, `"median"`, `"min"`, `"max"`, `"mode"`, `"nearest"`, `"phase-mean"`.
- Several layers with the **same key and different dates** are stored as `key@YYYY-MM-DD` and grouped by the viewer.
- A `transform` callable is not saved: its recipe records `"transform": "python callable (not saved)"`, and
  `rebuild` needs it passed again.

### A3. `zarrscape.json` (the viewer's one description file, in the store root)

```json
{
  "zarrscape_format": "0.1",
  "build": "20261214-101500",
  "title": "My site",
  "crs": {"epsg": 32611, "wkt": "PROJCRS[...]"},
  "base": {"transform": [3.0, 0, 637332.5, 0, -3.0, 4911543.0], "shape": [5515, 5059]},
  "ground": "base",
  "layers": [
    {
      "key": "base", "kind": "terrain", "label": "Elevation", "units": "m", "date": null,
      "scale_factor": 0.1, "add_offset": 2285.0, "colormap": "terrain", "range": [1830.0, 2673.8],
      "stats": {"p2": 1830.0, "p98": 2673.8, "min": 1616.2, "max": 2833.3, "valid_fraction": 0.67},
      "classes": null,
      "recipe": {"source": "dem.tif", "band": 1, "crs": "auto -> EPSG:32611 (local UTM)",
                 "resolution": "native -> 3 m", "resampling": "auto -> bilinear (...)", "coarsen": "mean",
                 "levels": "auto", "nodata": -9999, "scale": 1.0, "offset": 0.0,
                 "arguments": {"source": "dem.tif", "resolution": "native", "...": "the choices as given"}},
      "levels": [{"path": "base/0", "cell": 3.0, "shape": [5515, 5059], "tiles_per_shard": 4},
                 {"path": "base/1", "cell": 6.0, "shape": [2758, 2530], "tiles_per_shard": 2}],
      "precise": {"path": "base/precise", "dtype": "float64", "cell": 3.0, "shape": [5515, 5059],
                  "tiles_per_shard": 4}
    },
    {
      "key": "landsat8@2021-03-16", "kind": "bands", "label": "Landsat 8", "units": "reflectance",
      "scale_factor": null, "add_offset": null, "stats": null, "range": null, "colormap": "greys",
      "bands": [{"name": "green", "scale_factor": 0.0001, "add_offset": 0.35, "range": [0.12, 0.81],
                 "stats": {"p2": 0.12, "p98": 0.81, "min": 0.02, "max": 1.1, "valid_fraction": 1.0}}, "..."],
      "views": {"true colour": {"type": "rgb", "bands": ["red", "green", "blue"]},
                "snow index": {"type": "normalized_difference", "bands": ["green", "swir"]}},
      "levels": [{"path": "landsat8@2021-03-16/0", "cell": 30.0, "shape": [552, 506], "tiles_per_shard": 1}],
      "precise": null, "...": "the other fields as above"
    }
  ]
}
```
- `base.lonlat` (WP8): longitude and latitude at a 17 x 17 grid of points from the base's north-west corner to its
  south-east corner (`shape`, then `lon` and `lat`, row by row from the north), for the viewer's readout; written
  whenever the description is saved.
- `precise` is null when the layer has no full-precision copy. It is sharded like the display levels (256 x 256 tiles,
  gzip), so the viewer can read one cell's exact value with two range requests.
- A band layer (`"kind": "bands"`, PLAN D29) has `bands` (each with its own `scale_factor`, `add_offset`, `stats` and
  `range`) and `views` (`"band"`: 1 band with the layer's colormap; `"normalized_difference"`: (a - b) / (a + b) of 2
  bands, clipped to -1..1, no value where a band has none or a + b <= 0; `"rgb"`: 3 bands, each stretched over its
  own `range`); its own `scale_factor`,
  `add_offset`, `stats` and `range` are null. Its arrays are (band, y, x): chunks (1, 256, 256), so each tile holds
  one band and the viewer fetches only the bands a view uses.
- `classes` (categorical only): `[{"value": 41, "name": "Deciduous forest", "color": "#68ab5f"}, ...]`.
- `levels`: each level's cell is a whole multiple of level 0's: 1, 2, 4, ... for the auto pyramid, or any list
  (e.g. 3, 6, 15, 30 m); a level's shape is level 0's divided by that multiple, rounded up.
- `recipe` holds readable notes (what "auto" became) and `arguments`, the choices as given, which `rebuild` reruns.
- Every array has the same origin as the base grid. Tile size 256 x 256; each array's shard is `tiles_per_shard` x
  `tiles_per_shard` tiles (listed per level and precise copy: the largest power of two up to the store's
  `tiles_per_shard` that still gives the array at least 16 shards, PLAN D30); shard key
  `"<path>/c/<shard_row>/<shard_col>"`, or `"<path>/c/<band>/<shard_row>/<shard_col>"` for a band layer; sharding
  index at the end (`offset`, `nbytes` as uint64 per tile, C order, then 4 bytes crc32c). An empty tile has both =
  2^64 - 1. A missing shard file = no data. Tiles are gzip (level 1 by default, PLAN D31).

### A4. The kinds table (`src/zarrscape/kinds.py`)

`KINDS[kind]` is a frozen `KindInfo(name, coarsen, resampling_finer, resampling_coarser, colormap, units, step,
value_range)` for each kind (approved by Anant on 2026-12-13; see QUESTIONS.md Q4):
- `terrain` (mean, bilinear, average, terrain, m, 0.1);
- `continuous` (mean, bilinear, average, viridis, None, auto);
- `difference` (mean, bilinear, average, diverging centred on 0, None, auto);
- `coherence` (mean, bilinear, average, greys 0–1, None, 0.0001);
- `fraction` (mean, bilinear, average, greens 0–1, None, 0.0001);
- `phase` (phase-mean, nearest, phase-mean, cyclic, rad, 0.0001): wrapped phase must never be interpolated across
  the ±π jump; going coarser uses the circular mean;
- `categorical` (mode, nearest, mode, categorical (the class colours), None, 1);
- `bands` (mean, bilinear, average, greys, None, auto per band): several bands, e.g. a satellite image (PLAN D29).

`kind_info(kind)` raises `ValueError` for an unknown kind, naming the valid kinds (PLAN D15).
`pick_scale(values, kind, precision="auto")` picks an int16 scale and offset that fit the data's range:
- with `"auto"`, the kind's default step (or the finest step that fits when the kind has none); if the default step
  can't fit the range, it uses the finest step that does and **warns once**;
- with a number the user set, it uses exactly that step and **raises `ValueError`** if the data doesn't fit;
- values are never clipped or dropped silently (PLAN D15).

---

## B. Work packages

Every WP's "done when" also includes: **the CI run for its last commit is green on every job, and the fresh
reviewer's findings are fixed** (CLAUDE.md, quality gate). That isn't repeated below.

| WP | What | Depends on | Status |
| --- | --- | --- | --- |
| 0 | Project setup + the quality gate (private GitHub repo, CI workflow, pre-commit, coverage, mypy) | – | ✅ 2026-12-13 |
| 1 | kinds.py + pyramid.py | 0 | ✅ 2026-12-13 |
| 2 | grid.py | 0 | ✅ 2026-12-13 |
| 3 | Store core: Zarr v3 sharded writing, zarrscape.json, read, validate | 1, 2 | ✅ 2026-12-13 |
| 4 | readers.py: any GDAL file onto the base; block-wise, parallel, resumable | 3 | ✅ 2026-12-14 |
| 5 | examples.py: synthetic site + the on-the-fly giant test scene | 3 | ✅ 2026-12-14 |
| 5b | Multi-band layers (RGB, band indexes) + shard sizes that use every core (PLAN D29-D32) | 4, 5 | ✅ 2026-12-14 |
| **M1** | **check-in: a DEM in degrees + a 30 m layer → a valid store; a 20 GB store builds with small memory** | 4, 5 | |
| 6 | server.py + viewing.py: local server with ranges, app window / tab / Jupyter | 3 | ✅ 2026-12-15 |
| 7 | viewer engine: per-tile detail, tile cache, precision, sharded reader | 5, 6 | ✅ 2026-12-16 |
| **M2** | **check-in: `zs.view()` opens a window; the 1,000 km / 1 cm scene zooms smoothly** | 6, 7 | |
| 8 | viewer interface, minimal and set up in code (D34): options, linked maps, colour bar, text, tap for value, layer list | 7 | 🟨 2026-12-16 |
| 9 | Banner rebuilt with the package (regression against the AGU demo) | 4, 8 | ⬜ |
| **M3** | **check-in (Dec 23): Banner looks like the AGU demo; land cover works** | 8, 9 | |
| 10 | publish.py + offline copy + cli.py | 8 | ⬜ |
| 11 | README, docs/format.md, CHANGELOG | 10 | ⬜ |
| **M4** | **check-in: `zarrscape demo` and `publish` work; docs written** | 10, 11 | |
| 12 | packaging: wheel, clean-venv install test, release instructions | 11 | ⬜ |
| **M5** | **check-in: install from a built wheel works in a fresh venv; Anant OKs TestPyPI / GitHub / PyPI** | 12 | |

---

### WP0. Project setup + the quality gate (built first, so every later WP is held to it)
- `pyproject.toml` (already: Python >= 3.12; numpy >= 2, zarr >= 3.4, rasterio >= 1.4, pyproj >= 3.6). Add:
  - extra `dev` = pytest, pytest-cov, ruff, mypy, build, pre-commit, xarray;
  - package data so `src/zarrscape/viewer/**` ships in the wheel;
  - the `zarrscape` console script;
  - ruff rules (E, F, W, I, B, UP, SIM, D, T20, ERA, FIX, TD; line length 120);
  - mypy settings (strict for grid.py, store.py, pyramid.py);
  - pytest markers (`slow`) and coverage settings (`fail_under = 90`, branch coverage).
- `src/zarrscape/__init__.py`: `__version__ = "0.1.0.dev0"`. Public names are added by their WPs.
- `.github/workflows/ci.yml`: the jobs in CLAUDE.md (lint, types, tests on the 3 x 2 matrix, viewer, package,
  slow on manual trigger). Standard actions only; Node and Chrome set up for the viewer checks; pip caching.
- `.pre-commit-config.yaml` (ruff, ruff-format, fast pytest), installed with `pre-commit install`.
- `tests/test_package.py`: imports zarrscape and checks `__version__`, so the gate has something real to run.
- Create the private repo `AnantGahlaut/zarrscape` and push (CLAUDE.md, GitHub). Turn on branch protection only if
  Anant asks.
- **Done when:**
  - the first CI run on GitHub is green on every job (link in PROGRESS.md), including the package job installing the
    wheel into a fresh venv on Windows, Linux and macOS;
  - a deliberately broken commit (a ruff error, on a throwaway branch) fails the lint job, and the branch is then
    deleted;
  - `pre-commit` blocks a local commit with a ruff error.

### WP1. kinds.py + pyramid.py
- `kinds.py`: `KINDS`, `kind_info(kind)` (an unknown kind is a `ValueError`), `pick_scale(values, kind, precision)`
  (A4).
- `pyramid.py`:
  - `coarsen(block, how)`: 2 x 2 → 1, ignoring NaN, for every `coarsen` method in A2. Phase-mean = the angle of the
    mean of exp(i·phase). Mode on integers: ties go to the smaller value. Nearest: the first cell of the group
    that has data, top-left first (PLAN D16).
  - `pack(values, scale, offset)` and `unpack(...)`: float → int16 with -32768 = no data; -32767 is never written.
    `pack` raises `ValueError` when a finite value doesn't fit (never clips).
  - `stats(values)`: p2, p98, min, max, valid_fraction.
  - Coarsening must work **block-wise**: a function that turns one finer shard-sized block (16,384² or smaller at
    the edges) into its quarter of the coarser level. The builder (WP3–4) never needs a whole level in memory.
- **Done when:** tests cover:
  - every method with NaN and all-NaN blocks, and odd edge sizes;
  - mode ties, and nearest skipping no-data;
  - phase-mean across the ±π wrap;
  - pack/unpack round trips at the chosen precision, and pack raising on out-of-range values;
  - pick_scale: auto (warning when the default doesn't fit) and a user step (error when it doesn't fit);
  - kind_info raising on an unknown kind;
  - block-wise coarsening equal to whole-array coarsening on a 3,000 x 2,500 array.

### WP2. grid.py
- Everything in A1.
- `utm_crs` handles both hemispheres. `aligned` tolerates floating-point noise (1e-6 of a cell).
- **Done when:** tests check `from_raster` on a small GeoTIFF written in the test (rasterio), `from_bounds`
  snapping, `scaled` by 2 and 1/2, `aligned` true/false cases, and `to_xy` / `to_rowcol` round trips.

### WP3. Store core
- `Store.create` with `base=(array, grid)` (files come in WP4), `add_layer` from arrays already on the grid (or on
  `grid.scaled(k)`), `set_ground`, `remove_layer`, `describe`, `read`, `validate`, `open`.
- Writes Zarr v3 through zarr-python:
  - int16 arrays with `chunks=(256, 256)`, `shards=(16384, 16384)`, gzip, crc32c index at the end;
  - `dimension_names` `["y<n>", "x<n>"]` for level n (QUESTIONS Q6); `scale_factor`, `add_offset` and the cell
    size in each array's attributes.
- Writes and keeps up to date `zarrscape.json` (A3), plus zarr-python's consolidated metadata. Every write gets a
  new `build` (`YYYYMMDD-HHMMSS.ffffff`, QUESTIONS Q6).
- Pyramid levels: down until the whole level fits in one 256 x 256 tile (the explicit `levels` list moved to
  WP4, QUESTIONS Q6).
- `validate()`:
  - every level in zarrscape.json exists with the listed shape;
  - every array aligns with the base;
  - the ground is a terrain layer (or null);
  - a random sample of shards has valid sharding indexes.
- **Done when:**
  - tests write a store, reopen it, `read()` returns the input within the int16 precision, and `validate()` is
    empty;
  - plain `zarr.open_group(path)` reads every level;
  - the precise copy keeps a float64 input exactly (`read(precise=True)` is bit-identical), and `precise=False`
    writes none;
  - `xarray.open_zarr(path, group="base")` opens the base's levels (QUESTIONS Q6);
  - a test reads one tile's bytes straight from a shard file using only the A3 rules (offset, nbytes, gzip),
    which is the way the viewer will.

### WP4. readers.py (any GDAL file onto the base)
- `Store.create(path, "dem.tif", ...)` and `add_layer(key, "file.tif" or URL, ...)` with every choice in A2:
  - CRS `"auto"` → `Grid.utm_crs(...)` of the file's centre when the file is in degrees or feet (PLAN D20), else
    the file's own;
  - resolution (after a reprojection, "native" = GDAL's suggestion rounded down to a nice number, corners snapped
    to whole cells, PLAN D19), bounds with `bounds_crs` (PLAN D23), band, nodata, units;
  - vertical feet → metres for terrain (`vertical_units`, also on `add_layer`; an unknown height unit with a
    horizontal CRS in feet is an error, PLAN D21);
  - scale, offset, transform;
  - resampling through `rasterio.warp.reproject` with the chosen method (`"auto"` = up/down rule from A4).
- **Block-wise and parallel (PLAN D22):** readers return any block of the target grid on demand, reading only the
  source cells that block needs; the WP3 builder's worker threads each own whole shards and work in 4096 x 4096
  pieces, so each worker's memory stays about 1 GB whatever the input size.
- **Resumable:** finished pieces are skipped on a rerun (`resume=True`), as in WP3; the recipe records the source
  file's size and modification time, so a changed file is never resumed.
- The explicit `levels` list (moved from WP3, QUESTIONS Q6): cell sizes that are whole multiples of level 0's,
  each built from level 0's full-precision values (exact for every method; read in parts of at most 16 M cells).
- Categorical files: read the GDAL colour table and category names when present into `classes`.
- `phase-mean` going coarser isn't a GDAL method: reproject cos(phase) and sin(phase) with `average`, then take
  the angle (atan2).
- **Existing Zarr data (PLAN D17):** a Zarr array path, a `zarr.Array`, or a 2D xarray `DataArray` with a CRS
  (rioxarray-style `spatial_ref`, or CF `grid_mapping`) as `source`, read block-wise like a file; float64
  stays float64 in the precise copy.
- Records the recipe in zarrscape.json; `rebuild` / `rebuild_layer` re-run recipes.
- **Done when:** tests cover:
  - a small DEM in EPSG:4326 → auto UTM, with sensible cells;
  - a 30 m layer onto a 10 m base (bilinear) and a 10 m layer onto a 30 m base (average);
  - a categorical GeoTIFF with a colour table → classes;
  - feet → metres;
  - a resume after a killed build gives a store identical to an uninterrupted one;
  - a float64 Zarr array and a float64 xarray DataArray as sources: display tiles within the int16 step, and
    the precise copy bit-identical;
  - a **slow test**: a ~20 GB synthetic GeoTIFF (made by a test helper, e.g. a VRT or a windowed write) builds
    with peak memory under 2 GB (measure it), and the time is reported in PROGRESS.md.

### WP5. examples.py
- `zarrscape.examples.synthetic(path)`: a ~4 km x 4 km site at 2 m:
  - terrain from a few Gaussian hills plus noise;
  - "snow depth" depending on elevation and aspect, with a "model" and its difference;
  - a categorical land-cover layer with 5 classes;
  - the same snow layer on 3 dates.
  - It builds in under 30 s and stays under ~50 MB.
- `zarrscape.examples.giant_scene_server(port)`: a test-only HTTP server that **makes tiles on the fly** for a
  1,000 km x 1,000 km scene at 1 cm (19+ levels). It produces procedural terrain and colours from tile coordinates,
  in the exact store format (zarrscape.json + sharding indexes + gzip tiles answered through range requests).
  Nothing is stored on disk. It's used by WP7's checks.
- `zarrscape.examples.banner_summit(path)` (PLAN D27, D28):
  - downloads a small public bundle once (a GitHub Release asset; SHA-256 checked; cached in the user's cache
    folder): 3 m terrain, the March 2021 LiDAR snow depth, cropped Landsat 8 and NAIP;
  - reads Sentinel-2 (the clearest scene near the LiDAR date) straight from the public cloud archive by URL;
  - builds terrain, snow depth (levels 3 / 6 / 15 / 30 / 60 / 99 m), NDSI and near-infrared layers;
  - the bundle (files, size, sources and citations) is shown to Anant before anything is uploaded.
- **Done when:** the synthetic store validates; the giant server answers zarrscape.json and random tiles at levels
  0, 10 and 19 in under 50 ms each; banner_summit builds from a local copy of the bundle (tests never need the
  network; one network test is marked slow); all are covered by tests.

### WP5b. Multi-band layers + faster medium-sized builds (PLAN D29, D30)
- `add_layer(key, source, kind="bands", bands="all", band_names=None, views=None, ...)`:
  - `source`: a multi-band file (all bands, or `bands=[4, 3, 2]`), or a list of single-band sources (paths, URLs,
    `(path, band)` pairs or `(array, Grid)`), each mapped onto the layer's grid with its own resampling;
  - stored as (band, y, x) int16 arrays: chunks (1, 256, 256), shards (1, S, S); each band its own scale, offset and
    statistics; mean coarsening per band; no precise copy unless asked;
  - `views`: `{name: [band names]}`: 1 name = one band, 2 = normalised difference (a - b) / (a + b), 3 = RGB;
    default: "true colour" when red, green and blue are named (any band can always be shown on its own, so single
    bands need no view).
- zarrscape.json: a band layer lists `bands` (name, scale_factor, add_offset, stats) and `views`; every level lists
  its `tiles_per_shard`.
- Shard size per array (D30); `validate()`, `read(..., band=)`, `describe()`, recipes and rebuilds cover band layers.
- Banner Summit: Landsat 8, Sentinel-2 and NAIP become band layers with true colour, false colour and the snow
  index as views.
- **Done when:** tests cover a 5-band file, a list of single-band files at different cell sizes, views, a band
  layer read back within each band's step, xarray opening a band level, the viewer's way of reading one band's
  tile from shard bytes, rebuilds; and two 100 MB single-band files build at least 3 x faster than before (28 s).

### WP6. server.py + viewing.py
- `zs.serve(store, *, port=None) -> Server` (a server object, PLAN D33): a threaded server on 127.0.0.1 for one store
  plus the packaged viewer. A local store (folder or `Store`) is served at `/store/`, the viewer at `/`; for a
  store's URL only the viewer is served and it reads the store directly. It supports:
  - range requests (206, `Content-Range`, `Accept-Ranges`, 416), HEAD, OPTIONS;
  - correct content types and `Cache-Control: no-cache`; no CORS for a local store (the viewer and the store share
    one address; QUESTIONS Q8), CORS for the giant test scene (`Server(..., cors=True)`);
  - quiet (no line per request, no tracebacks for pages that leave mid-download), and port None / 0 → a free port;
    a busy port is a `ValueError` with advice;
  - only requests addressed to 127.0.0.1 / localhost (a `Host` check), and only the store's and the viewer's own
    files (`..`, absolute paths, drives and links out of the store are refused with 404);
  - `close()` ends open connections too; a file that shrinks while it is sent ends its connection at once;
  - presence: each viewer page keeps `/_zarrscape/presence` open (server-sent events); `.viewers`, `.ever_viewed`
    and `.unviewed_for()` tell whether pages are open.
- `Server`: `.url`, `.store_url`, `.view_url` (`<url>/?store=<store_url>`), `.close()`, `.closed`, a `with` block.
  The giant test scene uses the same request handling (`Server(find)`), with its files made on request.
- `zs.view(store_or_path_or_url, *, window="app", inline=False, port=None, block=None)` (module `viewing.py`:
  a module named `view` would be hidden by the function `zs.view`):
  - `"app"` opens Chrome, then Edge, then Chromium or Brave (not snap packages) with `--app=<url>`, looking in
    standard install paths on Windows, macOS and Linux, with its own profile in the cache folder, reserved before
    the browser starts (`app-window`, or `app-window-2`, ... while another window has it);
  - otherwise (or if the browser can't start) it falls back to `webbrowser.open` (a tab); `window="tab"` forces a
    tab; if no browser opens, a warning gives the address;
  - the view ends once every viewer page has been closed for 5 s (a reload reconnects sooner): the window's browser
    is ended (on macOS it would keep running without windows) and the server stops; a browser that ended without
    ever showing a page stops it after 30 s;
  - `inline=True` returns an IPython IFrame (its `.server` is the server);
  - `block=None` means block in scripts (until the view ends; Ctrl+C ends it and the script) and return at once in
    interactive sessions or Jupyter.
- The viewer folder holds a placeholder page until WP7: it opens the presence connection, reads `zarrscape.json`
  and lists the layers.
- **Done when:**
  - tests cover range requests (first bytes, a middle range, the suffix "last N bytes", 416 when out of range);
  - the server serves the viewer files from the installed package (CI installs the wheel and fetches the page);
  - `view(..., window="tab")` calls `webbrowser.open` (mocked); finding the app browser is tested with mocked paths
    on all three systems; closing the app window stops the server; a real headless browser reads a served store.

### WP7. Viewer engine (`src/zarrscape/viewer/`, the heart of v0)
Reference for camera, touch, shaders, mesh building and the time-budgeted mesh work:
`<research repo>/results/snow_depth_agu2026_site/index.html`. Reuse its ideas, but the engine is new.
- **Presence:** when served from 127.0.0.1 or localhost, the page opens `new EventSource("/_zarrscape/presence")`
  (WP6), so closing it ends the local view.
- **Reads** zarrscape.json; tiles through the sharded reader:
  - fetch each shard's index once with a suffix range request, keep it in an LRU cache;
  - then range-request the tile bytes, decode with `DecompressionStream("gzip")`, and turn them into int16;
  - every request carries `?v=<build>`;
  - each level's shard size comes from its own `tiles_per_shard` (PLAN D30), never the store-wide value;
  - **band layers** (PLAN D29): a view uses 1-3 bands, each band's tile at `<path>/c/<band>/<row>/<col>`; a drawn
    tile takes one texture slot per band in use, only those bands are fetched, and each band decodes with its own
    `scale_factor` / `add_offset`.
- **Per-tile detail (quadtree):**
  - start from the coarsest level and split a tile into its 4 children while its screen-space size is too big;
  - each drawn tile uses the same level for its colours and its 3D ground (built from the ground layer's tile at
    that level), so terrain always matches the colours;
  - while a child loads, its parent stays drawn.
- **Tile cache:** a fixed pool of tile slots (a `TEXTURE_2D_ARRAY` of 256 x 256 R16I, default 512 slots), oldest
  reused first; meshes are recycled the same way. GPU memory stays flat however big the store is.
- **Precision:**
  - mesh vertices are relative to each tile's origin;
  - the camera-relative offset is computed in double precision (JavaScript numbers) per tile;
  - near and far planes follow the camera height (or a logarithmic depth), so cm detail and a 1,000 km horizon
    both work.
- **Smoothness:** at most ~8 ms of mesh building per frame (the AGU fix), fewer pixels while moving, and an fps
  counter shown only when asked for in code (`stats=True`).
- **Looks (PLAN D34):** shading "soft" (default: bright, slight shadows), "strong", "flat" and "sun" (direction,
  height and strength set in code); a black background; terrain drawn from the ground layer, the chosen layer's colours draped on it.
- **Forced resolution** (set in code, `resolution=`):
  - Python estimates the tiles needed for the whole store at that cell size and warns when it is a lot
    ("needs 39,000 tiles ≈ 5 GB");
  - the engine draws the nearest N tiles (the cache size) at that size and the rest coarser;
  - an option raises N.
- Touch (one finger turns, two fingers move / pinch / twist) and mouse; the starting view centred on the data.
- **Done when** a headless check (`tests/viewer/check_engine.js`, Chrome) against `giant_scene_server` passes:
  - from the whole 1,000 km view, zoom smoothly (scripted camera path) to 1 cm cells: at the end the drawn level
    is the finest;
  - no frame over 100 ms after the first second;
  - texture slots never exceed the pool;
  - no console errors.
  - A precision probe: two adjacent 1 cm cells at the far corner of the scene project at least 1 pixel apart and
    don't jitter between frames.
  - The same check on the synthetic store also passes.

### WP8. Viewer interface: minimal, set up in code (PLAN D34)
The screen holds only the picture: the terrain with its layer on a black background, a small
colour bar, a line of text, and (when there is a choice) a small layer list. No panels, buttons or sliders.
Everything else is chosen in code and passed to the page in its address, so a copied link reopens the same view.
- **Options** (`zs.view(store, **options)`; `zs.publish()` takes the same in WP10):
  - `layer`: the layer of one map; `layers`: a list of up to 4 → linked maps with one shared camera (2: left |
    right in landscape, top / bottom in portrait; 3-4: a 2 x 2 grid); not both. `"name"` alone is its latest date,
    `"name@YYYY-MM-DD"` picks a date, `"name:view"` a band layer's view or band (default: its first view, else its
    first band). Default: the first layer after the ground (the ground's own colours if there is none). In the
    address: one `layer=` part per map.
  - `shading`: "soft" (default: bright, slight shadows), "strong" (hillshade with deeper shadows), "flat" (the
    layer's colours exactly), "sun" (light from `sun=(direction°, height°)` with strength `light=0-1`).
  - `menu`: None (default: on when 2+ layers can be draped, not counting the ground), True or False.
  - `legend`, `info`, `scale`, `north` (each default True; only a `=0` goes in the address), `exaggeration`
    ("auto" from the relief, or a number), `resolution` (a forced cell size, WP7), `sun` / `light` (shading "sun").
  - Python checks every option against the store before opening (an unknown layer, date or view is a `ValueError`
    naming the choices).
- **Layer list** (top-right, compact): one entry per layer, per date and per band view; picking one drapes it on
  the map last touched.
- **Colour bar** (bottom-left of each map): the colour ramp with its low and high values and units; for categorical
  layers the class names with their colours; -1 to 1 for a normalised difference; band names for an RGB view.
- **Text** (bottom-right of each map): "Label · date · 3 m" when colour and terrain have the same cell size,
  "Label · date · colour 30 m · terrain 3 m" when they differ, "(forced)" with a forced resolution.
- **Tap or click a cell:** a small label with its exact value (the precise copy: two range requests; the display
  value when there is none), units, and latitude / longitude (interpolated from `base.lonlat`; map coordinates for a
  store without it), fading after a few seconds. A band layer shows every
  band's value and the view's computed value.
- **Scale bar and north arrow** (requested 2026-12-15): a small length reference that updates with the zoom, in
  round numbers (1 cm, 5 m, 10 km, ...), and an arrow pointing north that turns with the camera; one of each for the
  whole screen (linked maps share the camera); `scale=False` / `north=False` in code hide them. Each linked map has
  its own colour bar and text.
- **Hidden keys:** M (layer list on / off), R (reset the view), F (full screen), + / - (height exaggeration).
- **Band layers:** an RGB view stretches each band over its `range` (p2-p98 by default); a normalised difference
  (a - b) / (a + b) is computed in the shader, clipped to -1..1, with no value where a band is missing or a + b <= 0.
  The synthetic store gets a small band layer (a made-up 4-band image: red, green, blue, nir from its terrain, snow
  and land cover, so snow looks white in true colour), so the checks below have one to test.
- **Done when** a headless check (`tests/viewer/check_interface.js`) on the synthetic store covers:
  - every layer, date and band view draws when chosen in the address, and an unknown one is refused in Python;
  - 2 and 4 linked maps share one camera (dragging one turns all);
  - the colour bar shows the layer's values and units, and the 5 land-cover classes by name;
  - the text shows one cell size when colour and terrain match, both when they differ;
  - the layer list is off with one drapeable layer and on with more; M toggles it; picking an entry drapes it;
  - the shading styles differ ("flat" shows the colours exactly; moving the sun moves the shaded side);
  - tapping a cell shows its exact float64 value (it matches the source to all digits);
  - the band layer draws in true colour and as a normalised difference, and tapping a cell shows the same
    (a - b) / (a + b) as Python computes from `store.read(key, band=...)`;
  - the scale bar's length matches the map (a probe of two points that distance apart) and the north arrow turns
    with the camera;
  - portrait and landscape layouts; no console errors.

### WP9. Banner rebuilt with the package
- `examples/banner_from_agu.py` (not part of the package; it reads Anant's local data, read-only) rebuilds the AGU
  Banner store with zarrscape. Sources:
  - the base: the prototype's 3 m elevation;
  - LiDAR 2021 at 3 m;
  - the 30 m maps in `<research repo>/data/agu_poster/agu_page/*.npz`. They sit on the prototype's 30 m grid: its
    `transform_3m` with a 30 m cell, 551 x 505; see `<research repo>/ml/AGU/build_agu_page_store.py`;
  - the radar layers.
- Written to a temp folder, not the repo.
- **Done when:**
  - per-layer statistics match the AGU store's within int16 precision;
  - the viewer check passes on it;
  - PROGRESS.md reports the build time and size.

### WP10. publish.py + offline copy + cli.py
- `zs.publish(store, out_dir, *, offline="auto")`: copies the viewer and the store (or links it with
  `store_url=`) into a folder any static host serves.
- `offline="auto"`: the whole store is saved when under 1 GB, else only the tiles already viewed. It uses a service
  worker with the build number in every address (the 2026-12-06 AGU bug); range requests are answered from saved
  shard files.
- `cli.py`: `zarrscape view <store>`, `zarrscape publish <store> <out>`, `zarrscape demo` (builds the synthetic store
  in a temp folder and opens it), `zarrscape describe <store>`, `zarrscape validate <store>`.
- **Done when:**
  - a published folder served by `python -m http.server` works in the headless check, including after the server
    stops (offline);
  - an update test like `<research repo>/ml/AGU/check_agu_page_update.js` passes (old offline copy, new store, one
    reload);
  - every CLI command has a test.

### WP11. Docs + CI
- `README.md`: what it is, install, the 6-line example from PLAN.md section 1, `zarrscape demo`, a screenshot
  placeholder (Anant adds the image), links.
- `docs/format.md`: the store format, A3 plus everything needed to read a store without zarrscape.
- `CHANGELOG.md`.
- **Done when:** the README example runs as a test (doctest or a script test); the format doc is complete enough
  that a test reads a tile using only its instructions (reuse the WP3 test); every public function has a docstring
  with an example, and the examples run (pytest `--doctest-modules`).

### WP12. Packaging + release preparation
- `python -m build` → wheel + sdist. Install the wheel into a **fresh** temp venv (Python 3.12). Then:
  - `zarrscape demo --no-open` builds and validates;
  - `zarrscape validate` passes;
  - the installed package contains the viewer files.
- Write `RELEASING.md`: the exact steps for TestPyPI and then PyPI (trusted publishing from GitHub Actions or an
  API token), the GitHub repo creation, and the version bump.
- **Do not** upload, push or create repos: add a QUESTIONS.md entry asking Anant for the OK and the account details.
- The Banner Summit bundle (QUESTIONS Q7: zarrscape's own release) is attached to the release under the tag
  `banner-summit-data-v1` once the repo is public; RELEASING.md lists that step, and the slow internet test of
  `banner_summit()` runs after it.
- **Done when:**
  - the fresh-venv test passes;
  - the slow CI job (manual trigger) is green;
  - `src/` has no TODO, stubs or skipped tests;
  - RELEASING.md is written;
  - CI is green on every job for the release commit.
