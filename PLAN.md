# zarrscape — plan (draft 4, 2026-12-13)

**Goal:** `pip install zarrscape`, then a few lines of Python put any gridded data (terrain, snow depth, radar,
model output) on 3D terrain in a window, streaming only the tiles the camera needs. The same store and viewer work
on a laptop and on any static web host (GitHub Pages, S3, the lab's server), with no server code.

**Deadline:** v0.1 on PyPI around **Mon 5 Jan 2027** (moved from Dec 31 for Zarr v3, then from Jan 3 for precise data
and the value readout; Anant 2026-12-13); 0.2 around Jan 16; v1 in Feb 2027.

**Starting point:** the AGU 2026 demo (`<research repo>/results/snow_depth_agu2026_site`, live at
anantgahlaut.github.io/snow-depth-agu2026). Its viewer already does tiled streaming, split view, auto/fixed resolution,
terrain at the colours' resolution, touch, offline copy and versioned updates, tested on an iPad. Its store builder
(`<research repo>/ml/AGU/build_agu_page_store.py`) already writes the format. v0 turns these into a general package; the
Banner Summit store becomes the first real example and the regression test.

**What changed since draft 3 (2026-10-21):**
- Split into **v0** (ship by Dec 31) and **v1** (later). Everything not needed for "pip install, build a store,
  view it, publish it" moves to v1.
- **Format:** Zarr v3 with sharding from the start, written by zarr-python (Anant, 2026-12-13). This is his October
  D1/D2 again, chosen after the no-maximum-size decision made one file per tile the weak point.
- **Way of working:** mixed (Anant, 2026-12-13; section 6).
- Name stays **zarrscape** (Anant, 2026-12-13). The AGU demo page title ("zarrscrape demo") gets updated to match.

---

## 1. v0: what a user can do (the whole scope)

```python
import zarrscape as zs

grid = zs.Grid.from_raster("dem.tif")                    # or zs.Grid(crs, transform, shape)
store = zs.Store.create("site.zarr", grid, title="My site")
store.add_layer("elevation", "dem.tif", kind="terrain")
store.add_layer("snow_depth", depth, kind="snow_depth", date="2021-03-15")   # a NumPy array on the grid
store.add_layer("error", model - depth, kind="difference", label="Model minus LiDAR")
store.set_ground("elevation")

zs.view(store)                     # an app window (Chrome / Edge app mode), else a browser tab
zs.publish(store, "site_web/")     # viewer + store as plain files, ready for GitHub Pages / S3
```

Command line (thin, no logic of its own):

```
zarrscape view site.zarr            # same as zs.view
zarrscape publish site.zarr out/    # same as zs.publish
zarrscape demo                      # builds and opens the synthetic example (nothing to download)
```

### 1b. The base, and lots of choice (Anant, 2026-12-13)

**The base is the main map.** Everything lives on top of it, at its grid (CRS, origin, extent) and, by default, at
its resolution. The user picks which file is the base and can change its resolution. zarrscape takes almost any
raster file and makes it usable, and the user decides how. Every choice has a sensible default, so the short example
above still works.

```python
store = zs.Store.create(
    "site.zarr",
    base="dem.tif",            # any file GDAL reads (GeoTIFF, COG, NetCDF, .img, .asc, JPEG2000, VRT, ...), a URL,
                               # or (array, grid)
    base_kind="terrain",       # terrain = the 3D ground; any other kind = a flat map (add a ground later if wanted)
    crs="auto",                # "auto" (local UTM if the file is in degrees, else the file's own), "native", or any EPSG / WKT
    resolution="native",       # "native", metres (e.g. 10), or relative to native ("2x" coarser, "1/2" finer)
    bounds=None,               # crop, in the store CRS or as lon / lat
    resampling="auto",         # how the base goes onto its new grid when crs / resolution change (section 1c)
    band=1, nodata="file", units="file", vertical_units="file",   # or "m" / "ft"; feet become metres for the 3D shape
    scale=1.0, offset=0.0,     # value = file value x scale + offset
)

store.add_layer(
    "landcover", "nlcd.tif",
    kind="categorical",        # continuous (default) / terrain / difference / coherence / phase / fraction /
                               # categorical / rgb
    resolution="base",         # "base" (default), "native" (the base multiple closest to the file's own), metres,
                               # or "2x" / "1/4" of the base
    resampling="mode",         # how the file is mapped onto the base grid (section 1c); default from the kind
    coarsen="mode",            # how the coarser pyramid levels are made: mean / median / min / max / mode / nearest /
                               # phase-mean
    levels="auto",             # or an explicit list of cell sizes, e.g. [3, 6, 15, 30, 60, 99] (as the AGU LiDAR)
    classes=None,              # categorical: {value: (name, colour)}; default from the file's colour table
    colormap=None, range=None, # continuous: colours and colour range; default from the kind and the 2-98 % values
    date=None,                 # time series: the same name with different dates = one layer with a date slider
    band=1, nodata="file", units="file", scale=1.0, offset=0.0,
    transform=None,            # any Python function applied to the values first, e.g. lambda a: a * 0.3048
)

store.set_ground("dem")                    # which terrain layer is the 3D ground (default: the base, if terrain)
store.rebuild(resolution=10)               # every layer remembers its recipe (source + choices): rebuild them all
store.rebuild_layer("landcover", resampling="nearest")    # or one, with a different choice
store.describe()                           # table: layers, kinds, recipes, resolutions, sizes
```

**Rules that keep it simple underneath:**
- Every layer is on the base grid: same CRS and origin. A layer's cell size is the base cell x an integer
  (coarser) or ÷ an integer (finer), so tiles always line up.
- Default resolution of everything = the base's. Changing the base resolution (`rebuild`) moves every layer with it,
  unless a layer chose its own.
- The 3D ground is the base when it is terrain, otherwise any terrain layer (`set_ground`), or none (a flat 2D map).
- The store records each layer's recipe, so the viewer can show it ("bilinear from 30 m, mean pyramid") and the
  user can rebuild with other choices to experiment.

### 1c. Mapping a file onto the base: the math (the user's choice)

| `resampling=` | What it does | Default for |
| --- | --- | --- |
| `nearest` | the value of the nearest source cell | categorical |
| `bilinear` | distance-weighted mean of the 4 nearest | continuous / terrain, when the base is finer than the file |
| `cubic`, `cubic_spline`, `lanczos` | smooth higher-order fits | (choice) |
| `average` | mean of every source cell inside the base cell | continuous / terrain, when the base is coarser than the file |
| `mode` | most common value inside the base cell | categorical, when coarser |
| `min`, `max`, `med`, `q1`, `q3`, `sum`, `rms` | other summaries of the cells inside | (choice) |
| `"auto"` | bilinear when going finer, average when going coarser, nearest / mode for categories | everything |

These are GDAL's methods (through rasterio), so every file type gets the same choices. `coarsen=` uses the same
idea for the pyramid levels, plus `phase-mean` (the angle of the mean of e^(i·phase)) for wrapped radar phase.

### 1d. How it shows: an app window (Anant, 2026-12-13)

`zs.view()` starts a small local server and opens **Chrome or Edge in app mode**: its own window, no tabs, no
address bar. Edge is always present on Windows. If neither browser exists, it opens a normal browser tab;
`zs.view(store, window="tab")` forces one. Nothing extra to install. In a script or the command line it runs until
Ctrl+C; in Jupyter or an interactive session it runs in the background and returns at once.

### 1e. No maximum size (Anant, 2026-12-13)

A store can be any size (terabytes), and its pyramid any depth (e.g. 1,000 km x 1,000 km down to 1 cm = 19 levels).
**The viewer's memory is set by the screen, not the store.** With auto resolution it loads only the tiles the camera
needs, about 60-150 at a time on an iPad, whether the store is 50 MB or 5 TB. Only the disk limits what can be built.

What makes that work (all in v0):
1. **Detail per tile (a quadtree):** each tile on screen picks its own level from how big it looks, so near ground is
   fine and the horizon coarse. Each tile's colours and 3D ground come from the same level, so terrain always
   matches the colours (the AGU rule).
2. **A fixed-size tile cache:** a pool of tile slots in graphics memory (e.g. 512 tiles, ~60 MB), oldest reused first,
   instead of one texture per whole level (which broke near 16,000 cells a side).
3. **Precision:** each tile is drawn in its own local coordinates and the depth range follows the zoom, so
   cm-scale cells don't jitter across a 1,000 km scene (32-bit graphics numbers only resolve ~6 cm at 1,000 km).
4. **A builder for terabytes:** reads the source and writes the pyramid in blocks (memory stays small), in parallel,
   and resumable (a restarted build skips tiles already written).
5. **Forced high resolution:** `zs.view(store, resolution=1)` or the menu forces a cell size. First the viewer works
   out the cost ("needs 39,000 tiles = 5 GB; showing the nearest 512, the rest coarser"), warns, and lets the user
   raise the limit if the computer can take it.

Files stay manageable because tiles are sharded (section 3). A 1 m, 1,000 km store is ~4,000 files, not ~15 million.


**v0 contains:**

| Piece | What it does in v0 |
| --- | --- |
| `Grid` | CRS (EPSG / WKT), affine transform, shape; from any raster, from bounds, or by hand; auto UTM; level grids; alignment check |
| the base | sections 1b–1c: any GDAL file (or array) as the base; crs / resolution / bounds / resampling / units choices |
| `Store` | create (with a base), open, add_layer (any GDAL file or array, mapped onto the base with the chosen math), set_ground, rebuild, rebuild_layer, remove_layer, describe, read, validate |
| kinds | terrain, continuous, difference, coherence, fraction, phase, **categorical** (classes, names, colours, mode coarsening); several dates of a layer get a date picker. RGB imagery and the time-series player come in **0.2** |
| size | no maximum (section 1e): per-tile detail, tile cache, precision, block-wise resumable builder, forced resolution with cost warnings |
| format | the demo format, written down in `docs/format.md` (section 3) |
| viewer | a new tile engine (section 1e) with the AGU viewer's interface: menu built from the store's layers (grouped by kind, with a date picker), one map or two linked maps, auto / forced resolution, terrain at the colours' resolution, exaggeration slider, legend, fps + resolution box, touch + mouse, full-screen button |
| precise data | section D14: int16 display tiles + a full-precision copy per layer; `read(precise=True)`; existing Zarr arrays / xarray as inputs |
| value readout | tap or click a cell: its exact value (from the precise copy), units and coordinates |
| `view()` | local server (HTTP range requests, quiet) + app window / tab; in local Jupyter, an iframe (`zs.view(store, inline=True)`) |
| `publish()` | static folder: viewer + store; offline copy (service worker, versioned) of the whole store when small (default under 1 GB: whole shard files, ranges answered from the saved copy), otherwise of the tiles already viewed |
| CLI | `view`, `publish`, `demo` |
| example | `zarrscape.examples.synthetic()`: a 4 km synthetic site (terrain, snow, a "model", its error), used by `demo`, the README and the tests |
| tests | pytest (grid, kinds, pyramid, store round trip, validate, server) + a headless-Chrome viewer check on the synthetic store |
| docs | README (install, the example above, one screenshot, format summary), `docs/format.md`, CHANGELOG |
| release | GitHub repo + PyPI 0.1.0 (each step only with Anant's OK) |

**Coming in 0.2 (~Jan 14):** RGB imagery (3-band images drawn as the image), the time-series player (date slider + play).

**Not in v0 (moved to v1):** xarray cubes with extra dimensions (time, band) as one input (2D arrays and DataArrays
are in v0), terrain download (3DEP / Copernicus), compare / swipe, 2D mode, markers (e.g. SNOTEL pins), anywidget for Colab /
VS Code, the MkDocs site, the SnowEx atlas HDF5 reader, the in-situ points tool. The **exaggeration slider moves into
v0**: flat places (fields, coasts) need more of it than mountains, and the default comes from the relief.

**Done means:** in a fresh virtual environment on Windows (and on Linux / macOS through CI),
`pip install zarrscape` then `zarrscape demo` opens a window showing the synthetic site in 3D, and the README
example works on Anant's Banner Summit GeoTIFFs.

---

## 2. v1 (Jan–Feb 2027)

| Piece | What it adds |
| --- | --- |
| Zarr v3 + GeoZarr multiscales | written through zarr-python 3; v0 stores still read |
| more inputs | `zs.view(xarray_dataset)`, Zarr groups, the SnowEx atlas HDF5 |
| reprojection | `add_layer(..., resample="bilinear")` reprojects a raster onto the grid |
| terrain download | `store.fetch_terrain("3dep")` (Copernicus 30 m elsewhere) |
| big layers | paged textures (Grand Mesa scale) |
| viewer | value readout (tap a point), compare (A minus B, swipe), 2D mode, exaggeration slider, markers, wrapped phase (cyclic colours, complex mean) |
| notebooks | anywidget (Colab, VS Code, JupyterHub) |
| docs | MkDocs site on GitHub Pages: tutorials that run in CI |

---

## 3. The store format (Zarr v3 + sharding, written down in `docs/format.md`)

Versioned as `"zarrscape_format": "0.1"`; written through zarr-python (>= 3.4).
- **A store is a folder (a Zarr v3 group).** Each layer is a group; each level of its pyramid is an array (`0` =
  finest, then coarser). Every level is a power-of-two multiple of the base cell, or a list of cell sizes the user
  gave (as the AGU demo's 3 / 6 / 15 / 30 / 60 / 99 m LiDAR).
- **Arrays:** int16, value = stored x `scale_factor` + `add_offset` (layer attributes); fill value -32768 = no
  data (-32767 reserved for the viewer); `dimension_names` `["y<n>", "x<n>"]` for level n (QUESTIONS Q6).
- **Sharding:** the viewer's tile = a 256 x 256 inner chunk. Shards hold up to 64 x 64 tiles (16,384 x 16,384 cells),
  inner codecs `bytes` (little endian) + `gzip` (browsers decode it natively), index at the end of each shard with
  `crc32c`. A shard with no data is not written; an empty tile inside a shard has the empty index entry.
  Banner ≈ 100 files; a 2 TB store ≈ 4,000.
- **Description:** zarr-python's consolidated metadata in the root `zarr.json`, plus `zarrscape.json`: one small file
  with everything the viewer needs (format version, CRS, base grid, ground, build number, layers, kinds, recipes,
  level shapes). The viewer reads only that file, then tiles.
- **Reading a tile (viewer):** fetch the shard's index once with an HTTP range request (the last 64 KB), cache it,
  then fetch the tile's bytes with a range request. Works on S3, GitHub Pages, any static host and the local server
  (which supports ranges).
- **Updates:** every request carries the build number (`?v=`), so a saved offline copy never mixes with a newer
  store (the 2026-12-06 AGU bug).
- Any zarr-python / xarray user opens the store directly; the tests prove it.

---

## 4. Files

```
zarrscape/
  pyproject.toml            name, version, dependencies (numpy; optional: rasterio)
  README.md   LICENSE (MIT)   CHANGELOG.md
  src/zarrscape/
    __init__.py             public names: Grid, Store, view, publish, __version__
    grid.py                 Anant: signatures + docstrings        Claude: bodies + tests
    store.py                Anant: signatures + docstrings        Claude: bodies + tests
    view.py                 Anant: signatures + docstrings        Claude: bodies + tests
    kinds.py                Claude drafts from the table in section 1, Anant reviews
    pyramid.py              Claude (coarsen, levels, pack / unpack, write_level, stats), Anant reviews
    readers.py              Claude (GeoTIFF on the grid, NumPy), Anant reviews
    server.py               Claude (local server), Anant reviews
    publish.py              Claude (static folder + offline copy), Anant reviews
    cli.py                  Claude (view / publish / demo), Anant reviews
    examples.py             Claude (the synthetic site), Anant reviews
    viewer/                 Claude ports the AGU viewer (index.html, app.js, tiles.js, ground.js, camera.js,
                            palettes.js, ui.js, sw.js), Anant reviews
  tests/                    pytest files + viewer/check_viewer.js (headless Chrome)
  docs/format.md
  .github/workflows/ci.yml  tests + ruff + build on Windows, Linux, macOS (Python 3.10 and 3.12)
```

Dependencies (required, Anant 2026-12-13): **numpy >= 2, zarr >= 3.4, rasterio (GDAL), pyproj**. **Python >= 3.12**
(zarr-python 3.4 needs it). rasterio's wheels include GDAL for Windows, macOS and Linux, so `pip install zarrscape`
works without system packages.

---

## 5. Schedule (Dec 14 – Jan 3)

| Dates | Anant | Claude | Milestone |
| --- | --- | --- | --- |
| Sun 14 – Mon 15 | signatures + docstrings: grid.py, store.py (the base, recipes, rebuild), view.py, `__init__` | pyramid.py (all coarsen methods, block-wise), kinds.py, examples.py (synthetic site) + tests; `docs/format.md` (section 3) | |
| Tue 16 – Thu 18 | review | Grid + Store bodies under Anant's docstrings: zarr-python sharded writes, block-wise, parallel, resumable; readers.py: any GDAL file onto the base (auto UTM, resolution, resampling, units, bands) + tests (zarr / xarray open the result) | **M1: a DEM in degrees + a 30 m layer become a valid Zarr v3 store; a 20 GB synthetic store builds with small memory** |
| Fri 19 – Sun 21 | review | the tile engine (per-tile detail, tile cache, precision) + the sharded reader (range requests, cached shard indexes), server.py (ranges), view.py (app window); the on-the-fly 1,000 km x 1,000 km, 1 cm test scene | **M2: `zs.view()` opens a window; the 1,000 km / 1 cm test scene zooms smoothly** |
| Mon 22 – Tue 23 | test files of other kinds (land cover, several dates) | interface from kinds (menu, legend, date picker), categorical, split view, auto / forced resolution with cost warnings, exaggeration slider; Banner rebuilt with the package | **M3: Banner looks like the AGU demo; land cover works** |
| Tue 23 | **checkpoint: on track?** | | |
| Wed 24 – Fri 26 | holidays | light: fixes from review | |
| Sat 27 – Mon 29 | review | publish.py (offline copy with shards), cli.py, headless viewer checks, README, CI | **M4: `zarrscape demo` + `publish` work** |
| Tue 30 – Thu 1 | OK each outward step | build the wheel, install into a clean venv (Windows, Linux, macOS via CI), TestPyPI upload | **M5: `pip install` from TestPyPI works in a fresh venv** |
| Fri 2 – Mon 5 | final review; GitHub + PyPI accounts | fixes; GitHub public; PyPI 0.1.0 | **v0.1.0 released** |
| ~Fri 16 Jan | | RGB imagery, time-series player | **0.2** |

Zarr v3 + sharding adds ~2.5 days, so the release moves to about Jan 3 with nothing cut (Anant, 2026-12-13).
**Dec 23 checkpoint:** if behind, Anant chooses what moves to 0.2. Never cut:
tests, the clean-venv install check, the format document.

---

## 6. How we work (Anant, 2026-12-13: agents build, Anant checks in)

Anant is busy with finals, so **agents build zarrscape from this plan, and Anant checks in at the milestones**.
This replaces the mixed way of working agreed earlier the same day.
- `CLAUDE.md`: the rules every agent follows (environment, what needs Anant's OK, code style, tests, reporting).
- `TASKS.md`: the fixed interfaces (Grid, Store, zarrscape.json, kinds) and 12 work packages, each with "done when"
  tests and milestones M1–M5.
- `PROGRESS.md`: what each agent built and tested, plus "Try it" commands. **This is where Anant checks in.**
- `QUESTIONS.md`: decisions and OKs only Anant can give. Agents keep working on other things meanwhile.
- The repo `AnantGahlaut/zarrscape` (public since 2026-12-15) is the home. GitHub Actions is the quality gate, and agents push to it
  after each WP. Making it public, releases and (Test)PyPI uploads happen only with Anant's OK. Commits carry no AI
  attribution.

---

## 7. Decisions

| # | Question | Decision |
| --- | --- | --- |
| D1 | Format | Zarr v3 + sharding from v0 (Anant, 2026-12-13; section 3); GeoZarr conventions where they fit; a single-file zip export for small stores in v1 |
| D2 | Writer | zarr-python >= 3.4, so Python >= 3.12 and NumPy >= 2 for users (Anant, 2026-12-13) |
| D3 | Stored values | int16 + scale for every level (Anant, 2026-10-21); the optional float copy of level 0 moves to v1 |
| D4 | Viewer code | plain JavaScript modules, no build step (recommended in draft 3, unchanged) |
| D5 | Jupyter | v0: iframe in local Jupyter; v1: anywidget |
| D6 | Big layers | no maximum size: per-tile detail + tile cache + precision + terabyte builder + sharding, all in v0 (Anant, 2026-12-13) |
| D7 | Docs | v0: README + format.md; v1: MkDocs on GitHub Pages |
| D8 | Name | zarrscape (Anant, 2026-12-13) |
| D9 | How it shows | app window (Chrome / Edge app mode), browser-tab fallback (Anant, 2026-12-13) |
| D10 | rasterio + pyproj | required, with lots of user choice (Anant, 2026-12-13) |
| D11 | The base | the main map is called "base"; everything lives on its grid at its resolution by default; the user chooses the base, its resolution, the mapping math and the pyramid math (sections 1b–1c) (Anant, 2026-12-13) |
| D12 | Map types | v0: continuous, terrain, differences + radar, categorical, several dates per layer; 0.2 (~Jan 14): RGB imagery, time-series player (Anant, 2026-12-13) |
| D13 | Release date | v0.1 around Jan 5, keeping everything in its scope (Anant, 2026-12-13) |
| D14 | Precise data | display tiles are always int16; a full-precision copy of every layer (the source's own type, e.g. float64, level 0 only) is kept in the store by default (`precise=False` to save space); `store.read(key, precise=True)`; the viewer shows a tapped cell's exact value from it (Anant, 2026-12-13) |
| D15 | Errors vs warnings | errors: an unknown kind, values that don't fit a precision the user set, anything that would clip or drop values. Warning + auto-fit: a kind's default step that can't fit the data's range (Anant, 2026-12-13) |
| D16 | `nearest` coarsening | the first cell of the 2 x 2 group that has data (top-left first); `mode` ties go to the smaller value (Anant, 2026-12-13) |
| D18 | The base's coordinates | always projected and in metres: `crs="auto"` = the local UTM zone; files in feet (e.g. State Plane) are reprojected to metres; a feet-based base CRS is an error; another metre-based CRS (e.g. Albers for continent-sized areas) may be chosen explicitly. Grids are north-up only; rotated or upside-down sources are reprojected by the readers (Anant, 2026-12-13) |
| D17 | Existing Zarr data | existing Zarr arrays and xarray DataArrays (e.g. float64) are inputs in v0 (moved from v1) (Anant, 2026-12-13) |
| D19 | "native" cells after a reprojection | when a source in degrees or feet is reprojected, its cell is GDAL's suggestion rounded down to a nice number (1, 2, 2.5 or 5 x 10^k: a 1 arc-second DEM at 44° N gives 26.87 m, so 25 m), and the grid's corners are snapped to whole cells, so stores of the same area line up. A source already in metres keeps its own cells and corners (Anant, 2026-12-13) |
| D20 | `crs="auto"` on a file in feet | the local UTM zone, as for degrees (Anant, 2026-12-13) |
| D21 | Height units | from the band's unit tag, then the vertical part of the CRS. Unknown = metres, except when the horizontal CRS is in feet: then an error asks for `vertical_units="m"` or `"ft"` (a feet DEM read as metres is 3.28 x too tall) (Anant, 2026-12-13) |
| D22 | Workers | threads, not processes (works on Windows, `transform` functions work, GDAL and gzip run in parallel on threads). Each worker owns whole shards and works in 4096 x 4096 pieces (about 1 GB each, whatever the input size). Default: CPU count - 1, capped so the workers fit in half the RAM (Anant, 2026-12-13) |
| D23 | Crop bounds | `bounds_crs="store"` (default), `"lonlat"` or any EPSG / WKT; never guessed from the numbers (Anant, 2026-12-13) |
| D24 | After a rebuild | the old store or layer is deleted only once the new one is fully built and in place; nothing else is ever deleted (Anant, 2026-12-14) |
| D25 | A height unit zarrscape doesn't recognise | an error asking for `vertical_units`; only a file that states no unit at all is taken as metres (D21) (Anant, 2026-12-14) |
| D26 | Examples | `zs.examples.synthetic()` (a 4 km fake site, seeded) and `zs.examples.giant_scene_server()` (1,000 km at 1 cm, tiles made on request, gzip level 0 so shard indexes are arithmetic); the synthetic site sits at real UTM 11N coordinates in Idaho, with precise copies for the terrain and the March snow only (Anant, 2026-12-14) |
| D27 | Banner Summit example | `zs.examples.banner_summit()`: 3 m terrain, the March 2021 LiDAR snow depth (levels 3 / 6 / 15 / 30 / 60 / 99 m), cropped Landsat 8 and NAIP in a small bundle attached to a GitHub Release (public data, cited; Anant approves the bundle before upload), downloaded once and cached; Sentinel-2 read straight from the public cloud archive by URL (Anant, 2026-12-14) |
| D28 | Satellite images in v0 | single-band layers (snow index NDSI, near-infrared); true colour comes with the RGB kind in 0.2 (D12) (Anant, 2026-12-14) |
| D29 | Multi-band layers (replaces D28; RGB moves into v0, changing D12) | kind `"bands"`: one array per level shaped (band, y, x), each tile one band of a 256 x 256 area, so the viewer fetches only the bands it shows; each band has its own int16 scale and offset and statistics; `views` name ways to show them: 1 band (a colour scale), 2 bands (a normalised difference, e.g. NDSI, computed live) or 3 bands (RGB with a brightness stretch per band); no precise copy by default (Anant, 2026-12-14) |
| D30 | Shard size per array | each array's tiles per shard is the largest power of two up to the store's (64) that still gives at least 16 shards, so a medium-sized layer is built on all cores; each level lists its own (Anant, 2026-12-14) |
| D31 | Default gzip level | 1 (was 6): on real tiles it compresses about 5 x faster for 1-3 % bigger files (int16 ratio 1.42 vs 1.43); any level 1-9 can still be chosen per store. Found while making medium builds 3 x faster (WP5b) (Anant, 2026-12-14) |
| D32 | Reading a layer once | a layer whose scanned values fit in memory (2 GB, and at most an eighth of the machine's) keeps the scan's blocks for level 0, so its file is read once (two 100 MB files: about 3.9 x faster than before WP5b instead of 3.2 x); a bigger layer is read again piece by piece, so memory stays bounded whatever the size (D22) (Anant, 2026-12-14) |
| D33 | What `zs.serve()` returns | a `Server` object (`.url`, `.view_url`, `.close()`, a `with` block), not a bare URL, so the server can be stopped (Anant, 2026-12-14) |
| D34 | How the viewer looks | minimal: the terrain with its layer on a black background, a small colour bar, a line of text (layer, date, resolution: one cell size, or colour and terrain when they differ), tap for the exact value; no panels or buttons. Everything is chosen in code (`zs.view` / `zs.publish` options, also in the page's address): layers (up to 4 linked maps), shading (soft default, strong, flat, sun with direction, height and strength), layer list (on by default only with 2+ drapeable layers), legend, text, exaggeration, resolution. Hidden keys: M, R, F, + / - (Anant, 2026-12-15; the galaxy background he first suggested was dropped the same day as feature creep) |

**Still to decide (before Dec 27):**

| # | Question | Options | Recommendation |
| --- | --- | --- | --- |
| N1 | GitHub home | AnantGahlaut/zarrscape / a CryoGARS organisation repo | ask the lab; Anant's account if no answer by Dec 22 |
| N2 | First version number | 0.1.0 / 0.0.1 | 0.1.0 (first usable release) |
| N3 | PyPI publishing | trusted publishing from GitHub Actions / an API token | trusted publishing (no token on the laptop); needs a PyPI account with 2FA, which Anant makes |
| N4 | The AGU demo page | leave it / rebuild it with zarrscape 0.1 | rebuild in January, as the v1 showcase |
| N5 | Maximum size | **decided:** none (D6, section 1e) | |
