# zarrscape — plan (draft 2, 2026-10-19; name chosen: zarrscape)

**Goal:** `pip install zarrscape`, then three lines of Python put any gridded data (terrain, snow depth, radar,
model output) on 3D terrain in a window, streaming only the tiles the camera needs. The same store and viewer work
on a laptop, in Jupyter, and on a static web host (the lab's production site), with no server code.

Starting point: the SnowEx tiles prototype (kept locally) and the swath viewer
(`<research repo>/ml/viewer/swath_viewer.html`, `<research repo>/ml/prep/tile_store.py`). Both work today, on Banner Summit and the
Grand Mesa UAVSAR swath. This package turns them into one clean, documented library.

How we work: this file lists every module and every public method with its signature and job. We fill them in
together, one method at a time. Anant writes or reviews each one; nothing is "done" until it has a test and a
docstring.

---

## 1. Design decisions (and why)

### 1.1 Python first, command line second

The main way in is Python:

```python
import zarrscape as zs

zs.view("grand_mesa.zarr")                          # an existing store: opens a viewer window
zs.view("https://example.org/grand_mesa.zarr")      # a store on the web works the same way
```

Building a store is also Python:

```python
store = zs.Store.create("site.zarr", grid=zs.Grid.from_raster("dem.tif"))
store.add_layer("elevation", "dem.tif", kind="terrain")
store.add_layer("snow_depth_20210315", "depth.tif", kind="snow_depth", date="2021-03-15")
store.set_ground("elevation")
zs.view(store)
```

**Is a command line needed?** It isn't essential. Three reasons to still ship a small one:
1. **Opening a store without writing code:** `zarrscape open site.zarr`. A collaborator who doesn't use Python can
   look at our data.
2. **Batch jobs on clusters:** a Slurm script can build a store with one line, no Python file needed.
3. **Publishing:** `zarrscape publish site.zarr out/` writes the viewer next to the store, ready for any web host.

The command line holds no logic of its own. Each command calls the same Python function, so it's about 40 lines
and can't drift from the library.

### 1.2 What "just import zarr and open it" means

Three cases, all handled by `zs.view(...)`:

| What you pass | What happens |
| --- | --- |
| A path or URL of a zarrscape store | opens it directly; nothing is copied |
| A `zarr.Group` or an `xarray.Dataset` / `DataArray` that has coordinates and a CRS | builds the tile pyramid into a temporary store, then opens it |
| Plain NumPy arrays plus a `Grid` | same as above |

So someone with ordinary Zarr or xarray data can view it with one call. Our own stores are just the version that is
already tiled, so it opens instantly.

### 1.3 A window, not a browser tab, but browser technology underneath

`view()` starts a tiny local web server and opens **Chrome or Edge in app mode**: its own window, no tabs, no
address bar. If neither is installed, it opens a normal browser tab. In Jupyter, it shows inline instead.

Why not a desktop toolkit (Qt, PyVista)? They are heavy installs that break across machines, and the web host
would need a second viewer anyway. One WebGL viewer covers every case.

### 1.4 The rule that decides what everything is drawn on

- Every store has **one base grid**: CRS, origin, cell size and shape.
- Every layer sits on the base grid or an **exact power-of-two multiple** of it, with the same origin (3 m base
  -> 6 m radar, 12 m, 24 m...). `add_layer` checks this, and reprojects a raster onto the grid when asked.
- The store names its **ground layer** (`"ground": "elevation"`). Everything is draped on it.
- **No ground layer:** the viewer shows a flat 2D map.
- **Optional:** `store.fetch_terrain(source="3dep")` downloads terrain for the grid (3DEP where it exists,
  Copernicus 30 m elsewhere). This is how the Grand Mesa swath got its ground.

### 1.5 Layers describe themselves, so the interface builds itself

Each layer records its **kind**, which sets defaults for colours, units and how levels are coarsened.

| Kind | Coarser levels by | Default colours | Example |
| --- | --- | --- | --- |
| terrain | mean | terrain | elevation |
| snow_depth | mean | blues | LiDAR depth |
| difference | mean | diverging, centred on 0 | model minus LiDAR |
| phase | complex mean (angle of the mean of exp(i·phase)) | cyclic | wrapped interferogram |
| coherence | mean | grey, 0–1 | InSAR coherence |
| fraction | mean | greens, 0–1 | canopy cover |
| category | most common value | qualitative | land cover |
| generic | mean | viridis | anything else |

Layers can also carry `date` or `date1`/`date2` (pairs). The interface groups layers by kind and shows a date or
pair picker when a group has more than one.

### 1.6 The store format (written down, versioned)

Plain Zarr v2, readable by any Zarr tool.
- Each layer is a group of levels: 0 = finest, then each next level 2 × 2 coarser.
- Each level is int16 in 256 × 256 zlib chunks: value = stored × scale + offset; −32768 = no data. Empty chunks
  are not written.
- The root `.zattrs` holds: `zarrscape` version, CRS (EPSG and WKT), base grid, ground layer, the layer list, and
  for each level the list of chunks that exist (so the viewer never asks for a missing one).
- Consolidated metadata goes in `.zmetadata`, plus `zmetadata.json` for web hosts that hide dot-files.
- Level groups follow the `multiscales` convention (as in OME-Zarr and GeoZarr), so other tools can read the pyramid.
- The spec lives in `docs/format.md` and has its own version number.

---

## 2. Files

```
zarrscape/
  pyproject.toml            name, version, dependencies (numpy; optional: rasterio, xarray, zarr)
  README.md                 what it is, one screenshot, the three-line example, links to the docs
  LICENSE                   MIT
  CHANGELOG.md
  src/zarrscape/
    __init__.py             public names: Grid, Store, view, publish, open_store, __version__
    grid.py                 the base grid: CRS, transform, shape; alignment checks; pixel <-> map coordinates
    kinds.py                the layer kinds table (section 1.5): coarsening rule, colours, units
    pyramid.py              building levels, packing to int16, writing chunks
    store.py                Store: create, open, add_layer, set_ground, remove_layer, describe, validate
    readers.py              GeoTIFF, NumPy, xarray, zarr.Group, and the SnowEx atlas HDF5 -> arrays on the grid
    terrain.py              optional: fetch 3DEP / Copernicus terrain for a grid
    server.py               small local web server (byte ranges, CORS, quiet logs)
    view.py                 view(): app window / browser tab / Jupyter inline
    publish.py              copy the viewer next to a store for static hosting
    cli.py                  thin command line over the functions above
    viewer/
      index.html            page layout only
      app.js                start-up: read the store description, build the interface
      tiles.js              tile queue, level choice, textures
      ground.js             terrain meshes, skirts, levels of detail
      camera.js             orbit / pan / zoom, aim on the ground, 2D mode
      palettes.js           colour scales (incl. cyclic), legends
      ui.js                 layer list, date / pair picker, value readout, compare, exaggeration
  tests/
    test_grid.py  test_kinds.py  test_pyramid.py  test_store.py  test_readers.py  test_server.py
    viewer/check_viewer.js  headless Chrome check (loads, zooms, every layer, no errors), run in CI
  docs/                     MkDocs + Material theme
    index.md                what and why, gallery
    getting-started.md      install, first view in three lines
    concepts.md             grid, ground, layers, kinds, pyramids, streaming
    tutorials/geotiff.md    your GeoTIFFs -> a store -> a window
    tutorials/jupyter.md    viewing inside a notebook
    tutorials/publish.md    putting a store online (GitHub Pages, S3)
    tutorials/snowex.md     the Grand Mesa UAVSAR swath example
    format.md               the store specification (versioned)
    api.md                  generated from docstrings (mkdocstrings)
    faq.md
  examples/
    tiny_synthetic.py       makes a 2 km synthetic site, so every tutorial runs without downloading anything
```

---

## 3. Methods (fill in together, one at a time)

**Status key:** ⬜ not started · 🟨 drafted · ✅ done (tested + documented). Each has an owner: Anant, Claude or both.

### grid.py
| Method | Job | Status | Owner |
| --- | --- | --- | --- |
| `Grid(crs, transform, shape)` | dataclass: CRS (EPSG or WKT), affine transform, (rows, cols) | ⬜ | |
| `Grid.from_raster(path)` | the grid of an existing GeoTIFF | ⬜ | |
| `Grid.from_bounds(crs, bounds, cell)` | a grid covering bounds, corners snapped to the cell size | ⬜ | |
| `Grid.cell` / `.bounds` / `.extent_m` | properties | ⬜ | |
| `Grid.level(n)` | the grid of pyramid level n (cell × 2ⁿ, same origin) | ⬜ | |
| `Grid.aligned(other)` | is `other` the same grid or an exact power-of-two multiple of it? | ⬜ | |
| `Grid.to_xy(rows, cols)` / `Grid.to_rowcol(x, y)` | cell centres <-> map coordinates | ⬜ | |
| `Grid.to_json()` / `Grid.from_json(d)` | for the store description | ⬜ | |

### kinds.py
| Method | Job | Status | Owner |
| --- | --- | --- | --- |
| `KINDS` | the table in section 1.5 | ⬜ | |
| `kind_info(kind)` | defaults for one kind; unknown kinds fall back to `generic` | ⬜ | |
| `pick_scale(array, kind)` | int16 scale and offset that keep the data's precision (e.g. 1 mm for depth, 0.1 mrad for phase) | ⬜ | |

### pyramid.py
| Method | Job | Status | Owner |
| --- | --- | --- | --- |
| `coarsen(a, how)` | one level 2 × 2 coarser: mean / complex-mean / max / mode, ignoring no-data | ⬜ | |
| `levels(a, how, min_size=96)` | all levels down to about one screen | ⬜ | |
| `pack(a, scale, offset)` / `unpack(q, scale, offset)` | float <-> int16 with the no-data value | ⬜ | |
| `write_level(dir, a, scale, offset)` | 256 × 256 zlib chunks, skip empty; returns the chunks written | ⬜ | |
| `stats(a)` | p2, p98, min, max, valid share (for colour ranges) | ⬜ | |

### store.py
| Method | Job | Status | Owner |
| --- | --- | --- | --- |
| `Store.create(path, grid, title=None)` | new empty store | ⬜ | |
| `Store.open(path_or_url)` | read an existing store (local or web) | ⬜ | |
| `Store.add_layer(key, data, kind, *, date=None, date1=None, date2=None, cell=None, units=None, label=None, resample=None)` | data = path / array / DataArray; check or reproject onto the grid; build and write the pyramid; update the description | ⬜ | |
| `Store.set_ground(key)` | which layer the viewer drapes everything on | ⬜ | |
| `Store.remove_layer(key)` | delete a layer and update the description | ⬜ | |
| `Store.layers` / `Store.describe()` | list of layers / a readable summary | ⬜ | |
| `Store.read(key, level=0, window=None)` | layer values back as a float array (for analysis, and for tests) | ⬜ | |
| `Store.validate()` | every listed chunk exists, every layer aligns, ground is set | ⬜ | |
| `Store.fetch_terrain(source="3dep")` | calls terrain.py, adds the ground layer | ⬜ | |
| `_write_description()` | root `.zattrs` + consolidated metadata, atomic (write then rename) | ⬜ | |

### readers.py
| Method | Job | Status | Owner |
| --- | --- | --- | --- |
| `read_geotiff(path, grid, resample)` | onto the store grid (rasterio, optional install) | ⬜ | |
| `read_xarray(obj, grid, resample)` | DataArray / Dataset with a CRS (rioxarray-style or CF) | ⬜ | |
| `read_zarr_group(group)` | a plain Zarr array with georeferencing attributes | ⬜ | |
| `read_atlas_hdf5(path, dataset)` | the SnowEx Field Atlas archive (our own use) | ⬜ | |

### terrain.py (optional extra)
| Method | Job | Status | Owner |
| --- | --- | --- | --- |
| `fetch_3dep(grid)` | 3DEP terrain for the grid (the method used for the Grand Mesa swath) | ⬜ | |
| `fetch_copernicus(grid)` | Copernicus 30 m DEM, worldwide fallback | ⬜ | |

### server.py / view.py / publish.py / cli.py
| Method | Job | Status | Owner |
| --- | --- | --- | --- |
| `serve(path, port=None)` | background local server for one store + the viewer; returns its URL | ⬜ | |
| `view(obj, *, layer=None, window="app")` | section 1.2 and 1.3: app window / tab / Jupyter inline | ⬜ | |
| `publish(store, out_dir)` | viewer + store as plain files for any static host | ⬜ | |
| `main()` | `zarrscape open | build | publish` | ⬜ | |

### viewer (JavaScript)
| Piece | Job | Status | Owner |
| --- | --- | --- | --- |
| split the prototype into modules | same behaviour, smaller files | ⬜ | |
| interface from layer kinds | groups, date / pair picker | ⬜ | |
| value readout | click a point: value, units, coordinates | ⬜ | |
| compare | layer A minus layer B, or a swipe | ⬜ | |
| 2D mode + exaggeration slider | | ⬜ | |
| texture paging | big levels (Grand Mesa) in pieces, not one texture | ⬜ | |

---

## 4. Order of work

1. `grid.py`, `kinds.py`, `pyramid.py` + their tests (the core; pure NumPy).
2. `store.py` (create, add_layer from arrays, set_ground, describe, read, validate).
3. `server.py` + `view.py`; the viewer reads the new description. **First milestone: the synthetic example opens in
   a window.**
4. `readers.py` (GeoTIFF, xarray, zarr), then rebuild the Grand Mesa swath with the package. **Second milestone.**
5. Viewer additions (readout, compare, 2D, paging), `publish.py`, `cli.py`.
6. Documentation (tutorials run in CI on the synthetic example), then GitHub (Anant's account, private until ready),
   then PyPI. Each outward step only with Anant's OK.

## 5. Names

`zarrscape` (import as `zarrscape`) says exactly what it is. Free on PyPI (checked 2026-10-18), as are
`zarrscape`, `terradrape`, `geodrape` and `tilescape`. A shorter brand name (e.g. `terradrape`: draping data on
terrain) can be decided later; the import name is the only thing that is hard to change after release.
