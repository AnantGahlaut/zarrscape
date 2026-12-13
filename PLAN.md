# zarrscape — plan (draft 4, 2026-12-13)

**Goal:** `pip install zarrscape`, then a few lines of Python put any gridded data (terrain, snow depth, radar,
model output) on 3D terrain in a window, streaming only the tiles the camera needs. The same store and viewer work
on a laptop and on any static web host (GitHub Pages, S3, the lab's server), with no server code.

**Deadline:** v0 on PyPI by **Wed 31 Dec 2026**. v1 in Jan–Feb 2027.

**Starting point:** the AGU 2026 demo (`<research repo>/results/snow_depth_agu2026_site`, live at
anantgahlaut.github.io/snow-depth-agu2026). Its viewer already does tiled streaming, split view, auto/fixed resolution,
terrain at the colours' resolution, touch, offline copy and versioned updates, tested on an iPad. Its store builder
(`<research repo>/ml/AGU/build_agu_page_store.py`) already writes the format. v0 turns these into a general package; the
Banner Summit store becomes the first real example and the regression test.

**What changed since draft 3 (2026-10-21):**
- Split into **v0** (ship by Dec 31) and **v1** (later). Everything not needed for "pip install, build a store,
  view it, publish it" moves to v1.
- **Format:** v0 uses the demo format (Zarr v2-style files, our own writer, NumPy only); Zarr v3 moves to v1
  (Anant, 2026-12-13; replaces D1/D2 for v0).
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

**v0 contains:**

| Piece | What it does in v0 |
| --- | --- |
| `Grid` | CRS (EPSG / WKT), affine transform, shape; from a GeoTIFF or by hand; pyramid level grids; alignment check |
| `Store` | create, open, add_layer (NumPy array or GeoTIFF on the grid or an exact power-of-two multiple), set_ground, remove_layer, describe, read, validate |
| kinds | terrain, snow_depth, difference, coherence, fraction, phase (unwrapped, plain mean), generic: colours, units, coarsening |
| format | the demo format, written down in `docs/format.md` (section 3) |
| viewer | the AGU viewer made general: menu built from the store's layers (grouped by kind, with a date picker), one map or two linked maps, auto / fixed resolution, terrain at the colours' resolution, legend, fps + resolution box, touch + mouse, full-screen button |
| `view()` | local server (byte ranges, quiet) + app window / tab; in local Jupyter, an iframe (`zs.view(store, inline=True)`) |
| `publish()` | static folder: viewer + store + offline copy (service worker, versioned) |
| CLI | `view`, `publish`, `demo` |
| example | `zarrscape.examples.synthetic()`: a 4 km synthetic site (terrain, snow, a "model", its error), used by `demo`, the README and the tests |
| tests | pytest (grid, kinds, pyramid, store round trip, validate, server) + a headless-Chrome viewer check on the synthetic store |
| docs | README (install, the example above, one screenshot, format summary), `docs/format.md`, CHANGELOG |
| release | GitHub repo + PyPI 0.1.0 (each step only with Anant's OK) |

**Not in v0 (moved to v1):** Zarr v3, xarray / Zarr inputs, reprojection, terrain download (3DEP / Copernicus),
paged textures for layers above ~16,000 cells a side, value readout, compare / swipe, 2D mode and exaggeration slider,
markers (e.g. SNOTEL pins), anywidget for Colab / VS Code, the MkDocs site, the SnowEx atlas HDF5 reader, the
in-situ points tool.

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

## 3. The store format (v0, written down in `docs/format.md`)

The format the AGU demo uses, cleaned up and versioned (`"zarrscape_format": "0.1"`).
- A store is a folder. Each layer is a group; each level of its pyramid is a Zarr v2 array (`.zarray`, `.zattrs`):
  level 0 = finest, then 2 x 2 coarser (power-of-two multiples of the base grid). Layers may also give their own list
  of cell sizes (as the demo's 3 / 6 / 15 / 30 / 60 / 99 m LiDAR).
- Values are int16 in 256 x 256 zlib chunks, named `row.col`: value = stored x scale + offset; -32768 = no data;
  -32767 is reserved for the viewer. Empty chunks are not written.
- The root `.zattrs` holds the format version, CRS, base grid, ground layer, build number and the layer list. For each
  level it lists the chunks that exist, so the viewer never asks for a missing one.
- Consolidated metadata: `.zmetadata`, plus `zmetadata.json` for web hosts that hide dot-files.
- Every request from the viewer carries the build number (`?v=`), so a saved offline copy can never mix with a newer
  store (the 2026-12-06 AGU bug).
- Readable by zarr-python and xarray as Zarr v2 arrays.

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

Dependencies: **numpy** only (required). Optional extra `zarrscape[geotiff]` = rasterio. pyproj moves to v1 (only
needed for reprojection and latitude / longitude readout). zarr-python moves to v1.

---

## 5. Schedule (Dec 14–31)

| Dates | Anant | Claude | Milestone |
| --- | --- | --- | --- |
| Sun 14 – Mon 15 | signatures + docstrings: grid.py, store.py, view.py, `__init__` | pyramid.py, kinds.py, examples.py (synthetic site) + tests; `docs/format.md` | |
| Tue 16 – Wed 17 | review | Grid + Store bodies under Anant's docstrings + tests (write, read back, validate) | **M1: the synthetic store is written and passes validate()** |
| Thu 18 – Fri 19 | review | server.py, view.py, viewer port reading any store | **M2: `zs.view(synthetic)` opens a window** |
| Sat 20 – Sun 21 | Banner GeoTIFFs for the example | GeoTIFF reader; Banner store rebuilt with the package; viewer menu from kinds + dates | **M3: Banner through the package looks like the AGU demo** |
| Mon 22 – Tue 23 | review | publish.py (offline copy), cli.py, headless viewer check, README, CI | **M4: `zarrscape demo` + `publish` work** |
| Wed 24 – Fri 26 | holidays | light: fixes from review | |
| Sat 27 – Sun 28 | OK each outward step | build the wheel, install into a clean venv, TestPyPI upload | **M5: `pip install` from TestPyPI works in a fresh venv** |
| Mon 29 – Tue 30 | final review; GitHub + PyPI accounts | fixes; GitHub public; PyPI 0.1.0 | **v0.1.0 released** |
| Wed 31 | | buffer | |

If something slips, cut in this order: Jupyter inline, the full-screen button, CI on macOS. Never cut: tests, the
clean-venv install check, the format document.

---

## 6. How we work (Anant, 2026-12-13: mixed)

1. **Core (grid.py, store.py, view.py, `__init__`):** Anant writes the files, class definitions, method
   signatures and rough docstrings. Claude fills in the bodies and tests under them, keeping Anant's docstring
   marked `ORIGINAL (Anant):` until he has checked the method. No changes to his signatures without asking.
2. **Everything else:** Claude drafts code, docstrings and tests from this plan, one module at a time; Anant reviews
   the diff and changes anything before the next module.
3. Anant's code style throughout: one step per line, descriptive names, named keyword arguments, plain loops,
   short `#` comments.
4. Each session ends with a local commit, with no Claude attribution in commit messages. Pushing, making the GitHub
   repo public and uploading to (Test)PyPI happen only with Anant's OK each time.

---

## 7. Decisions

| # | Question | Decision |
| --- | --- | --- |
| D1 | Format | v0: demo format (Zarr v2-style); v1: Zarr v3 + GeoZarr, still reading v0 (Anant, 2026-12-13) |
| D2 | Writer | v0: our own (NumPy + zlib); v1: zarr-python 3 (Anant, 2026-12-13) |
| D3 | Stored values | int16 + scale for every level (Anant, 2026-10-21); the optional float copy of level 0 moves to v1 |
| D4 | Viewer code | plain JavaScript modules, no build step (recommended in draft 3, unchanged) |
| D5 | Jupyter | v0: iframe in local Jupyter; v1: anywidget |
| D6 | Big layers | one texture per level in v0 (fine up to ~16k cells a side; Banner at 3 m is 5,515); paged textures in v1 |
| D7 | Docs | v0: README + format.md; v1: MkDocs on GitHub Pages |
| D8 | Name | zarrscape (Anant, 2026-12-13) |

**Still to decide (before Dec 27):**

| # | Question | Options | Recommendation |
| --- | --- | --- | --- |
| N1 | GitHub home | AnantGahlaut/zarrscape / a CryoGARS organisation repo | ask the lab; Anant's account if no answer by Dec 22 |
| N2 | First version number | 0.1.0 / 0.0.1 | 0.1.0 (first usable release) |
| N3 | PyPI publishing | trusted publishing from GitHub Actions / an API token | trusted publishing (no token on the laptop); needs a PyPI account with 2FA, which Anant makes |
| N4 | The AGU demo page | leave it / rebuild it with zarrscape 0.1 | rebuild in January, as the v1 showcase |
