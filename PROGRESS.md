# zarrscape progress log

Agents append one entry per work package (or per day of work), newest at the bottom; see CLAUDE.md "Reporting".
Anant reads this at check-ins.

Template:

```
## YYYY-MM-DD · WP<n> <name> · ✅ / 🟨 / ⛔
Built: files and what they do (one line each).
Tests: N passed, M failed (names of failures); slow tests and their timings.
Not done / problems: ...
Try it: one or two commands Anant can run.
```

---

## 2026-12-13 · planning · ✅
Built: PLAN.md draft 4 (v0 scope, the base and its choices, no maximum size, Zarr v3 + sharding, schedule), CLAUDE.md
(rules for agents), TASKS.md (interfaces + 12 work packages), this log, QUESTIONS.md.
Decisions made today by Anant: name zarrscape; app window with tab fallback; rasterio + pyproj required; the base;
no maximum size; Zarr v3 + sharding written by zarr-python (Python >= 3.12); all map types (RGB + time-series player
in 0.2); release around Jan 3; agents build, Anant checks in at M1-M5.
Try it: read TASKS.md section A (the interfaces) and B (the order). WP0 is next.

## 2026-12-13 · WP0 Project setup + the quality gate · ✅
Built:
- `pyproject.toml`: dependencies, dev extras, and the ruff / mypy / pytest / coverage settings (90 % gate, doctests on).
- `src/zarrscape/__init__.py`: the version, `0.1.0.dev0`.
- `src/zarrscape/cli.py`: `zarrscape --version` and help, plus `run()` dispatch for future commands.
- `src/zarrscape/__main__.py`: `python -m zarrscape`.
- `src/zarrscape/viewer/README.md`.
- `tests/`.
- `.github/workflows/ci.yml`:
  - lint and types;
  - tests on Windows / Linux / macOS x Python 3.12 / 3.13;
  - viewer checks;
  - package: the wheel built and installed into a fresh venv on all three systems;
  - slow tests, on manual trigger.
- `.pre-commit-config.yaml`.
- The private repo https://github.com/AnantGahlaut/zarrscape.

Tests: 12 passed, coverage 100 %.
- 9 tests: test_version_is_a_development_release_of_0_1_0, test_installed_metadata_matches_the_package_version,
  test_python_dash_m_runs_the_command_line, test_python_dash_m_exits_with_the_exit_code_of_main,
  test_version_flag_prints_the_version_and_exits_cleanly, test_no_command_prints_the_usage_and_returns_zero,
  test_an_unknown_argument_is_an_error_with_exit_code_2, test_parser_is_named_zarrscape,
  test_run_calls_the_chosen_command_and_returns_its_exit_code.
- 3 doctests.

"Done when":
- First CI run green on every job (slow skipped as intended):
  https://github.com/AnantGahlaut/zarrscape/actions/runs/49182458785, then after the review fixes
  https://github.com/AnantGahlaut/zarrscape/actions/runs/49183909005.
- A deliberately broken commit (unused import) on a throwaway branch failed the lint job with F401:
  https://github.com/AnantGahlaut/zarrscape/actions/runs/49182660801. The branch was deleted.
- pre-commit blocks a local commit with a ruff error: tested in a temporary clone (exit 1, nothing committed).

Review: a fresh reviewer found 10 items, and all were fixed except the last one in this list.
- Separate CI concurrency per event, so a push can't cancel a slow run.
- The slow job passes while there are no slow tests (exit code 5).
- No empty command list in the CLI.
- PLAN.md restored: the ruff hook had reformatted its example code. ruff now formats Python only, with `force-exclude`.
- Stronger version and `python -m` tests.
- The wheel check is an allowlist.
- Doctests run locally too.
- checkout v5, setup-python v6, setup-node v5 with Node 22, setup-chrome v2.
- The README / viewer wording matches what exists.
- Not changed: the first WP0 commit's subject is 78 characters (it's on GitHub already, and pushed history isn't
  rewritten).

History: before the first push, older local commit messages were reworded to drop "Co-Authored-By" lines. A backup
bundle of the old history is kept outside the repo.

Try it: `.venv\Scripts\zarrscape --version` · `.venv\Scripts\python -m pytest` · the Actions tab on GitHub.

## 2026-12-13 · WP1 kinds.py + pyramid.py · ✅
Built:
- `src/zarrscape/kinds.py`:
  - the approved kinds table (`KindInfo`: zoom-level math, mapping finer / coarser, colours, units, int16 step, fixed
    colour range);
  - `kind_info` (an unknown kind is an error);
  - `nice_step`;
  - `pick_scale`: auto-fit with a warning when a default can't fit; a step the user chose that can't fit is an error;
    offsets on the step; never finer than float64 resolves.
- `src/zarrscape/pyramid.py`:
  - `coarsen` with mean / median / min / max / mode / nearest / phase-mean, worked in strips of rows;
  - `coarser_shape`, `level_shapes`, `blocks`;
  - `pack` / `unpack` (int16, never clips, refuses bad scales);
  - `stats`.

Tests: 115 passed (106 tests + 9 doctests), coverage 100 %. Among them:
- test_the_kinds_table_matches_the_approved_defaults;
- test_an_unknown_kind_is_an_error_naming_the_valid_kinds;
- test_a_default_step_that_cannot_fit_auto_fits_with_a_warning;
- test_a_step_the_user_chose_that_cannot_fit_is_an_error;
- test_values_on_the_step_come_back_exactly;
- test_a_range_that_exactly_fills_the_codes_is_accepted;
- test_each_method_ignores_no_data_in_a_group;
- test_a_group_with_no_data_at_all_stays_no_data;
- test_odd_rows_and_columns_make_half_groups_at_the_edges;
- test_mode_tie_goes_to_the_smaller_class;
- test_nearest_skips_no_data_in_reading_order;
- test_phase_mean_averages_across_the_wrap;
- test_block_by_block_equals_the_whole_level_at_once (3000 x 2500 and 1001 x 777, every method);
- test_pack_refuses_values_that_do_not_fit_instead_of_clipping;
- test_pack_refuses_infinity_and_a_bad_scale_or_offset.

CI: https://github.com/AnantGahlaut/zarrscape/actions/runs/49208949250, green on every job.

Review: a fresh reviewer found 4 bugs and 6 smaller items, all fixed:
- step rounding broke for tiny steps;
- offsets weren't on the step (0 came back as -0.00005);
- a range that exactly fills the codes was refused;
- NaN or infinite scales and offsets got through;
- huge values overflowed;
- infinity inside coarsening;
- memory: a 16,384-cell block would peak at 6-13 GB. Strips bring it to about 1.3-1.9 GB (upper bound), and the
  median dropped from ~70 s to ~22 s per block;
- tests that checked less than their names;
- TASKS.md A4 didn't match the code. It now does (QUESTIONS.md Q4);
- `coarsen_blockwise` (test-only) moved into the tests;
- `level_shapes`' unused parameter (a 0 looped forever) removed.

Try it:
`.venv\Scripts\python -c "from zarrscape.pyramid import coarsen; print(coarsen([[41, 41], [11, 52]], 'mode'))"`

## 2026-12-13 · WP2 grid.py · ✅
Built: `src/zarrscape/grid.py` (exported as `zarrscape.Grid`):
- a frozen grid of a CRS, a north-up affine transform and a shape;
- `from_raster` (any GDAL file or URL; never reads pixels);
- `from_bounds` (corners snapped outward to whole cells, exact at any coordinate size);
- `utm_crs` (standard zones, both hemispheres);
- `cell`, `bounds`, `is_geographic`, `metres_per_unit`;
- `scaled` (whole numbers or 1 / whole numbers), `level`;
- `factor_to` / `aligned` (CRS, corner and cell ratio, checked at the far corner; shapes may differ, QUESTIONS.md
  Q5);
- `to_xy` / `to_rowcol` / `contains`;
- `to_json` / `from_json` (rebuilt from WKT; EPSG reported only for exact matches).

Tests: 161 passed in the whole suite (37 for the grid, incl. doctests), coverage 100 %. Among them:
- test_from_raster_never_reads_the_pixels (a 200,000 x 200,000 sparse file);
- test_from_bounds_keeps_tenth_of_a_metre_corners_at_utm_northings (2,000 random grids);
- test_from_bounds_snaps_negative_coordinates_outward;
- test_equal_grids_built_different_ways_hash_the_same;
- test_utm_crs_picks_the_standard_zone_and_hemisphere;
- test_scaled_coarser_and_finer_keep_the_corner (2, 1/2, 1/3);
- test_a_cell_size_that_drifts_across_a_huge_grid_does_not_line_up;
- test_json_keeps_a_crs_that_only_resembles_an_epsg_code;
- test_json_round_trip_with_a_crs_that_has_no_epsg_code;
- test_rotated_sheared_and_upside_down_grids_are_refused;
- test_non_finite_numbers_wrong_lengths_and_non_map_crs_are_refused.

CI: https://github.com/AnantGahlaut/zarrscape/actions/runs/49211110565, green on every job.

Review: a fresh reviewer found 4 bugs and 5 smaller items, all fixed:
- snapping added an extra row or column for 36 % of 0.1 m grids at UTM northings;
- equal grids hashed differently (pyproj hashes WKT text);
- JSON turned a custom UTM into an EPSG code matched at only 70 %;
- the alignment tolerance grew with the grid's size;
- `Grid` wasn't exported;
- NaN corners and vertical CRSs were accepted;
- a misleading longitude error;
- tests that checked less than their names.

Try it:
`.venv\Scripts\python -c "import zarrscape as zs; print(zs.Grid.utm_crs(-115.2, 44.3))"`

## 2026-12-13 · WP3 store.py · ✅
Built: `src/zarrscape/store.py` (exported as `zarrscape.Store`):
- `Store.create` (base from `(array, Grid)`; files come in WP4), `Store.open`, `add_layer`, `set_ground`,
  `remove_layer`, `read` (display tiles or `precise=True`), `validate`, `describe`;
- Zarr v3 written by zarr-python: int16 levels with 256 x 256 tiles in 16,384-cell shards, gzip, crc32c index; a
  full-precision copy of level 0 in the source's own type (PLAN D14);
- `zarrscape.json` (A3), rewritten atomically with a new build number on every change, plus Zarr's consolidated
  metadata;
- the builder: a scan for the exact range, a 1 M-cell colour sample and the classes; worker threads that each own
  whole shards and work in 4096 x 4096 pieces (about 0.7 GB each; the default worker count fits in half the
  memory, PLAN D22); coarser levels from full-precision temporaries; resumable piece by piece.

Tests: 216 passed in the whole suite (53 for the store), coverage 99.9 % on Windows (the one line left is the
Linux / macOS memory query, run on CI). Among them:
- test_a_tile_can_be_read_from_the_shard_bytes_alone_like_the_viewer_does;
- test_a_build_killed_part_way_through_a_level_resumes_to_the_same_store (a real `os._exit` in a subprocess);
- test_a_create_killed_part_way_finishes_when_run_again;
- test_memory_stays_the_same_whatever_the_layer_size (tracemalloc: 9 x the cells, the same peak, under 15 MB);
- test_pieces_inside_shards_give_exactly_the_same_store;
- test_other_workers_stop_at_their_next_piece_after_a_failure;
- test_layer_names_that_could_touch_other_files_are_refused;
- test_a_resume_with_another_precise_choice_or_changed_values_is_refused;
- test_phase_from_0_to_2_pi_is_wrapped_and_every_level_fits;
- test_xarray_opens_a_layer_with_its_levels_decoded, test_plain_zarr_reads_every_level.

Measured: one 16,384² int16 shard takes 40 s to gzip on this laptop as one write, 48 s as 16 piece writes; peak
memory is about 40 bytes per cell of a piece (0.7 GB for 4096²).

CI: https://github.com/AnantGahlaut/zarrscape/actions/runs/49222759603, green on every job.

Review: a fresh reviewer found 13 problems and 8 nits; all fixed:
- layer keys like `..` could delete files next to the store, and `Snow` overwrote `snow` on Windows;
- a resume accepted a different precise choice or changed values;
- memory per worker was about 8.5 GB (whole-shard blocks), times the CPU count;
- phase data in 0 to 2 pi failed at level 1; non-whole categories were rounded silently;
- an integer precise copy claimed nodata 0; NumPy numbers broke zarrscape.json;
- a crashed `create` couldn't resume; a failure didn't stop the other workers;
- a bad coarsen method was caught late; validate() missed a deleted precise copy;
- four spec differences, recorded as QUESTIONS.md Q6 (dimension names per level, build numbers to the microsecond,
  the xarray group, the explicit `levels` list moved to WP4).

Try it:
`.venv\Scripts\python -c "import numpy as np, zarrscape as zs; g = zs.Grid(32611, (10, 0, 6e5, 0, -10, 5e6), (300, 400)); print(zs.Store.create('try.zarr', base=(np.full((300, 400), 2e3), g), overwrite=True).describe())"`

## 2026-12-14 · WP4 readers.py · ✅
Built: `src/zarrscape/readers.py`, and `Store.create` / `add_layer` taking any source (PLAN D17-D25):
- `open_raster`: any file or URL GDAL opens, a Zarr array (path or `zarr.Array`), a 2D xarray DataArray with a CRS
  (rioxarray's `spatial_ref` or CF `grid_mapping`; coordinates before a stale GeoTransform), or `(array, Grid)`;
  nothing is read until a block is needed; south-up and east-to-west sources are turned north-up;
- `MappedRaster`: any block of a target grid on demand. An exact copy when the cells line up; otherwise GDAL
  reprojection with one resampling scale (XSCALE / YSCALE) for the whole layer, so blocks join with no seams, and in
  parts of about 16 M source cells when going much coarser (1 m onto 10 m stays small);
- the base grid: `crs="auto"` = the file's own if in metres, else local UTM (degrees and feet); "native" cells after a
  reprojection rounded down to 1 / 2 / 2.5 / 5 x 10^n with snapped corners; `bounds` with `bounds_crs`;
- layer grids at "base", "native", metres, "2x" or "1/2", always from the base's corner; resampling "auto" by kind
  (bilinear / average, nearest / mode, phase by its circular mean);
- heights in feet to metres from the unit tag (many spellings) or the vertical CRS; an unknown unit, or none on a map
  in feet, is an error;
- categorical colour tables and `.aux.xml` category names become classes;
- explicit pyramid `levels` (e.g. 3 / 6 / 15 / 30 / 60 / 99 m), each from level 0's full-precision values;
- `rebuild_layer` and `rebuild` rerun saved recipes; the new version is built beside the old one and swapped in;
  the old one is deleted only once the new one is in place (D24).

Tests: 283 passed in the whole suite (+1 slow), coverage 99 %. Among them:
- test_a_dem_in_degrees_becomes_local_utm_with_nice_snapped_cells (1 arc-second -> 25 m, corners on whole cells);
- test_a_30_m_layer_onto_a_10_m_base_is_bilinear, test_a_10_m_layer_onto_a_30_m_base_is_the_average (exact);
- test_block_by_block_matches_one_piece_and_any_worker_count (6 methods; to 1e-9, and bit-identical for 1 or 4
  workers);
- test_a_float64_zarr_array_and_dataarray_keep_their_values_exactly;
- test_a_categorical_file_brings_its_colours_and_names, test_heights_in_feet_become_metres;
- test_a_build_from_a_file_killed_part_way_resumes_to_the_same_store_and_a_changed_file_is_refused;
- test_a_file_at_a_url_is_read_with_range_requests;
- test_a_failed_swap_puts_the_old_store_back_and_a_rerun_finishes.

Measured (the slow test, `pytest -m slow`): a 20.3 GB raster (73,728 x 73,728 float32, a VRT mosaic) builds in
**14.0 min with 2 workers at a peak of 1.71 GB** of memory; the store is 1.7 GB. Each worker adds about 0.7 GB.

CI: https://github.com/AnantGahlaut/zarrscape/actions/runs/49381088391, green on every job (that run holds all of WP4
and the first WP5 commits; GitHub was short of macOS machines today, so two macOS jobs needed a rerun).

Review: a fresh reviewer found 14 problems and 8 nits; all fixed, among them:
- going much coarser read the whole source window (about 20 GB per worker for 1 m onto 10 m);
- a crashed rebuild, then remove_layer and add_layer, could leave silent holes;
- a rebuild could delete the only copy of a store if its swap failed (D24 now);
- NaN nodata wrote invalid JSON; a relative path was resolved against the wrong folder on rebuild;
- a user's float nodata didn't match float32 cells; CRS objects broke the recipe after the build;
- resume didn't notice changed values with the same range (now a fingerprint per piece);
- explicit levels weren't memory-bounded at big factors; rebuild with explicit levels failed late;
- float32 coordinates were refused; unknown height tags were taken as metres (D25 now); gauss was offered.

Try it:
`.venv\Scripts\python -c "import zarrscape as zs; s = zs.Store.create('dem.zarr', 'my_dem_in_degrees.tif', overwrite=True); print(s.describe())"`

## 2026-12-14 · WP5 examples.py · ✅
Built: `src/zarrscape/examples.py` (PLAN D26-D28):
- `synthetic(path)`: a made-up 4 km x 4 km mountain at 2 m in UTM 11N, the same every time: terrain from seven
  hills with a lake at the flattest place (a flat surface, a smooth shore, no walls), snow depth on three dates
  (deeper higher up and on north-facing slopes), a smoother biased "model" and its error, and five named land-cover
  classes. About 20 s on the laptop plugged in (under 30 s on CI's machines), 47 MB;
- `giant_scene_server()`: a local HTTP server for a 1,000 km x 1,000 km scene at 1 cm (20 levels) in the exact
  store format, every tile made on request; tiles are stored gzip (level 0), so each shard index is arithmetic.
  Index and tile requests take a few milliseconds; HTTP/1.1 with keep-alive, S3-like range handling, whole shards
  streamed tile by tile. Terrain waves from 200 km to 5 cm fade in as the cells get fine enough; a `pattern` layer
  shows each tile's level and edges for checking the viewer's tile engine;
- `banner_summit(path)`: Banner Summit, Idaho: 3 m LiDAR terrain and the 15 March 2021 LiDAR snow depth (levels
  3 / 6 / 15 / 30 / 60 / 99 m), the snow index from Landsat 8 (16 March) and Sentinel-2 (14 March), and
  near-infrared from Sentinel-2 and NAIP. About 90 s and 120 MB. Sentinel-2 is read from the public archive on AWS
  (only the Banner window, checked before anything is built); a store built part-way is finished by running it
  again;
- `download_banner_data()`: the bundle (90 MB, SHA-256 checked, each download in its own temporary file) into
  zarrscape's cache folder; `cache_folder()`.

Not yet: the bundle isn't uploaded anywhere (QUESTIONS.md Q7); until it is, `banner_summit` runs from a local copy
(`data_folder=`), and the one slow internet test waits.

Tests: 309 passed in the whole suite (+2 slow), coverage 99 %. Among them:
- test_plain_zarr_reads_a_shard_downloaded_from_the_giant_scene (zarr-python decodes its bytes);
- test_random_tiles_come_back_in_under_50_ms_exactly_as_made (levels 0, 10 and 19);
- test_the_giant_scene_answers_like_cloud_storage (ranges, 404 / 416, CORS, a whole shard streamed);
- test_the_synthetic_lake_is_flat_with_a_gentle_shore_and_no_walls;
- test_snow_is_deeper_higher_up_on_north_slopes_and_grows_through_the_season;
- test_banner_is_built_from_the_bundle_with_every_layer (a miniature bundle and a local stand-in for AWS);
- test_a_banner_build_stopped_part_way_is_finished_by_running_it_again;
- test_two_downloads_at_once_both_succeed_and_failures_leave_nothing_behind.

CI: https://github.com/AnantGahlaut/zarrscape/actions/runs/49403297568, green on every job.

Review: a fresh reviewer read every level of the giant scene with its own HTTP Zarr reader (0 mismatches), then
found 10 problems and 13 nits; all fixed, among them:
- the synthetic lake sat on a 200 m wall;
- the Landsat snow index had holes over deep snow (shortwave infrared just below 0);
- an unreachable Sentinel-2 failed after 65 s and left a store that couldn't be finished;
- two downloads into the same cache collided on Windows;
- the land cover had a precise copy (D26 says not);
- malformed HTTP ranges got 416 instead of the whole file; a whole shard was built in memory;
- an empty cache variable put the bundle in the current folder;
- the giant scene's finest waves were below its storage step;
- the NAIP near-infrared file had a dark edge without a nodata value.

Try it:
`.venv\Scripts\python -c "import zarrscape.examples as ex; print(ex.synthetic('site.zarr', overwrite=True).describe())"`


## 2026-12-14 · WP5b multi-band layers + faster builds · ✅
Built (PLAN D29-D32; Anant chose "keep multiple bands, and RGB fits in there"):
- **Band layers**, `add_layer(key, source, kind="bands", bands="all", band_names=None, views=None)`:
  - source: a multi-band file or URL (all bands, or e.g. `bands=[4, 3, 2]`), a 3D xarray DataArray (any dimension
    order), or a list of single-band sources (paths, URLs, `(path, band)`, `(array, Grid)`), each band mapped with
    its own resampling, so 10 m and 20 m bands share one grid;
  - stored as (band, y, x) arrays with one band per tile, so the viewer fetches only the bands a view uses; each
    band has its own int16 step, statistics and colour range; no precise copy unless asked (then float64);
  - `views`: 1 band name = that band, 2 = normalised difference (a snow index or NDVI, computed live by the viewer),
    3 = RGB; default "true colour" when bands are named red, green and blue;
  - `read(..., band=)`, `describe()`, `validate()`, recipes, `rebuild_layer` and `rebuild` cover band layers.
- **Faster builds**:
  - each array's shard size suits its size (D30), so a medium file spreads over every core;
  - shards are written by zarrscape itself (Zarr's own writer holds Python's lock, about 2.5 cores at most);
  - the scan's blocks are kept for level 0 when the layer fits in memory (2 GB, at most 1/8 of RAM), so the file
    is read once (D32);
  - gzip level 1 by default (D31: about 5 x faster than level 6, files 1-3 % bigger);
  - fewer full-size copies when packing values.
- **Banner Summit**: Landsat 8 (16 March), NAIP (Sep 2021) and Sentinel-2 (14 March) are band layers with views:
  true colour, false colour and the snow index (Landsat and Sentinel-2), colour infrared (NAIP). The precomputed
  snow-index and near-infrared layers are gone. The bundle now includes NAIP's colour file (about 105 MB).
- Format: every level and precise copy lists its `tiles_per_shard`; band layers list `bands` and `views` (A3).

Speed (two 100 MB float32 GeoTIFFs, 5,000 x 5,000 cells, terrain + one layer, the old and the new code run back
to back on the laptop, plugged in): **25.9 s before, 7.5 s now (3.45 x)**. Every level and both precise copies
are identical to the old builder's; the colour-range percentiles (p2, p98) moved in the fourth digit, since they
come from a sample whose pieces changed. Reopening a store still takes 0.04 s.
- The 20 GB test: 10.4 min, peak memory 1.45 GB (at WP4: 14 min, 1.71 GB).
- The real Banner (from the local bundle, Sentinel-2 from AWS): 131 s, 265 MB, `validate()` clean; the snow index
  from the stored bands is above 0.4 over 97 % (Landsat) and 98 % (Sentinel-2) of the cells, as expected mid-March.

Tests: 332 passed in the whole suite (+2 slow), coverage 99 %. Among them:
- test_a_five_band_file_keeps_every_band_within_its_own_step;
- test_single_band_files_at_different_cell_sizes_match_their_own_layers;
- test_the_viewer_reads_one_bands_tile_from_the_shard_bytes and test_xarray_opens_a_band_level;
- test_a_band_layer_from_pairs_of_file_and_band_rebuilds_from_its_recipe;
- test_a_layer_that_fits_in_memory_is_read_once_and_a_bigger_one_twice_with_the_same_result;
- test_a_worker_stopped_part_way_through_a_shard_leaves_no_half_written_files;
- test_a_levels_progress_reaches_the_disk_before_its_inputs_are_deleted.

CI: https://github.com/AnantGahlaut/zarrscape/actions/runs/49434377876 and
https://github.com/AnantGahlaut/zarrscape/actions/runs/49440959877, green on every job.

Review: a fresh reviewer decoded every shard with its own reader written from A3 alone (9 shapes, 2-5 bands, empty
tiles, multi-piece shards: identical to zarr-python) and killed builds at 5 points (each resume identical), then
found 9 problems and some nits; all fixed, among them:
- after a power cut (not a normal crash), lost progress lines could make a resumed build blank parts of a coarser
  level whose inputs were already deleted: a level's progress now reaches the disk before its inputs go;
- a band layer took its extent from the first band only, so a later, larger band was cut off;
- unnamed bands were numbered by position (`bands=[4, 3, 2]` gave "band 1" for file band 4);
- the giant test scene's levels didn't list `tiles_per_shard` (the WP7 viewer would have tripped on it);
- `base_kind="bands"` made an invalid base; a view could use one band twice;
- A3 now says where a normalised difference has no value (a + b <= 0).
Left as they are: `validate()` still samples 5 shards per array; a reprojected layer's precise copy can differ from
an older build by about 1e-11 (GDAL's results depend slightly on the block size).

Answered today: Q2 (trusted publishing to PyPI), Q5 (grids compare cells only), Q6 (keep all four), Q7 (the Banner
bundle goes on zarrscape's own release, tag `banner-summit-data-v1`, at WP12).

Try it:
`.venv\Scripts\python -c "import zarrscape.examples as ex; s = ex.banner_summit('banner.zarr', data_folder='<bundle folder>'); print(s.describe())"`

## 2026-12-15 · The repository is public
Anant made `AnantGahlaut/zarrscape` public (GitHub had stopped running CI on the private repo; public repos run it
free). Before that, its whole history was rewritten (same 40 commits, messages and code) to take out local and lab
paths and personal details from the planning files, and to put the GitHub no-reply address on every commit; a
backup of the history from before is kept off GitHub.
- Commit IDs quoted in the entries above are from before the rewrite; each commit has a new ID now.
- The CI runs linked above were removed with the old history (they pointed at its commits); each was green, as
  logged when it ran.


## 2026-12-15 · WP6 server.py + viewing.py · ✅
Built (PLAN D9, D33):
- `zs.serve(store)` → a `Server` (Anant's choice: an object, not a bare URL): `.url`, `.store_url`, `.view_url`,
  `.viewers`, `.close()`, a `with` block. A threaded server on 127.0.0.1 with byte ranges (206 / 416), HEAD and
  OPTIONS, no caching, quiet logs. A local store is served at `/store/` beside the packaged viewer; for a store's
  URL only the viewer is served and it reads the store directly.
- Safety: it answers only requests addressed to 127.0.0.1 / localhost, serves only the store's and the viewer's own
  files (`..`, encoded tricks, drives, links or junctions out of the store: 404), and sends no CORS for a local
  store (QUESTIONS Q8); a busy port is refused with advice; `close()` ends open connections too.
- `zs.view(store)` (module `viewing.py`, since a module named `view` would be hidden by the function): an app window
  in Chrome, Edge, Chromium or Brave with its own profile in the cache folder (reserved before the browser starts,
  one per open window), else a tab (with a warning giving the address if no browser opens); `inline=True` gives a
  Jupyter frame. Scripts wait; interactive sessions and notebooks return at once.
- Each viewer page keeps a presence connection open (`/_zarrscape/presence`); once every page has been closed for
  5 s, the window's browser is ended (on macOS it would keep running without windows) and the server stops. Ctrl+C
  ends the view and the script.
- The giant test scene now uses the same server (with CORS, as its viewer runs on another port); the viewer folder
  holds a placeholder page that lists a store's layers until WP7.

Tests: 371 passed in the whole suite (+2 slow), coverage 98 %, on Windows, macOS and Linux. Among them:
- test_byte_ranges_are_answered_like_cloud_storage (first bytes, a middle range, the last N bytes, 416);
- test_only_the_stores_and_the_viewers_own_files_are_served and
  test_a_link_inside_the_store_that_points_out_of_it_is_refused;
- test_closing_stops_the_server_and_every_open_connection;
- test_an_app_window_has_its_own_profile_and_closing_it_ends_the_view, test_a_reload_doesnt_end_the_view;
- test_the_app_browser_is_found_in_the_usual_places_best_first (Windows, macOS, Linux paths, mocked);
- test_the_viewer_page_reads_the_store_in_a_real_browser (headless Chrome, on every CI system);
- CI installs the wheel in a fresh venv and fetches the viewer page from `zs.serve`.

CI: https://github.com/AnantGahlaut/zarrscape/actions/runs/49476330439, green on every job (the first run on the
public repo).

Review: a fresh reviewer tried 30+ kinds of path tricks (none reached a file outside), compared the giant scene with
its old server over 15 kinds of request, then found 10 problems and some nits; all fixed, among them:
- on macOS, closing the window wouldn't have stopped the server (the browser keeps running): fixed with the
  presence connection;
- two quick `view()` calls could share one profile, and the second window lost its server;
- `close()` left kept-alive connections answering;
- on Windows a second server could silently share a busy port and answer for the first;
- a page leaving mid-download printed tracebacks; odd paths and ranges dropped the connection without an answer;
- a file shrinking while it was sent left the page waiting; a browser that failed to start left a server running;
- no address was shown when no browser opened; snap Chromium can't use the profile (now skipped).
Not done: the closing of a real, visible app window was not tested by a person on each system (the logic is tested
with simulated windows and pages); that is part of the M2 check-in.

Try it:
`.venv\Scripts\python -c "import zarrscape as zs, zarrscape.examples as ex; zs.view(ex.synthetic('site.zarr', overwrite=True))"`

## 2026-12-16 · WP7 viewer engine · ✅
Built (`src/zarrscape/viewer/`, plain JavaScript modules, no build step):
- `store.js`: reads `zarrscape.json`, each shard's index once (a request for its last bytes, kept in a cache), then
  single tiles by byte range, unzipped in the browser; also through servers that ignore byte ranges.
- `camera.js`: an orbiting camera in double precision; everything is drawn relative to the eye, so a 1 cm cell next
  to the camera and a 1,000 km horizon are both precise.
- `tiles.js`: the map split into patches (a quadtree): the blurriest patch is split first until cells are about a
  pixel or the tile budget is spent; a patch whose layer would need more than 2 x 2 tiles is split first; with
  `resolution=` the nearest patches get the forced cell size.
- `render.js`: one shared 64 x 64 mesh lifted on the GPU from a pool of 512 tiles (one texture array); heights
  interpolated between cell centres; each patch reads the real cells across its edges from the neighbouring tiles,
  so neighbours join without seams; one look at the 4 x 4 cells around each pixel gives its height and a smooth
  slope (hillshade "soft", "strong", "flat", "sun"); cells without data cut away exactly; short skirts only where a
  neighbour is drawn (none at the edge of the data or the map).
- `engine.js`: chooses the patches for up to 4 linked maps (one camera), asks for tiles (8 at once, nearest first,
  cancelling unwanted ones, failed ones tried again with a growing wait), uploads at most 4 ms of tiles per frame,
  draws far-to-near depth slices (the GPU skips hidden pixels), and draws only when something changed.
- `input.js`: mouse and touch; turning pivots on the ground in the middle of the map, zooming keeps the point under
  the cursor, a two-finger twist turns around the fingers; the camera is lifted above the ground, never snapped to it.
- Python: `zs.view(..., tiles=)` (the pool's size, 64-2048) and a warning when a forced `resolution=` needs more tiles
  for the whole store than the viewer holds; `pick_scale` now stores a layer with one value everywhere exactly (0.5
  read back as 0 before).

Tests: 383 passed locally (+7 skipped doctests). Viewer checks, all in headless Chrome:
- `check_engine.js`: zooms the 1,000 km giant scene down to 1 cm (depth 19/19, picture fully covered, no tile fetched
  over and over; slowest frame gap 74 ms, median 17 ms on this laptop) and the synthetic site; a precision probe on
  the GPU: the 2 cm line where two 1 cm tiles meet at the far corner is drawn where it is, the same in two frames.
- `check_pictures.js` (new): a tilted plane shades evenly (0 of 878,000 pixels off); holes stay their size; nothing
  hangs below the edge of the data; patch edges change the picture no more than lines inside patches (hills, one
  level and several); colours of one band, RGB, normalised difference and classes at 250 m to 6 km (0 of 27,850
  points wrong); a flat map; a one-level layer in a 64-tile pool settles; the picture recovers after 3 s of server
  errors.
- `check_store_reader.js`: every tile matches Python, also through a server that ignores ranges, with few cached
  indexes, an empty tile inside a shard, a cancelled read retried. `check_selection.js`: patch choice, tile
  bookkeeping, and the camera moves keeping their point in place.
On CI's software rendering, frame gaps are reported, not checked (they are asserted on a real GPU).

Review: a fresh reviewer found 12 bugs; all fixed, among them: a tile that failed once stayed empty for good; servers
that ignore ranges gave a blank map; layers with uneven levels blew the tile budget (endless refetching); a parent
patch smeared over its children while they loaded; a flat map drawn as 3D; shading seams on patch edges; holes
judged per mesh point; a half-cell shift between terrain and colours; checks that could not fail (the pool count,
the precision probe on the CPU) were replaced. Anant then found streaky walls under the edge of the data, odd camera
moves and a visible tile grid; all three fixed (causes and checks above). Speed: the giant scene's 1 cm close-up went
from 157 to 41 ms a frame.
Not done: lost WebGL contexts show a message (reload) rather than recovering.

Try it:
`.venv\Scripts\python -c "import zarrscape as zs, zarrscape.examples as ex; zs.view(ex.synthetic('site.zarr', overwrite=True))"`

