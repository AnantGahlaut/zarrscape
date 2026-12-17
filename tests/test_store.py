import gzip
import json
import shutil
import struct
import subprocess
import sys
import threading
import time
import tracemalloc
import warnings
from fractions import Fraction

import numpy as np
import pytest
import xarray
import zarr

import zarrscape
from zarrscape import store as store_module
from zarrscape.grid import Grid
from zarrscape.store import Store, _default_workers, _get_array, _LayerBuilder, _remove_if_empty, _total_memory


def make_grid(rows=600, cols=520, cell=10.0, crs=32611):
    return Grid(crs, (cell, 0.0, 600000.0, 0.0, -cell, 5000000.0), (rows, cols))


def terrain(rows=600, cols=520):
    y, x = np.mgrid[0:rows, 0:cols]
    return 2000.0 + 300.0 * np.sin(x / 90.0) * np.cos(y / 70.0)


class FailingValues:
    """Values that raise an error on a given read, like a disk that goes away part-way through a build."""

    def __init__(self, values, reads_before_failing):
        self.values = values
        self.shape = values.shape
        self.dtype = values.dtype
        self.reads_left = reads_before_failing

    def __getitem__(self, key):
        self.reads_left -= 1
        if self.reads_left < 0:
            raise RuntimeError("disk unplugged")
        return self.values[key]


class GeneratedValues:
    """Terrain made on the fly for each block read, so a large layer needs no array in memory."""

    def __init__(self, size):
        self.shape = (size, size)
        self.dtype = np.dtype("float64")

    def __getitem__(self, key):
        rows, cols = key
        y, x = np.mgrid[rows, cols]
        return 2000.0 + 300.0 * np.sin(x / 90.0) * np.cos(y / 70.0)


CRASHING_BUILD = """
import os
import sys

import numpy as np

import zarrscape.store
from zarrscape.grid import Grid
from zarrscape.store import Store

zarrscape.store.KEEP_SCAN_BYTES = 0  # level 0 reads the source again, so a read can crash it


class Crashing:
    def __init__(self, values, reads_before_crash):
        self.values = values
        self.shape = values.shape
        self.dtype = values.dtype
        self.reads_left = reads_before_crash

    def __getitem__(self, key):
        self.reads_left -= 1
        if self.reads_left < 0:
            os._exit(1)  # like a power cut: no clean-up runs
        return self.values[key]


path, what, reads = sys.argv[1], sys.argv[2], int(sys.argv[3])
y, x = np.mgrid[0:600, 0:520]
values = 2000.0 + 300.0 * np.sin(x / 90.0) * np.cos(y / 70.0)
grid = Grid(32611, (10.0, 0.0, 600000.0, 0.0, -10.0, 5000000.0), (600, 520))
if what == "base":
    Store.create(path, base=(Crashing(values, reads), grid), tiles_per_shard=1, workers=1)
else:
    Store.open(path).add_layer("snow", Crashing(values / 1000, reads), workers=1)
"""


def run_a_build_that_crashes(path, what, reads_before_crash):
    script = path.parent / "crashing_build.py"
    script.write_text(CRASHING_BUILD)
    finished = subprocess.run(
        [sys.executable, str(script), str(path), what, str(reads_before_crash)], capture_output=True, check=False
    )
    return finished.returncode


@pytest.fixture
def store(tmp_path):
    # 2 tiles per shard = 512-cell shards, so even small test layers are built in several blocks
    return Store.create(tmp_path / "site.zarr", base=(terrain(), make_grid()), title="Test site", tiles_per_shard=2)


def test_store_is_part_of_the_public_package():
    assert zarrscape.Store is Store


def test_a_new_store_holds_the_base_as_its_ground(store):
    assert [layer["key"] for layer in store.layers] == ["base"]
    assert store.ground == "base"
    assert store.grid == make_grid()
    assert store.validate() == []
    description = json.loads((store.path / "zarrscape.json").read_text())
    assert description["zarrscape_format"] == "0.1"
    assert description["crs"]["epsg"] == 32611
    assert description["tiles_per_shard"] == 2
    assert [level["cell"] for level in description["layers"][0]["levels"]] == [10.0, 20.0, 40.0]


def test_values_come_back_within_half_a_step_and_exactly_from_the_precise_copy(store, tmp_path):
    reopened = Store.open(tmp_path / "site.zarr")
    display = reopened.read("base")
    step = reopened.layers[0]["scale_factor"]
    assert np.max(np.abs(display - terrain())) <= step / 2 + 1e-9
    precise = reopened.read("base", precise=True)
    assert precise.dtype == np.float64
    assert np.array_equal(precise, terrain())


def test_coarser_levels_are_the_mean_of_the_full_precision_level_below(store):
    level_1 = store.read("base", level=1)
    exact_level_1 = terrain().reshape(300, 2, 260, 2).mean(axis=(1, 3))
    assert np.max(np.abs(level_1 - exact_level_1)) <= store.layers[0]["scale_factor"] / 2 + 1e-9
    level_2 = store.read("base", level=2)
    exact_level_2 = exact_level_1.reshape(150, 2, 130, 2).mean(axis=(1, 3))
    # built from full-precision values, so rounding doesn't pile up from level to level
    assert np.max(np.abs(level_2 - exact_level_2)) <= store.layers[0]["scale_factor"] / 2 + 1e-9


def test_building_in_small_blocks_gives_exactly_the_same_store(tmp_path):
    small_blocks = Store.create(tmp_path / "small.zarr", base=(terrain(), make_grid()), tiles_per_shard=1)
    one_block = Store.create(tmp_path / "one.zarr", base=(terrain(), make_grid()), tiles_per_shard=64)
    for level in range(3):
        assert np.array_equal(small_blocks.read("base", level), one_block.read("base", level), equal_nan=True)


def test_plain_zarr_reads_every_level(store):
    root = zarr.open_group(store.path, mode="r")
    for level in store.layers[0]["levels"]:
        array = root[level["path"]]
        assert list(array.shape) == level["shape"]
        assert array.dtype == np.int16
    assert root["base/precise"].dtype == np.float64


def test_xarray_opens_a_layer_with_its_levels_decoded(store):
    dataset = xarray.open_zarr(store.path, group="base", consolidated=False)
    assert set(dataset.data_vars) == {"0", "1", "2", "precise"}
    decoded = dataset["0"].values
    assert np.nanmax(np.abs(decoded - terrain())) <= store.layers[0]["scale_factor"] / 2 + 1e-6


def test_xarray_reads_no_data_as_nan_and_keeps_an_integer_layers_zeros(store):
    snow = np.where(terrain() > 2100, 1.5, np.nan)
    store.add_layer("snow", snow)
    codes = (np.round(terrain() / 100) % 3).astype("uint8")  # zeros are a class here: no no-data value
    store.add_layer("landcover", codes, kind="categorical")
    with_no_data = np.where(terrain() > 2200, 9, codes).astype("int32")
    store.add_layer("zones", with_no_data, kind="categorical", nodata=9)
    snow_read = xarray.open_zarr(store.path, group="snow", consolidated=False)
    assert np.array_equal(np.isnan(snow_read["0"].values), np.isnan(snow))
    assert np.array_equal(np.isnan(snow_read["precise"].values), np.isnan(snow))
    landcover = xarray.open_zarr(store.path, group="landcover", consolidated=False)
    assert np.array_equal(landcover["0"].values, codes) and np.array_equal(landcover["precise"].values, codes)
    zones = xarray.open_zarr(store.path, group="zones", consolidated=False)
    assert np.array_equal(np.isnan(zones["precise"].values), with_no_data == 9)


def tile_from_shard_bytes(store_path, level, tile_row, tile_col, band=None):
    """Read one tile the way the viewer does, from zarrscape.json's rules alone.

    The shard is "<path>/c/[<band>/]<shard row>/<shard col>"; its index sits at the end: (offset, nbytes) as
    uint64 per tile in C order, then 4 bytes of crc32c; a tile is gzip'd little-endian int16, 256 x 256.
    """
    tiles_per_shard = level["tiles_per_shard"]
    shard = [str(tile_row // tiles_per_shard), str(tile_col // tiles_per_shard)]
    if band is not None:
        shard.insert(0, str(band))
    shard_bytes = (store_path / level["path"] / "c").joinpath(*shard).read_bytes()
    index = shard_bytes[-(tiles_per_shard * tiles_per_shard * 16 + 4) : -4]
    entry = (tile_row % tiles_per_shard) * tiles_per_shard + tile_col % tiles_per_shard
    offset, nbytes = struct.unpack("<QQ", index[entry * 16 : entry * 16 + 16])
    return np.frombuffer(gzip.decompress(shard_bytes[offset : offset + nbytes]), dtype="<i2").reshape(256, 256)


def test_a_tile_can_be_read_from_the_shard_bytes_alone_like_the_viewer_does(store):
    layer = store.layers[0]
    tile = tile_from_shard_bytes(store.path, layer["levels"][0], 1, 2)  # the last column: partly beyond the edge
    decoded = tile * layer["scale_factor"] + layer["add_offset"]
    expected = terrain()[256:512, 512:520]
    assert np.max(np.abs(decoded[:, :8] - expected)) <= layer["scale_factor"] / 2 + 1e-9
    assert (tile[:, 8:] == -32768).all()  # beyond the layer's edge: no data


def test_layers_with_dates_on_finer_and_coarser_grids(store):
    snow = np.where(terrain() > 2100, 1.5, np.nan)
    store.add_layer("snow", snow, kind="continuous", date="2021-03-15")
    store.add_layer("snow", snow * 2, kind="continuous", date="2020-02-18")
    # resolution="native": a grid that already lines up with the base keeps its own cells (copied exactly)
    finer = store.grid.scaled(Fraction(1, 2))
    fine_grid = Grid(32611, finer.transform, (100, 90))
    store.add_layer("fine", (np.ones((100, 90)), fine_grid), kind="fraction", resolution="native")
    coarser = store.grid.scaled(3)
    store.add_layer("coarse", (np.full(coarser.shape, 7.0), coarser), units="mm", resolution="native")
    keys = [layer["key"] for layer in store.layers]
    assert keys == ["base", "snow@2021-03-15", "snow@2020-02-18", "fine", "coarse"]
    fine = next(layer for layer in store.layers if layer["key"] == "fine")
    assert fine["levels"][0]["cell"] == 5.0
    assert fine["factor_to_base"] == "1/2"
    assert fine["range"] == [0.0, 1.0]
    coarse = next(layer for layer in store.layers if layer["key"] == "coarse")
    assert coarse["levels"][0]["cell"] == 30.0
    assert coarse["units"] == "mm"
    highest_row, highest_col = np.unravel_index(np.argmax(terrain()), terrain().shape)
    older_snow = store.read("snow@2020-02-18")
    assert older_snow[highest_row, highest_col] == pytest.approx(3.0, abs=1e-4)
    assert np.isnan(older_snow).sum() == np.isnan(snow).sum()
    assert store.validate() == []


def test_without_a_precise_copy_none_is_written(store):
    store.add_layer("rough", terrain() - 2000, kind="difference", precise=False)
    layer = next(layer for layer in store.layers if layer["key"] == "rough")
    assert layer["precise"] is None
    assert not (store.path / "rough" / "precise").exists()
    assert layer["range"][0] == -layer["range"][1]  # differences are centred on 0
    with pytest.raises(ValueError, match="no precise copy"):
        store.read("rough", precise=True)


def test_categorical_layers_keep_exact_codes_classes_and_their_integer_type(store):
    codes = (np.round(terrain() / 100) % 4).astype("uint8") * 10
    store.add_layer("landcover", codes, kind="categorical")
    layer = next(layer for layer in store.layers if layer["key"] == "landcover")
    assert [found["value"] for found in layer["classes"]] == [0.0, 10.0, 20.0, 30.0]
    assert layer["precise"]["dtype"] == "uint8"
    assert np.array_equal(store.read("landcover", precise=True), codes)
    assert np.array_equal(store.read("landcover"), codes.astype(float))
    store.add_layer("named", codes, kind="categorical", classes={0: ("Water", "#0000ff"), 10: ("Forest", "#00aa00")})
    named = next(layer for layer in store.layers if layer["key"] == "named")
    assert named["classes"][1] == {"value": 10.0, "name": "Forest", "color": "#00aa00"}


def test_nodata_scale_offset_and_transform_shape_the_values(store):
    raw = np.full((600, 520), 50, dtype="int32")
    raw[0, 0] = -9999
    store.add_layer("counts", raw, nodata=-9999)
    counts = next(layer for layer in store.layers if layer["key"] == "counts")
    assert counts["precise"]["dtype"] == "int32"
    assert counts["precise"]["nodata"] == -9999
    assert np.isnan(store.read("counts")[0, 0])
    assert store.read("counts", precise=True)[0, 0] == -9999
    store.add_layer("feet", np.full((600, 520), 10.0), scale=0.3048, transform=lambda values: values + 1.0)
    feet = next(layer for layer in store.layers if layer["key"] == "feet")
    assert store.read("feet", precise=True)[0, 0] == pytest.approx(4.048)
    assert feet["recipe"]["transform"] == "python callable (not saved)"


def test_a_build_killed_part_way_through_a_level_resumes_to_the_same_store(tmp_path):
    values = terrain()
    finished = Store.create(tmp_path / "finished.zarr", base=(values, make_grid()), tiles_per_shard=1)
    finished.add_layer("snow", values / 1000)
    interrupted_path = tmp_path / "interrupted.zarr"
    Store.create(interrupted_path, base=(values, make_grid()), tiles_per_shard=1)
    # 9 pieces: the scan reads all 9, then level 0 reads 4 and the process dies like a power cut
    assert run_a_build_that_crashes(interrupted_path, "layer", reads_before_crash=13) == 1
    progress = (interrupted_path / "_build" / "snow" / "progress.txt").read_text().splitlines()
    assert progress == ["0 0 0", "0 0 256", "0 0 512", "0 256 0"]
    # a half-written file left by a hard stop is cleared on resume
    leftover = interrupted_path / "snow" / "0" / "c" / "1" / "1.3f2a.partial"
    leftover.parent.mkdir(parents=True, exist_ok=True)
    leftover.write_bytes(b"half")
    interrupted = Store.open(interrupted_path)
    assert any("rerun add_layer" in problem for problem in interrupted.validate())
    interrupted.add_layer("snow", values / 1000, workers=1)
    for level in range(3):
        assert np.array_equal(interrupted.read("snow", level), finished.read("snow", level), equal_nan=True)
    assert np.array_equal(interrupted.read("snow", precise=True), finished.read("snow", precise=True))
    assert not leftover.exists()
    assert not (interrupted_path / "_build").exists()
    assert interrupted.validate() == []


def test_a_create_killed_part_way_finishes_when_run_again(tmp_path):
    path = tmp_path / "site.zarr"
    assert run_a_build_that_crashes(path, "base", reads_before_crash=12) == 1
    unfinished = Store.open(path)
    assert unfinished.layers == []
    assert any("rerun Store.create" in problem for problem in unfinished.validate())
    with pytest.raises(ValueError, match="different settings; pass overwrite=True"):
        Store.create(path, base=(terrain(), make_grid()), tiles_per_shard=2)
    with pytest.raises(ValueError, match="different settings; pass overwrite=True"):
        Store.create(path, base=(terrain(), make_grid()), tiles_per_shard=1, precision=0.5)
    resumed = Store.create(path, base=(terrain(), make_grid()), tiles_per_shard=1)
    uninterrupted = Store.create(tmp_path / "other.zarr", base=(terrain(), make_grid()), tiles_per_shard=1)
    for level in range(3):
        assert np.array_equal(resumed.read("base", level), uninterrupted.read("base", level), equal_nan=True)
    assert resumed.ground == "base"
    assert resumed.validate() == []


def test_a_failure_stops_the_build_without_running_every_other_piece(tmp_path, read_twice):
    store = Store.create(tmp_path / "s.zarr", base=(terrain(), make_grid()), tiles_per_shard=1)
    with pytest.raises(RuntimeError, match="disk unplugged"):
        store.add_layer("snow", FailingValues(terrain() / 1000, reads_before_failing=11), workers=1)
    progress = (store.path / "_build" / "snow" / "progress.txt").read_text().splitlines()
    assert progress == ["0 0 0", "0 0 256"]


def test_resuming_with_different_settings_is_refused_unless_starting_over(tmp_path, monkeypatch):
    store = Store.create(tmp_path / "s.zarr", base=(terrain(), make_grid()), tiles_per_shard=1)
    original_mark_done = _LayerBuilder._mark_done

    def crash(self, block_name):
        original_mark_done(self, block_name)
        raise RuntimeError("stop")

    monkeypatch.setattr(_LayerBuilder, "_mark_done", crash)
    with pytest.raises(RuntimeError):
        store.add_layer("snow", terrain() / 1000, workers=1)
    monkeypatch.setattr(_LayerBuilder, "_mark_done", original_mark_done)
    with pytest.raises(ValueError, match="different settings"):
        store.add_layer("snow", terrain() / 1000, precision=0.5, workers=1)
    store.add_layer("snow", terrain() / 1000, precision=0.5, resume=False)
    assert store.validate() == []


def test_the_ground_and_removing_layers(store):
    store.add_layer("depth", np.ones((600, 520)))
    with pytest.raises(ValueError, match="must be a terrain layer"):
        store.set_ground("depth")
    store.add_layer("other_terrain", terrain() + 1.0, kind="terrain")
    store.set_ground("other_terrain")
    assert store.ground == "other_terrain"
    store.remove_layer("other_terrain")
    assert store.ground is None
    assert not (store.path / "other_terrain").exists()
    store.set_ground(None)
    with pytest.raises(ValueError, match="base can't be removed"):
        store.remove_layer("base")
    with pytest.raises(KeyError, match="no layer 'missing'"):
        store.remove_layer("missing")


def test_every_change_gets_a_new_build_number(store):
    before = store.build
    store.add_layer("depth", np.ones((600, 520)))
    assert store.build != before
    assert json.loads((store.path / "zarrscape.json").read_text())["build"] == store.build


def test_describe_lists_the_grid_and_every_layer(store):
    store.add_layer("snow", np.ones((600, 520)) * 1.2, date="2021-03-15")
    text = store.describe()
    assert "EPSG:32611, 10 m cells, 600 x 520" in text
    assert "ground: base" in text
    assert "snow@2021-03-15" in text
    assert "float64" in text


def test_validate_finds_a_damaged_shard_and_a_wrong_ground(store):
    # the coarsest level has one shard, so validate's random sample always reads it
    shard = store.path / store.layers[0]["levels"][-1]["path"] / "c" / "0" / "0"
    shard.write_bytes(shard.read_bytes()[:-20])
    problems = store.validate()
    assert any("a shard can't be read" in problem for problem in problems)
    store._description["ground"] = "nothing"
    assert any("not a terrain layer" in problem for problem in store.validate())


def test_reading_checks_the_level(store):
    with pytest.raises(ValueError, match="levels 0 to 2"):
        store.read("base", level=3)
    with pytest.raises(ValueError, match="level 0 only"):
        store.read("base", level=1, precise=True)
    window = store.read("base", window=(slice(10, 20), slice(30, 35)))
    assert window.shape == (10, 5)


def test_layer_names_dates_and_duplicates_are_checked(store):
    with pytest.raises(ValueError, match="letters, digits"):
        store.add_layer("snow depth", np.ones((600, 520)))
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        store.add_layer("snow", np.ones((600, 520)), date="15/03/2021")
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        store.add_layer("snow", np.ones((600, 520)), date="2021-3-5")
    with pytest.raises(ValueError, match="the base's key"):
        store.add_layer("base", np.ones((600, 520)))
    store.add_layer("snow", np.ones((600, 520)))
    with pytest.raises(ValueError, match="exists already"):
        store.add_layer("snow", np.ones((600, 520)))


def test_sources_that_do_not_fit_the_base_are_refused(store):
    with pytest.raises(ValueError, match="needs the base's shape"):
        store.add_layer("wrong_shape", np.ones((10, 10)))
    far_away = Grid(32611, (10.0, 0.0, 900000.0, 0.0, -10.0, 5000000.0), (10, 10))
    with pytest.raises(ValueError, match="doesn't overlap the base"):
        store.add_layer("far_away", (np.ones((10, 10)), far_away))
    with pytest.raises(ValueError, match="2D array"):
        store.add_layer("flat", np.ones(10))
    with pytest.raises(ValueError, match="must be numbers"):
        store.add_layer("words", np.full((600, 520), "a"))
    with pytest.raises(ValueError, match="or \\(array, Grid\\)"):
        store.add_layer("bad", (np.ones((600, 520)), "grid"))
    with pytest.raises(ValueError, match="infinity"):
        store.add_layer("infinite", np.full((600, 520), np.inf))
    with pytest.raises(ValueError, match="changed a block's shape"):
        store.add_layer("shrunk", np.ones((600, 520)), transform=lambda values: values[:1])
    with pytest.raises(ValueError, match="must be finite"):
        store.add_layer("odd", np.ones((600, 520)), scale=float("nan"))
    with pytest.raises(ValueError, match="nodata must be 'file'"):
        store.add_layer("odd", np.ones((600, 520)), nodata="none")


def test_a_grid_that_does_not_line_up_is_resampled_and_one_too_big_is_cropped(store):
    # 5 m to the east of the base's cells: bilinear onto the base grid
    shifted = Grid(32611, (10.0, 0.0, 600005.0, 0.0, -10.0, 5000000.0), (600, 520))
    ramp = np.tile(np.arange(520, dtype=float), (600, 1))
    store.add_layer("shifted", (ramp, shifted))
    resampled = store.read("shifted", precise=True)
    # the base's cell centres sit half a cell west of the ramp's: values half way between neighbours
    assert np.allclose(resampled[:, 1:519], ramp[:, 1:519] - 0.5)
    layer = next(layer for layer in store.layers if layer["key"] == "shifted")
    assert layer["recipe"]["resampling"].startswith("auto -> bilinear")
    # taller than the base: cropped to it
    too_big = Grid(32611, (10.0, 0.0, 600000.0, 0.0, -10.0, 5000000.0), (700, 520))
    store.add_layer("too_big", (np.ones((700, 520)), too_big))
    assert store.read("too_big").shape == (600, 520)
    assert store.validate() == []


def test_the_base_is_always_projected_metres_with_square_cells(tmp_path):
    degrees = Grid(4326, (0.001, 0, -116, 0, -0.001, 45), (50, 50))
    store = Store.create(tmp_path / "a.zarr", base=(np.ones((50, 50)), degrees))
    assert store.grid.crs.to_epsg() == 32611  # degrees become the local UTM zone
    with pytest.raises(ValueError, match="must be projected in metres"):
        Store.create(tmp_path / "b.zarr", base=(np.ones((50, 50)), degrees), crs=4326)
    feet = make_grid(50, 50, crs=2241)  # Idaho East, US survey feet
    with pytest.raises(ValueError, match="doesn't say its height unit and its map coordinates are in feet"):
        Store.create(tmp_path / "c.zarr", base=(np.ones((50, 50)), feet))
    in_feet = Store.create(tmp_path / "c.zarr", base=(np.full((50, 50), 1000.0), feet), vertical_units="us-ft")
    assert in_feet.grid.metres_per_unit == 1.0
    assert np.nanmax(in_feet.read("base", precise=True)) == pytest.approx(304.8006, abs=1e-4)
    non_square = Grid(32611, (10.0, 0, 600000.0, 0, -20.0, 5000000.0), (50, 50))
    squared = Store.create(tmp_path / "d.zarr", base=(np.ones((50, 50)), non_square))
    assert squared.grid.cell[0] == squared.grid.cell[1]
    with pytest.raises(ValueError, match="needs its place on Earth"):
        Store.create(tmp_path / "e.zarr", base=np.ones((5, 5)))


def test_create_and_open_check_their_arguments(tmp_path, store):
    with pytest.raises(ValueError, match="already exists"):
        Store.create(store.path, base=(terrain(), make_grid()))
    replaced = Store.create(store.path, base=(np.ones((10, 10)), make_grid(10, 10)), overwrite=True)
    assert replaced.grid.shape == (10, 10)
    with pytest.raises(ValueError, match="power of two"):
        Store.create(tmp_path / "x.zarr", base=(np.ones((10, 10)), make_grid(10, 10)), tiles_per_shard=3)
    with pytest.raises(ValueError, match="1 to 9"):
        Store.create(tmp_path / "y.zarr", base=(np.ones((10, 10)), make_grid(10, 10)), compression_level=0)
    with pytest.raises(ValueError, match="not a zarrscape store"):
        Store.open(tmp_path)
    description = json.loads((store.path / "zarrscape.json").read_text())
    description["zarrscape_format"] = "9.9"
    (store.path / "zarrscape.json").write_text(json.dumps(description))
    with pytest.raises(ValueError, match="uses store format '9.9'"):
        Store.open(store.path)


def test_a_base_that_is_not_terrain_gives_a_flat_map(tmp_path):
    flat = Store.create(tmp_path / "flat.zarr", base=(np.ones((50, 50)), make_grid(50, 50)), base_kind="continuous")
    assert flat.ground is None
    assert flat.layers[0]["kind"] == "continuous"


def test_a_layer_without_any_data_is_stored_and_valid(store):
    store.add_layer("empty", np.full((600, 520), np.nan))
    empty = next(layer for layer in store.layers if layer["key"] == "empty")
    assert empty["stats"]["valid_fraction"] == 0.0
    assert empty["stats"]["min"] is None
    assert empty["range"] is None
    assert np.isnan(store.read("empty")).all()
    assert store.validate() == []


def test_validate_reports_missing_reshaped_retyped_misaligned_and_outside_layers(store, tmp_path):
    for key in ("gone", "reshaped", "retyped", "misaligned", "outside"):
        store.add_layer(key, np.ones((600, 520)))
    layers = {layer["key"]: layer for layer in store._description["layers"]}
    shutil.rmtree(store.path / "gone" / "0")
    layers["reshaped"]["levels"][1]["shape"] = [1, 1]
    root = zarr.open_group(store.path, mode="a", use_consolidated=False)
    del root["retyped/2"]
    root.create_array(name="retyped/2", shape=tuple(layers["retyped"]["levels"][2]["shape"]), dtype="float32")
    layers["misaligned"]["grid"]["transform"][2] += 5.0
    layers["outside"]["grid"]["shape"] = [900, 520]
    problems = "\n".join(store.validate())
    assert "layer 'gone' level 0: can't be opened" in problems
    assert "layer 'reshaped' level 1: shape" in problems
    assert "layer 'retyped' level 2: type float32, not int16" in problems
    assert "layer 'misaligned' doesn't line up with the base grid" in problems
    assert "layer 'outside': the layer's area" in problems


def test_more_categories_than_int16_holds_is_an_error(tmp_path):
    grid = make_grid(300, 250)
    store = Store.create(tmp_path / "s.zarr", base=(np.ones((300, 250)), grid), base_kind="continuous")
    with pytest.raises(ValueError, match="more classes than int16 holds"):
        store.add_layer("ids", np.arange(300 * 250, dtype="int64").reshape(300, 250), kind="categorical")


def test_a_compact_date_is_refused(store):
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        store.add_layer("snow", np.ones((600, 520)), date="20210315")


def test_removing_a_layer_that_is_not_the_ground_keeps_the_ground(store):
    store.add_layer("depth", np.ones((600, 520)))
    store.remove_layer("depth")
    assert store.ground == "base"
    assert [layer["key"] for layer in store.layers] == ["base"]


def test_helpers_for_arrays_and_leftover_folders(store, tmp_path):
    root = zarr.open_group(store.path, mode="r", use_consolidated=False)
    with pytest.raises(TypeError, match="is a group, not an array"):
        _get_array(root, "base")
    assert _get_array(root, "base/0").dtype == np.int16
    _remove_if_empty(tmp_path / "does_not_exist")
    keep = tmp_path / "keep"
    keep.mkdir()
    (keep / "note.txt").write_text("still here")
    _remove_if_empty(keep)
    assert keep.is_dir()


def test_layer_names_that_could_touch_other_files_are_refused(store, tmp_path):
    (tmp_path / "precious.txt").write_text("keep me")
    for name in ("..", ".", "_build", "zarr.json", "zarrscape.json", "con", "Lpt1", "-snow", "snow/depth"):
        with pytest.raises(ValueError, match="starts with a letter or digit"):
            store.add_layer(name, np.ones((600, 520)))
    assert (tmp_path / "precious.txt").read_text() == "keep me"
    store.add_layer("snow", np.ones((600, 520)))
    with pytest.raises(ValueError, match="exists already"):
        store.add_layer("Snow", np.full((600, 520), 5.0))
    with pytest.raises(ValueError, match="the base's key"):
        store.add_layer("Base", np.ones((600, 520)))
    assert store.read("snow", precise=True)[0, 0] == 1.0
    assert store.validate() == []


def test_a_resume_with_another_precise_choice_or_changed_values_is_refused(tmp_path, read_twice):
    store = Store.create(tmp_path / "s.zarr", base=(terrain(), make_grid()), tiles_per_shard=1)
    with pytest.raises(RuntimeError):
        store.add_layer("snow", FailingValues(terrain() / 1000, reads_before_failing=11), precise=False, workers=1)
    with pytest.raises(ValueError, match="different settings; pass resume=False"):
        store.add_layer("snow", terrain() / 1000, precise=True, workers=1)
    changed = terrain() / 1000
    changed[0, 0] = 99.0
    with pytest.raises(ValueError, match="values changed since its unfinished build began; pass resume=False"):
        store.add_layer("snow", changed, precise=False, workers=1)
    store.add_layer("snow", changed, precise=False, resume=False)
    assert store.read("snow")[0, 0] == pytest.approx(99.0, abs=1e-3)
    assert store.validate() == []


def test_pieces_inside_shards_give_exactly_the_same_store(tmp_path, monkeypatch):
    whole_shards = Store.create(tmp_path / "whole.zarr", base=(terrain(), make_grid()), tiles_per_shard=2)
    monkeypatch.setattr(store_module, "PIECE_SIZE", 256)
    pieces = Store.create(tmp_path / "pieces.zarr", base=(terrain(), make_grid()), tiles_per_shard=2, workers=3)
    for level in range(3):
        assert np.array_equal(pieces.read("base", level), whole_shards.read("base", level), equal_nan=True)
    assert np.array_equal(pieces.read("base", precise=True), terrain())
    assert pieces.layers[0]["stats"] == whole_shards.layers[0]["stats"]


def test_memory_stays_the_same_whatever_the_layer_size(tmp_path, monkeypatch, read_twice):
    monkeypatch.setattr(store_module, "PIECE_SIZE", 256)
    monkeypatch.setattr(store_module, "SAMPLE_SIZE", 1000)
    peaks = {}
    for size in (512, 1536):
        grid = Grid(32611, (10.0, 0.0, 600000.0, 0.0, -10.0, 5000000.0), (size, size))
        tracemalloc.start()
        Store.create(tmp_path / f"{size}.zarr", base=(GeneratedValues(size), grid), tiles_per_shard=2, workers=1)
        peaks[size] = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    # 9 times the cells, about the same memory: one 256 x 256 piece at a time (a whole layer would be 19 MB)
    assert peaks[1536] < 2 * peaks[512]
    assert peaks[1536] < 15_000_000


def test_default_workers_fit_in_half_the_memory(monkeypatch):
    assert _total_memory() > 1_000_000_000
    monkeypatch.setattr(store_module.os, "cpu_count", lambda: 16)
    monkeypatch.setattr(store_module, "_total_memory", lambda: 64 * 1024**3)
    assert _default_workers(4096) == 15
    monkeypatch.setattr(store_module, "_total_memory", lambda: 4 * 1024**3)
    assert _default_workers(4096) == 3
    monkeypatch.setattr(store_module, "_total_memory", lambda: 1024**3)
    assert _default_workers(4096) == 1
    monkeypatch.setattr(store_module.os, "cpu_count", lambda: None)
    assert _default_workers(256) == 1


def test_phase_from_0_to_2_pi_is_wrapped_and_every_level_fits(store):
    phase = np.mod(terrain() / 50.0, 2 * np.pi)
    store.add_layer("phase", phase, kind="phase")
    layer = next(layer for layer in store.layers if layer["key"] == "phase")
    assert len(layer["levels"]) == 3
    display = store.read("phase")
    assert display.min() >= -np.pi - 1e-4 and display.max() <= np.pi + 1e-4
    assert np.abs(np.exp(1j * display) - np.exp(1j * phase)).max() < 1e-4  # the same angles
    precise = store.read("phase", precise=True)
    inside = phase <= np.pi
    assert np.array_equal(precise[inside], phase[inside])  # values already in -pi to pi stay exactly as they were
    store.add_layer("phase_inside", phase - np.pi, kind="phase")
    assert np.array_equal(store.read("phase_inside", precise=True), phase - np.pi)
    assert store.validate() == []


def test_categorical_values_must_be_whole_numbers(store):
    codes = np.ones((600, 520))
    codes[5, 5] = 1.5
    with pytest.raises(ValueError, match=r"aren't whole numbers \(e.g. 1.5\)"):
        store.add_layer("landcover", codes, kind="categorical")
    assert not (store.path / "_build").exists()
    assert store.validate() == []


def test_an_integer_precise_copy_without_nodata_has_no_nodata_value(store):
    codes = (np.round(terrain() / 100) % 3).astype("uint8")
    store.add_layer("landcover", codes, kind="categorical")
    layer = next(layer for layer in store.layers if layer["key"] == "landcover")
    assert layer["precise"]["nodata"] is None
    assert (store.read("landcover", precise=True) == 0).sum() == (codes == 0).sum()


def test_numpy_numbers_are_accepted_everywhere(store, tmp_path):
    counts = np.full((600, 520), 40, dtype="int32")
    counts[0, 0] = -9999
    store.add_layer(
        "counts",
        counts,
        nodata=np.int64(-9999),
        precision=np.float32(0.5),
        scale=np.float64(1.0),
        offset=np.float32(0.0),
        range=(np.float32(0), np.float32(80)),
    )
    store.add_layer(
        "landcover", np.ones((600, 520), dtype="uint8"), kind="categorical", classes={np.uint8(1): ("A", "#fff")}
    )
    reopened = Store.open(tmp_path / "site.zarr")
    counts_layer = next(layer for layer in reopened.layers if layer["key"] == "counts")
    assert counts_layer["range"] == [0.0, 80.0]
    assert counts_layer["recipe"]["nodata"] == -9999
    assert counts_layer["scale_factor"] == 0.5
    assert np.isnan(reopened.read("counts")[0, 0])


def test_a_failed_description_write_leaves_the_layer_unlisted(store, monkeypatch):
    def broken_write():
        raise OSError("disk full")

    monkeypatch.setattr(store, "_write_description", broken_write)
    with pytest.raises(OSError, match="disk full"):
        store.add_layer("snow", np.ones((600, 520)))
    assert [layer["key"] for layer in store.layers] == ["base"]


def test_arguments_are_checked_before_anything_is_written(store):
    with pytest.raises(ValueError, match="coarsen must be 'auto' or one of"):
        store.add_layer("snow", np.ones((600, 520)), coarsen="bogus")
    with pytest.raises(ValueError, match="nodata -9999 can't occur in uint8"):
        store.add_layer("snow", np.ones((600, 520), dtype="uint8"), nodata=-9999)
    with pytest.raises(ValueError, match="nodata 2.5 can't occur in int16"):
        store.add_layer("snow", np.ones((600, 520), dtype="int16"), nodata=2.5)
    with pytest.raises(ValueError, match="date must be YYYY-MM-DD"):
        store.add_layer("snow", np.ones((600, 520)), date="2021-W10-1")
    with pytest.raises(ValueError, match="real YYYY-MM-DD date"):
        store.add_layer("snow", np.ones((600, 520)), date="2021-02-30")
    assert not (store.path / "_build").exists()
    assert not (store.path / "snow").exists()


def test_a_float_precise_copy_keeps_its_own_type_with_nodata_as_nan(store):
    depth = np.full((600, 520), 1.25, dtype="float32")
    depth[3, 4] = -9999.0
    store.add_layer("depth", depth, nodata=-9999)
    layer = next(layer for layer in store.layers if layer["key"] == "depth")
    assert layer["precise"]["dtype"] == "float32"
    precise = store.read("depth", precise=True)
    assert precise.dtype == np.float32
    assert np.isnan(precise[3, 4])
    assert (precise[~np.isnan(precise)] == np.float32(1.25)).all()


def test_a_zarr_array_is_read_block_by_block(store, tmp_path):
    source = zarr.create_array(
        store=str(tmp_path / "source.zarr"), shape=(600, 520), dtype="float64", chunks=(100, 100)
    )
    source[:] = terrain() / 1000
    store.add_layer("snow", source)
    assert np.array_equal(store.read("snow", precise=True), terrain() / 1000)


def test_validate_reports_a_missing_precise_copy_and_levels_that_do_not_match_the_grid(store):
    shutil.rmtree(store.path / "base" / "precise")
    store._description["layers"][0]["levels"].pop()
    problems = "\n".join(store.validate())
    assert "layer 'base' precise copy: can't be opened" in problems
    assert "layer 'base': levels (cell, shape) listed as [(10.0, [600, 520]), (20.0, [300, 260])]" in problems


def test_overwrite_only_deletes_a_store_or_an_empty_folder(tmp_path):
    papers = tmp_path / "papers"
    papers.mkdir()
    (papers / "thesis.docx").write_text("years of work")
    with pytest.raises(ValueError, match="isn't a zarrscape store, so it won't be deleted"):
        Store.create(papers, base=(np.ones((10, 10)), make_grid(10, 10)), overwrite=True)
    assert (papers / "thesis.docx").exists()
    empty = tmp_path / "empty"
    empty.mkdir()
    Store.create(empty, base=(np.ones((10, 10)), make_grid(10, 10)), overwrite=True)
    assert (empty / "zarrscape.json").is_file()
    other_format = tmp_path / "other.zarr"
    other_format.mkdir()
    (other_format / "zarrscape.json").write_text(json.dumps({"zarrscape_format": "9.9", "layers": []}))
    with pytest.raises(ValueError, match="already exists"):
        Store.create(other_format, base=(np.ones((10, 10)), make_grid(10, 10)))


def test_removed_layers_and_unfinished_builds_stay_out_of_the_consolidated_metadata(store, read_twice):
    store.add_layer("snow", np.ones((600, 520)))
    store.remove_layer("snow")
    with pytest.raises(RuntimeError):
        # 9 pieces: the scan reads them all, then the write fails part-way
        store.add_layer("depth", FailingValues(terrain(), reads_before_failing=11), workers=1)
    store.set_ground("base")  # any change refreshes the consolidated metadata
    listed = json.loads((store.path / "zarr.json").read_text())["consolidated_metadata"]["metadata"]
    assert not any(path.startswith(("snow", "_build")) for path in listed)
    assert (store.path / "_build" / "depth").is_dir()


def test_default_class_names_are_whole_numbers(store):
    store.add_layer("ids", np.full((600, 520), 2_000_000, dtype="int32"), kind="categorical")
    layer = next(layer for layer in store.layers if layer["key"] == "ids")
    assert layer["classes"][0]["name"] == "2000000"


def test_classes_are_counted_across_pieces_too(tmp_path):
    store = Store.create(tmp_path / "s.zarr", base=(terrain(), make_grid()), tiles_per_shard=1)
    rows, cols = np.mgrid[0:600, 0:520]
    # under 50,000 classes in each 256 x 256 piece, but over 100,000 in the whole layer
    codes = (rows * 520 + cols) % 50_000 + 50_000 * (rows // 256)
    with pytest.raises(ValueError, match="more classes than int16 holds"):
        store.add_layer("ids", codes, kind="categorical")


def test_other_workers_stop_at_their_next_piece_after_a_failure(tmp_path, monkeypatch, read_twice):
    monkeypatch.setattr(store_module, "PIECE_SIZE", 256)
    store = Store.create(tmp_path / "s.zarr", base=(terrain(), make_grid()), tiles_per_shard=2)
    first_shard_failed = threading.Event()
    second_shard_started = threading.Event()
    reads = {}
    values = terrain() / 1000

    class OneShardFails:
        shape = values.shape
        dtype = values.dtype

        def __getitem__(self, key):
            rows, cols = key
            corner = (rows.start, cols.start)
            reads[corner] = reads.get(corner, 0) + 1
            if reads[corner] == 2 and corner == (0, 512):
                # the second shard's first piece (level 0): finish it only after the first shard has failed
                second_shard_started.set()
                first_shard_failed.wait(timeout=10)
                time.sleep(1)
            if reads[corner] == 2 and corner == (256, 0):
                second_shard_started.wait(timeout=10)
                first_shard_failed.set()
                raise RuntimeError("disk unplugged")
            return values[key]

    with pytest.raises(RuntimeError, match="disk unplugged"):
        store.add_layer("snow", OneShardFails(), workers=2)
    progress = (store.path / "_build" / "snow" / "progress.txt").read_text().splitlines()
    assert sorted(progress) == ["0 0 0", "0 0 256", "0 0 512"]


def test_a_worker_stopped_part_way_through_a_shard_leaves_no_half_written_files(tmp_path, monkeypatch, read_twice):
    # 2,048 x 2,048 cells: shards of 2 x 2 tiles (16 shards), each written in 4 pieces of 256 x 256
    monkeypatch.setattr(store_module, "PIECE_SIZE", 256)
    size = 2048
    grid = Grid(32611, (10.0, 0.0, 600000.0, 0.0, -10.0, 5000000.0), (size, size))
    store = Store.create(tmp_path / "s.zarr", base=(GeneratedValues(size)[0:size, 0:size], grid), tiles_per_shard=2)
    assert store.layers[0]["levels"][0]["tiles_per_shard"] == 2
    other_shard_started = threading.Event()
    first_shard_failed = threading.Event()
    reads = {}

    class OneShardFails(GeneratedValues):
        def __getitem__(self, key):
            rows, cols = key
            corner = (rows.start, cols.start)
            reads[corner] = reads.get(corner, 0) + 1
            if reads[corner] == 2 and corner == (0, 512):
                # the other shard's first piece (level 0): finish it only after the first shard has failed
                other_shard_started.set()
                first_shard_failed.wait(timeout=10)
            if reads[corner] == 2 and corner == (0, 256):
                # the first shard's second piece
                other_shard_started.wait(timeout=10)
                first_shard_failed.set()
                raise RuntimeError("disk unplugged")
            return super().__getitem__(key)

    with pytest.raises(RuntimeError, match="disk unplugged"):
        store.add_layer("snow", OneShardFails(size), workers=2)
    # neither shard was finished: no shard file, no half-written file, nothing recorded
    assert not list(store.path.rglob("*.partial"))
    assert not [path for path in (store.path / "snow").rglob("*") if path.is_file() and "c" in path.parts]
    assert not (store.path / "_build" / "snow" / "progress.txt").exists()


def test_nested_lists_are_values_too(store):
    store.add_layer("listed", [[1.5] * 520] * 600)
    assert store.read("listed", precise=True).shape == (600, 520)


def test_validate_ignores_stray_files_in_the_build_folder(store):
    (store.path / "_build").mkdir()
    (store.path / "_build" / "notes.txt").write_text("not a build")
    assert store.validate() == []


def test_explicit_levels_are_made_from_level_0_by_any_factor(tmp_path, monkeypatch):
    monkeypatch.setattr(store_module, "PIECE_SIZE", 256)
    monkeypatch.setattr(store_module, "PART_SOURCE_CELLS", 25 * 40 * 40)  # parts of 40 x 40 coarse cells at factor 5
    store = Store.create(tmp_path / "s.zarr", base=(terrain(), make_grid()), tiles_per_shard=2)
    snow = terrain() / 1000
    snow[:40, :40] = np.nan
    store.add_layer("snow", snow, levels=[10, 20, 50, 100])
    layer = next(layer for layer in store.layers if layer["key"] == "snow")
    assert [(level["cell"], level["shape"]) for level in layer["levels"]] == [
        (10.0, [600, 520]),
        (20.0, [300, 260]),
        (50.0, [120, 104]),
        (100.0, [60, 52]),
    ]
    step = layer["scale_factor"]
    for number, factor in ((1, 2), (2, 5), (3, 10)):
        groups = snow.reshape(600 // factor, factor, 520 // factor, factor)
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-no-data groups
            expected = np.nanmean(groups, axis=(1, 3))
        assert np.allclose(store.read("snow", number), expected, atol=step / 2 + 1e-9, equal_nan=True)
    assert store.validate() == []
    store.add_layer("landcover", (np.round(terrain() / 100) % 3).astype("uint8"), kind="categorical", levels=[10, 30])
    landcover = next(layer for layer in store.layers if layer["key"] == "landcover")
    assert [level["cell"] for level in landcover["levels"]] == [10.0, 30.0]
    assert set(np.unique(store.read("landcover", 1)[~np.isnan(store.read("landcover", 1))])) <= {0.0, 1.0, 2.0}
    assert store.validate() == []


def test_explicit_levels_skip_the_empty_parts_of_a_small_layer(tmp_path, monkeypatch):
    monkeypatch.setattr(store_module, "PIECE_SIZE", 256)
    grid = make_grid(1024, 1024)
    store = Store.create(tmp_path / "s.zarr", base=(np.zeros((1024, 1024)), grid), tiles_per_shard=1)
    small = Grid(32611, (10.0, 0, 607000.0, 0, -10.0, 4993000.0), (10, 10))
    store.add_layer("small", (np.full((10, 10), 2.0), small), levels=[10, 40])
    coarse = store.read("small", 1)
    assert np.nansum(~np.isnan(coarse)) == 9  # 10 cells across, 4 per coarse cell, starting 2 cells in: 3 x 3
    assert np.nanmax(coarse) == 2.0
    assert store.validate() == []


def test_explicit_levels_must_start_at_the_layer_and_grow_by_whole_multiples(store):
    values = np.ones((600, 520))
    for levels, message in (
        ([20, 40], "start with the layer's own cell size, 10 m"),
        ([10, 25], "bigger whole multiple of 10 m"),
        ([10, 30, 20], "bigger whole multiple"),
        ([10, 10], "bigger whole multiple"),
        ([], "start with the layer's own cell size"),
        ("fine", "levels must be 'auto' or a list"),
    ):
        with pytest.raises(ValueError, match=message):
            store.add_layer("snow", values, levels=levels)
    store.add_layer("snow", values, levels=[np.float32(10), 20])
    assert store.validate() == []


def test_explicit_levels_read_level_0_in_bounded_parts(tmp_path, monkeypatch):
    monkeypatch.setattr(store_module, "PART_SOURCE_CELLS", 10_000)
    sizes = []
    original = store_module.coarsen

    def recording_coarsen(block, how, factor=2):
        sizes.append(np.asarray(block).size)
        return original(block, how, factor)

    store = Store.create(tmp_path / "s.zarr", base=(terrain(), make_grid()), tiles_per_shard=1)
    monkeypatch.setattr(store_module, "coarsen", recording_coarsen)
    store.add_layer("snow", terrain() / 1000, levels=[10, 100])
    assert max(sizes) <= 10_000
    expected = (terrain() / 1000).reshape(60, 10, 52, 10).mean(axis=(1, 3))
    step = store.layers[1]["scale_factor"]
    assert np.allclose(store.read("snow", 1), expected, atol=step / 2 + 1e-9)


class CountingReads:
    """Values that count how often each block is read."""

    def __init__(self, values):
        self.values = values
        self.shape = values.shape
        self.dtype = values.dtype
        self.reads = {}

    def __getitem__(self, key):
        corner = (key[0].start, key[1].start)
        self.reads[corner] = self.reads.get(corner, 0) + 1
        return self.values[key]


def test_a_layer_that_fits_in_memory_is_read_once_and_a_bigger_one_twice_with_the_same_result(tmp_path, monkeypatch):
    monkeypatch.setattr(store_module, "PIECE_SIZE", 256)
    values = terrain() / 1000
    kept = Store.create(tmp_path / "kept.zarr", base=(terrain(), make_grid()), tiles_per_shard=1)
    once = CountingReads(values)
    kept.add_layer("snow", once)
    assert set(once.reads.values()) == {1}  # the scan's blocks went straight into level 0
    monkeypatch.setattr(store_module, "KEEP_SCAN_BYTES", 1000)  # now the layer is too big to keep
    streamed = Store.create(tmp_path / "streamed.zarr", base=(terrain(), make_grid()), tiles_per_shard=1)
    twice = CountingReads(values)
    streamed.add_layer("snow", twice)
    assert set(twice.reads.values()) == {2}
    assert once.reads.keys() == twice.reads.keys()
    for level in range(len(kept.layers[1]["levels"])):
        assert np.array_equal(kept.read("snow", level), streamed.read("snow", level), equal_nan=True)
    assert np.array_equal(kept.read("snow", precise=True), streamed.read("snow", precise=True), equal_nan=True)
    assert kept.layers[1]["stats"] == streamed.layers[1]["stats"]


def test_a_resumed_build_keeps_only_the_blocks_it_still_has_to_write(tmp_path, monkeypatch):
    monkeypatch.setattr(store_module, "PIECE_SIZE", 256)
    store = Store.create(tmp_path / "s.zarr", base=(terrain(), make_grid()), tiles_per_shard=1)
    original_finish = store_module._ShardFile.finish
    finished = [0]

    def unplugged(self):
        finished[0] += 1
        if finished[0] > 4:  # 4 of level 0's 9 shards (with their precise copies: 2 files each) are finished
            raise RuntimeError("disk unplugged")
        original_finish(self)

    monkeypatch.setattr(store_module._ShardFile, "finish", unplugged)
    with pytest.raises(RuntimeError, match="disk unplugged"):
        store.add_layer("snow", terrain() / 1000, workers=1)
    monkeypatch.setattr(store_module._ShardFile, "finish", original_finish)
    kept_at_level_0 = []
    original_write = store_module._LayerBuilder._write_level

    def watching(self, number, *arguments):
        if number == 0:
            kept_at_level_0.append(len(self.kept))
        return original_write(self, number, *arguments)

    monkeypatch.setattr(store_module._LayerBuilder, "_write_level", watching)
    store.add_layer("snow", terrain() / 1000, workers=1)
    assert kept_at_level_0 == [9 - 2]  # 9 shards of one piece each; the 2 finished ones aren't kept
    assert np.array_equal(store.read("snow", precise=True), terrain() / 1000)


def test_a_levels_progress_reaches_the_disk_before_its_inputs_are_deleted(tmp_path, monkeypatch):
    store = Store.create(tmp_path / "s.zarr", base=(terrain(), make_grid()), tiles_per_shard=1)
    events = []
    original_sync = store_module._sync
    original_remove = store_module.shutil.rmtree

    def sync(path):
        if path.name == "progress.txt":
            events.append("progress synced")
        original_sync(path)

    def remove(path, *arguments, **options):
        if path.name.startswith("level"):
            events.append(f"{path.name} deleted")
        original_remove(path, *arguments, **options)

    monkeypatch.setattr(store_module, "_sync", sync)
    monkeypatch.setattr(store_module.shutil, "rmtree", remove)
    store.add_layer("snow", terrain() / 1000)
    deleted = [index for index, event in enumerate(events) if event.endswith("deleted")]
    assert len(deleted) == len(store.layers[1]["levels"]) - 1  # each coarser level's inputs
    assert all(events[index - 1] == "progress synced" for index in deleted)


def test_a_progress_line_cut_short_by_a_crash_is_ended_before_the_build_goes_on(tmp_path, read_twice):
    store = Store.create(tmp_path / "s.zarr", base=(terrain(), make_grid()), tiles_per_shard=1)
    with pytest.raises(RuntimeError, match="disk unplugged"):
        store.add_layer("snow", FailingValues(terrain() / 1000, reads_before_failing=11), workers=1)
    progress = tmp_path / "s.zarr" / "_build" / "snow" / "progress.txt"
    with progress.open("a", encoding="utf-8") as cut_short:
        cut_short.write("0 512")  # a crash in the middle of writing a line
    with pytest.raises(RuntimeError, match="disk unplugged"):
        store.add_layer("snow", FailingValues(terrain() / 1000, reads_before_failing=11), workers=1)
    lines = progress.read_text(encoding="utf-8").split("\n")
    assert "0 512" in lines  # still on its own line, not joined to the next one (and never counted as a shard)
    assert all(len(line.split()) == 3 for line in lines if line and line != "0 512")
