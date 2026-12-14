import gzip
import json
import shutil
import struct
from fractions import Fraction

import numpy as np
import pytest
import xarray
import zarr

import zarrscape
from zarrscape.grid import Grid
from zarrscape.store import Store, _get_array, _LayerBuilder, _remove_if_empty


def make_grid(rows=600, cols=520, cell=10.0, crs=32611):
    return Grid(crs, (cell, 0.0, 600000.0, 0.0, -cell, 5000000.0), (rows, cols))


def terrain(rows=600, cols=520):
    y, x = np.mgrid[0:rows, 0:cols]
    return 2000.0 + 300.0 * np.sin(x / 90.0) * np.cos(y / 70.0)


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


def test_a_tile_can_be_read_from_the_shard_bytes_alone_like_the_viewer_does(store):
    # TASKS.md A3: shard "<path>/c/<shard row>/<shard col>", index at the end (offset, nbytes) uint64 per tile
    # in C order + 4 bytes crc32c; a tile is gzip'd little-endian int16, 256 x 256
    layer = store.layers[0]
    tiles_per_shard = 2
    shard_bytes = (store.path / "base/0/c/0/1").read_bytes()
    index = shard_bytes[-(tiles_per_shard * tiles_per_shard * 16 + 4) : -4]
    tile_row, tile_col = 1, 0  # tile (1, 2) of the level = tile (1, 0) of shard (0, 1)
    entry = tile_row * tiles_per_shard + tile_col
    offset, nbytes = struct.unpack("<QQ", index[entry * 16 : entry * 16 + 16])
    tile = np.frombuffer(gzip.decompress(shard_bytes[offset : offset + nbytes]), dtype="<i2").reshape(256, 256)
    decoded = tile * layer["scale_factor"] + layer["add_offset"]
    expected = terrain()[256:512, 512:520]
    assert np.max(np.abs(decoded[:, :8] - expected)) <= layer["scale_factor"] / 2 + 1e-9
    assert (tile[:, 8:] == -32768).all()  # beyond the layer's edge: no data


def test_layers_with_dates_on_finer_and_coarser_grids(store):
    snow = np.where(terrain() > 2100, 1.5, np.nan)
    store.add_layer("snow", snow, kind="continuous", date="2021-03-15")
    store.add_layer("snow", snow * 2, kind="continuous", date="2020-02-18")
    finer = store.grid.scaled(Fraction(1, 2))
    store.add_layer("fine", (np.ones((100, 90)), Grid(32611, finer.transform, (100, 90))), kind="fraction")
    coarser = store.grid.scaled(3)
    store.add_layer("coarse", (np.full(coarser.shape, 7.0), coarser), units="mm")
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


def test_a_build_that_stops_part_way_resumes_to_the_same_store(tmp_path, monkeypatch):
    values = terrain()
    finished = Store.create(tmp_path / "finished.zarr", base=(values, make_grid()), tiles_per_shard=1)
    finished.add_layer("snow", values / 1000)
    interrupted = Store.create(tmp_path / "interrupted.zarr", base=(values, make_grid()), tiles_per_shard=1)
    original_mark_done = _LayerBuilder._mark_done
    blocks_written = []

    def mark_done_then_crash(self, block_name):
        original_mark_done(self, block_name)
        blocks_written.append(block_name)
        if len(blocks_written) == 4:
            raise RuntimeError("power cut")

    monkeypatch.setattr(_LayerBuilder, "_mark_done", mark_done_then_crash)
    with pytest.raises(RuntimeError, match="power cut"):
        interrupted.add_layer("snow", values / 1000, workers=1)
    assert any("unfinished build" in problem for problem in interrupted.validate())
    monkeypatch.setattr(_LayerBuilder, "_mark_done", original_mark_done)
    interrupted.add_layer("snow", values / 1000, workers=1)
    for level in range(3):
        assert np.array_equal(interrupted.read("snow", level), finished.read("snow", level), equal_nan=True)
    assert interrupted.validate() == []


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
    shard = store.path / "base" / "0" / "c" / "0" / "0"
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
    with pytest.raises(ValueError, match="doesn't match its grid"):
        store.add_layer("wrong_shape", np.ones((10, 10)))
    shifted = Grid(32611, (10.0, 0.0, 600005.0, 0.0, -10.0, 5000000.0), (600, 520))
    with pytest.raises(ValueError, match="different top-left corners"):
        store.add_layer("shifted", (np.ones((600, 520)), shifted))
    too_big = Grid(32611, (10.0, 0.0, 600000.0, 0.0, -10.0, 5000000.0), (700, 520))
    with pytest.raises(ValueError, match="reaches outside the base"):
        store.add_layer("too_big", (np.ones((700, 520)), too_big))
    with pytest.raises(ValueError, match="2D array"):
        store.add_layer("flat", np.ones(10))
    with pytest.raises(ValueError, match="must be numbers"):
        store.add_layer("words", np.full((600, 520), "a"))
    with pytest.raises(ValueError, match="array, or \\(array, Grid\\)"):
        store.add_layer("bad", (np.ones((600, 520)), "grid"))
    with pytest.raises(ValueError, match="infinity"):
        store.add_layer("infinite", np.full((600, 520), np.inf))
    with pytest.raises(ValueError, match="changed a block's shape"):
        store.add_layer("shrunk", np.ones((600, 520)), transform=lambda values: values[:1])
    with pytest.raises(ValueError, match="must be finite"):
        store.add_layer("odd", np.ones((600, 520)), scale=float("nan"))


def test_the_base_must_be_projected_metres_with_square_cells(tmp_path):
    with pytest.raises(ValueError, match="in degrees"):
        Store.create(tmp_path / "a.zarr", base=(np.ones((5, 5)), Grid(4326, (0.1, 0, -116, 0, -0.1, 45), (5, 5))))
    with pytest.raises(ValueError, match="must be in metres"):
        Store.create(tmp_path / "b.zarr", base=(np.ones((5, 5)), make_grid(5, 5, crs=2241)))
    non_square = Grid(32611, (10.0, 0, 600000.0, 0, -20.0, 5000000.0), (5, 5))
    with pytest.raises(ValueError, match="square cells"):
        Store.create(tmp_path / "c.zarr", base=(np.ones((5, 5)), non_square))
    with pytest.raises(ValueError, match="needs its grid"):
        Store.create(tmp_path / "d.zarr", base=np.ones((5, 5)))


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
