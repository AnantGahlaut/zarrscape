"""Band layers (PLAN D29): several bands in one layer, each with its own int16 step, shown through views."""

import numpy as np
import pytest
import rasterio
import xarray
from rasterio.transform import from_origin

import zarrscape.store as store_module
from test_store import tile_from_shard_bytes
from zarrscape.grid import Grid
from zarrscape.store import Store

CORNER = (600000.0, 5000000.0)
ROWS, COLS = 300, 260
NAMES = ["red", "green", "blue", "nir", "swir"]


def write(path, bands, cell, descriptions=None, nodata=0):
    """Write a multi-band GeoTIFF on UTM 11N with its corner at CORNER."""
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=bands.shape[1],
        width=bands.shape[2],
        count=bands.shape[0],
        dtype=bands.dtype,
        crs="EPSG:32611",
        transform=from_origin(*CORNER, cell, cell),
        nodata=nodata,
    ) as dataset:
        dataset.write(bands)
        if descriptions is not None:
            dataset.descriptions = tuple(descriptions)
    return path


def five_bands(rows=ROWS, cols=COLS):
    """Five bands with very different ranges (so each needs its own step), smooth enough to interpolate."""
    y, x = np.mgrid[0:rows, 0:cols]
    bands = [
        1000 + 900 * np.sin(x / 30.0),
        8000 + 7000 * np.cos(y / 40.0),
        300 + 250 * np.sin((x + y) / 50.0),
        20000 + 15000 * np.cos(x / 25.0) * np.sin(y / 35.0),
        50 + 40 * np.sin(y / 20.0),
    ]
    return np.stack([np.round(band) for band in bands]).astype("uint16")


@pytest.fixture
def base(tmp_path):
    y, x = np.mgrid[0:ROWS, 0:COLS]
    grid = Grid(32611, (10.0, 0.0, CORNER[0], 0.0, -10.0, CORNER[1]), (ROWS, COLS))
    return Store.create(tmp_path / "bands.zarr", base=(2000.0 + x + y, grid), tiles_per_shard=1)


@pytest.fixture
def image(tmp_path):
    return write(tmp_path / "image.tif", five_bands(), 10, descriptions=NAMES)


def layer_of(store, key):
    return next(layer for layer in store.layers if layer["key"] == key)


def test_a_five_band_file_keeps_every_band_within_its_own_step(base, image):
    base.add_layer("image", image, kind="bands")
    layer = layer_of(base, "image")
    assert [band["name"] for band in layer["bands"]] == NAMES  # from the file's band descriptions
    assert layer["views"] == {"true colour": {"type": "rgb", "bands": ["red", "green", "blue"]}}
    assert layer["precise"] is None and layer["scale_factor"] is None
    steps = [band["scale_factor"] for band in layer["bands"]]
    assert len(set(steps)) > 1  # each band has its own step
    values = base.read("image")
    assert values.shape == (5, ROWS, COLS)
    for number, (band, expected) in enumerate(zip(layer["bands"], five_bands(), strict=True)):
        assert np.max(np.abs(values[number] - expected)) <= band["scale_factor"] / 2 + 1e-9
        assert band["stats"]["min"] == pytest.approx(expected.min(), abs=band["scale_factor"])
        assert band["range"] == [band["stats"]["p2"], band["stats"]["p98"]]
        assert np.array_equal(base.read("image", band=band["name"]), values[number], equal_nan=True)
        assert np.array_equal(base.read("image", band=number), values[number], equal_nan=True)
    assert base.read("image", level=1, band="nir").shape == tuple(layer["levels"][1]["shape"])
    assert base.validate() == []
    text = base.describe()
    assert "per band" in text and "bands: red, green, blue, nir, swir" in text


def test_some_bands_of_a_file_in_any_order(base, image):
    base.add_layer("colour", image, kind="bands", bands=[3, 2, 1])
    layer = layer_of(base, "colour")
    assert [band["name"] for band in layer["bands"]] == ["blue", "green", "red"]
    assert np.max(np.abs(base.read("colour", band="blue") - five_bands()[2])) <= layer["bands"][0]["scale_factor"] / 2
    with pytest.raises(ValueError, match="has bands 1 to 5"):
        base.add_layer("wrong", image, kind="bands", bands=[0, 1])


def test_single_band_files_at_different_cell_sizes_match_their_own_layers(base, tmp_path):
    bands = five_bands(rows=ROWS // 2, cols=COLS // 2)
    fine = write(tmp_path / "B03.tif", five_bands()[1:2], 10)
    coarse = write(tmp_path / "B11.tif", bands[4:5], 20)  # 20 m, interpolated onto the 10 m cells
    base.add_layer("mixed", [fine, coarse], kind="bands")
    base.add_layer("green_alone", fine)
    base.add_layer("swir_alone", coarse)
    layer = layer_of(base, "mixed")
    assert [band["name"] for band in layer["bands"]] == ["B03", "B11"]  # from the file names
    assert layer["views"] == {}
    for name, alone in (("B03", "green_alone"), ("B11", "swir_alone")):
        step = next(band["scale_factor"] for band in layer["bands"] if band["name"] == name)
        difference = base.read("mixed", band=name) - base.read(alone)
        valid = ~np.isnan(difference)
        assert valid.mean() > 0.95
        assert np.max(np.abs(difference[valid])) <= step / 2 + layer_of(base, alone)["scale_factor"] / 2 + 1e-9
    assert "B03: " in layer["recipe"]["resampling"]  # the two bands were mapped differently


def test_views_name_bands_indexes_and_colour_images(base, image):
    views = {"false colour": ["swir", "nir", "red"], "snow index": ["green", "swir"], "near-infrared": "nir"}
    base.add_layer("image", image, kind="bands", views=views)
    assert layer_of(base, "image")["views"] == {
        "false colour": {"type": "rgb", "bands": ["swir", "nir", "red"]},
        "snow index": {"type": "normalized_difference", "bands": ["green", "swir"]},
        "near-infrared": {"type": "band", "bands": ["nir"]},
    }
    with pytest.raises(ValueError, match="names bands this layer doesn't have: \\['pink'\\]"):
        base.add_layer("bad", image, kind="bands", views={"x": ["pink", "red"]})
    with pytest.raises(ValueError, match="uses 4 bands"):
        base.add_layer("bad", image, kind="bands", views={"x": ["red", "green", "blue", "nir"]})
    with pytest.raises(ValueError, match="band_names has 2 names for 5 bands"):
        base.add_layer("bad", image, kind="bands", band_names=["a", "b"])
    with pytest.raises(ValueError, match="repeats a name"):
        base.add_layer("bad", image, kind="bands", band_names=["a", "a", "b", "c", "d"])
    with pytest.raises(ValueError, match="are for band layers"):
        base.add_layer("bad", image, views={"x": ["red"]})
    with pytest.raises(ValueError, match="no band 'pink'"):
        base.read("image", band="pink")
    with pytest.raises(ValueError, match="has bands 0 to 4"):
        base.read("image", band=5)
    with pytest.raises(ValueError, match="has one band"):
        base.read("base", band=0)
    assert [layer["key"] for layer in base.layers] == ["base", "image"]  # nothing half-added


def test_the_viewer_reads_one_bands_tile_from_the_shard_bytes(base, image):
    base.add_layer("image", image, kind="bands")
    layer = layer_of(base, "image")
    level = layer["levels"][0]
    for number, band in enumerate(layer["bands"]):
        tile = tile_from_shard_bytes(base.path, level, 1, 0, band=number)
        decoded = np.where(tile == -32768, np.nan, tile * band["scale_factor"] + band["add_offset"])
        assert np.array_equal(decoded[:44], base.read("image", band=number)[256:300, :256], equal_nan=True)
        assert (tile[44:] == -32768).all()  # beyond the layer's edge


def test_xarray_opens_a_band_level(base, image):
    base.add_layer("image", image, kind="bands")
    layer = layer_of(base, "image")
    dataset = xarray.open_zarr(base.path, group="image", consolidated=False, mask_and_scale=False)
    codes = dataset["0"]
    assert codes.dims == ("band", "y0", "x0") and codes.shape == (5, ROWS, COLS)
    assert codes.attrs["band_names"] == NAMES
    for number, band in enumerate(layer["bands"]):
        decoded = np.where(
            codes[number].values == -32768,
            np.nan,
            codes[number].values * codes.attrs["band_scale_factors"][number] + codes.attrs["band_add_offsets"][number],
        )
        assert codes.attrs["band_scale_factors"][number] == band["scale_factor"]
        assert np.array_equal(decoded, base.read("image", band=number), equal_nan=True)


def test_a_3d_data_array_is_a_band_layer_named_by_its_band_coordinate(base):
    x = CORNER[0] + 5.0 + 10.0 * np.arange(COLS)
    y = CORNER[1] - 5.0 - 10.0 * np.arange(ROWS)
    cube = xarray.DataArray(
        five_bands()[:3].astype("float32"),
        dims=("band", "y", "x"),
        coords={"band": ["red", "green", "blue"], "y": y, "x": x},
        attrs={"crs": "EPSG:32611"},
    )
    base.add_layer("cube", cube, kind="bands")
    layer = layer_of(base, "cube")
    assert [band["name"] for band in layer["bands"]] == ["red", "green", "blue"]
    assert "true colour" in layer["views"]
    assert np.max(np.abs(base.read("cube", band="green") - five_bands()[1])) <= layer["bands"][1]["scale_factor"] / 2
    numbered = cube.assign_coords(band=[1, 2, 3])
    base.add_layer("numbered", numbered, kind="bands", bands=[2, 3])
    assert [band["name"] for band in layer_of(base, "numbered")["bands"]] == ["band 2", "band 3"]


def test_a_band_layer_can_keep_a_precise_copy(base, image):
    base.add_layer("image", image, kind="bands", precise=True)
    exact = base.read("image", precise=True)
    assert exact.shape == (5, ROWS, COLS)
    assert np.array_equal(exact, five_bands().astype("float64"))
    assert np.array_equal(base.read("image", precise=True, band="nir"), five_bands()[3].astype("float64"))
    assert base.validate() == []


def test_a_band_layer_from_pairs_of_file_and_band_rebuilds_from_its_recipe(base, image, tmp_path):
    source = [(image, 4), (image, 2)]
    base.add_layer("pair", source, kind="bands", band_names=["nir", "green"], views={"index": ["nir", "green"]})
    before = base.read("pair")
    recipe = layer_of(base, "pair")["recipe"]
    assert recipe["arguments"]["source"] == [[str(image.resolve()), 4], [str(image.resolve()), 2]]
    assert recipe["band"] == [4, 2]  # part of the build's fingerprint: a resume with the bands swapped is refused
    base.rebuild_layer("pair", views={"index": ["green", "nir"]})
    assert layer_of(base, "pair")["views"]["index"]["bands"] == ["green", "nir"]
    assert np.array_equal(base.read("pair"), before, equal_nan=True)
    base.rebuild_layer("pair", resolution=20)
    assert layer_of(base, "pair")["levels"][0]["cell"] == 20.0
    # the whole store at 20 m: the band layer follows from its recipe
    base.rebuild(resolution=20, sources={"base": (base.read("base"), base.grid)})
    rebuilt = Store.open(base.path)
    assert layer_of(rebuilt, "pair")["levels"][0]["cell"] == 20.0
    assert [band["name"] for band in layer_of(rebuilt, "pair")["bands"]] == ["nir", "green"]
    assert rebuilt.validate() == []


def test_a_band_layer_build_stopped_part_way_resumes_to_the_same_layer(base, image, tmp_path, monkeypatch):
    finished = Store.create(tmp_path / "finished.zarr", base=(base.read("base"), base.grid), tiles_per_shard=1)
    finished.add_layer("image", image, kind="bands")
    original = store_module._ShardFile.finish
    finished_files = [0]

    def unplugged(self):
        finished_files[0] += 1
        if finished_files[0] > 12:  # 4 shards of 5 bands each at level 0: stops in the third shard
            raise RuntimeError("disk unplugged")
        original(self)

    monkeypatch.setattr(store_module._ShardFile, "finish", unplugged)
    with pytest.raises(RuntimeError, match="disk unplugged"):
        base.add_layer("image", image, kind="bands", workers=1)
    progress = (base.path / "_build" / "image" / "progress.txt").read_text().splitlines()
    assert len(progress) == 2
    monkeypatch.setattr(store_module._ShardFile, "finish", original)
    base.add_layer("image", image, kind="bands", workers=1)
    for level in range(len(layer_of(finished, "image")["levels"])):
        assert np.array_equal(base.read("image", level), finished.read("image", level), equal_nan=True)
    assert base.validate() == []


def test_band_sources_that_cant_be_used_are_refused(base, image):
    with pytest.raises(ValueError, match="a band layer's source is a multi-band file"):
        base.add_layer("bad", np.zeros((3, ROWS, COLS)), kind="bands")
    with pytest.raises(ValueError, match="bands must be 'all' or a list"):
        base.add_layer("bad", image, kind="bands", bands="some")
    with pytest.raises(ValueError, match="with a list of sources, list just the ones you want"):
        base.add_layer("bad", [image], kind="bands", bands=[1])
    with pytest.raises(ValueError, match="has no place on Earth"):
        base.add_layer("bad", [image, np.zeros((ROWS, COLS))], kind="bands")
    assert [layer["key"] for layer in base.layers] == ["base"]


def test_a_band_layer_reaches_every_bands_far_edges_and_refuses_a_band_off_the_base(base, tmp_path):
    full = write(tmp_path / "full.tif", five_bands()[:1], 10)
    small = write(tmp_path / "small.tif", five_bands(rows=100, cols=80)[1:2], 10)
    for order in ([small, full], [full, small]):
        base.add_layer("both", order, kind="bands")
        layer = layer_of(base, "both")
        assert layer["levels"][0]["shape"] == [ROWS, COLS]  # the full band isn't cut to the small one
        full_band = base.read("both", band="full")
        assert np.max(np.abs(full_band - five_bands()[0])) <= layer["bands"][order.index(full)]["scale_factor"] / 2
        assert np.isnan(base.read("both", band="small")[100:, :]).all()
        base.remove_layer("both")
    far_away = tmp_path / "far.tif"
    with rasterio.open(
        far_away,
        "w",
        driver="GTiff",
        height=10,
        width=10,
        count=1,
        dtype="uint16",
        crs="EPSG:32611",
        transform=from_origin(CORNER[0] + 50_000, CORNER[1], 10, 10),
    ) as dataset:
        dataset.write(np.ones((1, 10, 10), dtype="uint16"))
    with pytest.raises(ValueError, match="doesn't overlap the base"):
        base.add_layer("bad", [full, far_away], kind="bands")


def test_unnamed_bands_are_named_by_their_number_in_the_file_and_recorded_in_the_recipe(base, tmp_path):
    unnamed = write(tmp_path / "unnamed.tif", five_bands(), 10)
    base.add_layer("picked", unnamed, kind="bands", bands=[4, 3, 2])
    layer = layer_of(base, "picked")
    assert [band["name"] for band in layer["bands"]] == ["band 4", "band 3", "band 2"]
    assert np.max(np.abs(base.read("picked", band="band 4") - five_bands()[3])) <= layer["bands"][0]["scale_factor"]
    assert layer["recipe"]["band"] == [4, 3, 2]
    base.add_layer("one", unnamed, kind="bands", bands=[5])
    assert layer_of(base, "one")["recipe"]["band"] == [5]  # a band layer of one band still lists its file band
    # NumPy integers work as band numbers too
    base.add_layer("pair", [(unnamed, np.int64(2))], kind="bands")
    assert [band["name"] for band in layer_of(base, "pair")["bands"]] == ["unnamed band 2"]


def test_a_data_array_with_its_bands_last_or_unlabelled_is_read_band_by_band(base):
    x = CORNER[0] + 5.0 + 10.0 * np.arange(COLS)
    y = CORNER[1] - 5.0 - 10.0 * np.arange(ROWS)
    bands_last = xarray.DataArray(
        np.moveaxis(five_bands()[:3].astype("float32"), 0, -1),
        dims=("y", "x", "band"),
        coords={"y": y, "x": x},
        name="reflectance",
        attrs={"crs": "EPSG:32611"},
    )
    base.add_layer("last", bands_last, kind="bands")
    layer = layer_of(base, "last")
    assert [band["name"] for band in layer["bands"]] == ["band 1", "band 2", "band 3"]
    assert np.max(np.abs(base.read("last", band="band 3") - five_bands()[2])) <= layer["bands"][2]["scale_factor"] / 2


def test_a_view_cant_use_one_band_twice_and_the_base_is_never_a_band_layer(base, image, tmp_path):
    with pytest.raises(ValueError, match="uses a band twice"):
        base.add_layer("bad", image, kind="bands", views={"nothing": ["red", "red"]})
    with pytest.raises(ValueError, match="the base is one band"):
        Store.create(tmp_path / "bands_base.zarr", image, base_kind="bands")
