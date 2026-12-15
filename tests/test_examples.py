import gzip
import json
import math
import os
import time
import urllib.error
import urllib.request

import google_crc32c
import numpy as np
import pytest
import zarr

from zarrscape import examples
from zarrscape.examples import INDEX_BYTES, LAND_COVER, SYNTHETIC_DATES, TILE_BYTES, giant_scene_server, synthetic
from zarrscape.pyramid import unpack


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    folder = tmp_path_factory.mktemp("synthetic")
    start = time.perf_counter()
    store = synthetic(folder / "site.zarr")
    return store, time.perf_counter() - start


def test_the_synthetic_site_builds_quickly_small_and_valid(site):
    store, seconds = site
    # the 30 s target is for CI's machines; a laptop on battery runs about twice as slow
    assert seconds < (30 if os.environ.get("CI") else 90)
    size = sum(file.stat().st_size for file in store.path.rglob("*") if file.is_file())
    assert size < 50e6
    assert store.validate() == []
    assert store.grid.shape == (2000, 2000) and store.grid.cell == (2.0, 2.0)
    assert store.grid.crs.to_epsg() == 32611
    assert store.ground == "base"
    keys = [layer["key"] for layer in store.layers]
    assert keys == ["base", *(f"snow@{day}" for day in SYNTHETIC_DATES), "model", "model_error", "landcover", "image"]
    kinds = {layer["key"]: layer["kind"] for layer in store.layers}
    assert kinds["model_error"] == "difference" and kinds["landcover"] == "categorical"
    precise = {layer["key"] for layer in store.layers if layer["precise"] is not None}
    assert precise == {"base", "snow@2021-03-15"}  # PLAN D26


def test_snow_is_deeper_higher_up_on_north_slopes_and_grows_through_the_season(site):
    store, _ = site
    terrain = store.read("base", precise=True).astype(np.float64)
    march = store.read("snow@2021-03-15", precise=True).astype(np.float64)
    january = store.read("snow@2021-01-15")
    has_snow = ~np.isnan(march)
    assert np.corrcoef(terrain[has_snow], march[has_snow])[0, 1] > 0.5
    _, northness = examples._slope_and_northness(store.read("base", precise=True))
    steep_north = has_snow & (northness > 0.7)
    steep_south = has_snow & (northness < -0.7)
    assert np.mean(march[steep_north]) > np.mean(march[steep_south])
    assert np.nanmean(january) == pytest.approx(0.45 * np.nanmean(march), rel=0.01)
    # stored to the centimetre
    assert np.nanmax(np.abs(store.read("snow@2021-03-15") - march)) <= 0.005 + 1e-9


def test_the_model_error_is_model_minus_observed_and_the_lake_has_no_snow(site):
    store, _ = site
    march = store.read("snow@2021-03-15", precise=True)
    difference = store.read("model") - march
    assert np.nanmax(np.abs(store.read("model_error") - difference)) <= 0.011
    lake = store.read("landcover") == 1
    assert lake.sum() > 10_000
    assert np.isnan(march[lake]).all()
    error_layer = next(layer for layer in store.layers if layer["key"] == "model_error")
    assert error_layer["range"][0] == -error_layer["range"][1]


def test_land_cover_has_its_five_named_classes(site):
    store, _ = site
    layer = next(layer for layer in store.layers if layer["key"] == "landcover")
    assert [(found["value"], found["name"], found["color"]) for found in layer["classes"]] == [
        (float(value), name, colour) for value, (name, colour) in LAND_COVER.items()
    ]
    codes = store.read("landcover").astype("uint8")  # categories are stored exactly
    shares = np.bincount(codes.ravel(), minlength=6)[1:] / codes.size
    assert (shares > 0.005).all()  # every class shows up


def test_the_synthetic_site_is_the_same_every_time(site, tmp_path):
    store, _ = site
    again = synthetic(tmp_path / "again.zarr", workers=2)
    for key in ("base", "snow@2021-03-15"):
        assert np.array_equal(again.read(key, precise=True), store.read(key, precise=True), equal_nan=True)
    assert np.array_equal(again.read("landcover"), store.read("landcover"))
    assert np.array_equal(again.read("model_error", 1), store.read("model_error", 1), equal_nan=True)
    with pytest.raises(ValueError, match="already exists"):
        synthetic(tmp_path / "again.zarr")


# ---------------------------------------------------------------------- the giant scene
@pytest.fixture(scope="module")
def giant():
    with giant_scene_server() as scene:
        yield scene


# no proxy lookup: on Windows the first lookup alone can take most of a second
DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def fetch(url, byte_range=None, method="GET"):
    request = urllib.request.Request(url, method=method, headers={"Range": byte_range} if byte_range else {})
    try:
        with DIRECT.open(request) as answer:
            return answer.status, dict(answer.headers), answer.read()
    except urllib.error.HTTPError as error:
        return error.code, dict(error.headers), b""


def test_the_giant_scene_describes_20_levels_of_a_1000_km_scene_at_1_cm(giant):
    fetch(giant.url + "/zarr.json")  # the first request opens the connection machinery
    start = time.perf_counter()
    status, _, body = fetch(giant.url + "/zarrscape.json")
    assert (time.perf_counter() - start) < 0.05
    assert status == 200
    description = json.loads(body)
    assert description["base"]["shape"] == [100_000_000, 100_000_000]
    assert [layer["key"] for layer in description["layers"]] == ["base", "pattern"]
    levels = description["layers"][0]["levels"]
    assert len(levels) == 20
    assert levels[0] == {"path": "base/0", "cell": 0.01, "shape": [100_000_000, 100_000_000], "tiles_per_shard": 64}
    assert levels[19]["shape"] == [191, 191] and levels[19]["cell"] == pytest.approx(5242.88)
    assert description["ground"] == "base" and description["tiles_per_shard"] == 64


@pytest.mark.parametrize("level", [0, 10, 19])
def test_random_tiles_come_back_in_under_50_ms_exactly_as_made(giant, level):
    random = np.random.default_rng(level)
    rows, cols = giant.shapes[level]
    tile_row = int(random.integers(0, math.ceil(rows / 256)))
    tile_col = int(random.integers(0, math.ceil(cols / 256)))
    shard_url = f"{giant.url}/base/{level}/c/{tile_row // 64}/{tile_col // 64}"
    start = time.perf_counter()
    status, headers, index = fetch(shard_url, f"bytes=-{INDEX_BYTES}")
    index_seconds = time.perf_counter() - start
    assert status == 206 and len(index) == INDEX_BYTES
    assert int(google_crc32c.value(index[:-4])).to_bytes(4, "little") == index[-4:]
    entries = np.frombuffer(index[:-4], dtype="<u8").reshape(64, 64, 2)
    offset, size = entries[tile_row % 64, tile_col % 64]
    start = time.perf_counter()
    status, _, encoded = fetch(shard_url, f"bytes={offset}-{offset + size - 1}")
    tile_seconds = time.perf_counter() - start
    assert index_seconds < 0.05 and tile_seconds < 0.05
    assert status == 206 and len(encoded) == size == TILE_BYTES
    tile = np.frombuffer(gzip.decompress(encoded), dtype="<i2").reshape(256, 256)
    assert np.array_equal(tile, giant.tile("base", level, tile_row, tile_col))
    assert headers["Access-Control-Allow-Origin"] == "*"


def test_plain_zarr_reads_a_shard_downloaded_from_the_giant_scene(giant, tmp_path):
    # level 16: 1,526 x 1,526 cells, one shard of 6 x 6 tiles (4.7 MB)
    folder = tmp_path / "copy.zarr"
    for name in ("zarr.json", "base/zarr.json", "base/16/zarr.json"):
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(fetch(f"{giant.url}/{name}")[2])
    (folder / "base/16/c/0").mkdir(parents=True)
    (folder / "base/16/c/0/0").write_bytes(fetch(f"{giant.url}/base/16/c/0/0")[2])
    level = zarr.open_array(folder / "base" / "16", mode="r")
    assert level.shape == (1526, 1526)
    # zarrscape.json lists each level's shard size, as for any store, and it matches the Zarr metadata
    description = json.loads(fetch(f"{giant.url}/zarrscape.json")[2])
    for layer in description["layers"]:
        assert {entry["tiles_per_shard"] for entry in layer["levels"]} == {level.shards[0] // 256}
    expected = np.block([[giant.tile("base", 16, row, col) for col in range(6)] for row in range(6)])[:1526, :1526]
    assert np.array_equal(level[:, :], expected)
    assert level.attrs["scale_factor"] == 0.02


def test_the_pattern_layer_shows_each_tiles_level_and_edges(giant):
    tile = unpack(giant.tile("pattern", 7, 3, 4), 0.01, 0.0)
    assert (tile[0, :] == -1).all() and (tile[:, -1] == -1).all()
    assert tile[100, 100] == pytest.approx(7.5)  # level 7, raised by 0.5 on every other tile
    assert unpack(giant.tile("pattern", 7, 3, 5), 0.01, 0.0)[100, 100] == pytest.approx(7.0)


def test_terrain_has_detail_at_every_level_and_children_look_like_their_parent(giant):
    random = np.random.default_rng(3)
    for level in range(20):
        rows, cols = giant.shapes[level]
        for _ in range(3):
            tile_row = int(random.integers(0, math.ceil(rows / 256)))
            tile_col = int(random.integers(0, math.ceil(cols / 256)))
            tile = giant.tile("base", level, tile_row, tile_col)
            assert len(np.unique(tile[tile != -32768])) > 10, (level, tile_row, tile_col)
    # a level-10 tile and the 2 x 2 tiles of level 9 beneath it: their mean heights agree closely
    parent = unpack(giant.tile("base", 10, 40, 40), 0.02, 2000.0)
    children = np.block(
        [[unpack(giant.tile("base", 9, 80 + row, 80 + col), 0.02, 2000.0) for col in (0, 1)] for row in (0, 1)]
    )
    assert abs(np.mean(parent) - np.mean(children)) < 0.05 * np.std(children) + 0.1


def test_the_giant_scene_answers_like_cloud_storage(giant):
    shard_url = f"{giant.url}/base/19/c/0/0"
    length = TILE_BYTES + INDEX_BYTES
    status, headers, body = fetch(shard_url, method="HEAD")
    assert status == 200 and headers["Content-Length"] == str(length) and body == b""
    status, headers, body = fetch(shard_url, f"bytes={length - 10}-")
    assert (
        status == 206 and headers["Content-Range"] == f"bytes {length - 10}-{length - 1}/{length}" and len(body) == 10
    )
    status, _, body = fetch(shard_url, "bytes=100-199")
    assert status == 206 and len(body) == 100
    for unmet in (f"bytes={length}-", "bytes=-0"):
        status, headers, _ = fetch(shard_url, unmet)
        assert status == 416 and headers["Content-Range"] == f"bytes */{length}", unmet
    # a header that isn't one plain byte range is ignored: the whole file, as HTTP allows and S3 does
    for ignored in ("bytes=abc", "bytes=-", "bytes=9-3", "Bytes=0-9", "bytes=0-1,5-6"):
        status, _, body = fetch(shard_url, ignored)
        assert status == 200 and len(body) == length, ignored
    for missing in ("/base/19/c/1/0", "/base/20/c/0/0", "/rivers/0/c/0/0", "/base/x/c/0/0", "/nothing.json"):
        assert fetch(giant.url + missing)[0] == 404, missing
    status, headers, _ = fetch(shard_url, method="OPTIONS")
    assert status == 204 and "Range" in headers["Access-Control-Allow-Headers"]
    assert giant.shard_bytes("base", 19, 5, 5, 0, 10) == b""
    # a whole shard is sent tile by tile (never held in memory at once); here a level-16 shard of 36 tiles
    status, headers, body = fetch(f"{giant.url}/base/16/c/0/0")
    assert status == 200 and len(body) == 36 * TILE_BYTES + INDEX_BYTES == int(headers["Content-Length"])


def test_the_synthetic_lake_is_flat_with_a_gentle_shore_and_no_walls():
    random = np.random.default_rng(examples.SYNTHETIC_SEED)
    terrain, water = examples._synthetic_terrain(random)
    slope, _ = examples._slope_and_northness(terrain)
    assert water.sum() > 20_000
    lake_level = terrain[water].max()
    assert terrain[water].min() == lake_level  # a flat surface
    rows, cols = np.nonzero(water)
    row_numbers, col_numbers = np.mgrid[0:2000, 0:2000]
    near = np.hypot(row_numbers - rows.mean(), col_numbers - cols.mean()) * 2.0 < examples.LAKE_RADII[1]
    assert (terrain[near & ~water] >= lake_level).all()  # the ground only goes up from the water
    assert math.degrees(slope.max()) < 60  # nowhere a wall


def test_the_synthetic_image_is_white_under_deep_snow_and_green_in_its_forests(site):
    store, _ = site
    image = next(layer for layer in store.layers if layer["key"] == "image")
    assert [band["name"] for band in image["bands"]] == ["red", "green", "blue", "nir"]
    assert set(image["views"]) == {"true colour", "vegetation index"}
    assert image["levels"][0]["cell"] == 10.0  # kept at its own cells, coarser than the 2 m terrain
    red, green, blue, nir = store.read("image")

    def per_image_cell(values):  # the 2 m cells under each 10 m cell (5 x 5 of them)
        return np.asarray(values, dtype=float).reshape(400, 5, 400, 5)

    march = np.nan_to_num(per_image_cell(store.read(f"snow@{SYNTHETIC_DATES[-1]}")))
    deep = march.min(axis=(1, 3)) > 0.5
    assert deep.any() and np.nanmean(red[deep]) > 0.7 and np.nanmean(blue[deep]) > 0.7  # snow looks white
    land = per_image_cell(store.read("landcover"))
    bare_forest = (land == 4).all(axis=(1, 3)) & (march.max(axis=(1, 3)) == 0)
    if bare_forest.any():
        vegetation = (nir - red) / (nir + red)
        assert np.nanmean(vegetation[bare_forest]) > 0.5  # forest without snow: a high vegetation index
