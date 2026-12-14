import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import rasterio
import rasterio.errors
from rasterio.transform import from_origin

from zarrscape import examples
from zarrscape.examples import BANNER_SNOW_LEVELS, banner_summit, cache_folder, download_banner_data
from zarrscape.store import Store

# a miniature Banner: 600 m x 540 m at the real site's corner (the real bundle is 15 km x 16.5 km)
CORNER = (637332.5, 4911543.0)
ROWS, COLS = 180, 200
# (green, shortwave infrared) reflectance: NDSI 0.846, -0.333, and deep snow whose infrared comes out below 0
SNOW, BARE, DEEP_SNOW = (0.6, 0.05), (0.1, 0.2), (0.5, -0.01)


def write(path, values, crs, transform, nodata=None, units=None):
    bands = values if values.ndim == 3 else values[np.newaxis]
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=bands.shape[1],
        width=bands.shape[2],
        count=bands.shape[0],
        dtype=bands.dtype,
        crs=crs,
        transform=transform,
        nodata=nodata,
    ) as dataset:
        dataset.write(bands)
        if units is not None:
            dataset.units = (units,)


def reflectance_codes(pair, scale, offset, shape, snowy):
    """Green and SWIR codes for a grid whose left half is snow and right half bare ground."""
    green = np.where(snowy, pair[0][0], pair[1][0])
    infrared = np.where(snowy, pair[0][1], pair[1][1])
    return [np.round((band - offset) / scale).astype("uint16") for band in (green, infrared)]


@pytest.fixture
def bundle(tmp_path):
    folder = tmp_path / "bundle"
    folder.mkdir()
    rows, cols = np.mgrid[0:ROWS, 0:COLS]
    elevation_dm = (20000 + 5 * rows + 3 * cols).astype("int16")
    write(folder / "banner_summit_dem_3m_dm.tif", elevation_dm, "EPSG:6340", from_origin(*CORNER, 3, 3), -32768, "dm")
    depth_mm = (1000 + 4 * cols).astype("int16")
    depth_mm[:5, :5] = -32768
    write(
        folder / "banner_summit_snow_depth_2021-03-15_3m_mm.tif",
        depth_mm,
        "EPSG:6340",
        from_origin(*CORNER, 3, 3),
        -32768,
        "mm",
    )
    # Landsat (UTM 11N on WGS 84), 30 m, with a margin around the site
    landsat_shape = (24, 26)
    snowy = np.arange(landsat_shape[1])[np.newaxis, :].repeat(landsat_shape[0], axis=0) < 13
    green, infrared = reflectance_codes((SNOW, BARE), 0.0000275, -0.2, landsat_shape, snowy)
    deep = reflectance_codes((DEEP_SNOW, DEEP_SNOW), 0.0000275, -0.2, (6, 6), np.ones((6, 6), dtype=bool))
    green[8:14, 2:8], infrared[8:14, 2:8] = deep
    landsat = np.stack([green, green, green, infrared, infrared])  # blue, green, red, NIR, SWIR (only 2 and 5 used)
    write(
        folder / "banner_summit_landsat8_2021-03-16_30m.tif",
        landsat,
        "EPSG:32611",
        from_origin(CORNER[0] - 60, CORNER[1] + 60, 30, 30),
        0,
    )
    near_infrared = np.full((ROWS, COLS), 120, dtype="uint8")
    write(folder / "banner_summit_naip_2021_nir_3m.tif", near_infrared, "EPSG:26911", from_origin(*CORNER, 3, 3))
    write(
        folder / "banner_summit_naip_2021_rgb_3m.tif",
        np.full((3, ROWS, COLS), 90, dtype="uint8"),
        "EPSG:26911",
        from_origin(*CORNER, 3, 3),
    )
    return folder


@pytest.fixture
def sentinel(tmp_path, file_server, monkeypatch):
    """A fake Sentinel-2 scene served over HTTP like the public archive (10 m, codes = reflectance x 10,000)."""
    folder = tmp_path / "sentinel"
    folder.mkdir()
    shape = (70, 76)
    snowy = np.arange(shape[1])[np.newaxis, :].repeat(shape[0], axis=0) < 38
    green, infrared = reflectance_codes((SNOW, BARE), 0.0001, 0.0, shape, snowy)
    transform = from_origin(CORNER[0] - 50, CORNER[1] + 50, 10, 10)
    write(folder / "B03.tif", green, "EPSG:32611", transform, 0)
    write(folder / "B11.tif", infrared, "EPSG:32611", transform, 0)
    write(folder / "B08.tif", np.full(shape, 3500, dtype="uint16"), "EPSG:32611", transform, 0)
    monkeypatch.setattr(examples, "BANNER_SENTINEL_2", file_server(folder) + "/")
    return folder


def test_banner_is_built_from_the_bundle_with_every_layer(bundle, sentinel, tmp_path):
    store = banner_summit(tmp_path / "banner.zarr", data_folder=bundle)
    assert store.validate() == []
    assert [layer["key"] for layer in store.layers] == [
        "base",
        "snow_depth@2021-03-15",
        "snow_index_landsat8@2021-03-16",
        "near_infrared_naip",
        "snow_index_sentinel2@2021-03-14",
        "near_infrared_sentinel2@2021-03-14",
    ]
    assert store.grid.crs.to_epsg() == 6340 and store.grid.cell == (3.0, 3.0)
    assert store.read("base")[10, 20] == pytest.approx(2000.0 + 0.5 * 10 + 0.3 * 20)  # decimetres became metres
    depth = store.read("snow_depth@2021-03-15")
    assert depth[50, 50] == pytest.approx(1.2) and np.isnan(depth[0, 0])
    layers = {layer["key"]: layer for layer in store.layers}
    assert [level["cell"] for level in layers["snow_depth@2021-03-15"]["levels"]] == BANNER_SNOW_LEVELS
    assert layers["snow_index_landsat8@2021-03-16"]["levels"][0]["cell"] == 30.0
    assert layers["snow_index_sentinel2@2021-03-14"]["levels"][0]["cell"] == 9.0
    landsat = store.read("snow_index_landsat8@2021-03-16")
    assert np.nanmin(landsat) == pytest.approx(-0.333, abs=0.002)
    assert landsat[2, 1] == pytest.approx(0.846, abs=0.002)
    # deep snow whose infrared reflectance came out just below 0 is still snow (index 1), not a hole
    assert landsat[8, 2] == pytest.approx(1.0)
    sentinel_index = store.read("snow_index_sentinel2@2021-03-14")
    assert sentinel_index[5, 5] == pytest.approx(0.846, abs=0.002)
    assert store.read("near_infrared_sentinel2@2021-03-14")[5, 5] == pytest.approx(0.35, abs=1e-4)
    assert store.read("near_infrared_naip")[5, 5] == pytest.approx(120.0)
    assert {layer["precise"] is None for layer in store.layers} == {True}


def test_banner_without_sentinel_needs_no_internet(bundle, tmp_path, monkeypatch):
    monkeypatch.setattr(examples, "BANNER_SENTINEL_2", "http://127.0.0.1:9/nothing-here/")
    store = banner_summit(tmp_path / "banner.zarr", data_folder=bundle, sentinel=False)
    assert len(store.layers) == 4 and store.validate() == []


def test_the_bundle_downloads_once_and_is_checked(bundle, file_server, tmp_path, monkeypatch):
    checksums = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(bundle.glob("*.tif"))}
    monkeypatch.setattr(examples, "BANNER_RELEASE", file_server(bundle) + "/")
    monkeypatch.setattr(examples, "BANNER_FILES", checksums)
    cache = tmp_path / "cache"
    folder = download_banner_data(cache)
    assert folder == cache / "banner_summit_v1"
    assert sorted(path.name for path in folder.iterdir()) == sorted(checksums)
    first_times = {path.name: path.stat().st_mtime_ns for path in folder.iterdir()}
    assert download_banner_data(cache) == folder  # nothing downloaded again
    assert {path.name: path.stat().st_mtime_ns for path in folder.iterdir()} == first_times
    (folder / "banner_summit_naip_2021_nir_3m.tif").write_bytes(b"damaged")
    download_banner_data(cache)
    assert (
        hashlib.sha256((folder / "banner_summit_naip_2021_nir_3m.tif").read_bytes()).hexdigest()
        == checksums["banner_summit_naip_2021_nir_3m.tif"]
    )
    monkeypatch.setattr(examples, "BANNER_FILES", {**checksums, "banner_summit_dem_3m_dm.tif": "0" * 64})
    with pytest.raises(ValueError, match="doesn't match its checksum"):
        download_banner_data(cache)
    assert not list(folder.glob("*.part"))
    # banner_summit downloads into the cache when no folder is given
    monkeypatch.setattr(examples, "BANNER_FILES", checksums)
    monkeypatch.setenv("ZARRSCAPE_CACHE", str(tmp_path / "from_environment"))
    store = banner_summit(tmp_path / "banner.zarr", sentinel=False)
    assert (tmp_path / "from_environment" / "banner_summit_v1" / "banner_summit_dem_3m_dm.tif").is_file()
    assert store.validate() == []


def test_the_cache_folder_follows_the_environment_and_the_system(monkeypatch, tmp_path):
    monkeypatch.setenv("ZARRSCAPE_CACHE", str(tmp_path))
    assert cache_folder() == tmp_path
    monkeypatch.delenv("ZARRSCAPE_CACHE")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.setattr(sys, "platform", "win32")
    assert cache_folder() == tmp_path / "local" / "zarrscape" / "Cache"
    monkeypatch.setattr(sys, "platform", "darwin")
    assert cache_folder() == Path.home() / "Library" / "Caches" / "zarrscape"
    monkeypatch.setattr(sys, "platform", "linux")
    assert cache_folder() == tmp_path / "xdg" / "zarrscape"


@pytest.mark.slow
def test_the_real_banner_summit_builds_from_the_internet(tmp_path):
    # downloads the real bundle (about 90 MB, once) and reads Sentinel-2 from AWS
    store = banner_summit(tmp_path / "banner.zarr")
    assert store.validate() == []
    assert store.grid.shape == (5515, 5059)
    snow_index = store.read("snow_index_sentinel2@2021-03-14")
    assert np.mean(snow_index[~np.isnan(snow_index)] > 0.4) > 0.9  # mid-March: snow almost everywhere


def test_an_unreachable_sentinel_is_found_before_anything_is_built(bundle, tmp_path, monkeypatch):
    monkeypatch.setattr(examples, "BANNER_SENTINEL_2", "http://127.0.0.1:9/nothing-here/")
    with pytest.raises(ValueError, match="Sentinel-2 can't be read .* pass sentinel=False"):
        banner_summit(tmp_path / "banner.zarr", data_folder=bundle)
    assert not (tmp_path / "banner.zarr").exists()


def test_a_banner_build_stopped_part_way_is_finished_by_running_it_again(bundle, sentinel, tmp_path, monkeypatch):
    original = examples._add_sentinel

    def internet_drops(store, built, workers):
        raise rasterio.errors.RasterioIOError("CURL error: Could not connect")

    monkeypatch.setattr(examples, "_add_sentinel", internet_drops)
    with pytest.raises(ValueError, match="every other layer is built: run banner_summit again to finish"):
        banner_summit(tmp_path / "banner.zarr", data_folder=bundle)
    assert len(Store.open(tmp_path / "banner.zarr").layers) == 4
    monkeypatch.setattr(examples, "_add_sentinel", original)
    store = banner_summit(tmp_path / "banner.zarr", data_folder=bundle)
    assert len(store.layers) == 6 and store.validate() == []
    other = Store.create(tmp_path / "other.zarr", bundle / "banner_summit_dem_3m_dm.tif", title="Somewhere else")
    with pytest.raises(ValueError, match="already exists"):
        banner_summit(other.path, data_folder=bundle, sentinel=False)


def test_two_downloads_at_once_both_succeed_and_failures_leave_nothing_behind(
    bundle, file_server, tmp_path, monkeypatch
):
    checksums = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(bundle.glob("*.tif"))}
    monkeypatch.setattr(examples, "BANNER_RELEASE", file_server(bundle) + "/")
    monkeypatch.setattr(examples, "BANNER_FILES", checksums)
    cache = tmp_path / "cache"
    with ThreadPoolExecutor(max_workers=2) as pool:
        folders = list(pool.map(download_banner_data, [cache, cache]))
    assert folders[0] == folders[1]
    assert all(
        hashlib.sha256((folders[0] / name).read_bytes()).hexdigest() == digest for name, digest in checksums.items()
    )
    assert not list(folders[0].glob("*.part"))
    monkeypatch.setattr(examples, "BANNER_RELEASE", "http://127.0.0.1:9/nothing-here/")
    with pytest.raises(ValueError, match="couldn't download .* pass data_folder= with the files"):
        download_banner_data(tmp_path / "offline")
    assert not list((tmp_path / "offline" / "banner_summit_v1").glob("*.part"))


def test_an_empty_or_relative_cache_variable_is_never_the_current_folder(monkeypatch, tmp_path):
    monkeypatch.setenv("ZARRSCAPE_CACHE", "")
    monkeypatch.setenv("LOCALAPPDATA", "")
    monkeypatch.setenv("XDG_CACHE_HOME", "relative/folder")
    for platform in ("win32", "darwin", "linux"):
        monkeypatch.setattr(sys, "platform", platform)
        assert cache_folder().is_absolute(), platform
    monkeypatch.setenv("ZARRSCAPE_CACHE", "also/relative")
    assert cache_folder().is_absolute()
