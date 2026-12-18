"""The code in README.md and docs/format.md runs, and does what they say."""

import re
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

import zarrscape
import zarrscape.publishing
from zarrscape.grid import Grid
from zarrscape.store import Store

ROOT = Path(__file__).resolve().parents[1]


def python_blocks(path, after=None):
    """The ```python blocks of a Markdown file (those after a heading, when given)."""
    text = (ROOT / path).read_text(encoding="utf-8")
    if after is not None:
        text = text.split(after, 1)[1]
    return re.findall(r"```python\n(.*?)```", text, flags=re.DOTALL)


def write_geotiff(path, values):
    profile = {
        "driver": "GTiff",
        "height": values.shape[0],
        "width": values.shape[1],
        "count": 1,
        "dtype": "float32",
        "crs": "EPSG:32611",
        "transform": from_origin(600000.0, 5000000.0, 10.0, 10.0),
        "nodata": -9999.0,
    }
    with rasterio.open(path, "w", **profile) as file:
        file.write(values.astype("float32"), 1)


def terrain(rows=300, cols=520):
    y, x = np.mgrid[0:rows, 0:cols]
    return 2000.0 + 300.0 * np.sin(x / 90.0) * np.cos(y / 70.0)


def test_the_readme_example_builds_shows_and_publishes(tmp_path, monkeypatch):
    heights = terrain()
    snow = np.where(heights > 2100, (heights - 2000) / 200, -9999.0)
    write_geotiff(tmp_path / "dem.tif", heights)
    write_geotiff(tmp_path / "snow_depth.tif", snow)
    write_geotiff(tmp_path / "model.tif", np.where(snow > 0, snow * 0.9, -9999.0))
    shown = []
    monkeypatch.setattr(zarrscape, "view", lambda store, **options: shown.append(options))
    monkeypatch.chdir(tmp_path)
    (example,) = python_blocks("README.md", after="## Use it")
    exec(example, {})
    store = Store.open(tmp_path / "site.zarr")
    assert [layer["key"] for layer in store.layers] == ["base", "snow_depth", "model", "error"]
    assert store.validate() == []
    error = store.read("error")
    assert np.nanmax(np.abs(error[snow > 0] + snow[snow > 0] * 0.1)) < 0.01
    assert np.isnan(error[snow < 0]).all()
    assert shown == [{"layers": ["snow_depth", "error"]}]
    assert (tmp_path / "site_web" / zarrscape.publishing.PAGE_FILE).is_file()


@pytest.fixture
def store(tmp_path):
    """A store whose snow layer has whole tiles of no data, on a level with 2 tiles per shard."""
    grid = Grid(32611, (10.0, 0.0, 600000.0, 0.0, -10.0, 5000000.0), (700, 900))
    heights = terrain(700, 900)
    site = Store.create(tmp_path / "site.zarr", base=(heights, grid), tiles_per_shard=2)
    snow = np.where(heights > 2150, (heights - 2000) / 300, np.nan)
    snow[:300, :300] = np.nan
    site.add_layer("snow", snow, date="2021-03-15", units="m")
    return site


def test_the_format_docs_read_every_tile_as_zarrscape_does(store):
    namespace = {}
    exec(python_blocks("docs/format.md", after="## Reading a tile by hand")[0], namespace)
    read_tile = namespace["read_tile"]
    key = "snow@2021-03-15"
    unstored = 0
    for number, level in enumerate(store.layers[1]["levels"]):
        values = store.read(key, number)
        rows, cols = level["shape"]
        for tile_row in range(-(-rows // 256)):
            for tile_col in range(-(-cols // 256)):
                expected = np.full((256, 256), np.nan)
                part = values[tile_row * 256 : (tile_row + 1) * 256, tile_col * 256 : (tile_col + 1) * 256]
                expected[: part.shape[0], : part.shape[1]] = part
                tile = read_tile(store.path, key, number, tile_row, tile_col)
                if tile is None:
                    unstored += 1
                    assert np.isnan(expected).all()
                else:
                    assert np.array_equal(tile, expected, equal_nan=True)
    assert unstored > 0  # the no-data corner: tiles (or shards) that aren't stored


def test_the_format_docs_xarray_example_decodes_values_and_no_data(store, monkeypatch):
    monkeypatch.chdir(store.path.parent)
    namespace = {}
    exec(python_blocks("docs/format.md", after="## Reading with Zarr or xarray")[0], namespace)
    level_0 = namespace["level_0"].values
    expected = store.read("snow@2021-03-15")
    assert np.array_equal(np.isnan(level_0), np.isnan(expected))
    assert np.nanmax(np.abs(level_0 - expected)) <= store.layers[1]["scale_factor"] / 2 + 1e-9


def test_a_band_layer_decodes_with_its_per_band_steps_as_the_format_docs_say(store):
    import xarray

    heights = store.read("base")
    red = (heights - 2000) / 300
    green = np.where(heights > 2200, np.nan, 200.0)
    store.add_layer("image", [(red, store.grid), (green, store.grid)], kind="bands", band_names=["red", "green"])
    codes = xarray.open_zarr(store.path, group="image", consolidated=False)["0"]
    steps = codes.attrs["band_scale_factors"]
    offsets = codes.attrs["band_add_offsets"]
    assert codes.attrs["band_names"] == ["red", "green"]
    for band, name in enumerate(["red", "green"]):
        decoded = codes.values[band] * steps[band] + offsets[band]
        expected = store.read("image", band=name)
        assert np.array_equal(np.isnan(decoded), np.isnan(expected))
        assert np.allclose(decoded, expected, rtol=1e-6, atol=1e-6, equal_nan=True)  # xarray's codes are float32


# ---------------------------------------------------------------- the docs site's pages


def write_bands(path, bands):
    profile = {
        "driver": "GTiff",
        "height": bands[0].shape[0],
        "width": bands[0].shape[1],
        "count": len(bands),
        "dtype": "float32",
        "crs": "EPSG:32611",
        "transform": from_origin(600000.0, 5000000.0, 10.0, 10.0),
    }
    with rasterio.open(path, "w", **profile) as file:
        for number, band in enumerate(bands, start=1):
            file.write(band.astype("float32"), number)


def write_classes(path, codes):
    profile = {
        "driver": "GTiff",
        "height": codes.shape[0],
        "width": codes.shape[1],
        "count": 1,
        "dtype": "uint8",
        "crs": "EPSG:32611",
        "transform": from_origin(600000.0, 5000000.0, 10.0, 10.0),
        "nodata": 0,
    }
    with rasterio.open(path, "w", **profile) as file:
        file.write(codes, 1)


@pytest.fixture
def site_files(tmp_path, monkeypatch):
    """The files the pages' examples read (a 5.2 x 3 km site in UTM 11N at 10 m), in the current folder."""
    heights = terrain()
    snow = np.where(heights > 2050, (heights - 2000) / 200, -9999.0)
    write_geotiff(tmp_path / "dem.tif", heights)
    write_geotiff(tmp_path / "snow_depth.tif", snow)
    write_geotiff(tmp_path / "snow_depth_feb.tif", np.where(snow > 0, snow * 0.7, -9999.0))
    write_geotiff(tmp_path / "model.tif", np.where(snow > 0, snow * 0.9, -9999.0))
    write_classes(tmp_path / "landcover.tif", (1 + (np.round(heights / 100) % 3)).astype("uint8"))
    shade = (heights - heights.min()) / np.ptp(heights)
    write_bands(tmp_path / "image.tif", [shade, 1 - shade, np.full(shade.shape, 0.4), shade * 0.8])
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.mark.parametrize(
    ("page", "layers"),
    [
        ("docs/index.md", None),
        ("docs/getting-started.md", None),
        ("docs/guide/building.md", None),
        ("docs/guide/layers.md", []),
        ("docs/guide/viewing.md", ["snow", "landcover"]),
        ("docs/guide/publishing.md", ["snow"]),
        ("docs/guide/large-stores.md", []),
    ],
)
def test_every_example_on_the_docs_pages_runs(page, layers, site_files, monkeypatch):
    shown = []
    monkeypatch.setattr(zarrscape, "view", lambda store, **options: shown.append(options))
    namespace = {"zs": zarrscape}
    if layers is not None:
        # pages that start from a store: the base, and the layers they use
        store = Store.create("site.zarr", "dem.tif", title="My site")
        if "snow" in layers:
            store.add_layer("snow", "snow_depth.tif", date="2021-03-15", units="m")
        if "landcover" in layers:
            store.add_layer("landcover", "landcover.tif", kind="categorical")
        namespace["store"] = store
    blocks = python_blocks(page)
    assert blocks, f"{page} has no examples"
    for block in blocks:
        exec(block, namespace)
    store = namespace["store"]
    assert store.validate() == []
    if page == "docs/guide/viewing.md":
        assert shown == [
            {},
            {"layer": "snow@2021-03-15", "shading": "sun", "sun": (225, 30)},
            {"layers": ["snow@2021-03-15", "landcover"]},
        ]


def test_every_command_on_the_command_line_page_parses():
    from zarrscape.cli import build_parser

    text = (ROOT / "docs/guide/command-line.md").read_text(encoding="utf-8")
    commands = [line.split("#")[0].split() for line in text.splitlines() if line.startswith("zarrscape ")]
    assert len(commands) >= 4
    for words in commands:
        arguments = build_parser().parse_args(words[1:])
        assert callable(arguments.run)
