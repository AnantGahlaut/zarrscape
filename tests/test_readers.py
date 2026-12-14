import json
import math
import os
import shutil
import subprocess
import sys
from fractions import Fraction

import numpy as np
import pytest
import rasterio
import xarray
import zarr
from pyproj import CRS
from rasterio.transform import Affine, from_origin
from rasterio.warp import transform_bounds

from zarrscape import readers
from zarrscape import store as store_module
from zarrscape.grid import Grid
from zarrscape.kinds import kind_info
from zarrscape.readers import (
    MappedRaster,
    array_raster,
    base_grid,
    choose_resampling,
    height_factor,
    layer_grid,
    nice_cell,
    open_raster,
    parse_factor,
    source_cell,
)
from zarrscape.store import Store

UTM_11N = 32611
ONE_ARC_SECOND = 1 / 3600


def write_tiff(path, values, crs, transform, nodata=None, units=None, colormap=None):
    """Write a one-band GeoTIFF (or several bands for a 3D array)."""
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
            dataset.units = (units,) * bands.shape[0]
        if colormap is not None:
            dataset.write_colormap(1, colormap)
    return path


def hills(rows, cols):
    y, x = np.mgrid[0:rows, 0:cols]
    return 2000.0 + 300.0 * np.sin(x / 40.0) * np.cos(y / 30.0)


@pytest.fixture
def dem_in_degrees(tmp_path):
    # 0.1 x 0.1 degrees at 1 arc-second near Banner Summit, Idaho
    transform = from_origin(-115.25, 44.35, ONE_ARC_SECOND, ONE_ARC_SECOND)
    values = hills(360, 360).astype("float32")
    values[:5, :5] = -9999.0
    return write_tiff(tmp_path / "dem_lonlat.tif", values, "EPSG:4326", transform, nodata=-9999.0, units="m")


def test_a_dem_in_degrees_becomes_local_utm_with_nice_snapped_cells(tmp_path, dem_in_degrees):
    store = Store.create(tmp_path / "s.zarr", dem_in_degrees, tiles_per_shard=1)
    grid = store.grid
    assert grid.crs.to_epsg() == UTM_11N
    assert grid.cell == (25.0, 25.0)  # GDAL suggests 26.87 m; rounded down to a nice number (PLAN D19)
    _, _, left, _, _, top = grid.transform
    assert left % 25 == 0 and top % 25 == 0  # corners snapped to whole cells
    recipe = store.layers[0]["recipe"]
    assert recipe["crs"] == "auto -> EPSG:32611 (local UTM)"
    assert recipe["resolution"] == "native -> 25 m"
    assert recipe["resampling"].startswith("auto -> bilinear")
    assert recipe["nodata"] == -9999.0
    heights = store.read("base")
    assert np.nanmin(heights) > 1690 and np.nanmax(heights) < 2310
    assert np.isnan(heights).any()  # corners outside the tilted lon/lat footprint, and the nodata cells
    assert store.validate() == []


def test_a_30_m_layer_onto_a_10_m_base_is_bilinear(tmp_path):
    base_file = write_tiff(
        tmp_path / "base.tif", hills(300, 300), f"EPSG:{UTM_11N}", from_origin(600000, 5000000, 10, 10), units="m"
    )
    store = Store.create(tmp_path / "s.zarr", base_file, tiles_per_shard=1)
    ramp = np.tile(np.arange(100, dtype="float64") * 3.0, (100, 1))  # rises 3 per 30 m cell = 0.1 per metre
    layer_file = write_tiff(tmp_path / "ramp30.tif", ramp, f"EPSG:{UTM_11N}", from_origin(600000, 5000000, 30, 30))
    store.add_layer("ramp", layer_file)
    layer = next(layer for layer in store.layers if layer["key"] == "ramp")
    assert layer["recipe"]["resampling"] == "auto -> bilinear (finer or the same: 30 m to 10 m)"
    values = store.read("ramp", precise=True)
    # a ramp is exact under bilinear: the value at a 10 m cell centre x is 0.1 * (x - 15 m) from the first centre
    centres = np.arange(300) * 10.0 + 5.0
    expected = 0.1 * (centres - 15.0)
    assert np.allclose(values[50, 3:-3], expected[3:-3], atol=1e-9)


def test_a_10_m_layer_onto_a_30_m_base_is_the_average(tmp_path):
    base_file = write_tiff(
        tmp_path / "base.tif", hills(100, 100), f"EPSG:{UTM_11N}", from_origin(600000, 5000000, 30, 30), units="m"
    )
    store = Store.create(tmp_path / "s.zarr", base_file, tiles_per_shard=1)
    fine = np.random.default_rng(1).normal(1.0, 0.2, (300, 300))
    layer_file = write_tiff(tmp_path / "fine10.tif", fine, f"EPSG:{UTM_11N}", from_origin(600000, 5000000, 10, 10))
    store.add_layer("depth", layer_file)
    layer = next(layer for layer in store.layers if layer["key"] == "depth")
    assert layer["recipe"]["resampling"] == "auto -> average (coarser: 10 m to 30 m)"
    expected = fine.reshape(100, 3, 100, 3).mean(axis=(1, 3))
    assert np.allclose(store.read("depth", precise=True), expected, atol=1e-12)
    # resolution="native" keeps the 10 m cells (a third of the base's), copied exactly
    store.add_layer("depth_native", layer_file, resolution="native")
    native = next(layer for layer in store.layers if layer["key"] == "depth_native")
    assert native["factor_to_base"] == "1/3"
    assert np.array_equal(store.read("depth_native", precise=True), fine)


def test_a_categorical_file_brings_its_colours_and_names(tmp_path):
    codes = np.full((120, 120), 42, dtype="uint8")
    codes[:60] = 11
    codes[:, :30] = 255  # no data
    path = write_tiff(
        tmp_path / "landcover.tif",
        codes,
        f"EPSG:{UTM_11N}",
        from_origin(600000, 5000000, 30, 30),
        nodata=255,
        colormap={11: (70, 107, 159, 255), 42: (28, 95, 44, 255)},
    )
    (tmp_path / "landcover.tif.aux.xml").write_text(
        "<PAMDataset><PAMRasterBand band='1'><GDALRasterAttributeTable>"
        "<FieldDefn index='0'><Name>Value</Name><Type>0</Type><Usage>5</Usage></FieldDefn>"
        "<FieldDefn index='1'><Name>Class_Name</Name><Type>2</Type><Usage>2</Usage></FieldDefn>"
        "<Row index='0'><F>11</F><F>Open Water</F></Row><Row index='1'><F>42</F><F>Evergreen Forest</F></Row>"
        "</GDALRasterAttributeTable></PAMRasterBand></PAMDataset>"
    )
    base = write_tiff(tmp_path / "base.tif", hills(120, 120), f"EPSG:{UTM_11N}", from_origin(600000, 5000000, 30, 30))
    store = Store.create(tmp_path / "s.zarr", base, vertical_units="m", tiles_per_shard=1)
    store.add_layer("landcover", path, kind="categorical")
    layer = next(layer for layer in store.layers if layer["key"] == "landcover")
    assert layer["classes"] == [
        {"value": 11.0, "name": "Open Water", "color": "#466b9f"},
        {"value": 42.0, "name": "Evergreen Forest", "color": "#1c5f2c"},
    ]
    assert layer["precise"]["dtype"] == "uint8"
    assert np.array_equal(store.read("landcover", precise=True), codes)
    assert np.isnan(store.read("landcover")[:, :30]).all()


def test_category_names_from_a_category_list_and_files_without_names(tmp_path):
    codes = np.array([[0, 1], [2, 1]], dtype="uint8")
    path = write_tiff(tmp_path / "classes.tif", codes, f"EPSG:{UTM_11N}", from_origin(600000, 5000000, 10, 10))
    (tmp_path / "classes.tif.aux.xml").write_text(
        "<PAMDataset><PAMRasterBand band='1'><CategoryNames><Category>Snow</Category><Category></Category>"
        "<Category>Rock</Category></CategoryNames></PAMRasterBand>"
        "<PAMRasterBand band='2'><CategoryNames><Category>Other band</Category></CategoryNames></PAMRasterBand>"
        "</PAMDataset>"
    )
    raster = open_raster(path)
    assert raster.classes == {0.0: ("Snow", None), 2.0: ("Rock", None)}
    base = write_tiff(tmp_path / "base.tif", np.ones((2, 2)), f"EPSG:{UTM_11N}", from_origin(600000, 5000000, 10, 10))
    store = Store.create(tmp_path / "s.zarr", base, base_kind="continuous")
    store.add_layer("classes", path, kind="categorical")
    classes = next(layer for layer in store.layers if layer["key"] == "classes")["classes"]
    assert [found["name"] for found in classes] == ["Snow", "1", "Rock"]
    (tmp_path / "classes.tif.aux.xml").write_text(
        "<PAMDataset><PAMRasterBand band='1'><GDALRasterAttributeTable>"
        "<FieldDefn index='0'><Name>Count</Name><Type>0</Type><Usage>1</Usage></FieldDefn>"
        "<Row index='0'><F>3</F></Row></GDALRasterAttributeTable></PAMRasterBand></PAMDataset>"
    )
    assert open_raster(path).classes is None  # a table without a name column has no names
    (tmp_path / "classes.tif.aux.xml").write_text(
        "<PAMDataset><PAMRasterBand band='1'><GDALRasterAttributeTable>"
        "<FieldDefn index='0'><Name>name</Name><Type>2</Type><Usage>0</Usage></FieldDefn>"
        "<Row index='0'><F>Snow</F></Row><Row index='1'><F></F></Row></GDALRasterAttributeTable>"
        "</PAMRasterBand></PAMDataset>"
    )
    assert open_raster(path).classes == {0.0: ("Snow", None)}  # no value column: the row number is the value


def test_heights_in_feet_become_metres(tmp_path):
    feet = np.full((50, 50), 1000.0)
    tagged = write_tiff(tmp_path / "ft.tif", feet, f"EPSG:{UTM_11N}", from_origin(600000, 5000000, 10, 10), units="ft")
    store = Store.create(tmp_path / "s.zarr", tagged)
    assert store.read("base", precise=True)[10, 10] == pytest.approx(304.8)
    assert store.layers[0]["units"] == "m"
    assert store.layers[0]["recipe"]["vertical_units"] == "file -> 'ft' = 0.3048 m"
    store.add_layer("other_dem", tagged, kind="terrain", vertical_units="m")
    assert store.read("other_dem", precise=True)[10, 10] == pytest.approx(1000.0)
    # a compound CRS whose heights are in US survey feet (NAD83 / UTM 11N + NAVD88 height (ftUS))
    compound = write_tiff(tmp_path / "compound.tif", feet, "EPSG:26911+6360", from_origin(600000, 5000000, 10, 10))
    assert open_raster(compound).vertical_crs_metres == pytest.approx(1200 / 3937)
    in_compound = Store.create(tmp_path / "c.zarr", compound)
    assert in_compound.read("base", precise=True)[10, 10] == pytest.approx(304.8006, abs=1e-4)


def test_height_units_are_checked():
    grid = Grid(UTM_11N, (10.0, 0, 600000.0, 0, -10.0, 5000000.0), (2, 2))
    raster = array_raster(np.ones((2, 2)), grid)
    assert height_factor(raster, "file") == (1.0, "file -> m (not stated)")
    assert height_factor(raster, "US survey foot")[0] == pytest.approx(1200 / 3937)
    with pytest.raises(ValueError, match="vertical_units must be 'file' or a unit such as"):
        height_factor(raster, "furlongs")


def test_a_layer_in_degrees_and_feet_is_reprojected_onto_the_base(tmp_path, dem_in_degrees):
    store = Store.create(tmp_path / "s.zarr", dem_in_degrees, tiles_per_shard=1)
    # the same hills as a layer in degrees: on the base grid they match the base
    store.add_layer("again", dem_in_degrees, kind="terrain")
    assert np.allclose(store.read("again", precise=True), store.read("base", precise=True), equal_nan=True)
    # a continuous layer in a State Plane CRS in feet (Idaho Central, EPSG:2242) covering the base
    feet_area = transform_bounds(store.grid.crs, CRS(2242), *store.grid.bounds, densify_pts=21)
    feet_grid = Grid.from_bounds(2242, feet_area, 100.0)
    values = np.full(feet_grid.shape, 7.0)
    store.add_layer("in_feet", (values, feet_grid), units="mm")
    layer = next(layer for layer in store.layers if layer["key"] == "in_feet")
    assert layer["units"] == "mm"
    middle = store.read("in_feet", window=(slice(100, 300), slice(100, 200)))
    assert np.allclose(middle, 7.0)


def test_block_by_block_matches_one_piece_and_any_worker_count(tmp_path, dem_in_degrees, monkeypatch):
    raster = open_raster(dem_in_degrees)
    target, _ = base_grid(raster)
    for method in ("bilinear", "cubic", "average", "mode", "nearest", "lanczos"):
        mapped = MappedRaster(raster, target, method)
        whole = mapped[:, :]
        pieces = np.full(target.shape, np.nan, dtype=whole.dtype)
        for row in range(0, target.shape[0], 97):
            for col in range(0, target.shape[1], 113):
                pieces[row : row + 97, col : col + 113] = mapped[row : row + 97, col : col + 113]
        assert np.allclose(pieces, whole, rtol=0, atol=1e-9, equal_nan=True), method
    one = Store.create(tmp_path / "one.zarr", dem_in_degrees, tiles_per_shard=1, workers=1)
    many = Store.create(tmp_path / "many.zarr", dem_in_degrees, tiles_per_shard=1, workers=4)
    assert np.array_equal(one.read("base", precise=True), many.read("base", precise=True), equal_nan=True)
    raster.close()


def test_phase_going_coarser_is_the_circular_mean(tmp_path):
    base = write_tiff(tmp_path / "base.tif", hills(10, 10), f"EPSG:{UTM_11N}", from_origin(600000, 5000000, 30, 30))
    store = Store.create(tmp_path / "s.zarr", base, vertical_units="m")
    phase = np.full((30, 30), 3.1)
    phase[:, 1::2] = -3.1  # alternating just either side of the +-pi jump: the mean angle is pi, not 0
    path = write_tiff(tmp_path / "phase.tif", phase, f"EPSG:{UTM_11N}", from_origin(600000, 5000000, 10, 10))
    store.add_layer("phase", path, kind="phase")
    layer = next(layer for layer in store.layers if layer["key"] == "phase")
    assert layer["recipe"]["resampling"] == "auto -> phase-mean (coarser: 10 m to 30 m)"
    coarse = store.read("phase", precise=True)
    assert np.allclose(np.abs(coarse), np.pi, atol=0.05)
    store.add_layer("phase_fine", path, kind="phase", resolution="1/3")
    assert np.array_equal(store.read("phase_fine", precise=True), phase)


def test_resolution_and_bounds_choices_for_the_base(tmp_path):
    path = write_tiff(
        tmp_path / "dem.tif", hills(200, 300), f"EPSG:{UTM_11N}", from_origin(600003, 5000007, 2, 2), units="m"
    )
    raster = open_raster(path)
    own, notes = base_grid(raster)
    assert own.transform == (2.0, 0.0, 600003.0, 0.0, -2.0, 5000007.0)  # its own corner and cells
    assert notes == {"crs": "auto -> EPSG:32611 (the file's own)", "resolution": "native -> 2 m"}
    coarser, notes = base_grid(raster, resolution="2x")
    assert coarser.cell == (4.0, 4.0) and coarser.shape == (100, 150) and coarser.transform[2] == 600003.0
    assert notes["resolution"] == "2x of native 2 m -> 4 m"
    finer, _ = base_grid(raster, resolution="1/2")
    assert finer.shape == (400, 600)
    metres, notes = base_grid(raster, resolution=5)
    assert metres.cell == (5.0, 5.0) and notes["resolution"] == "5 m"
    cropped, _ = base_grid(raster, bounds=(600100, 4999700, 600300, 4999900))
    # 600,100 is 48.5 cells from the corner at 600,003: snapped outward to whole cells, 48 to 149 (101 cells)
    assert cropped.transform[2] == 600099.0 and cropped.shape == (101, 101)
    # the same kind of crop given in longitude and latitude: it covers the area and stays on the file's 2 m cells
    lon_lat_box = transform_bounds(CRS(UTM_11N), CRS(4326), 600200, 4999800, 600400, 4999900, densify_pts=21)
    lon_lat, _ = base_grid(raster, bounds=lon_lat_box, bounds_crs="lonlat")
    left, bottom, right, top = lon_lat.bounds
    assert left <= 600200 and right >= 600400 and bottom <= 4999800 and top >= 4999900
    assert (left - 600003) % 2 == 0 and lon_lat.shape[1] < 110
    same, _ = base_grid(raster, bounds=(600100, 4999700, 600300, 4999900), bounds_crs=UTM_11N)
    assert same == cropped
    other_crs, notes = base_grid(raster, crs=32612)
    assert other_crs.crs.to_epsg() == 32612 and notes["crs"] == "32612 -> EPSG:32612"
    for bad, message in (("fine", "resolution must be"), (-3, "positive number"), ("0x", "resolution must be")):
        with pytest.raises(ValueError, match=message):
            base_grid(raster, resolution=bad)
    with pytest.raises(ValueError, match="xmin < xmax"):
        base_grid(raster, bounds=(5, 0, 1, 1))
    with pytest.raises(ValueError, match="must be projected in metres"):
        base_grid(raster, crs=2242)
    raster.close()


def test_resolution_choices_for_a_layer(tmp_path):
    base = Grid(UTM_11N, (10.0, 0, 600000.0, 0, -10.0, 5000000.0), (300, 300))
    raster = array_raster(np.ones((100, 100)), Grid(UTM_11N, (30.0, 0, 600000.0, 0, -30.0, 5000000.0), (100, 100)))
    assert layer_grid(raster, base)[0].cell == (10.0, 10.0)
    native, note = layer_grid(raster, base, resolution="native")
    assert native.cell == (30.0, 30.0) and note == "native -> 30 m (the base's 3)"
    assert layer_grid(raster, base, resolution="2x")[0].cell == (20.0, 20.0)
    assert layer_grid(raster, base, resolution="1/2")[0].cell == (5.0, 5.0)
    assert layer_grid(raster, base, resolution=40)[0].cell == (40.0, 40.0)
    assert layer_grid(raster, base, resolution=2.5)[0].cell == (2.5, 2.5)
    with pytest.raises(ValueError, match=r"25 m isn't \(the nearest are 20 m and 30 m\)"):
        layer_grid(raster, base, resolution=25)
    with pytest.raises(ValueError, match=r"4 m isn't \(the nearest are 3.33333 m and 5 m\)"):
        layer_grid(raster, base, resolution=4)
    with pytest.raises(ValueError, match="positive number of metres"):
        layer_grid(raster, base, resolution=float("nan"))
    with pytest.raises(ValueError, match="'base', 'native', metres"):
        layer_grid(raster, base, resolution="coarse")
    finer_source = array_raster(np.ones((10, 10)), Grid(UTM_11N, (3.0, 0, 600000.0, 0, -3.0, 5000000.0), (10, 10)))
    assert layer_grid(finer_source, base, resolution="native")[0].cell == pytest.approx((10 / 3, 10 / 3))
    # a small source in the middle: the layer starts at the base's corner and reaches just past it
    small = array_raster(np.ones((10, 10)), Grid(UTM_11N, (10.0, 0, 601000.0, 0, -10.0, 4999000.0), (10, 10)))
    assert layer_grid(small, base)[0].shape == (110, 110)


def test_resampling_choices():
    terrain = kind_info("terrain")
    assert choose_resampling("auto", terrain, 30, 10)[0] == "bilinear"
    assert choose_resampling("auto", terrain, 10, 30)[0] == "average"
    assert choose_resampling("auto", kind_info("categorical"), 10, 30)[0] == "mode"
    assert choose_resampling("cubic", terrain, 10, 30) == ("cubic", "cubic")
    with pytest.raises(ValueError, match="resampling must be 'auto' or one of"):
        choose_resampling("smooth", terrain, 10, 30)


def test_nice_cells_and_factors():
    assert [nice_cell(size) for size in (26.87, 9.99, 10.0, 3.0, 0.3, 1234.0)] == [25.0, 5.0, 10.0, 2.5, 0.25, 1000.0]
    with pytest.raises(ValueError, match="positive number"):
        nice_cell(0)
    assert parse_factor("2x") == 2
    assert parse_factor(" 1 / 4 ") == Fraction(1, 4)
    assert parse_factor("2/3") is None
    assert parse_factor("1/0") is None


def test_the_blocks_type_follows_the_method(tmp_path):
    grid = Grid(UTM_11N, (10.0, 0, 600000.0, 0, -10.0, 5000000.0), (20, 20))
    # 1.5 cells east: the first column's centres fall outside the source
    shifted = Grid(UTM_11N, (10.0, 0, 600015.0, 0, -10.0, 5000000.0), (20, 20))
    codes = array_raster(np.ones((20, 20), dtype="uint8"), shifted)
    assert MappedRaster(codes, grid, "bilinear").dtype == np.float64
    assert MappedRaster(codes, grid, "nearest").dtype == np.float64  # no nodata: the edges need NaN
    codes.nodata = 0.0
    nearest = MappedRaster(codes, grid, "nearest")
    assert nearest.dtype == np.uint8 and nearest.nodata == 0.0
    block = nearest[:, :]
    assert block.dtype == np.uint8 and (block[:, 0] == 0).all() and (block[:, 1:] == 1).all()
    floats = array_raster(np.ones((20, 20), dtype="float32"), shifted)
    assert MappedRaster(floats, grid, "bilinear").dtype == np.float32
    exact = MappedRaster(array_raster(np.ones((20, 20), dtype="int16"), grid), grid, "bilinear")
    assert exact.dtype == np.int16 and exact[:, :].dtype == np.int16
    with pytest.raises(ValueError, match="plain slices"):
        exact[::2, :]


def test_nodata_choices(tmp_path):
    values = np.full((20, 20), 5.0)
    values[0, 0] = -1.0
    path = write_tiff(tmp_path / "v.tif", values, f"EPSG:{UTM_11N}", from_origin(600000, 5000000, 10, 10), nodata=-1)
    store = Store.create(tmp_path / "s.zarr", path, base_kind="continuous")
    assert np.isnan(store.read("base")[0, 0])
    store.add_layer("no_nodata", path, nodata=None)
    assert store.read("no_nodata")[0, 0] == pytest.approx(-1.0)
    store.add_layer("five_is_nodata", path, nodata=5)
    assert np.isnan(store.read("five_is_nodata")[1, 1]) and store.read("five_is_nodata")[0, 0] == pytest.approx(-1.0)


def test_units_come_from_the_file(tmp_path):
    path = write_tiff(
        tmp_path / "swe.tif", np.ones((10, 10)), f"EPSG:{UTM_11N}", from_origin(600000, 5000000, 10, 10), units="mm"
    )
    store = Store.create(tmp_path / "s.zarr", path, base_kind="continuous")
    assert store.layers[0]["units"] == "mm"
    store.add_layer("labelled", path, units="kg m-2")
    store.add_layer("kind_default", np.ones((10, 10)), kind="phase")
    units = {layer["key"]: layer["units"] for layer in store.layers}
    assert units == {"base": "mm", "labelled": "kg m-2", "kind_default": "rad"}


def test_bands_and_files_without_a_crs(tmp_path):
    two_bands = np.stack([np.ones((10, 10)), np.full((10, 10), 2.0)])
    path = write_tiff(tmp_path / "two.tif", two_bands, f"EPSG:{UTM_11N}", from_origin(600000, 5000000, 10, 10))
    store = Store.create(tmp_path / "s.zarr", path, band=2, base_kind="continuous")
    assert store.read("base")[0, 0] == pytest.approx(2.0)
    with pytest.raises(ValueError, match="has bands 1 to 2, not 3"):
        store.add_layer("third", path, band=3)
    with rasterio.open(tmp_path / "plain.tif", "w", driver="GTiff", height=4, width=4, count=1, dtype="float32") as f:
        f.write(np.ones((1, 4, 4), dtype="float32"))
    with pytest.raises(ValueError, match="has no coordinate reference system"):
        store.add_layer("plain", tmp_path / "plain.tif")


def test_a_south_up_or_rotated_source_is_turned_north_up(tmp_path):
    north_up = Grid(UTM_11N, (10.0, 0, 600000.0, 0, -10.0, 5000000.0), (40, 30))
    values = hills(40, 30)
    south_up = write_tiff(
        tmp_path / "south.tif", values[::-1].copy(), f"EPSG:{UTM_11N}", Affine(10, 0, 600000, 0, 10, 4999600)
    )
    raster = open_raster(south_up)
    assert raster.transform == Affine(10, 0, 600000, 0, -10, 5000000)
    assert np.array_equal(MappedRaster(raster, north_up, "nearest")[:, :], values)
    east_to_west = write_tiff(
        tmp_path / "west.tif", values[:, ::-1].copy(), f"EPSG:{UTM_11N}", Affine(-10, 0, 600300, 0, -10, 5000000)
    )
    assert np.array_equal(MappedRaster(open_raster(east_to_west), north_up, "nearest")[:, :], values)
    # rotated 30 degrees: reprojected (no exact copy), its cell measured along its own axes
    angle = math.radians(30)
    rotation = Affine(
        10 * math.cos(angle), -10 * math.sin(angle), 600000, 10 * math.sin(angle), 10 * -math.cos(angle), 5000000
    )
    rotated = write_tiff(tmp_path / "rotated.tif", values, f"EPSG:{UTM_11N}", rotation)
    turned = open_raster(rotated)
    assert not turned.is_north_up
    assert source_cell(turned, CRS(32612)) == pytest.approx(10.0, rel=0.01)
    assert source_cell(turned, CRS(UTM_11N)) == pytest.approx(10.0)
    store = Store.create(tmp_path / "r.zarr", rotated, base_kind="continuous")
    assert store.grid.cell == (10.0, 10.0)
    assert np.nanmax(store.read("base", precise=True)) <= values.max() + 1e-9


def test_a_float64_zarr_array_and_dataarray_keep_their_values_exactly(tmp_path):
    grid = Grid(UTM_11N, (10.0, 0, 600000.0, 0, -10.0, 5000000.0), (300, 260))
    precise = np.random.default_rng(3).normal(0, 1, (300, 260)) * np.pi  # needs all 64 bits
    store = Store.create(tmp_path / "s.zarr", (hills(300, 260), grid), tiles_per_shard=1)
    transform_text = " ".join(str(number) for number in (600000.0, 10.0, 0.0, 5000000.0, 0.0, -10.0))
    array = zarr.create_array(store=str(tmp_path / "a.zarr"), shape=(300, 260), dtype="float64", chunks=(64, 64))
    array[:] = precise
    array.attrs.update({"crs_wkt": CRS(UTM_11N).to_wkt(), "GeoTransform": transform_text})
    store.add_layer("from_zarr", array)
    assert np.array_equal(store.read("from_zarr", precise=True), precise)
    step = next(layer for layer in store.layers if layer["key"] == "from_zarr")["scale_factor"]
    assert np.max(np.abs(store.read("from_zarr") - precise)) <= step / 2 + 1e-12
    store.add_layer("from_zarr_path", tmp_path / "a.zarr")
    assert np.array_equal(store.read("from_zarr_path", precise=True), precise)
    data_array = xarray.DataArray(
        precise,
        dims=("y", "x"),
        coords={
            "y": 5000000.0 - 5.0 - 10.0 * np.arange(300),
            "x": 600000.0 + 5.0 + 10.0 * np.arange(260),
            "spatial_ref": ((), 0, {"crs_wkt": CRS(UTM_11N).to_wkt()}),
        },
        attrs={"grid_mapping": "spatial_ref", "units": "rad"},
        name="phase_like",
    )
    store.add_layer("from_xarray", data_array)
    assert np.array_equal(store.read("from_xarray", precise=True), precise)
    layer = next(layer for layer in store.layers if layer["key"] == "from_xarray")
    assert layer["units"] == "rad" and layer["recipe"]["source"] == "xarray DataArray 'phase_like'"


def test_zarr_written_by_xarray_finds_its_coordinates_and_crs(tmp_path):
    values = hills(30, 20)
    ascending_y = 4999700.0 + 5.0 + 10.0 * np.arange(30)  # south-up, as many NetCDF files are
    dataset = xarray.Dataset(
        {"depth": (("y", "x"), values[::-1].copy(), {"grid_mapping": "crs", "units": "m", "_FillValue": -9999.0})},
        coords={"y": ascending_y, "x": 600000.0 + 5.0 + 10.0 * np.arange(20)},
    )
    dataset["crs"] = ((), 0, CRS(UTM_11N).to_cf())
    dataset.to_zarr(tmp_path / "cube.zarr", zarr_format=3, consolidated=False)
    raster = open_raster(tmp_path / "cube.zarr" / "depth")
    assert raster.crs == CRS(UTM_11N)
    assert raster.transform == Affine(10, 0, 600000, 0, -10, 5000000)
    grid = Grid(UTM_11N, (10.0, 0, 600000.0, 0, -10.0, 5000000.0), (30, 20))
    assert np.array_equal(MappedRaster(raster, grid, "nearest")[:, :], values)
    opened = zarr.open_group(tmp_path / "cube.zarr", mode="r")
    assert open_raster(opened["depth"]).crs == CRS(UTM_11N)
    with pytest.raises(ValueError, match="is a Zarr group"):
        open_raster(tmp_path / "cube.zarr")


def test_zarr_and_xarray_sources_without_a_crs(tmp_path):
    bare = zarr.create_array(store=str(tmp_path / "bare.zarr"), shape=(4, 4), dtype="float32")
    assert open_raster(bare) is None  # an array without a CRS is on the base grid
    with pytest.raises(ValueError, match="has no CRS and cells in its attributes"):
        open_raster(tmp_path / "bare.zarr")
    three_d = zarr.create_array(store=str(tmp_path / "cube.zarr"), shape=(2, 4, 4), dtype="float32")
    with pytest.raises(ValueError, match="has 3 dimensions"):
        open_raster(three_d)
    no_crs = xarray.DataArray(np.ones((4, 4)), dims=("y", "x"), coords={"y": np.arange(4.0), "x": np.arange(4.0)})
    with pytest.raises(ValueError, match="has no CRS: write one"):
        open_raster(no_crs)
    with pytest.raises(ValueError, match="a layer is 2D"):
        open_raster(xarray.DataArray(np.ones((2, 4, 4)), dims=("time", "y", "x")))
    lat_lon = xarray.DataArray(
        np.ones((4, 5)),
        dims=("lat", "lon"),
        coords={"lat": 44.0 - 0.01 * np.arange(4), "lon": -115 + 0.01 * np.arange(5)},
    )
    assert open_raster(lat_lon).crs == CRS(4326)
    transposed = lat_lon.transpose("lon", "lat")
    assert open_raster(transposed).shape == (4, 5)
    uneven = xarray.DataArray(
        np.ones((3, 3)), dims=("y", "x"), coords={"y": [0.0, 1.0, 5.0], "x": [0.0, 1.0, 2.0]}, attrs={"crs": UTM_11N}
    )
    with pytest.raises(ValueError, match="no evenly spaced x / y coordinates"):
        open_raster(uneven)
    with_cf = xarray.DataArray(
        np.ones((2, 2)),
        dims=("northing", "easting"),
        coords={
            "northing": [5000005.0, 4999995.0],
            "easting": [600005.0, 600015.0],
            "mapping": ((), 0, CRS(UTM_11N).to_cf()),
        },
        attrs={"grid_mapping": "mapping"},
    )
    assert open_raster(with_cf).crs == CRS(UTM_11N)


def test_a_small_layer_on_a_big_base_reads_only_near_its_area(tmp_path):
    base_grid_ = Grid(UTM_11N, (10.0, 0, 600000.0, 0, -10.0, 5000000.0), (1024, 1024))
    store = Store.create(
        tmp_path / "s.zarr", (np.zeros((1024, 1024)), base_grid_), base_kind="continuous", tiles_per_shard=1
    )
    reads = []

    class Counting:
        shape = (10, 10)
        dtype = np.dtype("float64")

        def __getitem__(self, key):
            reads.append(key)
            return np.ones((10, 10))[key]

    small = Grid(UTM_11N, (10.0, 0, 607000.0, 0, -10.0, 4993000.0), (10, 10))
    store.add_layer("small", (Counting(), small))
    # 16 pieces of 256 x 256 on level 0: only the one holding the small area reads the source (scan + write)
    assert len(reads) == 2
    values = store.read("small")
    assert np.nansum(values) == 100.0


def test_a_build_from_a_file_killed_part_way_resumes_to_the_same_store_and_a_changed_file_is_refused(
    tmp_path, dem_in_degrees
):
    finished = Store.create(tmp_path / "finished.zarr", dem_in_degrees, tiles_per_shard=1)
    finished.add_layer("again", dem_in_degrees)
    interrupted_path = tmp_path / "interrupted.zarr"
    Store.create(interrupted_path, dem_in_degrees, tiles_per_shard=1)
    script = tmp_path / "crash.py"
    script.write_text(
        "import os, sys\n"
        "import zarrscape.readers as readers\n"
        "from zarrscape.store import Store\n"
        "original = readers.MappedRaster.__getitem__\n"
        "reads = [0]\n"
        "def crashing(self, key):\n"
        "    reads[0] += 1\n"
        "    if reads[0] > int(sys.argv[3]):\n"
        "        os._exit(1)\n"
        "    return original(self, key)\n"
        "readers.MappedRaster.__getitem__ = crashing\n"
        "Store.open(sys.argv[1]).add_layer('again', sys.argv[2], workers=1)\n"
    )
    finished_run = subprocess.run(
        [sys.executable, str(script), str(interrupted_path), str(dem_in_degrees), "5"], check=False
    )
    # 4 pieces: the scan reads all 4, level 0 writes 1 and the process dies on the next read
    assert finished_run.returncode == 1
    progress = (interrupted_path / "_build" / "again" / "progress.txt").read_text().splitlines()
    assert len(progress) == 1
    interrupted = Store.open(interrupted_path)
    interrupted.add_layer("again", dem_in_degrees, workers=1)
    for level in range(len(finished.layers[1]["levels"])):
        assert np.array_equal(interrupted.read("again", level), finished.read("again", level), equal_nan=True)
    assert np.array_equal(interrupted.read("again", precise=True), finished.read("again", precise=True), equal_nan=True)
    # an unfinished build of a file that changed since is never resumed
    second_path = tmp_path / "second.zarr"
    Store.create(second_path, dem_in_degrees, tiles_per_shard=1)
    assert subprocess.run([sys.executable, str(script), str(second_path), str(dem_in_degrees), "5"]).returncode == 1
    os.utime(dem_in_degrees, ns=(1_000_000_000, 1_000_000_000))
    with pytest.raises(ValueError, match="used different settings; pass resume=False"):
        Store.open(second_path).add_layer("again", dem_in_degrees, workers=1)


RANGE_SERVER = """
import http.server
import os
import sys


class RangeRequests(http.server.SimpleHTTPRequestHandler):
    def send_head(self):
        path = self.translate_path(self.path)
        if not os.path.isfile(path):
            self.send_error(404)
            return None
        size = os.path.getsize(path)
        handle = open(path, "rb")
        wanted = self.headers.get("Range")
        if wanted is None:
            self.send_response(200)
            self.send_header("Content-Length", str(size))
            self.end_headers()
            return handle
        first, last = wanted.replace("bytes=", "").split("-")
        start = int(first)
        stop = min(int(last) if last else size - 1, size - 1)
        handle.seek(start)
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {start}-{stop}/{size}")
        self.send_header("Content-Length", str(stop - start + 1))
        self.end_headers()
        data = handle.read(stop - start + 1)
        handle.close()
        self.wfile.write(data)
        return None

    def log_message(self, *arguments):
        pass


os.chdir(sys.argv[1])
server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), RangeRequests)
print(server.server_address[1], flush=True)
server.serve_forever()
"""


def test_a_file_at_a_url_is_read_with_range_requests(tmp_path, dem_in_degrees):
    # a file server answering HTTP range requests, as cloud storage does (GDAL reads COGs this way); it runs in its
    # own process, because GDAL waits for the network while holding Python's lock
    script = tmp_path / "range_server.py"
    script.write_text(RANGE_SERVER)
    server = subprocess.Popen([sys.executable, str(script), str(tmp_path)], stdout=subprocess.PIPE, text=True)
    try:
        port = int(server.stdout.readline())
        url = f"http://127.0.0.1:{port}/{dem_in_degrees.name}"
        from_url = Store.create(tmp_path / "url.zarr", url, tiles_per_shard=1)
        from_disk = Store.create(tmp_path / "disk.zarr", dem_in_degrees, tiles_per_shard=1)
        assert np.array_equal(from_url.read("base", precise=True), from_disk.read("base", precise=True), equal_nan=True)
        assert from_url.layers[0]["recipe"]["source_file"] is None
    finally:
        server.kill()
        server.wait()


@pytest.fixture
def site(tmp_path):
    """A 10 m base from a file, a 30 m file layer, an array layer and a categorical layer with a transform."""
    base_file = write_tiff(
        tmp_path / "dem.tif", hills(300, 300), f"EPSG:{UTM_11N}", from_origin(600000, 5000000, 10, 10), units="m"
    )
    ramp = np.tile(np.arange(100, dtype="float64") * 3.0, (100, 1))
    ramp_file = write_tiff(tmp_path / "ramp30.tif", ramp, f"EPSG:{UTM_11N}", from_origin(600000, 5000000, 30, 30))
    store = Store.create(tmp_path / "site.zarr", base_file, title="Site", tiles_per_shard=1)
    store.add_layer("ramp", ramp_file)
    store.add_layer("ones", np.ones((300, 300)), date="2021-03-15")
    store.add_layer("doubled", ramp_file, transform=lambda values: values * 2)
    return store


def test_rebuilding_a_layer_with_another_choice_swaps_it_in(site):
    bilinear = site.read("ramp", precise=True)
    site.rebuild_layer("ramp", resampling="nearest")
    layer = next(layer for layer in site.layers if layer["key"] == "ramp")
    assert layer["recipe"]["resampling"] == "nearest"
    assert layer["recipe"]["arguments"]["resampling"] == "nearest"
    nearest = site.read("ramp", precise=True)
    assert not np.allclose(nearest, bilinear)
    assert np.array_equal(nearest[:, :3], np.zeros((300, 3)))  # the first 30 m cell copied to its three 10 m cells
    assert [layer["key"] for layer in site.layers] == ["base", "ramp", "ones@2021-03-15", "doubled"]
    assert not (site.path / "_rebuild").exists() and not (site.path / "_build").exists()
    assert site.validate() == []
    site.rebuild_layer("ramp", resolution="native")
    assert next(layer for layer in site.layers if layer["key"] == "ramp")["levels"][0]["cell"] == 30.0
    assert site.validate() == []


def test_a_rebuild_needs_what_the_recipe_could_not_keep(site):
    with pytest.raises(ValueError, match="made from an array, which isn't saved; pass it again with source="):
        site.rebuild_layer("ones@2021-03-15")
    site.rebuild_layer("ones@2021-03-15", source=np.full((300, 300), 2.0))
    assert site.read("ones@2021-03-15", precise=True)[0, 0] == 2.0
    with pytest.raises(ValueError, match="used a transform function, which isn't saved; pass it again"):
        site.rebuild_layer("doubled")
    site.rebuild_layer("doubled", transform=lambda values: values * 3)
    assert site.read("doubled", precise=True)[150, 150] == pytest.approx(3 * site.read("ramp", precise=True)[150, 150])
    with pytest.raises(TypeError, match="rebuild_layer has no choice colour"):
        site.rebuild_layer("ramp", colour="red")
    with pytest.raises(ValueError, match="the base is rebuilt with rebuild"):
        site.rebuild_layer("base")
    with pytest.raises(ValueError, match="keeps the layer's date"):
        site.rebuild_layer("ones@2021-03-15", source=np.ones((300, 300)), date="2022-01-01")


def test_a_failed_layer_rebuild_leaves_the_old_layer_and_resumes(site, monkeypatch):
    before = site.read("ramp", precise=True)
    with pytest.raises(ValueError, match="nearest are 20 m and 30 m"):
        site.rebuild_layer("ramp", resolution=25)
    original = MappedRaster.__getitem__
    reads = [0]

    def failing(self, key):
        reads[0] += 1
        if reads[0] > 5:  # 4 pieces scanned, 1 written, then the disk goes away
            raise OSError("disk unplugged")
        return original(self, key)

    monkeypatch.setattr(MappedRaster, "__getitem__", failing)
    with pytest.raises(OSError, match="disk unplugged"):
        site.rebuild_layer("ramp", resampling="cubic", workers=1)
    monkeypatch.setattr(MappedRaster, "__getitem__", original)
    assert np.array_equal(site.read("ramp", precise=True), before)  # the old layer is still in place
    assert any("rerun rebuild_layer" in problem for problem in site.validate())
    site.rebuild_layer("ramp", resampling="cubic", workers=1)
    assert next(layer for layer in site.layers if layer["key"] == "ramp")["recipe"]["resampling"] == "cubic"
    assert site.validate() == []


def test_rebuilding_the_store_at_a_new_resolution_moves_every_layer(site, tmp_path):
    with pytest.raises(ValueError, match="'ones@2021-03-15' needs its array again.*'doubled' needs its transform"):
        site.rebuild(resolution=20)
    site.rebuild(
        resolution=20,
        sources={"ones@2021-03-15": np.ones((150, 150))},
        transforms={"doubled": lambda values: values * 2},
    )
    assert site.grid.cell == (20.0, 20.0)
    assert {layer["key"]: layer["levels"][0]["cell"] for layer in site.layers} == {
        "base": 20.0,
        "ramp": 20.0,
        "ones@2021-03-15": 20.0,
        "doubled": 20.0,
    }
    assert site.ground == "base"
    assert Store.open(tmp_path / "site.zarr").grid.cell == (20.0, 20.0)
    assert not (tmp_path / "site.zarr.rebuild").exists() and not (tmp_path / "site.zarr.old").exists()
    assert site.validate() == []


def test_a_store_rebuild_stopped_part_way_resumes(site, tmp_path, monkeypatch):
    original = Store._add_layer
    calls = [0]

    def stop_at_the_third_layer(self, *arguments, **keywords):
        calls[0] += 1
        if calls[0] == 3:
            raise KeyboardInterrupt
        return original(self, *arguments, **keywords)

    monkeypatch.setattr(Store, "_add_layer", stop_at_the_third_layer)
    with pytest.raises(KeyboardInterrupt):
        site.rebuild(sources={"ones@2021-03-15": np.ones((300, 300))}, transforms={"doubled": lambda values: values})
    monkeypatch.setattr(Store, "_add_layer", original)
    assert (tmp_path / "site.zarr.rebuild" / "zarrscape.json").is_file()
    assert site.grid.cell == (10.0, 10.0)  # the store as it was until the rebuild finishes
    with pytest.raises(ValueError, match="an unfinished rebuild with other choices"):
        site.rebuild(resolution=30, sources={"ones@2021-03-15": np.ones((100, 100))}, transforms={"doubled": abs})
    site.rebuild(sources={"ones@2021-03-15": np.ones((300, 300))}, transforms={"doubled": lambda values: values})
    assert [layer["key"] for layer in site.layers] == ["base", "ramp", "ones@2021-03-15", "doubled"]
    assert site.validate() == []


def test_more_ways_rasters_say_where_they_are(tmp_path):
    utm = CRS(UTM_11N)
    gdal_transform = "600000.0 10.0 0.0 5000000.0 0.0 -10.0"
    # xarray: a spatial_ref coordinate without a grid_mapping attribute, and only a GeoTransform to place the cells
    no_coordinates = xarray.DataArray(
        np.ones((3, 4)),
        dims=("row", "col"),
        coords={"spatial_ref": ((), 0, {"spatial_ref": utm.to_wkt(), "GeoTransform": gdal_transform})},
    )
    raster = open_raster(no_coordinates)
    assert raster.crs == utm and raster.transform == Affine(10, 0, 600000, 0, -10, 5000000)
    # CF grid-mapping parameters only (no WKT)
    cf_only = {key: value for key, value in utm.to_cf().items() if key != "crs_wkt"}
    with_cf_parameters = xarray.DataArray(
        np.ones((2, 2), dtype="int16"),
        dims=("y", "x"),
        coords={"y": [5000005.0, 4999995.0], "x": [600005.0, 600015.0], "mapping": ((), 0, cf_only)},
        attrs={"grid_mapping": "mapping"},
    )
    with_cf_parameters.encoding["_FillValue"] = -1
    raster = open_raster(with_cf_parameters)
    assert raster.crs.to_epsg() == UTM_11N and raster.nodata == -1.0
    # Zarr: rasterio's six numbers, a nodata list, and lat/lon coordinates with no CRS at all
    array = zarr.create_array(store=str(tmp_path / "a.zarr"), shape=(4, 4), dtype="float32")
    array.attrs.update({"crs": "EPSG:32611", "transform": [10, 0, 600000, 0, -10, 5000000], "nodata": [-9999]})
    raster = open_raster(tmp_path / "a.zarr")
    assert raster.transform == Affine(10, 0, 600000, 0, -10, 5000000) and raster.nodata == -9999.0
    group = zarr.open_group(tmp_path / "lonlat.zarr", mode="w")
    group.create_array("lat", data=np.array([44.0, 43.99, 43.98]))
    group.create_array("lon", data=np.array([-115.0, -114.99]))
    values = group.create_array("snow", shape=(3, 2), dtype="float64", dimension_names=("lat", "lon"))
    values.attrs.update({"_FillValue": float("nan")})
    raster = open_raster(tmp_path / "lonlat.zarr" / "snow")
    assert raster.crs == CRS(4326) and raster.nodata is None
    # coordinates that are named but not stored beside the array: no way to place the cells
    lone = group.create_array("lone", shape=(3, 2), dtype="float64", dimension_names=("y", "x"))
    lone.attrs.update({"crs": UTM_11N})
    with pytest.raises(ValueError, match="has no CRS and cells"):
        open_raster(tmp_path / "lonlat.zarr" / "lone")
    group.create_group("inner")
    with pytest.raises(ValueError, match="inner is a Zarr group"):
        readers._get_array(group, "inner")
    # a Zarr array whose parent group can't be opened: it stands on its own
    nested = zarr.create_array(store=str(tmp_path / "nested.zarr"), name="deep/values", shape=(2, 2), dtype="f8")
    (tmp_path / "nested.zarr" / "deep" / "zarr.json").unlink()
    assert readers._parent_group(nested) is None
    # coordinates that can't place cells: text, or one value
    assert readers._transform_from_coordinates(np.array(["a", "b"]), np.array([0.0, 1.0])) is None
    assert readers._transform_from_coordinates(np.array([1.0]), np.array([0.0, 1.0])) is None
    assert readers._vertical_crs_metres(CRS("EPSG:26911+6360")) == pytest.approx(1200 / 3937)
    with pytest.raises(ValueError, match="doesn't match its grid's"):
        open_raster((np.ones((2, 3)), Grid(UTM_11N, (10.0, 0, 600000.0, 0, -10.0, 5000000.0), (2, 2))))


def test_blocks_at_and_just_beyond_the_edge_of_the_source():
    source_grid = Grid(UTM_11N, (10.0, 0, 600000.0, 0, -10.0, 5000000.0), (10, 10))
    target = Grid(UTM_11N, (10.0, 0, 600000.0, 0, -10.0, 5000000.0), (14, 14))
    exact = MappedRaster(array_raster(np.full((10, 10), 3.0), source_grid), target, "bilinear")
    assert exact[0:0, :].shape == (0, 14)
    # rows 10 and 11 are next to the source (so they may hold data) but outside it: no data, nothing read
    assert np.isnan(exact[10:12, :]).all()
    shifted = Grid(UTM_11N, (10.0, 0, 600003.0, 0, -10.0, 5000000.0), (14, 14))
    warped = MappedRaster(array_raster(np.full((10, 10), 3.0), source_grid), shifted, "bilinear")
    assert np.isnan(warped[12:14, :]).all()


def test_values_that_are_not_numbers_are_refused(tmp_path):
    flags = zarr.create_array(store=str(tmp_path / "flags.zarr"), shape=(4, 4), dtype="bool")
    flags.attrs.update({"crs": "EPSG:32611", "transform": [10, 0, 600000, 0, -10, 5000000]})
    with pytest.raises(ValueError, match="layer values must be numbers, got bool"):
        Store.create(tmp_path / "s.zarr", flags)


def test_rebuilds_keep_classes_ranges_bounds_and_the_ground(tmp_path, site):
    codes = (np.round(hills(300, 300) / 100) % 3).astype("uint8")
    codes_file = write_tiff(tmp_path / "codes.tif", codes, f"EPSG:{UTM_11N}", from_origin(600000, 5000000, 10, 10))
    site.add_layer(
        "landcover", codes_file, kind="categorical", classes={0: ("Snow", "#ffffff"), 1: ("Rock", "#888888")}
    )
    site.add_layer("other_dem", tmp_path / "dem.tif", kind="terrain", range=(1800, 2200))
    site.set_ground("other_dem")
    site.rebuild_layer("landcover", resampling="nearest")
    landcover = next(layer for layer in site.layers if layer["key"] == "landcover")
    assert landcover["classes"][0] == {"value": 0.0, "name": "Snow", "color": "#ffffff"}
    site.rebuild_layer("other_dem")
    assert next(layer for layer in site.layers if layer["key"] == "other_dem")["range"] == [1800.0, 2200.0]
    assert site.ground == "other_dem"
    site.rebuild_layer("other_dem", kind="continuous")
    assert site.ground is None  # the ground must be terrain
    # a missing layer folder (a crash between the swap's two renames) is replaced by the rebuild
    shutil.rmtree(site.path / "ramp")
    site.rebuild_layer("ramp")
    assert site.validate() == []
    cropped = Store.create(tmp_path / "cropped.zarr", tmp_path / "dem.tif", bounds=(600500, 4997500, 601500, 4998500))
    cropped.rebuild(resolution=20)
    assert cropped.grid.bounds == (600500.0, 4997500.0, 601500.0, 4998500.0)


def test_an_explicit_level_build_resumes_where_it_stopped(tmp_path, monkeypatch):
    monkeypatch.setattr(store_module, "PIECE_SIZE", 64)  # 16 pieces per level-1 shard
    base_file = write_tiff(
        tmp_path / "dem.tif", hills(600, 600), f"EPSG:{UTM_11N}", from_origin(600000, 5000000, 10, 10), units="m"
    )
    finished = Store.create(tmp_path / "finished.zarr", base_file, tiles_per_shard=1)
    finished.add_layer("depth", base_file, levels=[10, 30, 90])
    store = Store.create(tmp_path / "s.zarr", base_file, tiles_per_shard=1)
    original = store_module.coarsen
    calls = [0]

    def failing_coarsen(block, how, factor=2):
        calls[0] += 1
        if calls[0] > 5:
            raise OSError("disk unplugged")
        return original(block, how, factor)

    monkeypatch.setattr(store_module, "coarsen", failing_coarsen)
    with pytest.raises(OSError, match="disk unplugged"):
        store.add_layer("depth", base_file, levels=[10, 30, 90], workers=1)
    monkeypatch.setattr(store_module, "coarsen", original)
    progress = (store.path / "_build" / "depth" / "progress.txt").read_text().splitlines()
    assert sum(line.startswith("1 ") for line in progress) == 5  # five level-1 pieces were finished
    store.add_layer("depth", base_file, levels=[10, 30, 90], workers=1)
    for level in range(3):
        assert np.array_equal(store.read("depth", level), finished.read("depth", level), equal_nan=True)
    assert store.validate() == []


# ---------------------------------------------------------------------- fixes from the WP4 review
def test_going_much_coarser_reads_the_source_in_small_parts(monkeypatch):
    fine = Grid(UTM_11N, (1.0, 0, 600000.0, 0, -1.0, 5000000.0), (2000, 2000))
    values = np.random.default_rng(5).normal(size=(2000, 2000))
    target = Grid(UTM_11N, (10.0, 0, 600000.0, 0, -10.0, 5000000.0), (200, 200))
    shifted = Grid(UTM_11N, (10.0, 0, 600003.0, 0, -10.0, 5000000.0), (200, 200))  # no exact copy
    whole = MappedRaster(array_raster(values, fine), shifted, "average")[:, :]
    monkeypatch.setattr(readers, "MAX_SOURCE_CELLS", 100_000)
    raster = array_raster(values, fine)
    windows = []
    original_read = raster.read

    def spying_read(row_start, row_stop, col_start, col_stop):
        windows.append((row_stop - row_start) * (col_stop - col_start))
        return original_read(row_start, row_stop, col_start, col_stop)

    raster.read = spying_read
    parts = MappedRaster(raster, shifted, "average")
    assert parts.part_size == 31  # 31 x 31 coarse cells = about 100,000 fine cells
    assert np.allclose(parts[:, :], whole, rtol=0, atol=1e-12, equal_nan=True)
    assert max(windows) < 200_000  # each part reads its own small window, plus the kernel's margin
    assert target.shape == parts.shape


def test_float32_coordinates_are_evenly_spaced_enough():
    lat = (44.35 - ONE_ARC_SECOND * (np.arange(360) + 0.5)).astype("float32")
    lon = (-115.25 + ONE_ARC_SECOND * (np.arange(400) + 0.5)).astype("float32")
    data_array = xarray.DataArray(np.ones((360, 400)), dims=("lat", "lon"), coords={"lat": lat, "lon": lon})
    raster = open_raster(data_array)
    assert raster.crs == CRS(4326)
    # float32 longitudes near -115 are only good to about 1e-5 degrees, so the cell is good to about 1e-4
    assert raster.transform.a == pytest.approx(ONE_ARC_SECOND, rel=1e-3)


def test_a_stale_geotransform_loses_to_the_coordinates_in_zarr(tmp_path):
    group = zarr.open_group(tmp_path / "sliced.zarr", mode="w")
    group.create_array("y", data=4999000.0 - 5.0 - 10.0 * np.arange(3))
    group.create_array("x", data=600500.0 + 5.0 + 10.0 * np.arange(4))
    values = group.create_array("depth", shape=(3, 4), dtype="float64", dimension_names=("y", "x"))
    # left over from the whole scene, before it was sliced
    values.attrs.update({"crs": UTM_11N, "GeoTransform": "600000.0 10.0 0.0 5000000.0 0.0 -10.0"})
    assert open_raster(tmp_path / "sliced.zarr" / "depth").transform == Affine(10, 0, 600500, 0, -10, 4999000)


def test_height_unit_tags_in_many_spellings_and_unknown_ones_are_errors(tmp_path):
    grid = Grid(UTM_11N, (10.0, 0, 600000.0, 0, -10.0, 5000000.0), (4, 4))
    for tag, metres in (
        ("Foot (International)", 0.3048),
        ("feet (US survey)", 1200 / 3937),
        ("ft US", 1200 / 3937),
        ("metres above sea level", 1.0),
        ("cm", 0.01),
    ):
        raster = array_raster(np.ones((4, 4)), grid)
        raster.units = tag
        assert height_factor(raster, "file")[0] == pytest.approx(metres), tag
    raster = array_raster(np.ones((4, 4)), grid)
    raster.units = "furlongs"
    with pytest.raises(ValueError, match="says its heights are in 'furlongs', which zarrscape doesn't recognise"):
        height_factor(raster, "file")
    raster.vertical_crs_metres = 0.3048  # a vertical CRS that says it settles it
    assert height_factor(raster, "file")[0] == 0.3048
    assert readers.unit_metres("") is None


def test_nan_nodata_never_reaches_zarrscape_json_and_float_nodata_matches_its_type(tmp_path):
    values = np.full((20, 20), 5.0, dtype="float32")
    values[0, 0] = np.nan
    values[1, 1] = -9999.9
    path = write_tiff(
        tmp_path / "nan.tif", values, f"EPSG:{UTM_11N}", from_origin(600000, 5000000, 10, 10), nodata=float("nan")
    )
    store = Store.create(tmp_path / "s.zarr", path, base_kind="continuous")

    def refuse(constant):
        raise ValueError(f"not JSON: {constant}")

    description = json.loads((store.path / "zarrscape.json").read_text(), parse_constant=refuse)
    assert description["layers"][0]["recipe"]["nodata"] is None
    store.add_layer("masked", path, nodata=-9999.9)  # rounded to float32 like the cells
    assert np.isnan(store.read("masked")[1, 1])
    store.add_layer("nan_choice", path, nodata=np.nan)
    assert (
        next(layer for layer in store.layers if layer["key"] == "nan_choice")["recipe"]["arguments"]["nodata"] is None
    )


def test_crs_objects_are_saved_as_text_and_unsaveable_choices_are_refused_first(tmp_path, dem_in_degrees):
    store = Store.create(
        tmp_path / "s.zarr",
        dem_in_degrees,
        crs=CRS(32611),
        bounds_crs=rasterio.crs.CRS.from_epsg(4326),
        bounds=(-115.24, 44.26, -115.16, 44.34),
    )
    arguments = store.layers[0]["recipe"]["arguments"]
    assert CRS(arguments["crs"]) == CRS(32611) and CRS(arguments["bounds_crs"]) == CRS(4326)
    with pytest.raises(ValueError, match="can't be saved in the store's recipe"):
        Store.create(tmp_path / "t.zarr", dem_in_degrees, label=object())
    assert not (tmp_path / "t.zarr").exists()  # refused before anything was written
    with pytest.raises(ValueError, match="can't be saved in the store's recipe"):
        store.add_layer("bad_range", dem_in_degrees, range=(float("nan"), 1.0))
    assert not (store.path / "bad_range").exists()


def test_a_relative_source_is_saved_as_a_full_path(tmp_path, monkeypatch):
    first = tmp_path / "a"
    second = tmp_path / "b"
    first.mkdir()
    second.mkdir()
    transform = from_origin(600000, 5000000, 10, 10)
    write_tiff(first / "dem.tif", np.full((20, 20), 1000.0), f"EPSG:{UTM_11N}", transform, units="m")
    write_tiff(second / "dem.tif", np.full((20, 20), 2000.0), f"EPSG:{UTM_11N}", transform, units="m")
    monkeypatch.chdir(first)
    store = Store.create(tmp_path / "s.zarr", "dem.tif")
    store.add_layer("again", "dem.tif", kind="terrain")
    assert store.layers[1]["recipe"]["arguments"]["source"] == str((first / "dem.tif").resolve())
    monkeypatch.chdir(second)
    store.rebuild_layer("again")
    assert store.read("again", precise=True)[0, 0] == 1000.0  # still the first folder's file


def test_resuming_a_changed_array_with_the_same_range_is_refused(tmp_path):
    grid = Grid(UTM_11N, (10.0, 0, 600000.0, 0, -10.0, 5000000.0), (300, 300))
    store = Store.create(tmp_path / "s.zarr", (hills(300, 300), grid), tiles_per_shard=1)
    original = np.random.default_rng(0).normal(size=(300, 300))
    original[0, 0], original[0, 1] = -10.0, 10.0
    original_getitem = MappedRaster.__getitem__
    reads = [0]

    def failing(self, key):
        reads[0] += 1
        if reads[0] > 5:
            raise OSError("disk unplugged")
        return original_getitem(self, key)

    MappedRaster.__getitem__ = failing
    try:
        with pytest.raises(OSError):
            store.add_layer("noise", original, workers=1)
    finally:
        MappedRaster.__getitem__ = original_getitem
    corrected = original.copy()
    corrected[100:200, 100:200] *= 0.5  # same minimum and maximum, other values
    with pytest.raises(ValueError, match="values changed since its unfinished build began"):
        store.add_layer("noise", corrected, workers=1)


def test_a_crashed_rebuild_never_leaves_holes_in_a_new_layer_of_the_same_name(site, monkeypatch):
    original = MappedRaster.__getitem__
    reads = [0]

    def failing(self, key):
        reads[0] += 1
        if reads[0] > 5:
            raise OSError("disk unplugged")
        return original(self, key)

    monkeypatch.setattr(MappedRaster, "__getitem__", failing)
    with pytest.raises(OSError):
        site.rebuild_layer("ramp", resampling="cubic", workers=1)
    monkeypatch.setattr(MappedRaster, "__getitem__", original)
    site.remove_layer("ramp")
    assert not (site.path / "_build" / "ramp").exists() and not (site.path / "_rebuild").exists()
    site.add_layer("ramp", site.path.parent / "ramp30.tif", resampling="cubic", workers=1)
    assert not np.isnan(site.read("ramp", precise=True)[5:-5, 5:-5]).any()
    assert site.validate() == []


def test_a_failed_swap_puts_the_old_store_back_and_a_rerun_finishes(site, tmp_path, monkeypatch):
    keep = tmp_path / "site.zarr.before-rebuild"
    keep.mkdir()
    (keep / "notes.txt").write_text("someone's own folder")
    arrays = {"sources": {"ones@2021-03-15": np.ones((150, 150))}, "transforms": {"doubled": lambda values: values}}
    real_replace = os.replace
    calls = [0]

    def locked_on_the_second_rename(source, target):
        # the swap's second rename moves the new store into place; it fails once, as a locked folder would
        if str(source).endswith("site.zarr.rebuild"):
            calls[0] += 1
            if calls[0] == 1:
                raise PermissionError("the folder is in use (e.g. OneDrive)")
        return real_replace(source, target)

    monkeypatch.setattr(os, "replace", locked_on_the_second_rename)
    with pytest.raises(PermissionError):
        site.rebuild(resolution=20, **arrays)
    monkeypatch.setattr(os, "replace", real_replace)
    assert Store.open(tmp_path / "site.zarr").grid.cell == (10.0, 10.0)  # the old store is back in place
    assert (tmp_path / "site.zarr.rebuild").is_dir()
    site.rebuild(resolution=20, **arrays)  # resumes from the finished new store
    assert site.grid.cell == (20.0, 20.0)
    assert (keep / "notes.txt").read_text() == "someone's own folder"  # never touched
    assert not (tmp_path / "site.zarr.rebuild").exists() and not (tmp_path / "site.zarr.before-rebuild-2").exists()


def test_a_rebuild_stopped_between_its_two_renames_is_finished_by_the_next_one(site, tmp_path):
    shutil.copytree(site.path, tmp_path / "site.zarr.rebuild")  # a finished new store
    os.replace(site.path, tmp_path / "moved-aside")  # the first rename happened, then the power went
    site.rebuild()
    assert (tmp_path / "site.zarr" / "zarrscape.json").is_file() and not (tmp_path / "site.zarr.rebuild").exists()
    assert site.validate() == []


def test_a_rebuild_checks_every_layer_fits_before_building_anything(site, tmp_path):
    site.add_layer("levels", tmp_path / "dem.tif", kind="terrain", levels=[10, 30, 90])
    arrays = {"sources": {"ones@2021-03-15": np.ones((150, 150))}, "transforms": {"doubled": lambda values: values}}
    with pytest.raises(ValueError, match=r"don't fit the rebuilt base: 'levels': levels start with .* 20 m"):
        site.rebuild(resolution=20, **arrays)
    assert not (tmp_path / "site.zarr.rebuild").exists()
    with pytest.raises(TypeError, match="rebuild has no choice colour for 'levels'"):
        site.rebuild(resolution=20, changes={"levels": {"colour": "red"}}, **arrays)
    site.rebuild(resolution=20, changes={"levels": {"levels": [20, 60, 180]}}, **arrays)
    levels = next(layer for layer in site.layers if layer["key"] == "levels")["levels"]
    assert [level["cell"] for level in levels] == [20.0, 60.0, 180.0]


def test_smaller_reader_choices():
    terrain_kind = kind_info("terrain")
    with pytest.raises(ValueError, match="resampling must be 'auto' or one of"):
        choose_resampling("gauss", terrain_kind, 10, 30)
    assert parse_factor("2X") == 2
    base = Grid(UTM_11N, (10.0, 0, 600000.0, 0, -10.0, 5000000.0), (100, 100))
    halfway = array_raster(np.ones((10, 10)), Grid(UTM_11N, (25.0, 0, 600000.0, 0, -25.0, 5000000.0), (10, 10)))
    assert layer_grid(halfway, base, resolution="native")[0].cell == (30.0, 30.0)  # 2.5 rounds up, to 3
    with pytest.raises(ValueError, match="the _FillValue attribute 'not a number' isn't a number"):
        readers._nodata_from_attributes({"_FillValue": "not a number"}, np.dtype("float64"))
