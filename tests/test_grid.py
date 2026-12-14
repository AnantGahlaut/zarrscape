from fractions import Fraction

import numpy as np
import pytest
import rasterio
from pyproj import CRS
from rasterio.errors import NotGeoreferencedWarning
from rasterio.transform import from_origin

import zarrscape
from zarrscape.grid import Grid

BANNER = Grid(6340, (3.0, 0.0, 637332.5, 0.0, -3.0, 4911543.0), (5515, 5059))
SMALL = Grid(32611, (10.0, 0.0, 600000.0, 0.0, -10.0, 5000000.0), (5, 5))


def test_the_crs_can_be_given_as_a_code_a_string_wkt_or_a_crs():
    transform = (10.0, 0.0, 600000.0, 0.0, -10.0, 5000000.0)
    as_code = Grid(32611, transform, (5, 5))
    as_text = Grid("EPSG:32611", transform, (5, 5))
    as_wkt = Grid(CRS.from_epsg(32611).to_wkt(), transform, (5, 5))
    as_crs = Grid(CRS.from_epsg(32611), transform, (5, 5))
    assert as_code == as_text == as_wkt == as_crs
    assert isinstance(as_code.crs, CRS)
    assert as_code.transform == transform
    assert as_code.shape == (5, 5)


def test_grid_is_part_of_the_public_package():
    assert zarrscape.Grid is Grid


def test_an_affine_with_nine_numbers_is_accepted():
    affine_nine = (10.0, 0.0, 600000.0, 0.0, -10.0, 5000000.0, 0.0, 0.0, 1.0)
    assert Grid(32611, affine_nine, (5, 5)) == SMALL


def test_non_finite_numbers_wrong_lengths_and_non_map_crs_are_refused():
    with pytest.raises(ValueError, match="must be finite"):
        Grid(32611, (3.0, 0.0, float("nan"), 0.0, -3.0, 5e6), (2, 2))
    with pytest.raises(ValueError, match="6 numbers"):
        Grid(32611, (3.0, 0.0, 0.0, 0.0, -3.0, 5e6, 7.0), (2, 2))
    with pytest.raises(ValueError, match="6 numbers"):
        Grid(32611, (3.0, 0.0, 0.0, 0.0, -3.0, 5e6, 0.0, 0.0, 2.0), (2, 2))
    with pytest.raises(ValueError, match="projected or geographic CRS"):
        Grid(5703, SMALL.transform, (5, 5))  # NAVD88 height: a vertical CRS


def test_rotated_sheared_and_upside_down_grids_are_refused():
    with pytest.raises(ValueError, match="rotated or sheared"):
        Grid(32611, (10.0, 0.5, 600000.0, 0.0, -10.0, 5000000.0), (5, 5))
    with pytest.raises(ValueError, match="north-up"):
        Grid(32611, (10.0, 0.0, 600000.0, 0.0, 10.0, 5000000.0), (5, 5))
    with pytest.raises(ValueError, match="north-up"):
        Grid(32611, (-10.0, 0.0, 600000.0, 0.0, -10.0, 5000000.0), (5, 5))


def test_the_transform_and_shape_are_checked():
    with pytest.raises(ValueError, match="6 numbers"):
        Grid(32611, (10.0, 0.0, 600000.0), (5, 5))
    with pytest.raises(ValueError, match=r"\(rows, cols\)"):
        Grid(32611, SMALL.transform, (5, 5, 1))
    for bad_shape in [(0, 5), (5, -1), (2.5, 3)]:
        with pytest.raises(ValueError, match="positive whole numbers"):
            Grid(32611, SMALL.transform, bad_shape)


def test_grids_are_immutable_and_hashable():
    with pytest.raises(AttributeError):
        SMALL.shape = (1, 1)
    assert {SMALL: "small"}[Grid(32611, SMALL.transform, (5, 5))] == "small"


def test_equal_grids_built_different_ways_hash_the_same(tmp_path):
    path = tmp_path / "small.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=5,
        width=5,
        count=1,
        dtype="uint8",
        crs="EPSG:32611",
        transform=from_origin(600000.0, 5000000.0, 10.0, 10.0),
    ) as file:
        file.write(np.zeros((1, 5, 5), dtype="uint8"))
    from_file = Grid.from_raster(path)
    assert from_file == SMALL
    assert hash(from_file) == hash(SMALL)
    assert len({from_file, SMALL}) == 1


def test_cell_and_bounds():
    assert BANNER.cell == (3.0, 3.0)
    assert BANNER.bounds == (637332.5, 4894998.0, 652509.5, 4911543.0)


def test_from_raster_reads_the_grid_without_the_pixels(tmp_path):
    path = tmp_path / "dem.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=4,
        width=7,
        count=1,
        dtype="float32",
        crs="EPSG:32611",
        transform=from_origin(600000.0, 5000000.0, 10.0, 10.0),
    ) as file:
        file.write(np.zeros((1, 4, 7), dtype="float32"))
    grid = Grid.from_raster(path)
    assert grid == Grid(32611, (10.0, 0.0, 600000.0, 0.0, -10.0, 5000000.0), (4, 7))


def test_from_raster_never_reads_the_pixels(tmp_path):
    # 200,000 x 200,000 float32 would be 160 GB to read; the sparse file is tiny and its grid comes back at once
    path = tmp_path / "huge.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=200_000,
        width=200_000,
        count=1,
        dtype="float32",
        crs="EPSG:32611",
        transform=from_origin(600000.0, 5000000.0, 1.0, 1.0),
        tiled=True,
        sparse_ok=True,
    ):
        pass
    assert path.stat().st_size < 50_000_000
    assert Grid.from_raster(path).shape == (200_000, 200_000)


def test_from_raster_refuses_a_file_without_coordinates(tmp_path):
    path = tmp_path / "plain.tif"
    # rasterio itself warns that the file has no georeferencing, both when writing and when reading it
    with (
        pytest.warns(NotGeoreferencedWarning),
        rasterio.open(path, "w", driver="GTiff", height=2, width=2, count=1, dtype="uint8") as file,
    ):
        file.write(np.zeros((1, 2, 2), dtype="uint8"))
    with pytest.warns(NotGeoreferencedWarning), pytest.raises(ValueError, match="no coordinate reference system"):
        Grid.from_raster(path)


def test_from_bounds_snaps_the_corners_outward_to_whole_cells():
    grid = Grid.from_bounds(32611, (637331.0, 4900001.0, 650000.5, 4911543.0), cell=10.0)
    assert grid.bounds == (637330.0, 4900000.0, 650010.0, 4911550.0)
    assert grid.shape == (1155, 1268)
    assert grid.cell == (10.0, 10.0)


def test_from_bounds_keeps_corners_that_are_already_on_whole_cells():
    grid = Grid.from_bounds(32611, (600000.0, 4999900.0, 600100.0, 5000000.0), cell=10.0)
    assert grid.bounds == (600000.0, 4999900.0, 600100.0, 5000000.0)
    assert grid.shape == (10, 10)


def test_from_bounds_keeps_tenth_of_a_metre_corners_at_utm_northings():
    random = np.random.default_rng(seed=5)
    for _ in range(2000):
        left_cells = int(random.integers(1_000_000, 9_000_000))
        bottom_cells = int(random.integers(1_000_000, 50_000_000))
        width_cells = int(random.integers(1, 500))
        height_cells = int(random.integers(1, 500))
        bounds = (
            left_cells * 0.1,
            bottom_cells * 0.1,
            (left_cells + width_cells) * 0.1,
            (bottom_cells + height_cells) * 0.1,
        )
        assert Grid.from_bounds(32611, bounds, cell=0.1).shape == (height_cells, width_cells)


def test_from_bounds_snaps_negative_coordinates_outward():
    grid = Grid.from_bounds(3031, (-12.5, -27.0, 7.5, -3.0), cell=10.0)
    assert grid.bounds == (-20.0, -30.0, 10.0, 0.0)
    assert grid.shape == (3, 3)


def test_from_bounds_checks_the_cell_and_the_bounds():
    with pytest.raises(ValueError, match="cell must be positive"):
        Grid.from_bounds(32611, (0.0, 0.0, 10.0, 10.0), cell=0.0)
    with pytest.raises(ValueError, match="xmax > xmin"):
        Grid.from_bounds(32611, (10.0, 0.0, 10.0, 10.0), cell=1.0)


@pytest.mark.parametrize(
    ("lon", "lat", "epsg"),
    [
        (-115.2, 44.3, 32611),  # Banner Summit, Idaho
        (-108.1, 39.0, 32612),  # Grand Mesa, Colorado
        (-70.6, -33.4, 32719),  # Santiago, Chile: southern hemisphere
        (-180.0, 0.0, 32601),
        (180.0, 10.0, 32660),
    ],
)
def test_utm_crs_picks_the_standard_zone_and_hemisphere(lon, lat, epsg):
    assert Grid.utm_crs(lon, lat).to_epsg() == epsg


def test_utm_crs_refuses_points_outside_the_utm_zones():
    with pytest.raises(ValueError, match="polar CRS"):
        Grid.utm_crs(10.0, 85.0)
    with pytest.raises(ValueError, match="longitude 190.0 is outside -180 to 180"):
        Grid.utm_crs(190.0, 10.0)


def test_metres_per_unit_and_geographic():
    assert SMALL.metres_per_unit == 1.0
    assert not SMALL.is_geographic
    idaho_east_feet = Grid(2241, (10.0, 0.0, 600000.0, 0.0, -10.0, 1000000.0), (5, 5))
    assert idaho_east_feet.metres_per_unit == pytest.approx(0.3048006096)
    lat_lon = Grid(4326, (0.01, 0.0, -116.0, 0.0, -0.01, 45.0), (5, 5))
    assert lat_lon.is_geographic
    assert lat_lon.metres_per_unit is None


def test_scaled_coarser_and_finer_keep_the_corner():
    coarser = BANNER.scaled(2)
    assert coarser.shape == (2758, 2530)
    assert coarser.cell == (6.0, 6.0)
    assert (coarser.transform[2], coarser.transform[5]) == (637332.5, 4911543.0)
    half = BANNER.scaled(Fraction(1, 2))
    assert half.shape == (5515 * 2, 5059 * 2)
    assert half.cell == (1.5, 1.5)
    finer = BANNER.scaled(Fraction(1, 3))
    assert finer.shape == (5515 * 3, 5059 * 3)
    assert finer.cell == (1.0, 1.0)


def test_scaled_only_by_whole_numbers_or_their_inverses():
    for bad_factor in (Fraction(3, 2), Fraction(2, 3), 0, -2):
        with pytest.raises(ValueError, match="positive whole number or 1 / a whole number"):
            BANNER.scaled(bad_factor)


def test_level_n_is_scaled_by_two_to_the_n():
    assert BANNER.level(3) == BANNER.scaled(8)
    assert BANNER.level(0) == BANNER
    with pytest.raises(ValueError, match="levels start at 0"):
        BANNER.level(-1)


def test_factor_to_coarser_and_finer_grids():
    assert BANNER.factor_to(BANNER.scaled(5)) == Fraction(5)
    assert BANNER.factor_to(BANNER.scaled(Fraction(1, 3))) == Fraction(1, 3)
    assert BANNER.factor_to(BANNER) == Fraction(1)


def test_factor_to_compares_cells_not_shapes():
    # a layer may cover only part of the base: the store checks extents, the grid only that the cells line up
    one_cell_at_six_metres = Grid(6340, (6.0, 0.0, 637332.5, 0.0, -6.0, 4911543.0), (1, 1))
    assert BANNER.factor_to(one_cell_at_six_metres) == Fraction(2)


def test_a_cell_size_that_drifts_across_a_huge_grid_does_not_line_up():
    one_centimetre = Grid(32611, (0.01, 0.0, 0.0, 0.0, -0.01, 1e6), (100_000_000, 100_000_000))
    almost_two_centimetres = Grid(32611, (0.02000002, 0.0, 0.0, 0.0, -0.02000002, 1e6), (50_000_000, 50_000_000))
    with pytest.raises(ValueError, match="drift"):
        one_centimetre.factor_to(almost_two_centimetres)
    exactly_two = Grid(32611, (0.02, 0.0, 0.0, 0.0, -0.02, 1e6), (50_000_000, 50_000_000))
    assert one_centimetre.factor_to(exactly_two) == Fraction(2)


def test_factor_to_says_why_grids_do_not_line_up():
    other_crs = Grid(32612, BANNER.transform, BANNER.shape)
    with pytest.raises(ValueError, match="different coordinate reference systems"):
        BANNER.factor_to(other_crs)
    shifted = Grid(6340, (3.0, 0.0, 637333.5, 0.0, -3.0, 4911543.0), BANNER.shape)
    with pytest.raises(ValueError, match="different top-left corners"):
        BANNER.factor_to(shifted)
    four_and_a_half = Grid(6340, (4.5, 0.0, 637332.5, 0.0, -4.5, 4911543.0), (10, 10))
    with pytest.raises(ValueError, match="aren't a whole number"):
        BANNER.factor_to(four_and_a_half)
    tall_cells = Grid(6340, (6.0, 0.0, 637332.5, 0.0, -9.0, 4911543.0), (10, 10))
    with pytest.raises(ValueError, match="aren't a whole number"):
        BANNER.factor_to(tall_cells)


def test_aligned_tolerates_floating_point_noise_only():
    nearly_the_same_corner = Grid(6340, (3.0, 0.0, 637332.5 + 1e-9, 0.0, -3.0, 4911543.0), BANNER.shape)
    assert BANNER.aligned(nearly_the_same_corner)
    one_centimetre_off = Grid(6340, (3.0, 0.0, 637332.51, 0.0, -3.0, 4911543.0), BANNER.shape)
    assert not BANNER.aligned(one_centimetre_off)
    assert BANNER.aligned(BANNER.scaled(5))
    assert not BANNER.aligned(Grid(6340, (4.5, 0.0, 637332.5, 0.0, -4.5, 4911543.0), (10, 10)))


def test_to_xy_gives_cell_centres_and_to_rowcol_inverts_it():
    rows = np.array([0, 3, 5514])
    cols = np.array([0, 7, 5058])
    x, y = BANNER.to_xy(rows, cols)
    assert x.tolist() == [637334.0, 637355.0, 652508.0]
    assert y.tolist() == [4911541.5, 4911532.5, 4894999.5]
    back_rows, back_cols = BANNER.to_rowcol(x, y)
    assert back_rows.tolist() == rows.tolist()
    assert back_cols.tolist() == cols.tolist()


def test_to_rowcol_and_contains_for_points_outside_the_grid():
    rows, cols = SMALL.to_rowcol([599995.0, 600055.0], [5000005.0, 4999945.0])
    assert rows.tolist() == [-1, 5]
    assert cols.tolist() == [-1, 5]
    assert SMALL.contains(
        [600025.0, 599995.0, 600049.9, 600050.0], [4999995.0, 4999995.0, 4999950.1, 4999995.0]
    ).tolist() == [
        True,
        False,
        True,
        False,
    ]


def test_json_round_trip_with_an_epsg_code():
    description = BANNER.to_json()
    assert description["epsg"] == 6340
    assert description["shape"] == [5515, 5059]
    assert Grid.from_json(description) == BANNER


def test_json_keeps_a_crs_that_only_resembles_an_epsg_code():
    utm_on_grs80 = CRS.from_proj4("+proj=utm +zone=11 +ellps=GRS80 +units=m +no_defs")
    grid = Grid(utm_on_grs80, (10.0, 0.0, 500000.0, 0.0, -10.0, 5000000.0), (3, 3))
    description = grid.to_json()
    assert description["epsg"] is None  # not "Mexico ITRF2008 / UTM zone 11N", a 70 % match
    assert Grid.from_json(description) == grid


def test_json_round_trip_with_a_crs_that_has_no_epsg_code():
    custom_albers = CRS.from_proj4(
        "+proj=aea +lat_1=31.1 +lat_2=47.3 +lat_0=38.2 +lon_0=-102.7 +x_0=0 +y_0=0 +ellps=GRS80 +units=m +no_defs"
    )
    grid = Grid(custom_albers, (30.0, 0.0, -1000000.0, 0.0, -30.0, 2000000.0), (100, 200))
    description = grid.to_json()
    assert description["epsg"] is None
    restored = Grid.from_json(description)
    assert restored.crs.equals(custom_albers)
    assert restored.transform == grid.transform
    assert restored.shape == grid.shape
