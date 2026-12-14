import math

import numpy as np
import pytest

from zarrscape.pyramid import (
    COARSEN_METHODS,
    MAX_STORED,
    MIN_STORED,
    NO_DATA,
    RESERVED,
    _coarsen_strip_by,
    blocks,
    coarsen,
    coarser_shape,
    level_shapes,
    pack,
    stats,
    unpack,
)

NAN = float("nan")
ONE_GROUP_WITH_A_HOLE = [[1.0, 2.0], [NAN, 3.0]]


@pytest.mark.parametrize(
    ("how", "expected"),
    [("mean", 2.0), ("median", 2.0), ("min", 1.0), ("max", 3.0), ("nearest", 1.0)],
)
def test_each_method_ignores_no_data_in_a_group(how, expected):
    assert coarsen(ONE_GROUP_WITH_A_HOLE, how).tolist() == [[expected]]


@pytest.mark.parametrize("how", COARSEN_METHODS)
def test_a_group_with_no_data_at_all_stays_no_data(how):
    result = coarsen([[NAN, NAN, 1.0, 1.0], [NAN, NAN, 1.0, 1.0]], how)
    assert math.isnan(result[0, 0])
    assert result[0, 1] == pytest.approx(1.0)


@pytest.mark.parametrize("how", COARSEN_METHODS)
def test_odd_rows_and_columns_make_half_groups_at_the_edges(how):
    values = np.arange(15.0).reshape(3, 5) / 10.0  # small values, valid as radians for phase-mean too
    result = coarsen(values, how)
    assert result.shape == (2, 3)
    # the bottom-right half group holds only the corner cell 1.4
    assert result[1, 2] == pytest.approx(1.4)


def test_a_two_cell_half_group_at_the_edge():
    values = [[0.4], [0.9]]
    assert coarsen(values, "mean")[0, 0] == pytest.approx(0.65)
    assert coarsen(values, "mode").tolist() == [[0.4]]
    assert coarsen(values, "nearest").tolist() == [[0.4]]
    assert coarsen(values, "median")[0, 0] == pytest.approx(0.65)


@pytest.mark.parametrize("how", COARSEN_METHODS)
def test_a_block_with_no_data_at_all_coarsens_to_no_data(how):
    result = coarsen(np.full((7, 9), np.nan), how)
    assert result.shape == (4, 5)
    assert np.isnan(result).all()


def test_coarsening_refuses_infinity():
    with pytest.raises(ValueError, match="infinity"):
        coarsen([[float("inf"), 1.0], [2.0, 3.0]], "mean")


def test_mean_of_a_full_group_and_a_partial_group():
    values = [[1.0, 3.0, 10.0, NAN], [5.0, 7.0, NAN, 20.0]]
    assert coarsen(values, "mean").tolist() == [[4.0, 15.0]]


def test_median_of_four_values_is_the_middle_two_averaged():
    assert coarsen([[1.0, 2.0], [10.0, 20.0]], "median").tolist() == [[6.0]]


def test_mode_picks_the_most_common_class():
    assert coarsen([[41, 41], [11, 52]], "mode").tolist() == [[41.0]]


def test_mode_tie_goes_to_the_smaller_class():
    assert coarsen([[52, 11], [11, 52]], "mode").tolist() == [[11.0]]
    assert coarsen([[90, 31], [NAN, 52]], "mode").tolist() == [[31.0]]


def test_mode_ignores_no_data_even_when_no_data_is_most_common():
    assert coarsen([[NAN, NAN], [NAN, 7]], "mode").tolist() == [[7.0]]


def test_nearest_skips_no_data_in_reading_order():
    assert coarsen([[NAN, NAN], [5.0, 6.0]], "nearest").tolist() == [[5.0]]
    assert coarsen([[NAN, 4.0], [5.0, 6.0]], "nearest").tolist() == [[4.0]]


def test_phase_mean_averages_across_the_wrap():
    near_pi = math.radians(179.0)
    result = coarsen([[near_pi, -near_pi], [NAN, NAN]], "phase-mean")
    # +179 and -179 degrees average to 180 degrees (pi or -pi), never to 0
    assert abs(result[0, 0]) == pytest.approx(math.pi)


def test_phase_mean_of_nearby_angles_is_their_angle():
    result = coarsen([[0.1, 0.3], [0.2, 0.2]], "phase-mean")
    assert result[0, 0] == pytest.approx(0.2, abs=1e-12)


def test_median_with_one_two_and_three_cells_of_data():
    assert coarsen([[5.0, NAN], [NAN, NAN]], "median").tolist() == [[5.0]]
    assert coarsen([[5.0, 9.0], [NAN, NAN]], "median").tolist() == [[7.0]]
    assert coarsen([[5.0, 9.0], [1.0, NAN]], "median").tolist() == [[5.0]]


def test_a_large_block_is_worked_in_strips_with_the_same_answer():
    random = np.random.default_rng(seed=11)
    block = random.normal(size=(1203, 301))  # more than one 256-row strip of output, odd sizes
    block[random.random(size=block.shape) < 0.2] = np.nan
    for how in ("mean", "median", "max"):
        strips = coarsen(block, how)
        one_strip = np.vstack([coarsen(block[start : start + 512], how) for start in range(0, 1203, 512)])
        assert np.array_equal(strips, one_strip, equal_nan=True)


def test_unknown_method_and_wrong_dimensions_are_errors():
    with pytest.raises(ValueError, match="unknown coarsen method 'average'"):
        coarsen([[1.0, 2.0]], "average")
    with pytest.raises(ValueError, match="2D block"):
        coarsen([1.0, 2.0], "mean")


def test_level_shapes_stop_at_the_first_level_that_fits_one_tile():
    assert level_shapes((5515, 5059)) == [(5515, 5059), (2758, 2530), (1379, 1265), (690, 633), (345, 317), (173, 159)]
    assert level_shapes((100, 80)) == [(100, 80)]
    assert level_shapes((257, 1)) == [(257, 1), (129, 1)]
    assert coarser_shape((3, 5)) == (2, 3)


def test_blocks_cover_the_level_exactly_once():
    covered = np.zeros((37, 23), dtype=int)
    for row_slice, col_slice in blocks((37, 23), 10):
        assert row_slice.start % 2 == 0
        assert col_slice.start % 2 == 0
        covered[row_slice, col_slice] += 1
    assert (covered == 1).all()


def test_blocks_need_an_even_positive_size():
    with pytest.raises(ValueError, match="positive even"):
        list(blocks((10, 10), 3))
    with pytest.raises(ValueError, match="positive even"):
        list(blocks((10, 10), 0))


def coarsen_block_by_block(level, how, block_size):
    """Coarsen a level one block at a time, as the store's builder does."""
    coarser = np.full(coarser_shape(level.shape), np.nan)
    for row_slice, col_slice in blocks(level.shape, block_size):
        part = coarsen(level[row_slice, col_slice], how)
        row_start = row_slice.start // 2
        col_start = col_slice.start // 2
        coarser[row_start : row_start + part.shape[0], col_start : col_start + part.shape[1]] = part
    return coarser


@pytest.mark.parametrize("shape", [(3000, 2500), (1001, 777)])
@pytest.mark.parametrize("how", COARSEN_METHODS)
def test_block_by_block_equals_the_whole_level_at_once(how, shape):
    random = np.random.default_rng(seed=7)
    level = random.normal(size=shape)
    if how == "mode":
        level = np.round(random.uniform(0, 5, size=shape))
    if how == "phase-mean":
        level = random.uniform(-math.pi, math.pi, size=shape)
    level[random.random(size=shape) < 0.1] = np.nan
    whole = coarsen(level, how)
    block_by_block = coarsen_block_by_block(level, how, block_size=512 if shape[0] > 2000 else 128)
    assert np.array_equal(whole, block_by_block, equal_nan=True)


def test_pack_and_unpack_round_trip_within_half_a_step():
    values = np.array([0.0, 1.23456, -2.5, 3.276, NAN])
    codes = pack(values, scale=0.0001, offset=0.0)
    assert codes.dtype == np.int16
    assert codes[-1] == NO_DATA
    restored = unpack(codes, scale=0.0001, offset=0.0)
    assert np.isnan(restored[-1])
    assert np.all(np.abs(restored[:-1] - values[:-1]) <= 0.00005 + 1e-12)


def test_pack_never_writes_the_reserved_code():
    lowest_value = MIN_STORED * 0.5
    codes = pack([lowest_value], scale=0.5, offset=0.0)
    assert codes.tolist() == [MIN_STORED]
    assert RESERVED not in codes


def test_pack_refuses_values_that_do_not_fit_instead_of_clipping():
    with pytest.raises(ValueError, match="don't fit int16"):
        pack([0.0, (MAX_STORED + 1) * 0.1], scale=0.1, offset=0.0)
    with pytest.raises(ValueError, match="don't fit int16"):
        pack([(MIN_STORED - 1) * 0.1], scale=0.1, offset=0.0)


def test_pack_refuses_infinity_and_a_bad_scale_or_offset():
    with pytest.raises(ValueError, match="infinity"):
        pack([1.0, float("inf")], scale=0.1, offset=0.0)
    for bad_scale in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="scale must be a positive finite number"):
            pack([1.0], scale=bad_scale, offset=0.0)
    for bad_offset in (float("inf"), float("nan")):
        with pytest.raises(ValueError, match="offset must be a finite number"):
            pack([1.0], scale=1.0, offset=bad_offset)
    with pytest.raises(ValueError, match="scale must be a positive finite number"):
        unpack([1], scale=float("nan"), offset=0.0)


def test_pack_of_only_no_data_is_all_no_data():
    assert pack([NAN, NAN], scale=1.0, offset=0.0).tolist() == [NO_DATA, NO_DATA]


def test_unpack_treats_the_reserved_code_as_no_data():
    assert np.isnan(unpack([RESERVED], scale=1.0, offset=0.0)[0])


def test_stats_gives_the_colour_range_and_coverage():
    values = np.concatenate([np.arange(100.0), [NAN] * 100])
    summary = stats(values)
    assert summary["min"] == 0.0
    assert summary["max"] == 99.0
    assert summary["p2"] == pytest.approx(1.98)
    assert summary["p98"] == pytest.approx(97.02)
    assert summary["valid_fraction"] == 0.5


def test_stats_of_no_data_has_no_numbers():
    assert stats([NAN, NAN]) == {"p2": None, "p98": None, "min": None, "max": None, "valid_fraction": 0.0}
    assert stats([])["valid_fraction"] == 0.0


@pytest.mark.parametrize("how", COARSEN_METHODS)
def test_any_factor_matches_the_two_by_two_rules_at_factor_two(how):
    random = np.random.default_rng(7)
    for _ in range(25):
        block = random.integers(0, 4, (9, 11)).astype(float)
        block[random.random((9, 11)) < 0.3] = np.nan
        assert np.allclose(_coarsen_strip_by(block, how, 2), coarsen(block, how), equal_nan=True, atol=1e-12)


def test_a_factor_of_three_and_its_part_groups_at_the_edges():
    block = np.arange(1, 26, dtype=float).reshape(5, 5)
    block[0, 0] = np.nan
    means = coarsen(block, "mean", factor=3)
    assert means.shape == (2, 2)
    assert means[0, 0] == pytest.approx(np.nanmean(block[:3, :3]))
    assert means[1, 1] == pytest.approx(block[3:, 3:].mean())  # a 2 x 2 part group
    assert coarsen(block, "median", factor=3)[0, 0] == pytest.approx(np.nanmedian(block[:3, :3]))
    assert coarsen(block, "min", factor=3)[0, 0] == 2.0
    assert coarsen(block, "max", factor=3)[1, 0] == 23.0
    assert coarsen(block, "nearest", factor=3)[0, 0] == 2.0  # the first cell with data, row by row
    angles = np.array([[3.1, -3.1, 3.1], [-3.1, 3.1, -3.1], [3.1, -3.1, 3.1]])
    assert abs(coarsen(angles, "phase-mean", factor=3)[0, 0]) == pytest.approx(math.pi, abs=0.05)


def test_mode_of_big_groups_ties_to_the_smaller_value_and_ignores_no_data():
    classes = np.array([[5, 5, 2, 2], [7, np.nan, np.nan, np.nan], [9, 9, 9, np.nan], [np.nan] * 4])
    # within the 4 x 4 group: 9 three times beats 5 and 2 twice; no data (seven cells) never counts
    assert coarsen(classes, "mode", factor=4)[0, 0] == 9.0
    tie = np.array([[4.0, 4.0, 1.0], [1.0, np.nan, 8.0], [np.nan, np.nan, np.nan]])
    assert coarsen(tie, "mode", factor=3)[0, 0] == 1.0
    assert np.isnan(coarsen(np.full((6, 6), np.nan), "mode", factor=6)[0, 0])


def test_big_factors_work_in_strips_with_the_same_answer():
    random = np.random.default_rng(3)
    block = random.normal(size=(330, 99))
    whole = block.reshape(10, 33, 3, 33).mean(axis=(1, 3))
    assert np.allclose(coarsen(block, "mean", factor=33), whole)


def test_a_factor_must_be_a_whole_number_of_two_or_more():
    for bad in (1, 0, 2.5, True):
        with pytest.raises(ValueError, match="factor must be a whole number of 2 or more"):
            coarsen(np.ones((4, 4)), "mean", factor=bad)
