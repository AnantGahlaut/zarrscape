import math

import numpy as np
import pytest

from zarrscape.pyramid import (
    COARSEN_METHODS,
    MAX_STORED,
    MIN_STORED,
    NO_DATA,
    RESERVED,
    blocks,
    coarsen,
    coarsen_blockwise,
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


def test_unknown_method_and_wrong_dimensions_are_errors():
    with pytest.raises(ValueError, match="unknown coarsen method 'average'"):
        coarsen([[1.0, 2.0]], "average")
    with pytest.raises(ValueError, match="2D block"):
        coarsen([1.0, 2.0], "mean")


def test_level_shapes_stop_at_the_first_level_that_fits_one_tile():
    assert level_shapes((5515, 5059)) == [(5515, 5059), (2758, 2530), (1379, 1265), (690, 633), (345, 317), (173, 159)]
    assert level_shapes((100, 80)) == [(100, 80)]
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


@pytest.mark.parametrize("how", COARSEN_METHODS)
def test_block_by_block_equals_the_whole_level_at_once(how):
    random = np.random.default_rng(seed=7)
    level = random.normal(size=(3000, 2500))
    if how == "mode":
        level = np.round(random.uniform(0, 5, size=(3000, 2500)))
    if how == "phase-mean":
        level = random.uniform(-math.pi, math.pi, size=(3000, 2500))
    level[random.random(size=level.shape) < 0.1] = np.nan
    whole = coarsen(level, how)
    block_by_block = coarsen_blockwise(level, how, block_size=512)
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


def test_pack_refuses_infinity_and_a_bad_scale():
    with pytest.raises(ValueError, match="infinity"):
        pack([1.0, float("inf")], scale=0.1, offset=0.0)
    with pytest.raises(ValueError, match="scale must be positive"):
        pack([1.0], scale=0.0, offset=0.0)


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
