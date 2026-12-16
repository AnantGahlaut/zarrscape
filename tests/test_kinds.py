import math
import warnings

import numpy as np
import pytest

from zarrscape.kinds import KINDS, USABLE_CODES, kind_info, nice_step, pick_scale
from zarrscape.pyramid import COARSEN_METHODS, MIN_STORED, pack, unpack

APPROVED_TABLE = {
    # kind: (coarsen, mapping going finer, mapping going coarser, colours, default step)
    "terrain": ("mean", "bilinear", "average", "terrain", 0.1),
    "continuous": ("mean", "bilinear", "average", "viridis", None),
    "difference": ("mean", "bilinear", "average", "diverging", None),
    "coherence": ("mean", "bilinear", "average", "greys", 0.0001),
    "fraction": ("mean", "bilinear", "average", "greens", 0.0001),
    "phase": ("phase-mean", "nearest", "phase-mean", "cyclic", 0.0001),
    "categorical": ("mode", "nearest", "mode", "categorical", 1.0),
    "bands": ("mean", "bilinear", "average", "greys", None),  # PLAN D29
}


def test_the_kinds_table_matches_the_approved_defaults():
    assert set(KINDS) == set(APPROVED_TABLE)
    for kind, (coarsen_method, finer, coarser, colormap, step) in APPROVED_TABLE.items():
        info = kind_info(kind)
        assert (info.coarsen, info.resampling_finer, info.resampling_coarser, info.colormap, info.step) == (
            coarsen_method,
            finer,
            coarser,
            colormap,
            step,
        )
        assert info.coarsen in COARSEN_METHODS


def test_kinds_with_their_own_units():
    assert kind_info("terrain").units == "m"
    assert kind_info("phase").units == "rad"
    assert kind_info("continuous").units is None


def test_fixed_colour_ranges():
    assert kind_info("coherence").value_range == (0.0, 1.0)
    assert kind_info("phase").value_range == (-math.pi, math.pi)
    assert kind_info("terrain").value_range is None


def test_an_unknown_kind_is_an_error_naming_the_valid_kinds():
    with pytest.raises(ValueError, match="unknown kind 'snowdepth'; choose one of: terrain, continuous"):
        kind_info("snowdepth")


@pytest.mark.parametrize(
    ("smallest", "expected"),
    [(0.1428, 0.2), (7.4e-05, 0.0001), (0.1, 0.1), (0.3, 0.5), (0.21, 0.25), (6.0, 10.0), (12.0, 20.0)],
)
def test_nice_step_rounds_up_to_1_2_2_5_or_5_times_a_power_of_ten(smallest, expected):
    assert nice_step(smallest) == pytest.approx(expected)


def test_nice_step_needs_a_positive_finite_number():
    for bad in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="positive finite"):
            nice_step(bad)


def test_terrain_uses_its_default_step_when_it_fits():
    scale, offset = pick_scale([1616.2, 2833.3], "terrain")
    assert scale == 0.1
    # the offset is the middle of the range (2224.75) put on the 0.1 step
    assert offset == pytest.approx(2224.8)


def test_a_default_step_that_cannot_fit_auto_fits_with_a_warning():
    global_relief = [-430.0, 8849.0]
    with pytest.warns(UserWarning, match="default step 0.1 can't hold a range of 9279"):
        scale, offset = pick_scale(global_relief, "terrain")
    assert scale == 0.2
    codes = pack(global_relief, scale, offset)
    assert codes.min() >= MIN_STORED


def test_auto_without_a_default_picks_the_finest_round_step_that_fits():
    scale, offset = pick_scale([0.0, 4.8], "continuous")
    assert scale == 0.0001
    assert offset == pytest.approx(2.4)
    assert 4.8 / scale <= USABLE_CODES


def test_a_step_the_user_chose_is_used_exactly():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        scale, _ = pick_scale([0.0, 100.0], "continuous", precision=0.01)
    assert scale == 0.01


def test_values_on_the_step_come_back_exactly():
    scale, offset = pick_scale([0.0, 0.9999], "fraction")
    assert offset == pytest.approx(0.5)
    exact = [0.0, 0.5, 0.25, 0.9999]
    assert unpack(pack(exact, scale, offset), scale, offset) == pytest.approx(exact, abs=1e-12)
    terrain_scale, terrain_offset = pick_scale([1616.2, 2833.3], "terrain")
    assert unpack(pack([1616.2], terrain_scale, terrain_offset), terrain_scale, terrain_offset)[0] == pytest.approx(
        1616.2, abs=1e-9
    )


def test_a_range_that_exactly_fills_the_codes_is_accepted():
    scale, offset = pick_scale([0.0, 0.065], "continuous", precision=1e-6)
    assert scale == 1e-6
    codes = pack([0.0, 0.065], scale, offset)
    assert int(codes.max()) - int(codes.min()) == 65_000


def test_a_nearly_constant_layer_gets_a_step_float64_can_resolve():
    values = [1.0, 1.0 + 1e-13]
    scale, offset = pick_scale(values, "continuous")
    assert scale >= np.spacing(1.0)
    assert unpack(pack(values, scale, offset), scale, offset) == pytest.approx(values, abs=scale)


def test_huge_values_and_huge_ranges():
    scale, offset = pick_scale([1e308, 1.7e308], "continuous")
    assert math.isfinite(offset)
    assert pack([1e308, 1.7e308], scale, offset).tolist() != [-32768, -32768]
    with pytest.raises(ValueError, match="too large to store"):
        pick_scale([-1.7e308, 1.7e308], "continuous")


def test_precision_accepts_numpy_numbers_and_refuses_booleans_and_infinity():
    assert pick_scale([0.0, 1.0], "continuous", precision=np.float32(0.01))[0] == 0.01
    assert pick_scale([0.0, 1.0], "continuous", precision=np.int64(1))[0] == 1.0
    for bad in (True, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="positive finite number"):
            pick_scale([0.0, 1.0], "continuous", precision=bad)


def test_a_step_the_user_chose_that_cannot_fit_is_an_error():
    with pytest.raises(ValueError, match="Choose a step of at least 0.2"):
        pick_scale([-430.0, 8849.0], "terrain", precision=0.1)


def test_precision_must_be_auto_or_a_positive_number():
    with pytest.raises(ValueError, match="positive finite number"):
        pick_scale([1.0, 2.0], "continuous", precision=0)
    with pytest.raises(ValueError, match="positive finite number"):
        pick_scale([1.0, 2.0], "continuous", precision="fine")


def test_no_data_at_all_still_gives_a_valid_scale():
    assert pick_scale([float("nan")], "terrain") == (0.1, 0.0)
    assert pick_scale([float("nan")], "continuous") == (1.0, 0.0)
    assert pick_scale([float("nan")], "continuous", precision=0.5) == (0.5, 0.0)


def test_a_constant_layer_gets_a_valid_scale():
    scale, offset = pick_scale([7.0, 7.0], "continuous")
    assert scale == 1.0
    assert unpack(pack([7.0], scale, offset), scale, offset).tolist() == [7.0]


def test_scale_and_offset_round_trip_real_data_within_half_a_step():
    random = np.random.default_rng(seed=3)
    depths = random.uniform(0.0, 4.8, size=10_000)
    scale, offset = pick_scale(depths, "continuous")
    restored = unpack(pack(depths, scale, offset), scale, offset)
    assert np.max(np.abs(restored - depths)) <= scale / 2 + 1e-12


def test_categorical_codes_are_stored_exactly():
    classes = np.array([11.0, 41.0, 42.0, 95.0])
    scale, offset = pick_scale(classes, "categorical")
    assert (scale, offset) == (1.0, 0.0)
    assert unpack(pack(classes, scale, offset), scale, offset).tolist() == classes.tolist()


def test_large_categorical_codes_are_shifted_to_fit_and_still_exact():
    classes = np.array([60_000.0, 60_007.0])
    scale, offset = pick_scale(classes, "categorical")
    assert scale == 1.0
    assert unpack(pack(classes, scale, offset), scale, offset).tolist() == classes.tolist()


def test_categorical_layers_refuse_fractions_too_many_codes_and_other_steps():
    with pytest.raises(ValueError, match="whole-number"):
        pick_scale([1.0, 2.5], "categorical")
    with pytest.raises(ValueError, match="distinct codes"):
        pick_scale([0.0, 70_000.0], "categorical")
    with pytest.raises(ValueError, match="stored exactly"):
        pick_scale([1.0, 2.0], "categorical", precision=2)
    assert pick_scale([1.0, 2.0], "categorical", precision=1) == (1.0, 0.0)


@pytest.mark.parametrize("value", [0.5, 0.3, 1.0, 2000.25, -7.125])
def test_a_layer_with_one_value_everywhere_comes_back_exactly(value):
    scale, offset = pick_scale(np.array([value, value]), "continuous")
    assert unpack(pack(np.array([value]), scale, offset), scale, offset)[0] == value
