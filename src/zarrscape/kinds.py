"""Map kinds: the defaults each kind of layer gets, and how its values are stored.

A layer's *kind* (terrain, continuous, difference, coherence, fraction, phase, categorical) sets how it is mapped onto
the base, how its coarser zoom levels are made, its colours, units and storage precision. Every default can be
overridden per layer (``Store.add_layer(..., resampling=..., coarsen=..., colormap=..., precision=...)``).
"""

import math
import numbers
import warnings
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from zarrscape.pyramid import MAX_STORED, MIN_STORED

# how many int16 codes a layer may use; a little below the 65,533 available, so rounding never falls off an end
USABLE_CODES = 65_000


@dataclass(frozen=True)
class KindInfo:
    """The defaults of one kind of layer.

    Attributes
    ----------
    name : str
        The kind's name.
    coarsen : str
        How coarser zoom levels are made (see ``zarrscape.pyramid.coarsen``).
    resampling_finer : str
        How a source is mapped onto a base with smaller cells than its own (a rasterio resampling name).
    resampling_coarser : str
        How a source is mapped onto a base with larger cells than its own (a rasterio resampling name, or
        ``"phase-mean"``, which zarrscape does itself).
    colormap : str
        The default colour scale.
    units : str or None
        Default units, when the kind implies them.
    step : float or None
        The default int16 step (``scale``); None = the finest step that fits the data.
    value_range : tuple of float or None
        A fixed colour range (e.g. 0 to 1 for coherence); None = from the data (2nd to 98th percentile).
    """

    name: str
    coarsen: str
    resampling_finer: str
    resampling_coarser: str
    colormap: str
    units: str | None
    step: float | None
    value_range: tuple[float, float] | None


KINDS: dict[str, KindInfo] = {
    "terrain": KindInfo("terrain", "mean", "bilinear", "average", "terrain", "m", 0.1, None),
    "continuous": KindInfo("continuous", "mean", "bilinear", "average", "viridis", None, None, None),
    "difference": KindInfo("difference", "mean", "bilinear", "average", "diverging", None, None, None),
    "coherence": KindInfo("coherence", "mean", "bilinear", "average", "greys", None, 0.0001, (0.0, 1.0)),
    "fraction": KindInfo("fraction", "mean", "bilinear", "average", "greens", None, 0.0001, (0.0, 1.0)),
    # wrapped phase is never interpolated across the +-pi jump: nearest going finer, circular mean going coarser
    "phase": KindInfo("phase", "phase-mean", "nearest", "phase-mean", "cyclic", "rad", 0.0001, (-math.pi, math.pi)),
    "categorical": KindInfo("categorical", "mode", "nearest", "mode", "categorical", None, 1.0, None),
    # several bands (e.g. a satellite image), shown one at a time, as RGB or as a normalised difference (PLAN D29)
    "bands": KindInfo("bands", "mean", "bilinear", "average", "greys", None, None, None),
}


def kind_info(kind: str) -> KindInfo:
    """Look up the defaults of one kind.

    Raises
    ------
    ValueError
        For an unknown kind (often a typo), naming the valid kinds: a wrong kind would give the layer the wrong
        colours and the wrong zoom-level math, so it is never guessed.

    Examples
    --------
    >>> kind_info("terrain").coarsen
    'mean'
    """
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}; choose one of: {', '.join(KINDS)}")
    return KINDS[kind]


def nice_step(smallest: float) -> float:
    """Round a step up to the nearest "round" step: 1, 2, 2.5 or 5 times a power of ten.

    Examples
    --------
    >>> nice_step(0.1428)
    0.2
    >>> nice_step(7.4e-05)
    0.0001
    """
    if not (math.isfinite(smallest) and smallest > 0):
        raise ValueError(f"a step must be a positive finite number, got {smallest}")
    power = 10.0 ** math.floor(math.log10(smallest))
    for multiple in (1.0, 2.0, 2.5, 5.0):
        # 12 significant digits removes floating-point noise (0.30000000000000004) at any size of step
        step = float(f"{multiple * power:.12g}")
        if step >= smallest * (1 - 1e-12):
            return step
    # anything above 5 x the power rounds up to the next power of ten
    return float(f"{10.0 * power:.12g}")


def pick_scale(values: ArrayLike, kind: str, precision: float | str = "auto") -> tuple[float, float]:
    """Choose how a layer's values are stored as int16: the step (``scale``) and the ``offset``.

    ``value = code * scale + offset``. The offset is the middle of the data's range, so the codes are used evenly.

    Parameters
    ----------
    values : array_like
        The layer's values (or a representative sample), NaN = no data.
    kind : str
        The layer's kind; it gives the default step.
    precision : float or "auto", default "auto"
        ``"auto"``: the kind's default step, or the finest round step that fits when the kind has none. If the
        default step can't hold the data's range, the finest round step that can is used, with a warning.
        A number: exactly that step; an error if the data doesn't fit.

    Returns
    -------
    tuple of float
        (scale, offset).

    Raises
    ------
    ValueError
        For an unknown kind, a step that isn't positive, a step the user chose that can't hold the data, or a
        categorical layer with non-integer values or more distinct codes than int16 holds.

    Warns
    -----
    UserWarning
        When the kind's default step can't hold the data and a coarser step is used instead.

    Examples
    --------
    >>> pick_scale([1000.0, 3000.0], "terrain")
    (0.1, 2000.0)
    >>> pick_scale([0.0, 4.8], "continuous")
    (0.0001, 2.4)
    """
    info = kind_info(kind)
    values_array = np.asarray(values, dtype=np.float64)
    with_data = values_array[np.isfinite(values_array)]
    user_step_given = precision != "auto"
    if user_step_given and not _is_positive_finite_number(precision):
        raise ValueError(f'precision must be "auto" or a positive finite number, got {precision!r}')

    if with_data.size == 0:
        # no data at all: any valid step works
        step = _as_float(precision) if user_step_given else (info.step or 1.0)
        return (step, 0.0)

    lowest = float(with_data.min())
    highest = float(with_data.max())
    value_span = highest - lowest
    if not math.isfinite(value_span):
        raise ValueError(f"the data's range ({lowest:g} to {highest:g}) is too large to store")

    if kind == "categorical":
        return _categorical_scale(with_data, lowest, highest, precision)

    # halves first, so huge values can't overflow
    middle = lowest / 2 + highest / 2
    if user_step_given:
        step = _as_float(precision)
        if value_span > USABLE_CODES * step * (1 + 1e-9):
            smallest_step = nice_step(value_span / USABLE_CODES)
            raise ValueError(
                f"the data spans {value_span:g} (from {lowest:g} to {highest:g}); a step of {step:g} needs "
                f"{value_span / step:,.0f} int16 codes but only {USABLE_CODES:,} are usable. "
                f"Choose a step of at least {smallest_step:g}."
            )
        return (step, _offset_on_step(middle, step))

    if value_span == 0:
        # one value everywhere: it becomes the offset, so code 0 gives it back exactly (rounding the offset to the
        # step would turn 0.5 into 0)
        return (info.step or 1.0, middle)
    # never finer than float64 can tell apart at the data's size: finer steps would only store rounding noise
    float_resolution = float(np.spacing(max(abs(lowest), abs(highest))))
    finest_fitting = nice_step(max(value_span / USABLE_CODES, float_resolution))
    if info.step is None:
        return (finest_fitting, _offset_on_step(middle, finest_fitting))
    if value_span <= USABLE_CODES * info.step * (1 + 1e-9):
        return (info.step, _offset_on_step(middle, info.step))
    warnings.warn(
        f"kind {kind!r}: the default step {info.step:g} can't hold a range of {value_span:g} "
        f"(from {lowest:g} to {highest:g}); storing at a step of {finest_fitting:g} instead. "
        f"The precise copy keeps the exact values.",
        UserWarning,
        stacklevel=2,
    )
    return (finest_fitting, _offset_on_step(middle, finest_fitting))


def _offset_on_step(middle: float, step: float) -> float:
    """Put the offset on a multiple of the step, so values that lie on the step come back exactly."""
    return round(middle / step) * step


def _as_float(value: object) -> float:
    """Turn a user's number into a Python float; a NumPy float32 0.01 becomes exactly 0.01, not 0.009999999776."""
    if isinstance(value, np.floating) and value.dtype.itemsize < 8:
        return float(str(value))
    return float(value)  # type: ignore[arg-type]


def _is_positive_finite_number(value: object) -> bool:
    """Accept any real number type (Python or NumPy), but not booleans, infinity, NaN, zero or negatives."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return False
    as_number = float(value)
    return math.isfinite(as_number) and as_number > 0


def _categorical_scale(
    with_data: np.ndarray, lowest: float, highest: float, precision: float | str
) -> tuple[float, float]:
    """Categories are stored exactly: step 1, codes shifted only when they don't fit int16 as they are."""
    if precision != "auto" and not (_is_positive_finite_number(precision) and _as_float(precision) == 1.0):
        raise ValueError(f"categorical layers are stored exactly (step 1); got precision={precision!r}")
    if not np.array_equal(with_data, np.round(with_data)):
        raise ValueError("categorical layers need whole-number class values")
    if highest - lowest > MAX_STORED - MIN_STORED:
        raise ValueError(
            f"categorical values span {highest - lowest:g} codes (from {lowest:g} to {highest:g}); "
            f"int16 holds {MAX_STORED - MIN_STORED:,} distinct codes"
        )
    if lowest >= MIN_STORED and highest <= MAX_STORED:
        return (1.0, 0.0)
    return (1.0, lowest - MIN_STORED)
