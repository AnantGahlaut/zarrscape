"""Map kinds: the defaults each kind of layer gets, and how its values are stored.

A layer's *kind* (terrain, continuous, difference, coherence, fraction, phase, categorical) sets how it is mapped onto
the base, how its coarser zoom levels are made, its colours, units and storage precision. Every default can be
overridden per layer (``Store.add_layer(..., resampling=..., coarsen=..., colormap=..., precision=...)``).
"""

import math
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
    if not smallest > 0:
        raise ValueError(f"a step must be positive, got {smallest}")
    power = 10.0 ** math.floor(math.log10(smallest))
    for multiple in (1.0, 2.0, 2.5, 5.0):
        step = round(multiple * power, 15)
        if step >= smallest * (1 - 1e-12):
            return step
    # anything above 5 x the power rounds up to the next power of ten
    return round(10.0 * power, 15)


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
    numbers = np.asarray(values, dtype=np.float64)
    with_data = numbers[np.isfinite(numbers)]
    if precision != "auto" and not (isinstance(precision, int | float) and precision > 0):
        raise ValueError(f'precision must be "auto" or a positive number, got {precision!r}')

    if with_data.size == 0:
        # no data at all: any valid step works
        step = float(precision) if precision != "auto" else (info.step or 1.0)
        return (step, 0.0)

    lowest = float(with_data.min())
    highest = float(with_data.max())
    value_span = highest - lowest

    if kind == "categorical":
        return _categorical_scale(with_data, lowest, highest, precision)

    offset = (lowest + highest) / 2
    if precision != "auto":
        step = float(precision)
        if value_span / step > USABLE_CODES:
            smallest_step = nice_step(value_span / USABLE_CODES)
            raise ValueError(
                f"the data spans {value_span:g} (from {lowest:g} to {highest:g}); a step of {step:g} needs "
                f"{value_span / step:,.0f} int16 codes but only {USABLE_CODES:,} are usable. "
                f"Choose a step of at least {smallest_step:g}."
            )
        return (step, offset)

    finest_fitting = nice_step(value_span / USABLE_CODES) if value_span > 0 else (info.step or 1.0)
    if info.step is None:
        return (finest_fitting, offset)
    if value_span / info.step <= USABLE_CODES:
        return (info.step, offset)
    warnings.warn(
        f"kind {kind!r}: the default step {info.step:g} can't hold a range of {value_span:g} "
        f"(from {lowest:g} to {highest:g}); storing at a step of {finest_fitting:g} instead. "
        f"The precise copy keeps the exact values.",
        UserWarning,
        stacklevel=2,
    )
    return (finest_fitting, offset)


def _categorical_scale(
    with_data: np.ndarray, lowest: float, highest: float, precision: float | str
) -> tuple[float, float]:
    """Categories are stored exactly: step 1, codes shifted only when they don't fit int16 as they are."""
    if precision not in ("auto", 1, 1.0):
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
