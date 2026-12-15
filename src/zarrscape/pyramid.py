"""Pyramid math: coarser zoom levels, int16 packing and colour statistics.

Every layer is stored as a pyramid: level 0 is the finest, and each next level has cells twice as wide, each made
from a 2 x 2 group of finer cells. Values are stored as int16 (``stored * scale + offset = value``) so tiles are small
and the browser decodes them fast.

Everything here works on one block at a time, so a store of any size is built without holding a whole level in
memory: a block at even row and column offsets coarsens to exactly its part of the coarser level.
"""

import math
from collections.abc import Iterator

import numpy as np
from numpy.typing import ArrayLike, NDArray

# int16 codes
NO_DATA = -32768  # a cell with no data
RESERVED = -32767  # never written: the viewer uses it for "tile not loaded yet"
MIN_STORED = -32766  # the smallest code a value can have
MAX_STORED = 32767  # the largest code a value can have

COARSEN_METHODS = ("mean", "median", "min", "max", "mode", "nearest", "phase-mean")

TILE_SIZE = 256  # cells per tile side: the unit the viewer fetches
# coarsen this many output rows at a time, so the temporary arrays for a 16,384-cell block stay small
STRIP_ROWS = 256


def coarsen(block: ArrayLike, how: str, factor: int = 2) -> NDArray[np.float64]:
    """Make one coarser block: every ``factor`` x ``factor`` group of cells becomes one cell.

    No-data cells (NaN) are ignored; a group with no data at all stays no data. A block whose rows or columns aren't
    a multiple of ``factor`` gets part groups at its edge, made from the cells that exist.

    Parameters
    ----------
    block : array_like
        A 2D block of values, NaN = no data.
    how : str
        How a group becomes one value:

        - ``"mean"``, ``"median"``, ``"min"``, ``"max"``: of the cells with data;
        - ``"mode"``: the most common value (for categories); a tie goes to the smaller value;
        - ``"nearest"``: the first cell with data, row by row from the top-left;
        - ``"phase-mean"``: the circular mean of angles in radians, the angle of the mean of exp(i * phase), so
          values either side of the +-pi jump average correctly.
    factor : int, default 2
        Cells per group side: 2 for the usual pyramid, any whole number for an explicit list of levels.

    Returns
    -------
    numpy.ndarray
        float64 block of shape ``(ceil(rows / factor), ceil(cols / factor))``.

    Raises
    ------
    ValueError
        If ``how`` is not one of ``COARSEN_METHODS``, ``factor`` isn't a whole number of 2 or more, ``block`` is not
        2D, or it contains infinity (use NaN for no data).

    Examples
    --------
    >>> coarsen([[1.0, 2.0], [float("nan"), 3.0]], "mean").tolist()
    [[2.0]]
    >>> coarsen([[41, 41], [11, 52]], "mode").tolist()
    [[41.0]]
    >>> coarsen([[1, 2, 3], [4, 5, 6], [7, 8, 9]], "median", factor=3).tolist()
    [[5.0]]
    """
    if how not in COARSEN_METHODS:
        raise ValueError(f"unknown coarsen method {how!r}; choose one of: {', '.join(COARSEN_METHODS)}")
    if isinstance(factor, bool) or not isinstance(factor, int) or factor < 2:
        raise ValueError(f"factor must be a whole number of 2 or more, got {factor!r}")
    values = np.asarray(block)
    if values.ndim != 2:
        raise ValueError(f"coarsen needs a 2D block, got {values.ndim} dimensions")
    result = np.empty((math.ceil(values.shape[0] / factor), math.ceil(values.shape[1] / factor)), dtype=np.float64)
    # groups are independent, so working in strips of rows gives exactly the same answer with small temporaries;
    # bigger groups get fewer rows per strip, so a strip holds about as many cells whatever the factor
    strip_rows = max(1, STRIP_ROWS * 4 // (factor * factor))
    for out_start in range(0, result.shape[0], strip_rows):
        out_stop = min(out_start + strip_rows, result.shape[0])
        strip = np.asarray(values[factor * out_start : factor * out_stop], dtype=np.float64)
        if np.isinf(strip).any():
            raise ValueError("the block contains infinity; use NaN for no data")
        if factor == 2:
            result[out_start:out_stop] = _coarsen_strip(strip, how)
        else:
            result[out_start:out_stop] = _coarsen_strip_by(strip, how, factor)
    return result


def _coarsen_strip_by(values: NDArray[np.float64], how: str, factor: int) -> NDArray[np.float64]:
    """Coarsen one strip of rows by any factor (see :func:`coarsen`); sorts each group, so it suits big groups."""
    groups = _groups(values, factor)
    has_data = np.isfinite(groups)
    cells_with_data = has_data.sum(axis=-1)
    empty = cells_with_data == 0
    if how == "mean":
        result = np.where(has_data, groups, 0.0).sum(axis=-1) / np.maximum(cells_with_data, 1)
    elif how in ("median", "mode"):
        ordered = np.sort(groups, axis=-1)  # no data (NaN) sorts last
        result = _median_of_sorted(ordered, cells_with_data) if how == "median" else _mode_of_sorted(ordered)
    elif how == "min":
        result = np.where(has_data, groups, np.inf).min(axis=-1)
    elif how == "max":
        result = np.where(has_data, groups, -np.inf).max(axis=-1)
    elif how == "nearest":
        first_with_data = np.argmax(has_data, axis=-1)
        result = np.take_along_axis(groups, first_with_data[..., np.newaxis], axis=-1)[..., 0]
    else:
        sine_total = np.where(has_data, np.sin(np.where(has_data, groups, 0.0)), 0.0).sum(axis=-1)
        cosine_total = np.where(has_data, np.cos(np.where(has_data, groups, 0.0)), 0.0).sum(axis=-1)
        result = np.arctan2(sine_total, cosine_total)
    result = np.asarray(result, dtype=np.float64)
    result[empty] = np.nan
    return result


def _groups(values: NDArray[np.float64], factor: int) -> NDArray[np.float64]:
    """Split a 2D block into its ``factor`` x ``factor`` groups: shape (rows / factor, cols / factor, factor ** 2).

    Edges are padded with NaN; each group's cells are in row order from its top-left.
    """
    rows, cols = values.shape
    padded_rows = math.ceil(rows / factor) * factor
    padded_cols = math.ceil(cols / factor) * factor
    padded = np.full((padded_rows, padded_cols), np.nan, dtype=np.float64)
    padded[:rows, :cols] = values
    grouped = padded.reshape(padded_rows // factor, factor, padded_cols // factor, factor)
    return grouped.transpose(0, 2, 1, 3).reshape(padded_rows // factor, padded_cols // factor, factor * factor)


def _median_of_sorted(ordered: NDArray[np.float64], cells_with_data: NDArray[np.int64]) -> NDArray[np.float64]:
    """Find the median of each sorted group's cells with data (they come first)."""
    last = ordered.shape[-1] - 1
    lower_middle = np.maximum((cells_with_data - 1) // 2, 0)
    upper_middle = np.minimum(cells_with_data // 2, last)
    lower = np.take_along_axis(ordered, lower_middle[..., np.newaxis], axis=-1)[..., 0]
    upper = np.take_along_axis(ordered, upper_middle[..., np.newaxis], axis=-1)[..., 0]
    median: NDArray[np.float64] = (lower + upper) / 2
    return median


def _mode_of_sorted(ordered: NDArray[np.float64]) -> NDArray[np.float64]:
    """Find the most common value of each sorted group (ties: the smaller value), ignoring no data (sorted last).

    In a sorted group equal values sit together, so each value's count is the length of its run.
    """
    size = ordered.shape[-1]
    positions = np.arange(size)
    starts_run = np.ones(ordered.shape, dtype=bool)
    starts_run[..., 1:] = ordered[..., 1:] != ordered[..., :-1]
    ends_run = np.ones(ordered.shape, dtype=bool)
    ends_run[..., :-1] = starts_run[..., 1:]
    run_start = np.maximum.accumulate(np.where(starts_run, positions, 0), axis=-1)
    run_end = np.flip(np.minimum.accumulate(np.flip(np.where(ends_run, positions, size), axis=-1), axis=-1), axis=-1)
    run_length = np.where(np.isfinite(ordered), run_end - run_start + 1, 0)
    # argmax picks the first of the longest runs: the smallest of the most common values
    most_common = np.argmax(run_length, axis=-1)
    mode: NDArray[np.float64] = np.take_along_axis(ordered, most_common[..., np.newaxis], axis=-1)[..., 0]
    return mode


def _coarsen_strip(values: NDArray[np.float64], how: str) -> NDArray[np.float64]:
    """Coarsen one strip of rows (see :func:`coarsen`)."""
    groups = _groups_of_four(values)
    has_data = np.isfinite(groups)
    cells_with_data = has_data.sum(axis=-1, dtype=np.uint8)
    empty = cells_with_data == 0

    if how == "mean":
        totals = np.where(has_data, groups, 0.0).sum(axis=-1)
        result = totals / np.maximum(cells_with_data, 1)
    elif how == "median":
        result = _median_of_four(groups, cells_with_data)
    elif how == "min":
        result = np.where(has_data, groups, np.inf).min(axis=-1)
    elif how == "max":
        result = np.where(has_data, groups, -np.inf).max(axis=-1)
    elif how == "nearest":
        first_with_data = np.argmax(has_data, axis=-1)
        result = np.take_along_axis(groups, first_with_data[..., np.newaxis], axis=-1)[..., 0]
    elif how == "mode":
        result = _mode_of_four(groups, has_data)
    else:
        sine_total = np.where(has_data, np.sin(np.where(has_data, groups, 0.0)), 0.0).sum(axis=-1)
        cosine_total = np.where(has_data, np.cos(np.where(has_data, groups, 0.0)), 0.0).sum(axis=-1)
        result = np.arctan2(sine_total, cosine_total)

    result = np.asarray(result, dtype=np.float64)
    result[empty] = np.nan
    return result


def _groups_of_four(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Split a 2D block into its 2 x 2 groups: shape (rows / 2, cols / 2, 4), padded with NaN at odd edges.

    The 4 cells of a group are in the order top-left, top-right, bottom-left, bottom-right.
    """
    rows, cols = values.shape
    padded = np.full((rows + rows % 2, cols + cols % 2), np.nan, dtype=np.float64)
    padded[:rows, :cols] = values
    grouped = padded.reshape(padded.shape[0] // 2, 2, padded.shape[1] // 2, 2)
    return grouped.transpose(0, 2, 1, 3).reshape(padded.shape[0] // 2, padded.shape[1] // 2, 4)


def _median_of_four(groups: NDArray[np.float64], cells_with_data: NDArray[np.uint8]) -> NDArray[np.float64]:
    """Find the median of each group's cells with data: sort the 4 values (no data sorts last) and take the middle."""
    ordered = np.sort(groups, axis=-1)
    count = cells_with_data.astype(np.int64)
    lower_middle = np.maximum((count - 1) // 2, 0)
    upper_middle = np.minimum(count // 2, 3)
    lower = np.take_along_axis(ordered, lower_middle[..., np.newaxis], axis=-1)[..., 0]
    upper = np.take_along_axis(ordered, upper_middle[..., np.newaxis], axis=-1)[..., 0]
    median: NDArray[np.float64] = (lower + upper) / 2
    return median


def _mode_of_four(groups: NDArray[np.float64], has_data: NDArray[np.bool_]) -> NDArray[np.float64]:
    """Find the most common value of each group of 4 (ties: the smaller value), ignoring no-data."""
    # how many cells of its group each cell's value appears in (NaN never equals anything, so it counts 0)
    appearances = (groups[..., :, np.newaxis] == groups[..., np.newaxis, :]).sum(axis=-1, dtype=np.uint8)
    most_appearances = appearances.max(axis=-1, keepdims=True)
    is_candidate = has_data & (appearances == most_appearances)
    mode: NDArray[np.float64] = np.where(is_candidate, groups, np.inf).min(axis=-1)
    return mode


def coarser_shape(shape: tuple[int, int]) -> tuple[int, int]:
    """Give the shape of the next coarser level.

    Examples
    --------
    >>> coarser_shape((5515, 5059))
    (2758, 2530)
    """
    rows, cols = shape
    return (math.ceil(rows / 2), math.ceil(cols / 2))


def level_shapes(shape: tuple[int, int]) -> list[tuple[int, int]]:
    """List the shape of every pyramid level, from ``shape`` down to the first level that fits in one tile.

    Parameters
    ----------
    shape : tuple of int
        (rows, cols) of level 0.

    Returns
    -------
    list of tuple of int
        One (rows, cols) per level; the last one fits in one 256 x 256 tile.

    Examples
    --------
    >>> level_shapes((1000, 600))
    [(1000, 600), (500, 300), (250, 150)]
    """
    shapes = [shape]
    while max(shapes[-1]) > TILE_SIZE:
        shapes.append(coarser_shape(shapes[-1]))
    return shapes


def blocks(shape: tuple[int, int], block_size: int) -> Iterator[tuple[slice, slice]]:
    """Walk a level in square blocks: yields (row slice, column slice) pairs, row by row.

    ``block_size`` must be even, so every block starts at an even row and column and coarsens to exactly its own
    part of the coarser level.

    Raises
    ------
    ValueError
        If ``block_size`` is not a positive even number.

    Examples
    --------
    >>> [(rows.start, cols.start) for rows, cols in blocks((5, 3), 4)]
    [(0, 0), (4, 0)]
    """
    if block_size <= 0 or block_size % 2:
        raise ValueError(f"block_size must be a positive even number, got {block_size}")
    rows, cols = shape
    for row_start in range(0, rows, block_size):
        for col_start in range(0, cols, block_size):
            yield (
                slice(row_start, min(row_start + block_size, rows)),
                slice(col_start, min(col_start + block_size, cols)),
            )


def pack(values: ArrayLike, scale: float, offset: float) -> NDArray[np.int16]:
    """Turn values into int16 codes: ``code = round((value - offset) / scale)``, no data = -32768.

    Values are never clipped: a value that doesn't fit is an error, so a map is never silently wrong.

    Parameters
    ----------
    values : array_like
        Values, NaN = no data.
    scale, offset : float
        ``value = code * scale + offset``; ``scale`` must be positive.

    Returns
    -------
    numpy.ndarray
        int16 codes; -32767 is never used (the viewer reserves it).

    Raises
    ------
    ValueError
        If ``scale`` isn't a positive finite number, ``offset`` isn't finite, any value is infinite, or any value
        falls outside the int16 codes.

    Examples
    --------
    >>> pack([1.2345, float("nan")], scale=0.0001, offset=0.0).tolist()
    [12345, -32768]
    """
    _check_scale_and_offset(scale, offset)
    numbers = np.asarray(values, dtype=np.float64)
    if np.isinf(numbers).any():
        raise ValueError("values contain infinity; use NaN for no data")
    no_data = np.isnan(numbers)
    if no_data.all():
        return np.full(numbers.shape, NO_DATA, dtype=np.int16)
    # one working copy, changed in place (NaN stays NaN and never counts as outside)
    rounded = np.subtract(numbers, offset, out=np.empty_like(numbers))  # an array even for a single value
    rounded /= scale
    np.round(rounded, out=rounded)
    outside = (rounded < MIN_STORED) | (rounded > MAX_STORED)
    if outside.any():
        raise ValueError(
            f"{int(outside.sum())} values don't fit int16 with scale={scale} and offset={offset} "
            f"(data from {float(np.nanmin(numbers))} to {float(np.nanmax(numbers))}); choose a larger step"
        )
    rounded[no_data] = NO_DATA
    return rounded.astype(np.int16)


def unpack(codes: ArrayLike, scale: float, offset: float) -> NDArray[np.float64]:
    """Turn int16 codes back into values: ``value = code * scale + offset``; -32768 and -32767 become NaN.

    Examples
    --------
    >>> unpack([3, -32768], scale=0.5, offset=1.0).tolist()
    [2.5, nan]
    """
    _check_scale_and_offset(scale, offset)
    stored = np.asarray(codes, dtype=np.int16)
    values = stored.astype(np.float64) * scale + offset
    values[(stored == NO_DATA) | (stored == RESERVED)] = np.nan
    return values


def _check_scale_and_offset(scale: float, offset: float) -> None:
    """Refuse a scale or offset that would turn every value into garbage (NaN, infinity, zero or a negative step)."""
    if not (math.isfinite(scale) and scale > 0):
        raise ValueError(f"scale must be a positive finite number, got {scale}")
    if not math.isfinite(offset):
        raise ValueError(f"offset must be a finite number, got {offset}")


def stats(values: ArrayLike) -> dict[str, float | None]:
    """Summarise a layer for the viewer.

    The 2nd and 98th percentiles are the default colour range; also the min, max and the fraction of cells with
    data.

    Values are ``None`` when there is no data at all.

    Examples
    --------
    >>> stats([0.0, 1.0, 2.0, float("nan")])["valid_fraction"]
    0.75
    """
    numbers = np.asarray(values, dtype=np.float64)
    with_data = numbers[np.isfinite(numbers)]
    valid_fraction = float(with_data.size / numbers.size) if numbers.size else 0.0
    if with_data.size == 0:
        return {"p2": None, "p98": None, "min": None, "max": None, "valid_fraction": valid_fraction}
    return {
        "p2": float(np.percentile(with_data, 2)),
        "p98": float(np.percentile(with_data, 98)),
        "min": float(with_data.min()),
        "max": float(with_data.max()),
        "valid_fraction": valid_fraction,
    }
