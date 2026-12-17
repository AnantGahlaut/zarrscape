"""The grid: where a map's cells sit on Earth.

A grid is a coordinate reference system (CRS), an affine transform (the top-left corner and the cell size) and a
shape (rows, cols); no pixel values. The base's grid is the store's grid: every layer lines up with it, at the same
cells or at a whole-number multiple (or fraction) of them, with the same top-left corner.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from numpy.typing import ArrayLike, NDArray
from pyproj import CRS

Transform = tuple[float, float, float, float, float, float]

# two grids line up when their corners agree to within this share of a cell (floating-point noise only)
ALIGNMENT_TOLERANCE = 1e-6


@dataclass(frozen=True, init=False)
class Grid:
    """Where a map's cells sit: a CRS, a north-up affine transform and a shape.

    Parameters
    ----------
    crs : pyproj.CRS, int or str
        The coordinate reference system: a ``pyproj.CRS``, an EPSG code (``32611``), ``"EPSG:32611"`` or WKT.
    transform : tuple of 6 float
        The affine transform ``(a, b, c, d, e, f)`` in rasterio's order: ``x = a * col + c``, ``y = e * row + f``.
        ``a`` is the cell width, ``-e`` the cell height and ``(c, f)`` the top-left corner. Only north-up grids:
        ``b = d = 0``, ``a > 0`` and ``e < 0``.
    shape : tuple of int
        (rows, cols).

    Raises
    ------
    ValueError
        For a rotated, sheared or upside-down transform, or a shape that isn't two positive whole numbers.

    Examples
    --------
    >>> banner = Grid(6340, (3.0, 0.0, 637332.5, 0.0, -3.0, 4911543.0), (5515, 5059))
    >>> banner.cell
    (3.0, 3.0)
    >>> banner.bounds
    (637332.5, 4894998.0, 652509.5, 4911543.0)
    """

    crs: CRS
    transform: Transform
    shape: tuple[int, int]

    def __init__(self, crs: CRS | int | str, transform: Sequence[float], shape: Sequence[int]) -> None:
        """Check the inputs and store them in their canonical types."""
        canonical_crs = crs if isinstance(crs, CRS) else CRS.from_user_input(crs)
        if not (canonical_crs.is_projected or canonical_crs.is_geographic):
            raise ValueError(f"a grid needs a projected or geographic CRS, got {canonical_crs.name!r}")
        if len(transform) not in (6, 9) or (len(transform) == 9 and tuple(transform[6:]) != (0, 0, 1)):
            raise ValueError(
                "transform needs the 6 numbers (a, b, c, d, e, f), or an affine's 9 ending in (0, 0, 1); "
                f"got {transform}"
            )
        a, b, c, d, e, f = (float(number) for number in transform[:6])
        if not all(math.isfinite(number) for number in (a, b, c, d, e, f)):
            raise ValueError(f"transform numbers must be finite, got {(a, b, c, d, e, f)}")
        if b != 0 or d != 0:
            raise ValueError("rotated or sheared grids aren't supported; reproject the data onto a north-up grid")
        if not (a > 0 and e < 0):
            raise ValueError(
                f"only north-up grids are supported (cell width > 0 and cell height < 0); got a={a}, e={e}. "
                "Reproject the data onto a north-up grid."
            )
        if len(shape) != 2:
            raise ValueError(f"shape must be (rows, cols), got {tuple(shape)}")
        rows, cols = shape
        if int(rows) != rows or int(cols) != cols or rows <= 0 or cols <= 0:
            raise ValueError(f"shape must be two positive whole numbers (rows, cols), got {tuple(shape)}")
        # a frozen dataclass: fields are set once, here
        object.__setattr__(self, "crs", canonical_crs)
        object.__setattr__(self, "transform", (a, b, c, d, e, f))
        object.__setattr__(self, "shape", (int(rows), int(cols)))

    def __hash__(self) -> int:
        """Hash consistently with ``==``: equal grids have equal transforms and shapes (CRSs compare by meaning)."""
        return hash((self.transform, self.shape))

    @classmethod
    def from_raster(cls, path: str | Path) -> "Grid":
        """Read the grid of any file GDAL opens (GeoTIFF, COG, NetCDF, .img, a URL, ...) without reading its pixels.

        Raises
        ------
        ValueError
            If the file has no coordinate reference system.

        Examples
        --------
        >>> grid = Grid.from_raster("dem.tif")  # doctest: +SKIP
        >>> grid.cell, grid.shape  # doctest: +SKIP
        ((3.0, 3.0), (5515, 5059))
        """
        with rasterio.open(path) as source:
            if source.crs is None:
                raise ValueError(f"{path} has no coordinate reference system; give the grid by hand with Grid(...)")
            crs = CRS.from_wkt(source.crs.to_wkt())
            transform = [float(number) for number in tuple(source.transform)[:6]]
            shape = (int(source.height), int(source.width))
        return cls(crs, transform, shape)

    @classmethod
    def from_bounds(cls, crs: CRS | int | str, bounds: tuple[float, float, float, float], cell: float) -> "Grid":
        """Make a grid that covers ``bounds`` with square cells, its corners snapped outward to whole cells.

        Parameters
        ----------
        crs : pyproj.CRS, int or str
            The coordinate reference system of ``bounds`` and of the grid.
        bounds : tuple of float
            (xmin, ymin, xmax, ymax).
        cell : float
            The cell size, in the CRS's units.

        Raises
        ------
        ValueError
            If ``cell`` isn't positive or ``bounds`` is empty.

        Examples
        --------
        >>> grid = Grid.from_bounds(32611, (637331.0, 4900001.0, 650000.5, 4911543.0), cell=10.0)
        >>> grid.bounds
        (637330.0, 4900000.0, 650010.0, 4911550.0)
        >>> grid.shape
        (1155, 1268)
        """
        if not cell > 0:
            raise ValueError(f"cell must be positive, got {cell}")
        xmin, ymin, xmax, ymax = bounds
        if not (xmax > xmin and ymax > ymin):
            raise ValueError(f"bounds must have xmax > xmin and ymax > ymin, got {bounds}")
        # snap outward to whole cells; a corner already on a whole cell (to within floating-point noise) stays put
        left_cells = _snap_to_cells(xmin, cell, rounding=math.floor)
        bottom_cells = _snap_to_cells(ymin, cell, rounding=math.floor)
        right_cells = _snap_to_cells(xmax, cell, rounding=math.ceil)
        top_cells = _snap_to_cells(ymax, cell, rounding=math.ceil)
        cols = right_cells - left_cells
        rows = top_cells - bottom_cells
        left = left_cells * cell
        top = top_cells * cell
        return cls(crs, (cell, 0.0, left, 0.0, -cell, top), (rows, cols))

    @staticmethod
    def utm_crs(lon: float, lat: float) -> CRS:
        """Find the standard WGS 84 UTM zone (6 degrees wide) of a point, north or south of the equator.

        Raises
        ------
        ValueError
            For a longitude outside -180 to 180, or a latitude outside UTM's 80 S to 84 N (there, choose a polar CRS
            such as EPSG:3413 or EPSG:3031).

        Examples
        --------
        >>> Grid.utm_crs(-115.2, 44.3).to_epsg()
        32611
        >>> Grid.utm_crs(-70.6, -33.4).to_epsg()
        32719
        """
        if not -180 <= lon <= 180:
            raise ValueError(f"longitude {lon} is outside -180 to 180")
        if not -80 <= lat <= 84:
            raise ValueError(
                f"({lon}, {lat}) is outside the UTM zones (latitudes -80 to 84); "
                "choose a polar CRS such as EPSG:3413 (north) or EPSG:3031 (south)"
            )
        # zone 1 starts at 180 W; 180 E itself belongs to zone 60
        zone = min(int((lon + 180) // 6) + 1, 60)
        first_code = 32600 if lat >= 0 else 32700
        return CRS.from_epsg(first_code + zone)

    @property
    def cell(self) -> tuple[float, float]:
        """The cell size (width, height), both positive, in the CRS's units."""
        return (self.transform[0], -self.transform[4])

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """The area the grid covers: (xmin, ymin, xmax, ymax)."""
        width, height = self.cell
        rows, cols = self.shape
        left = self.transform[2]
        top = self.transform[5]
        return (left, top - height * rows, left + width * cols, top)

    @property
    def is_geographic(self) -> bool:
        """True for latitude / longitude grids (in degrees)."""
        return bool(self.crs.is_geographic)

    @property
    def metres_per_unit(self) -> float | None:
        """How many metres one CRS unit is: 1.0 for metres, 0.3048 for feet; None for degrees."""
        if self.is_geographic:
            return None
        return float(self.crs.axis_info[0].unit_conversion_factor)

    def scaled(self, factor: int | Fraction) -> "Grid":
        """Make the grid with the same top-left corner and cells ``factor`` times as wide.

        ``factor`` 2 makes cells twice as wide (half the rows and columns, rounded up); ``Fraction(1, 2)`` makes
        them half as wide (twice the rows and columns).

        Raises
        ------
        ValueError
            Unless ``factor`` is a positive whole number or 1 / a whole number (only those keep tiles lined up).

        Examples
        --------
        >>> banner = Grid(6340, (3.0, 0.0, 637332.5, 0.0, -3.0, 4911543.0), (5515, 5059))
        >>> banner.scaled(2).shape
        (2758, 2530)
        >>> banner.scaled(Fraction(1, 3)).cell
        (1.0, 1.0)
        """
        ratio = Fraction(factor)
        if ratio <= 0 or (ratio.denominator != 1 and ratio.numerator != 1):
            raise ValueError(f"factor must be a positive whole number or 1 / a whole number, got {factor}")
        a, _, c, _, e, f = self.transform
        rows, cols = self.shape
        new_shape = (math.ceil(Fraction(rows) / ratio), math.ceil(Fraction(cols) / ratio))
        return Grid(self.crs, (a * float(ratio), 0.0, c, 0.0, e * float(ratio), f), new_shape)

    def level(self, n: int) -> "Grid":
        """Make the grid of pyramid level ``n``: cells ``2 ** n`` times as wide.

        Raises
        ------
        ValueError
            If ``n`` is negative.

        Examples
        --------
        >>> grid = Grid(32611, (10.0, 0.0, 600000.0, 0.0, -10.0, 5000000.0), (100, 90))
        >>> grid.level(1).cell, grid.level(1).shape
        ((20.0, 20.0), (50, 45))
        """
        if n < 0:
            raise ValueError(f"levels start at 0, got {n}")
        return self.scaled(2**n)

    def factor_to(self, other: "Grid") -> Fraction:
        """Give the factor between this grid's cells and ``other``'s.

        ``other``'s cells line up with ``self.scaled(factor)``'s cells; the shapes may differ (a layer may cover only
        part of the base, checked by the store).

        Raises
        ------
        ValueError
            If the grids don't line up (different CRS, different corner, or a cell ratio that isn't a whole number or
            1 / a whole number), saying which.

        Examples
        --------
        >>> base = Grid(32611, (3.0, 0.0, 600000.0, 0.0, -3.0, 5000000.0), (100, 100))
        >>> base.factor_to(base.scaled(5))
        Fraction(5, 1)
        """
        if not self.crs.equals(other.crs, ignore_axis_order=True):
            raise ValueError("the grids have different coordinate reference systems")
        tolerance = ALIGNMENT_TOLERANCE * min(*self.cell, *other.cell)
        if (
            abs(self.transform[2] - other.transform[2]) > tolerance
            or abs(self.transform[5] - other.transform[5]) > tolerance
        ):
            raise ValueError(
                f"the grids have different top-left corners: ({self.transform[2]}, {self.transform[5]}) and "
                f"({other.transform[2]}, {other.transform[5]})"
            )
        width_ratio = other.cell[0] / self.cell[0]
        height_ratio = other.cell[1] / self.cell[1]
        factor = _whole_or_inverse_whole(width_ratio)
        if factor is None or _whole_or_inverse_whole(height_ratio) != factor:
            raise ValueError(
                f"the cell sizes {self.cell} and {other.cell} aren't a whole number (or 1 / a whole number) apart"
            )
        # a tiny ratio error grows across many cells: the far corners must still agree to within the tolerance
        expected_width = self.cell[0] * float(factor)
        expected_height = self.cell[1] * float(factor)
        far_corner_gap = max(
            abs(other.cell[0] - expected_width) * other.shape[1],
            abs(other.cell[1] - expected_height) * other.shape[0],
        )
        if far_corner_gap > tolerance:
            raise ValueError(
                f"the cell sizes {self.cell} and {other.cell} are nearly but not exactly {factor} apart: the grids "
                f"drift {far_corner_gap:g} apart by their far corner"
            )
        return factor

    def aligned(self, other: "Grid") -> bool:
        """Check whether ``other`` lines up with this grid.

        Lining up means the same CRS and top-left corner, with cells a whole number (or 1 / a whole number) of times
        as wide.

        Examples
        --------
        >>> base = Grid(32611, (3.0, 0.0, 600000.0, 0.0, -3.0, 5000000.0), (100, 100))
        >>> base.aligned(base.scaled(5)), base.aligned(Grid(32611, (4.5, 0.0, 600000.0, 0.0, -4.5, 5000000.0), (9, 9)))
        (True, False)
        """
        try:
            self.factor_to(other)
        except ValueError:
            return False
        return True

    def to_xy(self, rows: ArrayLike, cols: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Give the map coordinates of cell centres.

        Examples
        --------
        >>> grid = Grid(32611, (10.0, 0.0, 600000.0, 0.0, -10.0, 5000000.0), (5, 5))
        >>> [value.tolist() for value in grid.to_xy([0], [2])]
        [[600025.0], [4999995.0]]
        """
        a, _, c, _, e, f = self.transform
        x = c + a * (np.asarray(cols, dtype=np.float64) + 0.5)
        y = f + e * (np.asarray(rows, dtype=np.float64) + 0.5)
        return (x, y)

    def to_rowcol(self, x: ArrayLike, y: ArrayLike) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        """Give the (row, col) of the cell each point falls in; points outside give rows / cols outside the shape.

        Examples
        --------
        >>> grid = Grid(32611, (10.0, 0.0, 600000.0, 0.0, -10.0, 5000000.0), (5, 5))
        >>> [value.tolist() for value in grid.to_rowcol([600025.0, 599995.0], [4999995.0, 4999995.0])]
        [[0, 0], [2, -1]]
        """
        a, _, c, _, e, f = self.transform
        cols = np.floor((np.asarray(x, dtype=np.float64) - c) / a).astype(np.int64)
        rows = np.floor((np.asarray(y, dtype=np.float64) - f) / e).astype(np.int64)
        return (rows, cols)

    def contains(self, x: ArrayLike, y: ArrayLike) -> NDArray[np.bool_]:
        """Check which points fall inside the grid.

        Examples
        --------
        >>> grid = Grid(32611, (10.0, 0.0, 600000.0, 0.0, -10.0, 5000000.0), (5, 5))
        >>> grid.contains([600025.0, 599995.0], [4999995.0, 4999995.0]).tolist()
        [True, False]
        """
        rows, cols = self.to_rowcol(x, y)
        inside: NDArray[np.bool_] = (rows >= 0) & (rows < self.shape[0]) & (cols >= 0) & (cols < self.shape[1])
        return inside

    def to_json(self) -> dict[str, Any]:
        """Describe the grid for ``zarrscape.json``: ``{"crs_wkt", "epsg", "transform", "shape"}``.

        ``epsg`` is given only for an exact match (for people and other tools); the WKT is what rebuilds the CRS.

        Examples
        --------
        >>> grid = Grid(32611, (10.0, 0.0, 600000.0, 0.0, -10.0, 5000000.0), (100, 90))
        >>> description = grid.to_json()
        >>> description["epsg"], description["shape"]
        (32611, [100, 90])
        """
        return {
            "crs_wkt": self.crs.to_wkt(),
            "epsg": self.crs.to_epsg(min_confidence=100),
            "transform": list(self.transform),
            "shape": list(self.shape),
        }

    @classmethod
    def from_json(cls, description: dict[str, Any]) -> "Grid":
        """Rebuild a grid from :meth:`to_json`'s description (from the WKT, so the CRS comes back exactly).

        Examples
        --------
        >>> grid = Grid(32611, (10.0, 0.0, 600000.0, 0.0, -10.0, 5000000.0), (100, 90))
        >>> Grid.from_json(grid.to_json()) == grid
        True
        """
        crs = CRS.from_wkt(description["crs_wkt"])
        transform = [float(number) for number in description["transform"]]
        rows, cols = description["shape"]
        return cls(crs, transform, (int(rows), int(cols)))


def _whole_or_inverse_whole(ratio: float) -> Fraction | None:
    """Give the ratio as a whole number or 1 / a whole number, when it is one (to within floating-point noise)."""
    if ratio >= 1:
        whole = round(ratio)
        return Fraction(whole) if abs(ratio - whole) <= ALIGNMENT_TOLERANCE * whole else None
    whole = round(1 / ratio)
    return Fraction(1, whole) if abs(1 / ratio - whole) <= ALIGNMENT_TOLERANCE * whole else None


def _snap_to_cells(value: float, cell: float, rounding: Any) -> int:
    """Give ``value`` in whole cells.

    A value on a whole cell (to within floating-point noise) stays there; others are rounded with ``rounding``
    (``math.floor`` or ``math.ceil``).
    """
    in_cells = value / cell
    nearest = round(in_cells)
    if abs(in_cells - nearest) <= ALIGNMENT_TOLERANCE:
        return int(nearest)
    return int(rounding(in_cells))
