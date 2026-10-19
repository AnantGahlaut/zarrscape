"""The base grid of a store: coordinate system, position and size of the cells.

Every layer in a store sits on this grid or on an exact power-of-two multiple of it (same origin), and the viewer
drapes everything on the ground layer drawn on this grid.

Decisions so far:
- The coordinate system is kept as both an EPSG code (when there is one, easy to read) and full WKT text
  (works for any system). pyproj does the conversions. (Anant, 2026-10-19)
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Grid:
    """A north-up grid of square cells.

    Attributes:
        epsg: EPSG code of the coordinate system, or None if it has none.
        wkt: Full WKT text of the coordinate system.
        transform: (cell, 0, x_left, 0, -cell, y_top), the same order as a GeoTIFF affine transform.
        shape: (rows, cols).
    """

    epsg: int | None
    wkt: str
    transform: tuple[float, float, float, float, float, float]
    shape: tuple[int, int]

    # --- to fill in together, one at a time (see PLAN.md, section 3) ---

    @classmethod
    def from_raster(cls, path) -> "Grid":
        """The grid of an existing GeoTIFF."""
        raise NotImplementedError

    @classmethod
    def from_bounds(cls, crs, bounds, cell) -> "Grid":
        """A grid covering bounds (x_min, y_min, x_max, y_max), corners snapped to multiples of the cell size."""
        raise NotImplementedError

    @property
    def cell(self) -> float:
        """Cell size in coordinate units (metres for UTM)."""
        raise NotImplementedError

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """(x_min, y_min, x_max, y_max) of the outer cell edges."""
        raise NotImplementedError

    def level(self, n: int) -> "Grid":
        """The grid of pyramid level n: cells 2**n times bigger, same top-left corner."""
        raise NotImplementedError

    def aligned(self, other: "Grid") -> bool:
        """True if other is this grid or an exact power-of-two coarsening of it (same corner, same CRS)."""
        raise NotImplementedError

    def to_xy(self, rows, cols):
        """Map coordinates of cell centres."""
        raise NotImplementedError

    def to_rowcol(self, x, y):
        """Row and column of the cells containing points (x, y)."""
        raise NotImplementedError

    def to_json(self) -> dict:
        """For the store description."""
        raise NotImplementedError

    @classmethod
    def from_json(cls, d: dict) -> "Grid":
        raise NotImplementedError
