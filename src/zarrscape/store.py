"""The store: a folder of layers on one base grid, each a pyramid of int16 tiles, written as Zarr v3 with sharding.

Layout (see ``docs/format.md`` and TASKS.md A3)::

    site.zarr/
      zarr.json            the root group, with Zarr's consolidated metadata
      zarrscape.json       everything the viewer needs, in one small file
      base/                the main map: levels 0, 1, ... (int16) and precise/ (full precision, level 0)
      <key>/ or <key>@<date>/
      _build/<key>/        only while a layer is being built: progress, settings and temporary levels

Layers are built by parallel workers. Each worker owns whole shards (so no two workers ever write the same shard
file) and works through its shard in pieces of ``PIECE_SIZE`` x ``PIECE_SIZE`` cells, so memory stays bounded
whatever the layer's size. Coarser levels are made from the full-precision values of the level below (never from
rounded int16 codes). A build that stops part-way resumes where it stopped.
"""

import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import threading
import warnings
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import zarr
from numpy.typing import NDArray
from pyproj import CRS
from zarr.codecs import GzipCodec

from zarrscape.grid import Grid
from zarrscape.kinds import KindInfo, kind_info, pick_scale
from zarrscape.pyramid import COARSEN_METHODS, NO_DATA, TILE_SIZE, coarsen, level_shapes, pack, stats, unpack
from zarrscape.readers import (
    MappedRaster,
    Raster,
    array_raster,
    choose_resampling,
    height_factor,
    open_raster,
    source_cell,
)
from zarrscape.readers import base_grid as choose_base_grid
from zarrscape.readers import layer_grid as choose_layer_grid

FORMAT_VERSION = "0.1"
DESCRIPTION_FILE = "zarrscape.json"
BUILD_FOLDER = "_build"  # unfinished layer builds: progress, settings and temporary full-precision levels
REBUILD_FOLDER = "_rebuild"  # a layer being rebuilt is written here, then swapped in when finished
# the add_layer choices a recipe keeps, and the extra ones of Store.create
LAYER_CHOICES = (
    "kind", "resolution", "resampling", "coarsen", "levels", "classes", "colormap", "range", "date", "band", "nodata",
    "units", "vertical_units", "scale", "offset", "precision", "precise", "label",
)  # fmt: skip
BASE_CHOICES = (
    "base_kind", "crs", "resolution", "bounds", "bounds_crs", "resampling", "band", "nodata", "units",
    "vertical_units", "scale", "offset", "precision", "precise", "label",
)  # fmt: skip
BASE_KEY = "base"
SAMPLE_SIZE = 1_000_000  # cells sampled for the colour statistics (min and max are exact)
PIECE_SIZE = 4096  # a worker reads, packs and writes this many cells per side at a time
BYTES_PER_PIECE_CELL = 40  # a worker's peak memory per cell of its piece (measured: about 32 bytes)
PART_SOURCE_CELLS = 16_777_216  # explicit levels read level 0 in parts of at most this many cells
KEY_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")
DATE_PATTERN = re.compile(r"\d{4}-\d{2}-\d{2}")
# folder names Windows can't use, whatever their case
RESERVED_NAMES = frozenset(
    {
        "con",
        "prn",
        "aux",
        "nul",
        *(f"com{number}" for number in range(1, 10)),
        *(f"lpt{number}" for number in range(1, 10)),
    }
)
# the 20-colour palette for categorical layers without their own colours
CLASS_COLOURS = (
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    "#aec7e8", "#ffbb78", "#98df8a", "#ff9896", "#c5b0d5", "#c49c94", "#f7b6d2", "#c7c7c7", "#dbdb8d", "#9edae5",
)  # fmt: skip


class Values(Protocol):
    """Anything 2D that reads a block when sliced: a NumPy array, a ``zarr.Array``, or a zarrscape reader."""

    @property
    def shape(self) -> tuple[int, ...]:
        """(rows, cols)."""

    @property
    def dtype(self) -> Any:
        """The values' NumPy type."""

    def __getitem__(self, key: Any, /) -> Any:
        """Read the block ``key`` = (rows, cols) as an array."""


ValuesFunction = Callable[[NDArray[np.float64]], NDArray[np.float64]]


class Store:
    """A zarrscape store: a base map and layers on its grid, as Zarr v3 pyramids of int16 tiles.

    Make one with :meth:`create` and open one with :meth:`open`; don't call the constructor directly.

    Examples
    --------
    >>> import numpy as np, tempfile
    >>> grid = Grid(32611, (10.0, 0.0, 600000.0, 0.0, -10.0, 5000000.0), (300, 400))
    >>> folder = tempfile.mkdtemp()
    >>> store = Store.create(folder + "/site.zarr", base=(np.full((300, 400), 2000.0), grid))
    >>> [layer["key"] for layer in store.layers], store.ground
    (['base'], 'base')
    """

    def __init__(self, path: Path, description: dict[str, Any]) -> None:
        """Hold an open store (use :meth:`create` or :meth:`open`)."""
        self._path = path
        self._description = description
        self._grid = Grid.from_json(description["base"]["grid"])

    # ------------------------------------------------------------------ making and opening
    @classmethod
    def create(
        cls,
        path: str | Path,
        base: Any,
        *,
        base_kind: str = "terrain",
        crs: Any = "auto",
        resolution: Any = "native",
        bounds: tuple[float, float, float, float] | None = None,
        bounds_crs: Any = "store",
        resampling: str = "auto",
        band: int = 1,
        nodata: Any = "file",
        units: str | None = "file",
        vertical_units: str = "file",
        scale: float = 1.0,
        offset: float = 0.0,
        title: str | None = None,
        overwrite: bool = False,
        tiles_per_shard: int = 64,
        compression_level: int = 6,
        precision: float | str = "auto",
        precise: bool = True,
        transform: ValuesFunction | None = None,
        label: str | None = None,
        workers: int | None = None,
    ) -> "Store":
        """Make a new store with its base map (PLAN 1b).

        If a store at ``path`` was being created and stopped part-way (no layers yet), calling ``create`` again with
        the same arguments finishes it.

        Parameters
        ----------
        path : str or Path
            The store's folder (by convention ending in ``.zarr``).
        base
            The base map: a path or URL any GDAL driver opens (GeoTIFF, COG, NetCDF, .img, VRT, ...), a Zarr array
            (path or ``zarr.Array``) or 2D xarray ``DataArray`` with a CRS, or ``(array, Grid)``.
        base_kind : str, default "terrain"
            The base's kind. A terrain base becomes the 3D ground.
        crs : default "auto"
            The store's CRS, always projected in metres (PLAN D18): "auto" = the file's own when it is in metres,
            else the local UTM zone (degrees and feet, PLAN D20); "native" = the file's own; or any EPSG code / WKT.
        resolution : default "native"
            The base's cell size: "native" (the file's own; after a reprojection, GDAL's suggestion rounded down to
            1, 2, 2.5 or 5 x 10^n m, PLAN D19), metres, ``"2x"`` (coarser than native) or ``"1/2"`` (finer).
        bounds : (xmin, ymin, xmax, ymax), optional
            Crop to this area, in ``bounds_crs``.
        bounds_crs : default "store"
            The CRS of ``bounds``: "store" (the store's CRS), "lonlat", or any EPSG code / WKT (PLAN D23).
        resampling : str, default "auto"
            How the file is mapped onto the base grid when it moves (section 1c): "auto" (bilinear going finer,
            average going coarser; nearest / mode for categories) or any GDAL method name.
        band : int, default 1
            Which band of a multi-band file.
        nodata : default "file"
            The value meaning "no data": "file" (the file's own), a number, or None (none). NaN always means no data.
        units : str, default "file"
            The values' units (a label): "file" = the file's unit tag, else the kind's. Terrain is always metres.
        vertical_units : str, default "file"
            Terrain only: the height unit ("m", "ft", "us-ft", ...); heights in feet become metres. "file" reads
            the band's unit tag or the vertical CRS; when neither says and the map is in feet, it is an error
            (PLAN D21).
        scale, offset, title, precision, precise, transform, label, workers
            As in :meth:`add_layer`; ``title`` is shown by the viewer.
        overwrite : bool, default False
            Replace an existing zarrscape store (or an empty folder) at ``path``; otherwise that is an error. Any
            other folder is never deleted.
        tiles_per_shard : int, default 64
            Tiles per shard side (a power of two): 64 gives 16,384-cell shards. Smaller shards mean more files.
        compression_level : int, default 6
            gzip level, 1 (fast, larger) to 9 (slow, smaller).

        Returns
        -------
        Store

        Raises
        ------
        ValueError
            For a base without a CRS, a CRS that isn't projected metres, a bad resolution or resampling, an existing
            store without ``overwrite`` (or a folder that isn't a store), a bad ``tiles_per_shard`` or
            ``compression_level``, or the errors of :meth:`add_layer`.
        """
        store_path = Path(path)
        if tiles_per_shard < 1 or tiles_per_shard & (tiles_per_shard - 1):
            raise ValueError(f"tiles_per_shard must be a power of two (1, 2, 4, ..., 64), got {tiles_per_shard}")
        if not 1 <= compression_level <= 9:
            raise ValueError(f"compression_level must be 1 to 9, got {compression_level}")
        raster = open_raster(base, band=band)
        if raster is None:
            raise ValueError(
                "the base needs its place on Earth: a file GDAL opens, (array, Grid), or a Zarr array or xarray "
                "DataArray with a CRS"
            )
        try:
            _set_nodata(raster, nodata)
            base_grid, notes = choose_base_grid(
                raster, crs=crs, resolution=resolution, bounds=bounds, bounds_crs=bounds_crs
            )
            info = kind_info(base_kind)
            method, notes["resampling"] = choose_resampling(
                resampling, info, source_cell(raster, base_grid.crs), base_grid.cell[0]
            )
            mapped = MappedRaster(raster, base_grid, method)
            _check_numbers(scale, offset)
            arguments = {
                "source": _rebuildable(base),
                "base_kind": base_kind,
                "crs": _crs_choice(_plain(crs)),
                "resolution": _plain(resolution),
                "bounds": None if bounds is None else [float(number) for number in bounds],
                "bounds_crs": _crs_choice(_plain(bounds_crs)),
                "resampling": resampling,
                "band": band,
                "nodata": _nodata_choice(nodata),
                "units": units,
                "vertical_units": vertical_units,
                "scale": _plain(scale),
                "offset": _plain(offset),
                "precision": _plain(precision),
                "precise": precise,
                "transform": transform is not None,
                "label": label,
            }
            _check_saveable(arguments)
            description = _unfinished_creation(store_path) if not overwrite else None
            if description is not None:
                # a create that stopped part-way: finish it with the same settings
                if (
                    description["tiles_per_shard"] != tiles_per_shard
                    or description["compression_level"] != compression_level
                    or Grid.from_json(description["base"]["grid"]) != base_grid
                ):
                    raise ValueError(
                        f"{store_path} is an unfinished store made with different settings; pass overwrite=True to "
                        "start over"
                    )
            else:
                if store_path.exists():
                    if not overwrite:
                        raise ValueError(f"{store_path} already exists; pass overwrite=True to replace it")
                    _check_deletable(store_path)
                    shutil.rmtree(store_path)
                zarr.open_group(store_path, mode="w", zarr_format=3)
                description = {
                    "zarrscape_format": FORMAT_VERSION,
                    "build": _new_build(),
                    "title": title,
                    "crs": {"epsg": base_grid.to_json()["epsg"], "wkt": base_grid.to_json()["crs_wkt"]},
                    "base": {
                        "transform": list(base_grid.transform),
                        "shape": list(base_grid.shape),
                        "grid": base_grid.to_json(),
                    },
                    "ground": None,
                    "tile_size": TILE_SIZE,
                    "tiles_per_shard": tiles_per_shard,
                    "compression_level": compression_level,
                    "layers": [],
                }
            store = cls(store_path, description)
            store._write_description()
            store._add(
                BASE_KEY,
                mapped,
                raster=raster,
                kind=base_kind,
                date=None,
                coarsen_method="auto",
                levels="auto",
                classes=None,
                colormap=None,
                colour_range=None,
                units=units,
                vertical_units=vertical_units,
                scale=scale,
                offset=offset,
                precision=precision,
                precise=precise,
                transform=transform,
                label=label or "Base",
                workers=workers,
                resume=True,
                restart_hint="pass overwrite=True to start over",
                notes=notes,
                arguments=arguments,
            )
        finally:
            raster.close()
        if base_kind == "terrain":
            store.set_ground(BASE_KEY)
        return store

    @classmethod
    def open(cls, path: str | Path) -> "Store":
        """Open an existing store.

        Raises
        ------
        ValueError
            If ``path`` has no ``zarrscape.json`` or its format version isn't one this zarrscape reads.
        """
        store_path = Path(path)
        description_path = store_path / DESCRIPTION_FILE
        if not description_path.is_file():
            raise ValueError(f"{store_path} is not a zarrscape store (no {DESCRIPTION_FILE})")
        description = json.loads(description_path.read_text(encoding="utf-8"))
        if description.get("zarrscape_format") != FORMAT_VERSION:
            raise ValueError(
                f"{store_path} uses store format {description.get('zarrscape_format')!r}; this zarrscape reads "
                f"{FORMAT_VERSION!r}"
            )
        return cls(store_path, description)

    # ------------------------------------------------------------------ what's in it
    @property
    def path(self) -> Path:
        """The store's folder."""
        return self._path

    @property
    def grid(self) -> Grid:
        """The base grid: every layer lines up with it."""
        return self._grid

    @property
    def title(self) -> str | None:
        """The store's title (shown by the viewer)."""
        title: str | None = self._description["title"]
        return title

    @property
    def ground(self) -> str | None:
        """The key of the layer the viewer drapes everything on (None = a flat map)."""
        ground: str | None = self._description["ground"]
        return ground

    @property
    def build(self) -> str:
        """The build number, new after every change (the viewer puts it in every request)."""
        build: str = self._description["build"]
        return build

    @property
    def layers(self) -> list[dict[str, Any]]:
        """The layer descriptions (copies), as in ``zarrscape.json``."""
        layers: list[dict[str, Any]] = json.loads(json.dumps(self._description["layers"]))
        return layers

    def _layer(self, key: str) -> dict[str, Any]:
        """Find a layer's description by its key (``name`` or ``name@YYYY-MM-DD``)."""
        for layer in self._description["layers"]:
            if layer["key"] == key:
                found: dict[str, Any] = layer
                return found
        known = ", ".join(layer["key"] for layer in self._description["layers"])
        raise KeyError(f"no layer {key!r} in {self._path}; the layers are: {known}")

    # ------------------------------------------------------------------ adding layers
    def add_layer(
        self,
        key: str,
        source: Any,
        *,
        kind: str = "continuous",
        resolution: Any = "base",
        resampling: str = "auto",
        coarsen: str = "auto",
        levels: Any = "auto",
        classes: dict[float, tuple[str, str]] | None = None,
        colormap: str | None = None,
        range: tuple[float, float] | None = None,  # the plan's name for it, though it hides Python's range here
        date: str | None = None,
        band: int = 1,
        nodata: Any = "file",
        units: str | None = "file",
        vertical_units: str = "file",
        scale: float = 1.0,
        offset: float = 0.0,
        precision: float | str = "auto",
        precise: bool = True,
        transform: ValuesFunction | None = None,
        label: str | None = None,
        workers: int | None = None,
        resume: bool = True,
    ) -> None:
        """Add a layer on top of the base (PLAN 1b).

        Parameters
        ----------
        key : str
            The layer's name: a letter or digit, then letters, digits, ``_`` and ``-``. Names are compared without
            regard to case (``Snow`` and ``snow`` are the same layer). With a ``date``, it is stored as
            ``key@YYYY-MM-DD``, and layers sharing a name get a date picker in the viewer.
        source
            A path or URL any GDAL driver opens, a Zarr array (path or ``zarr.Array``) or 2D xarray ``DataArray`` with
            a CRS, or ``(array, Grid)``: it is mapped onto the base grid (any CRS, any cells). An array without a
            CRS (NumPy, or a ``zarr.Array`` without one) must already be on the base grid. Everything is read block
            by block.
        kind : str, default "continuous"
            terrain, continuous, difference, coherence, fraction, phase or categorical; it sets the defaults. Phase
            values outside -pi to pi are wrapped into that range (the same angles). Categorical values must be
            whole numbers.
        resolution : default "base"
            The layer's cell size: "base"; "native" (the base's multiple or fraction nearest the source's own);
            metres (the base's cell times or divided by a whole number); ``"2x"`` or ``"1/4"`` of the base.
        resampling : str, default "auto"
            How the source is mapped onto the layer's grid: "auto" (the kind's method for finer or coarser cells), any
            GDAL method name, or "phase-mean". Ignored when the source's cells already are the layer's.
        coarsen : str, default "auto"
            How coarser levels are made (``zarrscape.pyramid.COARSEN_METHODS``); "auto" = the kind's.
        levels : default "auto"
            The pyramid: "auto" (cells twice as wide each level, down to one tile) or a list of cell sizes in metres,
            starting with the layer's own and each a whole multiple of it, e.g. ``[3, 6, 15, 30, 60, 99]``. Each
            listed level is made from level 0's full-precision values by ``coarsen``.
        classes : dict, optional
            Categorical: ``{value: (name, colour)}``; default: the file's colour table and category names, else the
            values found in a 20-colour palette.
        colormap : str, optional
            The colour scale; default: the kind's.
        range : tuple of float, optional
            The colour range; default: the kind's fixed range, else the 2nd to 98th percentile (symmetric about 0
            for differences).
        date : str, optional
            ``YYYY-MM-DD``.
        band : int, default 1
            Which band of a multi-band file.
        nodata : default "file"
            The value meaning "no data": "file" (the source's own), a number, or None (none). For integer values it
            must be a whole number their type can hold. NaN always means no data.
        units : str, default "file"
            The values' units (a label): "file" = the source's unit tag, else the kind's. Terrain is always metres.
        vertical_units : str, default "file"
            Terrain only: the height unit, as in :meth:`create`.
        scale, offset : float
            ``value = source value * scale + offset``, applied after the height unit and before ``transform``.
        precision : float or "auto"
            The int16 step for the display tiles (``zarrscape.kinds.pick_scale``).
        precise : bool, default True
            Keep a full-precision copy of level 0 (PLAN D14): the source's own values and type when nothing changes
            them (an exact copy, or a method that keeps source values), else floats.
        transform : callable, optional
            A function applied to every block of values (after ``scale`` and ``offset``); it isn't saved with the
            store, so a rebuild needs it again.
        label : str, optional
            The name the viewer shows; default: ``key``.
        workers : int, optional
            Threads building at the same time; default: the CPU count - 1, as many as fit in half the memory.
        resume : bool, default True
            Continue a build of this layer that stopped part-way (it must have the same settings, source file and
            values); False starts it over.

        Raises
        ------
        ValueError
            For a bad key or date, a key that exists already (use :meth:`remove_layer` first), a source without a
            CRS that isn't the base's shape, a source that doesn't overlap the base, a bad resolution, resampling,
            coarsen method, nodata or precision, an unknown height unit with a map in feet, values that changed since
            an unfinished build, or the errors of ``zarrscape.kinds.pick_scale``.
        """
        if key.lower() == BASE_KEY:
            raise ValueError(f"{BASE_KEY!r} is the base's key; choose another name")
        self._add_layer(
            key,
            source,
            kind=kind,
            resolution=resolution,
            resampling=resampling,
            coarsen=coarsen,
            levels=levels,
            classes=classes,
            colormap=colormap,
            range=range,
            date=date,
            band=band,
            nodata=nodata,
            units=units,
            vertical_units=vertical_units,
            scale=scale,
            offset=offset,
            precision=precision,
            precise=precise,
            transform=transform,
            label=label,
            workers=workers,
            resume=resume,
            replacing=False,
        )

    def _add_layer(
        self,
        key: str,
        source: Any,
        *,
        kind: str,
        resolution: Any,
        resampling: str,
        coarsen: str,
        levels: Any,
        classes: dict[float, tuple[str, str]] | None,
        colormap: str | None,
        range: tuple[float, float] | None,
        date: str | None,
        band: int,
        nodata: Any,
        units: str | None,
        vertical_units: str,
        scale: float,
        offset: float,
        precision: float | str,
        precise: bool,
        transform: ValuesFunction | None,
        label: str | None,
        workers: int | None,
        resume: bool,
        replacing: bool,
    ) -> None:
        """Open a layer's source, map it onto its grid and build it (see :meth:`add_layer`)."""
        raster = open_raster(source, band=band)
        if raster is None:
            raster = array_raster(_plain_array(source, self._grid), self._grid)
        try:
            _set_nodata(raster, nodata)
            info = kind_info(kind)
            grid, resolution_note = choose_layer_grid(raster, self._grid, resolution=resolution)
            method, resampling_note = choose_resampling(
                resampling, info, source_cell(raster, self._grid.crs), grid.cell[0]
            )
            _check_numbers(scale, offset)
            arguments = {
                "source": _rebuildable(source),
                "kind": kind,
                "resolution": _plain(resolution),
                "resampling": resampling,
                "coarsen": coarsen,
                "levels": levels if isinstance(levels, str) else [float(_plain(cell)) for cell in levels],
                "classes": None
                if classes is None
                else [[float(value), str(name), str(colour)] for value, (name, colour) in classes.items()],
                "colormap": colormap,
                "range": None if range is None else [float(range[0]), float(range[1])],
                "date": date,
                "band": band,
                "nodata": _nodata_choice(nodata),
                "units": units,
                "vertical_units": vertical_units,
                "scale": _plain(scale),
                "offset": _plain(offset),
                "precision": _plain(precision),
                "precise": precise,
                "transform": transform is not None,
                "label": label,
            }
            _check_saveable(arguments)
            self._add(
                key,
                MappedRaster(raster, grid, method),
                raster=raster,
                kind=kind,
                date=date,
                coarsen_method=coarsen,
                levels=levels,
                classes=classes,
                colormap=colormap,
                colour_range=range,
                units=units,
                vertical_units=vertical_units,
                scale=scale,
                offset=offset,
                precision=precision,
                precise=precise,
                transform=transform,
                label=label,
                workers=workers,
                resume=resume,
                restart_hint="pass resume=False to start over",
                notes={"resolution": resolution_note, "resampling": resampling_note},
                arguments=arguments,
                replacing=replacing,
            )
        finally:
            raster.close()

    def _add(
        self,
        name: str,
        values: MappedRaster,
        *,
        raster: Raster,
        kind: str,
        date: str | None,
        coarsen_method: str,
        levels: Any,
        classes: dict[float, tuple[str, str]] | None,
        colormap: str | None,
        colour_range: tuple[float, float] | None,
        units: str | None,
        vertical_units: str,
        scale: float,
        offset: float,
        precision: float | str,
        precise: bool,
        transform: ValuesFunction | None,
        label: str | None,
        workers: int | None,
        resume: bool,
        restart_hint: str,
        notes: dict[str, Any],
        arguments: dict[str, Any],
        replacing: bool = False,
    ) -> None:
        """Build one layer (the base or any other) from a mapped source and list it in the description.

        With ``replacing``, the layer of the same key is rebuilt: the new one is written beside it and swapped in.
        """
        # NumPy numbers (np.float32(0.5), np.int64(-9999)) become plain Python numbers, so zarrscape.json can hold them
        scale = _plain(scale)
        offset = _plain(offset)
        precision = _plain(precision)
        colour_range = None if colour_range is None else (float(colour_range[0]), float(colour_range[1]))
        if classes is not None:
            classes = {float(value): (str(class_name), str(colour)) for value, (class_name, colour) in classes.items()}
        key = _layer_key(name, date)
        same_name = [layer["key"] for layer in self._description["layers"] if layer["key"].lower() == key.lower()]
        if same_name and not (replacing and same_name == [key]):
            raise ValueError(f"layer {key!r} exists already; remove it first (remove_layer) to replace it")
        info = kind_info(kind)
        method = info.coarsen if coarsen_method == "auto" else coarsen_method
        if method not in COARSEN_METHODS:
            raise ValueError(f"coarsen must be 'auto' or one of {', '.join(COARSEN_METHODS)}; got {coarsen_method!r}")
        # check the precision now, before anything is written (pick_scale raises for a bad one)
        pick_scale(np.array([0.0]), kind, precision)
        layer_grid = values.target
        factor = self._grid.factor_to(layer_grid)
        _check_inside(layer_grid, self._grid)
        level_cells = _level_cells(levels, layer_grid.cell[0])
        if kind == "terrain":
            metres_per_unit, height_note = height_factor(raster, vertical_units)
            layer_units: str | None = "m"
        else:
            metres_per_unit, height_note = 1.0, None
            layer_units = raster.units if units == "file" else units
        layer_units = layer_units or info.units
        total_scale = metres_per_unit * scale
        block_nodata = values.nodata
        source_dtype = np.dtype(values.dtype)
        values_unchanged = total_scale == 1.0 and offset == 0.0 and transform is None
        # the precise copy keeps the source's own values and type, unless scale, offset, height unit or transform
        # change them (a phase layer's integers may be wrapped, so they become floats too)
        keeps_source_type = np.issubdtype(source_dtype, np.floating) or kind != "phase"
        if not precise:
            precise_dtype = None
        elif values_unchanged and keeps_source_type:
            precise_dtype = source_dtype
        else:
            precise_dtype = np.dtype("float64")

        def prepare(block: NDArray[Any]) -> NDArray[np.float64]:
            """Turn source values into layer values: no data to NaN, then metres, scale, offset and the transform."""
            numbers = np.asarray(block, dtype=np.float64)
            if block_nodata is not None:
                numbers = np.where(numbers == block_nodata, np.nan, numbers)
            numbers = numbers * total_scale + offset
            if transform is not None:
                numbers = np.asarray(transform(numbers), dtype=np.float64)
                if numbers.shape != block.shape:
                    raise ValueError(f"transform changed a block's shape from {block.shape} to {numbers.shape}")
            if kind == "phase":
                # the same angle, moved into -pi to pi (values already inside are left exactly as they are)
                outside = (numbers < -math.pi) | (numbers > math.pi)
                if outside.any():
                    numbers = np.where(outside, np.remainder(numbers + math.pi, 2 * math.pi) - math.pi, numbers)
            return numbers

        # what decides the layer's values (a resumed build must match it)
        recipe = {
            "source": raster.name,
            "source_file": raster.identity,
            "band": arguments["band"],
            **notes,
            "kind": kind,
            "coarsen": method,
            "levels": "auto" if level_cells is None else level_cells,
            "cell": layer_grid.cell[0],
            "precision": precision,
            "nodata": raster.nodata,
            "vertical_units": height_note,
            "scale": scale,
            "offset": offset,
            "transform": "python callable (not saved)" if transform is not None else None,
        }
        builder = _LayerBuilder(
            store=self,
            key=key,
            values=values,
            prepare=prepare,
            layer_grid=layer_grid,
            info=info,
            method=method,
            precision=precision,
            precise_dtype=precise_dtype,
            nodata=block_nodata,
            level_cells=level_cells,
            recipe=recipe,
            workers=workers,
            restart_hint=restart_hint,
            folder=f"{REBUILD_FOLDER}/{key}" if replacing else None,
        )
        layer = builder.build(resume=resume)
        layer.update(
            {
                "key": key,
                "name": name,
                "date": date,
                "kind": kind,
                "label": label or name,
                "units": layer_units,
                "factor_to_base": str(factor),
                "recipe": {**recipe, "arguments": arguments},
            }
        )
        layer["colormap"] = colormap or info.colormap
        layer["classes"] = _class_list(classes, builder.class_values, raster.classes) if kind == "categorical" else None
        layer["range"] = list(colour_range) if colour_range is not None else _default_range(info, layer["stats"])
        if replacing:
            self._swap_in(layer)
            return
        self._description["layers"].append(layer)
        try:
            self._write_description()
        except BaseException:
            # the store on disk doesn't list the layer, so neither does this object
            self._description["layers"].remove(layer)
            raise

    def _swap_in(self, layer: dict[str, Any]) -> None:
        """Put a rebuilt layer in place of the old one (PLAN D24).

        The old folder moves aside, the new one moves in and the description is updated; if any of that fails, the
        old layer is put back. The old folder is deleted only once the new layer is listed.
        """
        key = layer["key"]
        staging = self._path / REBUILD_FOLDER / key
        retired = _unused_path(self._path / REBUILD_FOLDER / f"{key}.old") if (self._path / key).exists() else None
        old_layer = self._layer(key)
        old_ground = self._description["ground"]
        position = self._description["layers"].index(old_layer)
        if retired is not None:
            os.replace(self._path / key, retired)
        try:
            os.replace(staging, self._path / key)
            self._description["layers"][position] = layer
            if old_ground == key and layer["kind"] != "terrain":
                self._description["ground"] = None
            self._write_description()
        except BaseException:
            # put the old layer back as it was
            self._description["layers"][position] = old_layer
            self._description["ground"] = old_ground
            if (self._path / key).exists() and not staging.exists():
                os.replace(self._path / key, staging)
            if retired is not None:
                os.replace(retired, self._path / key)
            raise
        if retired is not None:
            shutil.rmtree(retired)
        _remove_if_empty(self._path / REBUILD_FOLDER)
        self._consolidate()

    # ------------------------------------------------------------------ rebuilding from recipes
    def rebuild_layer(self, key: str, *, workers: int | None = None, resume: bool = True, **changes: Any) -> None:
        """Rebuild one layer from its recipe, with any of :meth:`add_layer`'s choices changed.

        The new layer is written beside the old one and swapped in when it is finished, so a failure part-way
        leaves the old layer as it was (and rerunning resumes the rebuild).

        Parameters
        ----------
        key : str
            The layer (``name`` or ``name@YYYY-MM-DD``); not the base (use :meth:`rebuild`).
        workers, resume
            As in :meth:`add_layer`.
        **changes
            Any of :meth:`add_layer`'s choices (e.g. ``resampling="nearest"``, ``resolution=30``). A layer made
            from an array, not a path or URL, needs ``source=`` again, and one made with a ``transform`` function
            needs ``transform=`` again: neither is saved in the store.

        Raises
        ------
        ValueError
            For the base, a missing source or transform, a change of date, or the errors of :meth:`add_layer`.
        TypeError
            For a choice :meth:`add_layer` doesn't have.
        """
        if key == BASE_KEY:
            raise ValueError("the base is rebuilt with rebuild(), which moves every layer onto the new base")
        layer = self._layer(key)
        arguments = layer["recipe"]["arguments"]
        unknown = sorted(set(changes) - set(LAYER_CHOICES) - {"source", "transform"})
        if unknown:
            raise TypeError(f"rebuild_layer has no choice {', '.join(unknown)}; see add_layer for the choices")
        if "date" in changes and changes["date"] != layer["date"]:
            raise ValueError("a rebuild keeps the layer's date; add a new layer for another date")
        source = changes.pop("source", arguments["source"])
        transform = changes.pop("transform", None)
        _check_rebuildable(key, source, arguments["transform"], transform)
        choices = _layer_choices(arguments)
        choices.update(changes)
        self._add_layer(
            layer["name"], source, transform=transform, workers=workers, resume=resume, replacing=True, **choices
        )

    def rebuild(
        self,
        resolution: Any = None,
        *,
        workers: int | None = None,
        sources: dict[str, Any] | None = None,
        transforms: dict[str, ValuesFunction] | None = None,
        changes: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        """Rebuild the whole store from its recipes, optionally with a new base resolution.

        Every layer is rebuilt onto the new base; a layer at the "base" resolution follows it, and one that chose
        its own cells keeps them (they must still be a whole multiple or fraction of the base's). Every layer's new
        grid and levels are checked before anything is built. The new store is written beside this one
        (``<path>.rebuild``) and swapped in when it is finished; only then is the old one deleted (PLAN D24). A
        rebuild stopped part-way resumes when it is run again.

        Parameters
        ----------
        resolution : optional
            A new base resolution (as in :meth:`create`); None keeps the recipe's.
        workers : int, optional
            As in :meth:`add_layer`.
        sources : dict, optional
            ``{key: source}`` for layers made from arrays (not paths or URLs), which aren't saved in the store.
        transforms : dict, optional
            ``{key: function}`` for layers made with a ``transform`` function, which isn't saved either.
        changes : dict, optional
            ``{key: {choice: value}}``: :meth:`add_layer` choices to change for some layers, e.g.
            ``{"depth": {"levels": [20, 60, 180]}}`` when a new base resolution needs new explicit levels.

        Raises
        ------
        ValueError
            Listing every layer whose source or transform must be given again, or whose grid or levels don't fit the
            new base, before anything is built; or the errors of :meth:`create` and :meth:`add_layer`.
        TypeError
            For a choice :meth:`add_layer` doesn't have.
        """
        sources = sources or {}
        transforms = transforms or {}
        changes = changes or {}
        new_path = self._path.with_name(self._path.name + ".rebuild")
        if not self._path.exists() and _finished_base(new_path):
            # a rebuild stopped between its two renames: the new store is complete, so finish the swap
            os.replace(new_path, self._path)
            self._reload()
            return
        for key, layer_changes in changes.items():
            self._layer(key)
            unknown = sorted(set(layer_changes) - set(LAYER_CHOICES))
            if unknown:
                raise TypeError(f"rebuild has no choice {', '.join(unknown)} for {key!r}; see add_layer")
        missing = []
        for layer in self._description["layers"]:
            arguments = layer["recipe"]["arguments"]
            if sources.get(layer["key"], arguments["source"]) is None:
                missing.append(f"{layer['key']!r} needs its array again (sources={{{layer['key']!r}: ...}})")
            if arguments["transform"] and layer["key"] not in transforms:
                missing.append(f"{layer['key']!r} needs its transform function again (transforms={{...}})")
        if missing:
            raise ValueError("these layers can't be rebuilt from their recipes: " + "; ".join(missing))
        base = self._layer(BASE_KEY)
        base_choices = _base_choices(base["recipe"]["arguments"])
        if resolution is not None:
            base_choices["resolution"] = _plain(resolution)
        layer_choices = {}
        for layer in self._description["layers"][1:]:
            layer_choices[layer["key"]] = {
                **_layer_choices(layer["recipe"]["arguments"]),
                **changes.get(layer["key"], {}),
            }
        self._check_rebuild(base_choices, layer_choices, sources)
        if _finished_base(new_path):
            new_store = Store.open(new_path)
            if _base_choices(new_store._layer(BASE_KEY)["recipe"]["arguments"]) != json.loads(json.dumps(base_choices)):
                raise ValueError(f"an unfinished rebuild with other choices is at {new_path}; delete it to start over")
        else:
            new_store = Store.create(
                new_path,
                sources.get(BASE_KEY, base["recipe"]["arguments"]["source"]),
                title=self._description["title"],
                tiles_per_shard=self._description["tiles_per_shard"],
                compression_level=self._description["compression_level"],
                transform=transforms.get(BASE_KEY),
                workers=workers,
                **base_choices,
            )
        built = {layer["key"] for layer in new_store._description["layers"]}
        for layer in self._description["layers"]:
            if layer["key"] in built:
                continue
            arguments = layer["recipe"]["arguments"]
            new_store._add_layer(
                layer["name"],
                sources.get(layer["key"], arguments["source"]),
                transform=transforms.get(layer["key"]),
                workers=workers,
                resume=True,
                replacing=False,
                **layer_choices[layer["key"]],
            )
        ground = self._description["ground"]
        new_store.set_ground(ground if ground in {layer["key"] for layer in new_store.layers} else None)
        # the old store moves aside under a name nothing else uses, the new one takes its place, then the old one goes
        retired = _unused_path(self._path.with_name(self._path.name + ".before-rebuild"))
        os.replace(self._path, retired)
        try:
            os.replace(new_path, self._path)
        except BaseException:
            os.replace(retired, self._path)
            raise
        self._reload()
        shutil.rmtree(retired)

    def _reload(self) -> None:
        """Read the store's description again from disk."""
        reopened = Store.open(self._path)
        self._description = reopened._description
        self._grid = reopened._grid

    def _check_rebuild(
        self, base_choices: dict[str, Any], layer_choices: dict[str, dict[str, Any]], sources: dict[str, Any]
    ) -> None:
        """Check every layer's grid and levels fit the rebuilt base, without reading any values.

        Raises
        ------
        ValueError
            Listing every layer that wouldn't fit.
        """
        base_arguments = self._layer(BASE_KEY)["recipe"]["arguments"]
        base_raster = open_raster(sources.get(BASE_KEY, base_arguments["source"]), band=base_choices["band"])
        if base_raster is None:
            raise ValueError("the base needs its place on Earth: a file, (array, Grid), or an array with a CRS")
        try:
            new_base, _ = choose_base_grid(
                base_raster,
                crs=base_choices["crs"],
                resolution=base_choices["resolution"],
                bounds=base_choices["bounds"],
                bounds_crs=base_choices["bounds_crs"],
            )
        finally:
            base_raster.close()
        problems = []
        for layer in self._description["layers"][1:]:
            key = layer["key"]
            choices = layer_choices[key]
            source = sources.get(key, layer["recipe"]["arguments"]["source"])
            try:
                raster = open_raster(source, band=choices["band"])
                if raster is None:
                    raster = array_raster(_plain_array(source, new_base), new_base)
                try:
                    grid, _ = choose_layer_grid(raster, new_base, resolution=choices["resolution"])
                    _level_cells(choices["levels"], grid.cell[0])
                finally:
                    raster.close()
            except ValueError as error:
                problems.append(f"{key!r}: {error}")
        if problems:
            raise ValueError("these layers don't fit the rebuilt base: " + "; ".join(problems))

    # ------------------------------------------------------------------ changing and checking
    def set_ground(self, key: str | None) -> None:
        """Choose the terrain layer the viewer drapes everything on (None = a flat 2D map).

        Raises
        ------
        ValueError
            If the layer isn't a terrain layer.
        """
        if key is not None and self._layer(key)["kind"] != "terrain":
            raise ValueError(f"the ground must be a terrain layer; {key!r} is {self._layer(key)['kind']!r}")
        self._description["ground"] = key
        self._write_description()

    def remove_layer(self, key: str) -> None:
        """Delete a layer (not the base). If it was the ground, the map becomes flat.

        The layer leaves ``zarrscape.json`` first, then its data is deleted, so a stop in between leaves only unlisted
        files, never a listed layer without data.

        Raises
        ------
        ValueError
            For the base.
        KeyError
            For a key that isn't a layer.
        """
        if key == BASE_KEY:
            raise ValueError("the base can't be removed; make a new store instead")
        layer = self._layer(key)
        self._description["layers"].remove(layer)
        if self._description["ground"] == key:
            self._description["ground"] = None
        self._write_description()
        shutil.rmtree(self._path / key, ignore_errors=True)
        # an unfinished rebuild of the layer goes too, so a new layer of the same name never resumes it
        shutil.rmtree(self._path / BUILD_FOLDER / key, ignore_errors=True)
        shutil.rmtree(self._path / REBUILD_FOLDER / key, ignore_errors=True)
        _remove_if_empty(self._path / BUILD_FOLDER)
        _remove_if_empty(self._path / REBUILD_FOLDER)
        # the consolidated metadata listed the deleted arrays: refresh it
        self._consolidate()

    def read(
        self,
        key: str,
        level: int = 0,
        window: tuple[slice, slice] | None = None,
        precise: bool = False,
    ) -> NDArray[Any]:
        """Read a layer's values.

        Parameters
        ----------
        key : str
            The layer (``name`` or ``name@YYYY-MM-DD``).
        level : int, default 0
            The pyramid level (0 = finest).
        window : (slice, slice), optional
            Rows and columns to read; default: all.
        precise : bool, default False
            Read the full-precision copy (level 0 only; its own dtype, e.g. float64) instead of the display tiles.

        Returns
        -------
        numpy.ndarray
            Display tiles as float64 with NaN for no data; the precise copy in its own dtype.

        Raises
        ------
        ValueError
            For a level that doesn't exist, or ``precise`` on a layer without a precise copy or with ``level`` > 0.
        """
        layer = self._layer(key)
        rows, cols = window if window is not None else (slice(None), slice(None))
        if precise:
            if layer["precise"] is None:
                raise ValueError(f"layer {key!r} has no precise copy (it was added with precise=False)")
            if level != 0:
                raise ValueError("the precise copy is level 0 only")
            precise_array = zarr.open_array(self._path / layer["precise"]["path"], mode="r")
            exact: NDArray[Any] = np.asarray(precise_array[rows, cols])
            return exact
        if not 0 <= level < len(layer["levels"]):
            raise ValueError(f"layer {key!r} has levels 0 to {len(layer['levels']) - 1}, not {level}")
        level_array = zarr.open_array(self._path / layer["levels"][level]["path"], mode="r")
        return unpack(np.asarray(level_array[rows, cols]), layer["scale_factor"], layer["add_offset"])

    def validate(self) -> list[str]:
        """Check the store; returns the problems found (an empty list = valid).

        Checks that every listed level and precise copy exists with its listed shape and type, that the levels match
        the layer's grid, that every layer lines up with the base and lies inside it, that the ground is a terrain
        layer, that no build was left unfinished, and that a random sample of shards reads back (Zarr checks each
        shard index's checksum).
        """
        problems: list[str] = []
        for layer in self._description["layers"]:
            problems.extend(self._layer_problems(layer))
        ground = self._description["ground"]
        layer_kinds = {layer["key"]: layer["kind"] for layer in self._description["layers"]}
        if ground is not None and layer_kinds.get(ground) != "terrain":
            problems.append(f"the ground {ground!r} is not a terrain layer of this store")
        build_folder = self._path / BUILD_FOLDER
        if build_folder.is_dir():
            for unfinished in sorted(build_folder.iterdir()):
                if not unfinished.is_dir():
                    continue
                if unfinished.name == BASE_KEY:
                    advice = "rerun Store.create with the same arguments to finish it"
                elif (self._path / REBUILD_FOLDER / unfinished.name).is_dir():
                    advice = "rerun rebuild_layer to finish it (the layer as it was is still in place)"
                else:
                    advice = "rerun add_layer (resume=True) to finish it"
                problems.append(f"layer {unfinished.name!r} has an unfinished build: {advice}, or delete {unfinished}")
        return problems

    def _layer_problems(self, layer: dict[str, Any]) -> list[str]:
        """Check one layer (see :meth:`validate`)."""
        problems: list[str] = []
        key = layer["key"]
        layer_grid = Grid.from_json(layer["grid"])
        expected = _expected_levels(layer_grid, layer["recipe"].get("levels", "auto"))
        listed = [(level["cell"], level["shape"]) for level in layer["levels"]]
        if listed != expected:
            problems.append(f"layer {key!r}: levels (cell, shape) listed as {listed}, but its grid gives {expected}")
        arrays = [(f"level {number}", level, "int16") for number, level in enumerate(layer["levels"])]
        if layer["precise"] is not None:
            arrays.append(("precise copy", layer["precise"], layer["precise"]["dtype"]))
        for name, entry, dtype in arrays:
            problem = self._array_problem(entry, dtype)
            if problem is not None:
                problems.append(f"layer {key!r} {name}: {problem}")
        if not self._grid.aligned(layer_grid):
            problems.append(f"layer {key!r} doesn't line up with the base grid")
        else:
            try:
                _check_inside(layer_grid, self._grid)
            except ValueError as error:
                problems.append(f"layer {key!r}: {error}")
        return problems

    def _array_problem(self, entry: dict[str, Any], dtype: str) -> str | None:
        """Check one listed array: it opens, has the listed shape and type, and a sample of its shards reads."""
        try:
            array = zarr.open_array(self._path / entry["path"], mode="r")
        except Exception as error:  # any failure to open is a problem to report
            return f"can't be opened ({error})"
        if list(array.shape) != entry["shape"]:
            return f"shape {list(array.shape)}, listed as {entry['shape']}"
        if array.dtype != np.dtype(dtype):
            return f"type {array.dtype}, not {dtype}"
        try:
            _read_sample_of_shards(array, self._description["tiles_per_shard"])
        except Exception as error:  # a damaged shard can fail in many ways
            return f"a shard can't be read ({error})"
        return None

    def describe(self) -> str:
        """Summarise the store in a readable table: its grid, then one line per layer.

        Examples
        --------
        >>> import numpy as np, tempfile
        >>> grid = Grid(32611, (10.0, 0.0, 600000.0, 0.0, -10.0, 5000000.0), (300, 400))
        >>> store = Store.create(tempfile.mkdtemp() + "/s.zarr", base=(np.full((300, 400), 2000.0), grid))
        >>> print(store.describe().splitlines()[0])  # doctest: +ELLIPSIS
        zarrscape store ...s.zarr (format 0.1)
        """
        epsg = self._description["crs"]["epsg"]
        crs_text = f"EPSG:{epsg}" if epsg else "custom CRS"
        rows, cols = self._grid.shape
        lines = [
            f"zarrscape store {self._path} (format {FORMAT_VERSION})",
            f"title: {self._description['title'] or '-'} | base grid: {crs_text}, {self._grid.cell[0]:g} m cells, "
            f"{rows:,} x {cols:,} | ground: {self._description['ground'] or 'none (flat map)'}",
            f"{'layer':<28} {'kind':<12} {'cells (m)':<22} {'levels':>6} {'step':>10} {'precise':>9}",
        ]
        for layer in self._description["layers"]:
            cells = [level["cell"] for level in layer["levels"]]
            cell_text = f"{cells[0]:g} to {cells[-1]:g}" if len(cells) > 1 else f"{cells[0]:g}"
            precise_text = layer["precise"]["dtype"] if layer["precise"] else "-"
            lines.append(
                f"{layer['key']:<28} {layer['kind']:<12} {cell_text:<22} {len(cells):>6} "
                f"{layer['scale_factor']:>10g} {precise_text:>9}"
            )
        return "\n".join(lines)

    # ------------------------------------------------------------------ the description file
    def _write_description(self) -> None:
        """Write ``zarrscape.json`` with a new build number (atomically) and refresh Zarr's consolidated metadata."""
        self._description["build"] = _new_build()
        # allow_nan=False: NaN isn't JSON, and the viewer's JSON.parse would refuse the whole file
        text = json.dumps(self._description, indent=1, allow_nan=False)
        temporary = self._path / (DESCRIPTION_FILE + ".tmp")
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, self._path / DESCRIPTION_FILE)
        self._consolidate()

    def _consolidate(self) -> None:
        """Refresh Zarr's consolidated metadata (the list of every array, for plain Zarr and xarray readers)."""
        with warnings.catch_warnings():
            # zarr-python warns that consolidated metadata is not yet in the Zarr v3 spec; zarrscape uses it on purpose
            warnings.simplefilter("ignore", UserWarning)
            zarr.consolidate_metadata(self._path)


@dataclass
class _PieceScan:
    """What the scan found in one piece of a layer."""

    lowest: float
    highest: float
    valid_cells: int
    sample: NDArray[np.float64]
    classes: set[float]
    fingerprint: str = ""  # a hash of the piece's values, so a resumed build notices any changed value


class _LayerBuilder:
    """Build one layer: scan it, write level 0 (+ precise copy), then each coarser level, shard by shard."""

    def __init__(
        self,
        *,
        store: Store,
        key: str,
        values: Values,
        prepare: Callable[[NDArray[Any]], NDArray[np.float64]],
        layer_grid: Grid,
        info: KindInfo,
        method: str,
        precision: float | str,
        precise_dtype: np.dtype[Any] | None,
        nodata: float | None,
        level_cells: list[float] | None,
        recipe: dict[str, Any],
        workers: int | None,
        restart_hint: str,
        folder: str | None = None,
    ) -> None:
        """Gather what the build needs (see :meth:`Store.add_layer`).

        ``folder`` is where the arrays are written, if not the layer's own folder (a rebuild writes beside it);
        the description lists them under the layer's key.
        """
        self.store = store
        self.key = key
        self.folder = folder or key
        self.values = values
        self.prepare = prepare
        self.layer_grid = layer_grid
        self.info = info
        self.method = method
        self.precision = precision
        self.precise_dtype = precise_dtype
        self.nodata = nodata
        self.recipe = recipe
        self.restart_hint = restart_hint
        self.shard_size = store._description["tiles_per_shard"] * TILE_SIZE
        self.piece_size: int = min(PIECE_SIZE, self.shard_size)
        self.workers = workers or _default_workers(self.piece_size)
        self.compression_level = store._description["compression_level"]
        self.build_folder = store.path / BUILD_FOLDER / key
        self.class_values: list[float] = []
        self.fingerprints: list[str] = []
        self.progress_lock = threading.Lock()
        # each level's cells, as a whole multiple of level 0's: 1, 2, 4, ... (auto) or the user's list
        self.explicit_levels = level_cells is not None
        if level_cells is None:
            self.factors = [2**number for number in range(len(level_shapes(layer_grid.shape)))]
        else:
            self.factors = [round(cell / level_cells[0]) for cell in level_cells]
        rows, cols = layer_grid.shape
        self.shapes = [(math.ceil(rows / factor), math.ceil(cols / factor)) for factor in self.factors]

    def build(self, resume: bool) -> dict[str, Any]:
        """Run the whole build and return the layer's description (without the user-facing fields)."""
        fresh = self._start(resume)
        try:
            lowest, highest, sample, valid_cells, class_values = self._scan()
            if self.info.name == "phase":
                # coarser levels hold circular means, anywhere in -pi to pi: the step must fit all of it
                scale, offset = pick_scale(np.array([-math.pi, math.pi]), "phase", self.precision)
            else:
                scale, offset = pick_scale(np.array([lowest, highest]), self.info.name, self.precision)
            self._check_scan(fresh, lowest, highest, valid_cells, class_values, scale, offset)
        except Exception:
            if fresh:
                # nothing was written yet: leave no unfinished build behind
                shutil.rmtree(self.build_folder, ignore_errors=True)
                _remove_if_empty(self.store.path / BUILD_FOLDER)
            raise
        self.class_values = class_values
        shapes = self.shapes
        # the consolidated metadata is a snapshot from before this layer's arrays existed: read the folder itself
        root = zarr.open_group(self.store.path, mode="a", zarr_format=3, use_consolidated=False)
        level_paths = [f"{self.key}/{number}" for number in range(len(shapes))]
        array_paths = [f"{self.folder}/{number}" for number in range(len(shapes))]
        for number, shape in enumerate(shapes):
            cell = self.layer_grid.cell[0] * self.factors[number]
            self._array(root, array_paths[number], shape, "int16", NO_DATA, number, cell, scale, offset)
        precise_entry = None
        if self.precise_dtype is not None:
            precise_fill = _precise_fill(self.precise_dtype, self.nodata)
            cell = self.layer_grid.cell[0]
            self._array(root, f"{self.folder}/precise", shapes[0], self.precise_dtype, precise_fill, 0, cell, 1.0, 0.0)
            integer_nodata = np.issubdtype(self.precise_dtype, np.integer) and self.nodata is not None
            precise_entry = {
                "path": f"{self.key}/precise",
                "dtype": str(self.precise_dtype),
                "cell": self.layer_grid.cell[0],
                "shape": list(shapes[0]),
                "nodata": precise_fill if integer_nodata else None,
            }
        if self.explicit_levels:
            self._write_level(root, 0, shapes[0], array_paths, shapes, scale, offset)
            for number in range(1, len(shapes)):
                self._write_explicit_level(root, number, array_paths[number], scale, offset)
        else:
            for number, shape in enumerate(shapes):
                self._write_level(root, number, shape, array_paths, shapes, scale, offset)
        shutil.rmtree(self.build_folder, ignore_errors=True)
        _remove_if_empty(self.store.path / BUILD_FOLDER)
        summary = stats(sample)
        summary["min"] = lowest if valid_cells else None
        summary["max"] = highest if valid_cells else None
        summary["valid_fraction"] = valid_cells / (self.layer_grid.shape[0] * self.layer_grid.shape[1])
        return {
            "scale_factor": scale,
            "add_offset": offset,
            "stats": summary,
            "grid": self.layer_grid.to_json(),
            "levels": [
                {
                    "path": level_paths[number],
                    "cell": self.layer_grid.cell[0] * self.factors[number],
                    "shape": list(shape),
                }
                for number, shape in enumerate(shapes)
            ],
            "precise": precise_entry,
        }

    # ---- resuming
    def _start(self, resume: bool) -> bool:
        """Start fresh (returns True), or check an unfinished build of this layer has the same settings and resume it.

        Resuming also clears any half-written file a hard stop left behind (Zarr writes ``*.partial`` files, then
        renames them).
        """
        settings_file = self.build_folder / "settings.json"
        settings = {
            "recipe": self.recipe,
            "shape": list(self.values.shape),
            "dtype": str(np.dtype(self.values.dtype)),
            "grid": self.layer_grid.to_json(),
            "precise_dtype": None if self.precise_dtype is None else str(self.precise_dtype),
            "shard_size": self.shard_size,
            "piece_size": self.piece_size,
            "compression_level": self.compression_level,
            "folder": self.folder,
        }
        if resume and settings_file.is_file():
            if json.loads(settings_file.read_text(encoding="utf-8")) != json.loads(json.dumps(settings)):
                raise ValueError(
                    f"an unfinished build of layer {self.key!r} used different settings; {self.restart_hint}"
                )
            for folder in (self.store.path / self.folder, self.build_folder):
                for leftover in folder.rglob("*.partial"):
                    leftover.unlink()
            return False
        shutil.rmtree(self.build_folder, ignore_errors=True)
        shutil.rmtree(self.store.path / self.folder, ignore_errors=True)
        self.build_folder.mkdir(parents=True)
        settings_file.write_text(json.dumps(settings), encoding="utf-8")
        return True

    def _check_scan(
        self,
        fresh: bool,
        lowest: float,
        highest: float,
        valid_cells: int,
        class_values: list[float],
        scale: float,
        offset: float,
    ) -> None:
        """Save what the scan found, or, when resuming, check the values haven't changed since the build began."""
        found = {
            "lowest": lowest if valid_cells else None,
            "highest": highest if valid_cells else None,
            "valid_cells": valid_cells,
            "classes": class_values,
            "scale": scale,
            "offset": offset,
            "fingerprints": self.fingerprints,
        }
        scan_file = self.build_folder / "scan.json"
        if fresh or not scan_file.is_file():
            scan_file.write_text(json.dumps(found), encoding="utf-8")
            return
        if json.loads(scan_file.read_text(encoding="utf-8")) != json.loads(json.dumps(found)):
            raise ValueError(
                f"layer {self.key!r}'s values changed since its unfinished build began; {self.restart_hint}"
            )

    def _done_pieces(self) -> set[str]:
        """List the pieces already written (one line each in progress.txt)."""
        progress = self.build_folder / "progress.txt"
        if not progress.is_file():
            return set()
        return {line for line in progress.read_text(encoding="utf-8").splitlines() if line}

    def _mark_done(self, piece_name: str) -> None:
        """Record one finished piece (appended, flushed and synced, so a crash never loses a finished piece)."""
        with self.progress_lock, (self.build_folder / "progress.txt").open("a", encoding="utf-8") as progress:
            progress.write(piece_name + "\n")
            progress.flush()
            os.fsync(progress.fileno())

    # ---- the passes
    def _scan(self) -> tuple[float, float, NDArray[np.float64], int, list[float]]:
        """Read the source once: exact range, valid cells, a sample for colours, and the classes of categories."""
        total_cells = self.layer_grid.shape[0] * self.layer_grid.shape[1]
        share = min(1.0, SAMPLE_SIZE / total_cells)
        categorical = self.info.name == "categorical"

        def scan_piece(piece: tuple[slice, slice]) -> _PieceScan:
            rows, cols = piece
            if not self._piece_has_data(0, rows, cols):
                return _PieceScan(math.inf, -math.inf, 0, np.array([], dtype=np.float64), set())
            block = self.prepare(np.asarray(self.values[rows, cols]))
            if np.isinf(block).any():
                raise ValueError(f"layer {self.key!r} contains infinity; use NaN or nodata for no data")
            fingerprint = hashlib.blake2b(np.ascontiguousarray(block).data, digest_size=16).hexdigest()
            with_data = block[np.isfinite(block)]
            if with_data.size == 0:
                return _PieceScan(math.inf, -math.inf, 0, np.array([], dtype=np.float64), set(), fingerprint)
            classes: set[float] = set()
            if categorical:
                not_whole = with_data[with_data != np.round(with_data)]
                if not_whole.size:
                    raise ValueError(
                        f"categorical layer {self.key!r} has values that aren't whole numbers (e.g. {not_whole[0]:g})"
                    )
                classes = set(np.unique(with_data).tolist())
                if len(classes) > 65_533:
                    raise ValueError(f"layer {self.key!r} has more classes than int16 holds")
            # a sample that doesn't depend on which worker read which piece first
            generator = np.random.default_rng([rows.start, cols.start])
            take = min(with_data.size, max(1, math.ceil(with_data.size * share)))
            sample = generator.choice(with_data, size=take, replace=False)
            return _PieceScan(
                float(with_data.min()), float(with_data.max()), int(with_data.size), sample, classes, fingerprint
            )

        pieces = [
            piece
            for shard in _blocks(self.layer_grid.shape, self.shard_size)
            for piece in _pieces(shard, self.piece_size)
        ]
        found = _in_parallel(self.workers, scan_piece, pieces, threading.Event())
        self.fingerprints = [piece.fingerprint for piece in found]
        valid_cells = sum(piece.valid_cells for piece in found)
        if valid_cells == 0:
            return math.nan, math.nan, np.array([], dtype=np.float64), 0, []
        lowest = min(piece.lowest for piece in found)
        highest = max(piece.highest for piece in found)
        class_values: set[float] = set()
        for piece in found:
            class_values.update(piece.classes)
            if len(class_values) > 65_533:
                raise ValueError(f"layer {self.key!r} has more classes than int16 holds")
        sample = np.concatenate([piece.sample for piece in found])
        return lowest, highest, sample, valid_cells, sorted(class_values)

    def _array(
        self,
        root: zarr.Group,
        path: str,
        shape: tuple[int, int],
        dtype: Any,
        fill: Any,
        level: int,
        cell: float,
        scale: float,
        offset: float,
    ) -> None:
        """Create one sharded array (unless a resumed build made it already)."""
        if _exists(root, path):
            return
        root.create_array(
            name=path,
            shape=shape,
            dtype=dtype,
            chunks=(TILE_SIZE, TILE_SIZE),
            shards=(self.shard_size, self.shard_size),
            compressors=GzipCodec(level=self.compression_level),
            fill_value=fill,
            dimension_names=(f"y{level}", f"x{level}"),
            attributes={"scale_factor": scale, "add_offset": offset, "cell": cell},
            config={"write_empty_chunks": False},
        )

    def _temporary(self, level: int, shape: tuple[int, int]) -> zarr.Array[Any]:
        """Open (or make) the full-precision values of a level, kept until the levels made from them are built.

        They are a separate Zarr array inside ``_build/``, outside the store's hierarchy, so Zarr's consolidated
        metadata never lists them. One chunk holds exactly what one piece writes (a coarsened piece for the usual
        pyramid, the piece itself for explicit levels), so no two workers share a chunk.
        """
        path = self.build_folder / f"level{level}"
        if (path / "zarr.json").is_file():
            return zarr.open_array(store=str(path), mode="r+")
        chunk = self._temporary_chunk()
        return zarr.create_array(
            store=str(path), shape=shape, dtype="float64", chunks=(chunk, chunk), fill_value=np.nan
        )

    def _temporary_chunk(self) -> int:
        """Give the chunk size of the temporary full-precision levels."""
        return self.piece_size if self.explicit_levels else self.piece_size // 2

    def _write_level(
        self,
        root: zarr.Group,
        number: int,
        shape: tuple[int, int],
        level_paths: list[str],
        shapes: list[tuple[int, int]],
        scale: float,
        offset: float,
    ) -> None:
        """Write one level shard by shard (piece by piece inside each), and the full-precision input of the next."""
        display = _get_array(root, level_paths[number])
        precise = _get_array(root, f"{self.folder}/precise") if self.precise_dtype is not None and number == 0 else None
        has_next = number + 1 < len(shapes)
        if self.explicit_levels:
            # every explicit level is made from level 0's full-precision values, kept as they are
            next_values = self._temporary(0, shapes[0]) if has_next else None
        else:
            next_values = self._temporary(number + 1, shapes[number + 1]) if has_next else None
        this_values = None if number == 0 else self._temporary(number, shape)
        done = self._done_pieces()
        stop = threading.Event()

        def write_piece(rows: slice, cols: slice) -> None:
            """Write one piece of this level (it lies inside one shard, which only this worker writes)."""
            if this_values is None:
                # level 0 comes from the source itself
                source_block = np.asarray(self.values[rows, cols])
                block = self.prepare(source_block)
                if precise is not None:
                    if np.issubdtype(precise.dtype, np.integer):
                        precise[rows, cols] = np.asarray(source_block, dtype=precise.dtype)
                    else:
                        precise[rows, cols] = block.astype(precise.dtype)
            else:
                # coarser levels come from the full-precision values of the level below
                block = np.asarray(this_values[rows, cols], dtype=np.float64)
            display[rows, cols] = pack(block, scale, offset)
            written = [self._shard_file(level_paths[number], rows, cols)]
            if precise is not None:
                written.append(self._shard_file(f"{self.folder}/precise", rows, cols))
            if next_values is not None and self.explicit_levels:
                next_values[rows, cols] = block
                chunk = self._temporary_chunk()
                written.append(self.build_folder / "level0" / "c" / str(rows.start // chunk) / str(cols.start // chunk))
            elif next_values is not None:
                coarser = coarsen(block, self.method)
                row_start = rows.start // 2
                col_start = cols.start // 2
                next_values[row_start : row_start + coarser.shape[0], col_start : col_start + coarser.shape[1]] = (
                    coarser
                )
                chunk = self._temporary_chunk()
                written.append(
                    self.build_folder / f"level{number + 1}" / "c" / str(row_start // chunk) / str(col_start // chunk)
                )
            # the data reaches the disk before the piece is recorded as done
            for file in written:
                _sync(file)

        def write_shard(shard: tuple[slice, slice]) -> None:
            for rows, cols in _pieces(shard, self.piece_size):
                if stop.is_set():
                    return
                piece_name = f"{number} {rows.start} {cols.start}"
                if piece_name in done or not self._piece_has_data(number, rows, cols):
                    # an empty piece writes nothing: its tiles stay "no data" (and it is quick to check again)
                    continue
                write_piece(rows, cols)
                self._mark_done(piece_name)

        _in_parallel(self.workers, write_shard, list(_blocks(shape, self.shard_size)), stop)
        if this_values is not None:
            # this level's full-precision values were only needed to build it and the next one
            shutil.rmtree(self.build_folder / f"level{number}", ignore_errors=True)

    def _write_explicit_level(self, root: zarr.Group, number: int, path: str, scale: float, offset: float) -> None:
        """Write one level of an explicit list: each cell the ``coarsen`` of its whole group of level-0 cells.

        Each piece reads level 0's full-precision values in square parts of at most ``PART_SOURCE_CELLS`` cells, so
        memory stays bounded for any factor.
        """
        display = _get_array(root, path)
        full = self._temporary(0, self.shapes[0])
        factor = self.factors[number]
        done = self._done_pieces()
        stop = threading.Event()

        def write_shard(shard: tuple[slice, slice]) -> None:
            for rows, cols in _pieces(shard, self.piece_size):
                if stop.is_set():
                    return
                piece_name = f"{number} {rows.start} {cols.start}"
                if piece_name in done or not self._piece_has_data(number, rows, cols):
                    continue
                block = np.full((rows.stop - rows.start, cols.stop - cols.start), np.nan)
                side = max(1, math.isqrt(PART_SOURCE_CELLS // (factor * factor)))  # coarse cells per part side
                for row_start in range(rows.start, rows.stop, side):
                    row_stop = min(row_start + side, rows.stop)
                    for col_start in range(cols.start, cols.stop, side):
                        col_stop = min(col_start + side, cols.stop)
                        source = full[row_start * factor : row_stop * factor, col_start * factor : col_stop * factor]
                        block[
                            row_start - rows.start : row_stop - rows.start,
                            col_start - cols.start : col_stop - cols.start,
                        ] = coarsen(source, self.method, factor)
                display[rows, cols] = pack(block, scale, offset)
                _sync(self._shard_file(path, rows, cols))
                self._mark_done(piece_name)

        _in_parallel(self.workers, write_shard, list(_blocks(self.shapes[number], self.shard_size)), stop)

    def _piece_has_data(self, level: int, rows: slice, cols: slice) -> bool:
        """Whether a piece of a level can hold any data (pieces outside a source's area are skipped).

        Level 0 asks the source (a mapped raster knows its area); a coarser level checks whether the level below
        wrote any of the temporary chunks under the piece (Zarr writes no chunk that is all no data).
        """
        if level == 0:
            check = getattr(self.values, "may_have_data", None)
            return True if check is None else bool(check(rows, cols))
        chunk = self._temporary_chunk()
        if self.explicit_levels:
            # the level-0 cells this piece is made from
            factor = self.factors[level]
            chunks = self.build_folder / "level0" / "c"
            first_row, last_row = rows.start * factor, rows.stop * factor - 1
            first_col, last_col = cols.start * factor, cols.stop * factor - 1
        else:
            chunks = self.build_folder / f"level{level}" / "c"
            first_row, last_row = rows.start, rows.stop - 1
            first_col, last_col = cols.start, cols.stop - 1
        return any(
            (chunks / str(chunk_row) / str(chunk_col)).is_file()
            for chunk_row in range(first_row // chunk, last_row // chunk + 1)
            for chunk_col in range(first_col // chunk, last_col // chunk + 1)
        )

    def _shard_file(self, array_path: str, rows: slice, cols: slice) -> Path:
        """Find the file of the shard that cell (rows.start, cols.start) of an array lies in."""
        return (
            self.store.path / array_path / "c" / str(rows.start // self.shard_size) / str(cols.start // self.shard_size)
        )


# ---------------------------------------------------------------------- helpers
def _new_build() -> str:
    """Make a new build number: the UTC time to the microsecond (two changes in one second still differ)."""
    return datetime.now(UTC).strftime("%Y%m%d-%H%M%S.%f")


def _layer_key(name: str, layer_date: str | None) -> str:
    """Check a layer's name and date and give its key (``name`` or ``name@YYYY-MM-DD``)."""
    if not KEY_PATTERN.fullmatch(name) or name.lower() in RESERVED_NAMES:
        raise ValueError(
            f"a layer name starts with a letter or digit, then has letters, digits, '_' and '-' only (and isn't a "
            f"name Windows reserves, like 'con'); got {name!r}"
        )
    if layer_date is None:
        return name
    if not DATE_PATTERN.fullmatch(layer_date):
        raise ValueError(f"date must be YYYY-MM-DD, got {layer_date!r}")
    try:
        date.fromisoformat(layer_date)
    except ValueError as error:
        raise ValueError(f"date must be a real YYYY-MM-DD date, got {layer_date!r}") from error
    return f"{name}@{layer_date}"


def _plain(value: Any) -> Any:
    """Turn a NumPy number into the same plain Python number (anything else is returned as it is)."""
    if isinstance(value, np.generic):
        return value.item()
    return value


def _layer_choices(arguments: dict[str, Any]) -> dict[str, Any]:
    """Turn a recipe's saved choices back into add_layer's keyword arguments."""
    choices = {name: arguments[name] for name in LAYER_CHOICES}
    if choices["classes"] is not None:
        choices["classes"] = {value: (name, colour) for value, name, colour in choices["classes"]}
    if choices["range"] is not None:
        choices["range"] = (choices["range"][0], choices["range"][1])
    return choices


def _base_choices(arguments: dict[str, Any]) -> dict[str, Any]:
    """Turn the base's saved choices back into create's keyword arguments."""
    choices = {name: arguments[name] for name in BASE_CHOICES}
    if choices["bounds"] is not None:
        choices["bounds"] = tuple(choices["bounds"])
    return choices


def _check_rebuildable(key: str, source: Any, had_transform: bool, transform: Any) -> None:
    """Check a rebuild has what the recipe couldn't keep: the source of an array layer, and a transform function."""
    if source is None:
        raise ValueError(f"layer {key!r} was made from an array, which isn't saved; pass it again with source=")
    if had_transform and transform is None:
        raise ValueError(f"layer {key!r} used a transform function, which isn't saved; pass it again with transform=")


def _finished_base(store_path: Path) -> bool:
    """Whether a store exists at ``store_path`` with its base built (so a rebuild there can continue)."""
    description_path = store_path / DESCRIPTION_FILE
    if not description_path.is_file():
        return False
    layers = json.loads(description_path.read_text(encoding="utf-8")).get("layers", [])
    return any(layer["key"] == BASE_KEY for layer in layers)


def _expected_levels(layer_grid: Grid, levels: Any) -> list[tuple[float, list[int]]]:
    """List the (cell, shape) every level of a layer should have: the auto pyramid's, or the explicit list's."""
    rows, cols = layer_grid.shape
    cell = layer_grid.cell[0]
    if levels == "auto":
        factors = [2**number for number in range(len(level_shapes(layer_grid.shape)))]
    else:
        factors = [round(level_cell / levels[0]) for level_cell in levels]
    return [(cell * factor, [math.ceil(rows / factor), math.ceil(cols / factor)]) for factor in factors]


def _level_cells(levels: Any, layer_cell: float) -> list[float] | None:
    """Check an explicit list of level cell sizes (None for "auto").

    Raises
    ------
    ValueError
        Unless the list starts with the layer's own cell and each next cell is a bigger whole multiple of it.
    """
    if isinstance(levels, str):
        if levels != "auto":
            raise ValueError(f"levels must be 'auto' or a list of cell sizes in metres; got {levels!r}")
        return None
    cells = [float(_plain(cell)) for cell in levels]
    if not cells or not math.isclose(cells[0], layer_cell, rel_tol=1e-9):
        raise ValueError(f"levels start with the layer's own cell size, {layer_cell:g} m; got {cells}")
    previous = 1
    for cell in cells[1:]:
        factor = cell / cells[0]
        if not math.isclose(factor, round(factor), rel_tol=1e-9) or round(factor) <= previous:
            raise ValueError(
                f"each level's cell must be a bigger whole multiple of {cells[0]:g} m than the one before; got {cells}"
            )
        previous = round(factor)
    return [layer_cell * round(cell / cells[0]) for cell in cells]


def _plain_array(source: Any, base_grid: Grid) -> Values:
    """Check an array without a CRS: it must be 2D numbers with the base's shape (it is on the base grid).

    Arrays that slice (NumPy, ``zarr.Array``) are kept as they are, so they are read block by block; anything else
    (e.g. nested lists) becomes a NumPy array.
    """
    if isinstance(source, tuple):
        raise ValueError("a source is a file or URL, an array, a Zarr array, an xarray DataArray, or (array, Grid)")
    if hasattr(source, "shape") and hasattr(source, "dtype") and hasattr(source, "__getitem__"):
        values: Values = source
    else:
        values = np.asarray(source)
    if len(values.shape) != 2:
        raise ValueError(f"a layer is a 2D array, got {len(values.shape)} dimensions")
    if tuple(values.shape) != base_grid.shape:
        raise ValueError(
            f"an array without a CRS is on the base grid, so it needs the base's shape {base_grid.shape}; got "
            f"{tuple(values.shape)} (pass (array, Grid) to place it anywhere)"
        )
    dtype = np.dtype(values.dtype)
    if not (np.issubdtype(dtype, np.floating) or np.issubdtype(dtype, np.integer)):
        raise ValueError(f"layer values must be numbers, got {dtype}")
    return values


def _set_nodata(raster: Raster, nodata: Any) -> None:
    """Apply the user's nodata choice to a raster: "file" keeps its own, None means none, a number replaces it.

    A float value is rounded to the raster's own type (so -9999.9 matches float32 cells), and NaN means none (NaN is
    always no data).
    """
    if isinstance(nodata, str):
        if nodata != "file":
            raise ValueError(f"nodata must be 'file', a number or None; got {nodata!r}")
    else:
        raster.nodata = None if nodata is None else float(_plain(nodata))
    if not (np.issubdtype(raster.dtype, np.floating) or np.issubdtype(raster.dtype, np.integer)):
        raise ValueError(f"layer values must be numbers, got {raster.dtype}")
    if raster.nodata is not None and math.isnan(raster.nodata):
        raster.nodata = None
    _check_nodata(raster.nodata, raster.dtype)
    if raster.nodata is not None and np.issubdtype(raster.dtype, np.floating):
        raster.nodata = float(np.asarray(raster.nodata).astype(raster.dtype))


def _rebuildable(source: Any) -> str | None:
    """Keep the source for the recipe if it is a path or URL (anything else can't be saved; it is given again).

    A local path is kept as a full path, so a rebuild from another folder still finds the same file.
    """
    if not isinstance(source, str | Path):
        return None
    text = str(source)
    if "://" in text or text.startswith("/vsi") or not Path(text).exists():
        return text
    return str(Path(text).resolve())


def _nodata_choice(nodata: Any) -> Any:
    """Keep a nodata choice as JSON can hold it ("file", a number, or None; NaN is the same as None)."""
    nodata = _plain(nodata)
    if isinstance(nodata, float) and math.isnan(nodata):
        return None
    return nodata


def _crs_choice(crs: Any) -> Any:
    """Keep a CRS choice as JSON can hold it: words and EPSG codes as they are, CRS objects as WKT."""
    if crs is None or isinstance(crs, str | int):
        return crs
    return CRS.from_user_input(crs).to_wkt()


def _check_numbers(scale: Any, offset: Any) -> None:
    """Check scale and offset are finite numbers."""
    if not (math.isfinite(_plain(scale)) and math.isfinite(_plain(offset))):
        raise ValueError(f"scale and offset must be finite, got {scale} and {offset}")


def _check_saveable(arguments: dict[str, Any]) -> None:
    """Check a recipe's choices can be saved in zarrscape.json, before anything is built.

    Raises
    ------
    ValueError
        For a choice JSON can't hold (e.g. an object, or NaN).
    """
    try:
        json.dumps(arguments, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"a choice can't be saved in the store's recipe ({error}); pass plain numbers and text"
        ) from error


def _unused_path(path: Path) -> Path:
    """Find a path that doesn't exist yet: ``path`` itself, else ``path-2``, ``path-3``, ..."""
    candidate = path
    number = 2
    while candidate.exists():
        candidate = path.with_name(f"{path.name}-{number}")
        number += 1
    return candidate


def _check_nodata(nodata: float | None, dtype: np.dtype[Any]) -> None:
    """Check a nodata value can occur in an integer array (any number can be compared with floats)."""
    if nodata is None or not np.issubdtype(dtype, np.integer):
        return
    limits = np.iinfo(dtype)
    if not (math.isfinite(nodata) and nodata == math.floor(nodata) and limits.min <= nodata <= limits.max):
        raise ValueError(
            f"nodata {nodata:g} can't occur in {dtype} values (they are whole numbers {limits.min} to {limits.max})"
        )


def _check_inside(layer_grid: Grid, base_grid: Grid) -> None:
    """Check that a layer lies inside the base (it may cover only part of it)."""
    tolerance = 1e-6 * min(base_grid.cell)
    layer_left, layer_bottom, layer_right, layer_top = layer_grid.bounds
    base_left, base_bottom, base_right, base_top = base_grid.bounds
    # a coarser layer's last cells may overhang the base by less than one of its cells
    overhang = max(0.0, max(layer_grid.cell) - min(base_grid.cell))
    if (
        layer_left < base_left - tolerance
        or layer_top > base_top + tolerance
        or layer_right > base_right + overhang + tolerance
        or layer_bottom < base_bottom - overhang - tolerance
    ):
        raise ValueError(f"the layer's area {layer_grid.bounds} reaches outside the base's {base_grid.bounds}")


def _unfinished_creation(store_path: Path) -> dict[str, Any] | None:
    """Read the description of a store whose ``create`` stopped part-way (no layers yet); None for anything else."""
    description_path = store_path / DESCRIPTION_FILE
    if not description_path.is_file():
        return None
    description: dict[str, Any] = json.loads(description_path.read_text(encoding="utf-8"))
    if description.get("zarrscape_format") != FORMAT_VERSION or description.get("layers"):
        return None
    return description


def _check_deletable(store_path: Path) -> None:
    """Allow ``overwrite`` to delete only a zarrscape store or an empty folder, never anything else.

    A folder holding only an empty Zarr group counts as empty: a create stopped in its first moment leaves one.
    """
    if store_path.is_dir():
        contents = {entry.name for entry in store_path.iterdir()}
        if DESCRIPTION_FILE in contents or contents <= {"zarr.json"}:
            return
    raise ValueError(f"{store_path} isn't a zarrscape store, so it won't be deleted; choose another path")


def _blocks(shape: tuple[int, ...], size: int) -> Iterator[tuple[slice, slice]]:
    """Walk an array in square blocks (rows first)."""
    rows, cols = shape[0], shape[1]
    for row_start in range(0, rows, size):
        for col_start in range(0, cols, size):
            yield slice(row_start, min(row_start + size, rows)), slice(col_start, min(col_start + size, cols))


def _pieces(block: tuple[slice, slice], size: int) -> Iterator[tuple[slice, slice]]:
    """Walk one block (e.g. a shard) in square pieces (rows first)."""
    rows, cols = block
    for row_start in range(rows.start, rows.stop, size):
        for col_start in range(cols.start, cols.stop, size):
            yield slice(row_start, min(row_start + size, rows.stop)), slice(col_start, min(col_start + size, cols.stop))


def _in_parallel[Item, Result](
    workers: int, task: Callable[[Item], Result], items: list[Item], stop: threading.Event
) -> list[Result]:
    """Run ``task`` on every item with ``workers`` threads and return the results in the items' order.

    The first error (or Ctrl+C) sets ``stop``, cancels the items not yet started and is raised; tasks that check
    ``stop`` end early, so a failure never waits for the whole job to finish.
    """

    def guarded(item: Item) -> Result:
        # the failing worker sets stop itself, before its thread can pick up another item
        try:
            return task(item)
        except BaseException:
            stop.set()
            raise

    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(guarded, item) for item in items]
        try:
            wait(jobs, return_when=FIRST_EXCEPTION)
            for job in jobs:
                if job.done() and not job.cancelled() and job.exception() is not None:
                    job.result()
        except BaseException:
            stop.set()
            for job in jobs:
                job.cancel()
            raise
        return [job.result() for job in jobs]


def _default_workers(piece_size: int) -> int:
    """Choose the worker count: the CPU count - 1, but no more than fit in half the machine's memory (PLAN D22)."""
    wanted = max(1, (os.cpu_count() or 1) - 1)
    per_worker = piece_size * piece_size * BYTES_PER_PIECE_CELL
    fit = max(1, (_total_memory() // 2) // per_worker)
    return min(wanted, fit)


def _total_memory() -> int:
    """Find the machine's memory in bytes."""
    if sys.platform == "win32":
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [  # noqa: RUF012 (ctypes reads this class attribute)
                ("length", ctypes.c_ulong),
                ("memory_load", ctypes.c_ulong),
                ("total_physical", ctypes.c_ulonglong),
                ("available_physical", ctypes.c_ulonglong),
                ("total_page_file", ctypes.c_ulonglong),
                ("available_page_file", ctypes.c_ulonglong),
                ("total_virtual", ctypes.c_ulonglong),
                ("available_virtual", ctypes.c_ulonglong),
                ("available_extended_virtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.length = ctypes.sizeof(MemoryStatus)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        return int(status.total_physical)
    return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))


def _sync(file: Path) -> None:
    """Make sure a written file is on the disk (not only in the system's cache); a missing file is fine."""
    if not file.is_file():
        return
    with file.open("r+b") as handle:
        os.fsync(handle.fileno())


def _precise_fill(dtype: np.dtype[Any], nodata: float | None) -> Any:
    """Choose the fill value of a precise copy: NaN for floats; the nodata value (or 0) for integers."""
    if np.issubdtype(dtype, np.floating):
        return np.nan
    return int(nodata) if nodata is not None else 0


def _class_list(
    classes: dict[float, tuple[str, str]] | None,
    found: list[float],
    file_classes: dict[float, tuple[str | None, str | None]] | None,
) -> list[dict[str, Any]]:
    """List the classes of a categorical layer.

    The user's classes are listed as given. Otherwise every value found is listed, with its name and colour from the
    file when it has them (a colour table, category names), else its number and a colour from a 20-colour palette.
    """
    if classes is not None:
        return [{"value": value, "name": name, "color": colour} for value, (name, colour) in sorted(classes.items())]
    listed = []
    for number, value in enumerate(found):
        file_name, file_colour = (file_classes or {}).get(value, (None, None))
        listed.append(
            {
                "value": value,
                "name": file_name or str(int(value)),
                "color": file_colour or CLASS_COLOURS[number % len(CLASS_COLOURS)],
            }
        )
    return listed


def _default_range(info: KindInfo, summary: dict[str, float | None]) -> list[float] | None:
    """Choose the default colour range: the kind's fixed one, else the 2nd to 98th percentile.

    For differences the range is symmetric about 0.
    """
    if info.value_range is not None:
        return list(info.value_range)
    low = summary["p2"]
    high = summary["p98"]
    if low is None or high is None:
        return None
    if info.name == "difference":
        largest = max(abs(low), abs(high))
        return [-largest, largest]
    return [low, high]


def _read_sample_of_shards(array: zarr.Array[Any], tiles_per_shard: int) -> None:
    """Read the first tile of up to 5 shards chosen at random (Zarr checks each shard index's checksum)."""
    shard_size = tiles_per_shard * TILE_SIZE
    rows, cols = array.shape
    corners = [(row, col) for row in range(0, rows, shard_size) for col in range(0, cols, shard_size)]
    for row, col in random.sample(corners, min(5, len(corners))):
        array[row : min(row + TILE_SIZE, rows), col : min(col + TILE_SIZE, cols)]


def _get_array(root: zarr.Group, path: str) -> zarr.Array[Any]:
    """Get the array at ``path`` inside ``root`` (a group there is an error)."""
    node = root[path]
    if not isinstance(node, zarr.Array):
        raise TypeError(f"{path} is a group, not an array")
    return node


def _exists(root: zarr.Group, path: str) -> bool:
    """Whether a Zarr node exists at ``path`` inside ``root``."""
    try:
        root[path]
    except KeyError:
        return False
    return True


def _remove_if_empty(folder: Path) -> None:
    """Delete a folder (and Zarr's group file in it) when nothing else is left in it."""
    if not folder.is_dir():
        return
    leftovers = [entry for entry in folder.iterdir() if entry.name != "zarr.json"]
    if not leftovers:
        shutil.rmtree(folder)
