"""The store: a folder of layers on one base grid, each a pyramid of int16 tiles, written as Zarr v3 with sharding.

Layout (the format is described in ``docs/format.md``)::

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
import numbers
import os
import random
import re
import shutil
import sys
import threading
import uuid
import warnings
import zlib
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Protocol

import google_crc32c
import numpy as np
import zarr
from numpy.typing import NDArray
from pyproj import CRS, Transformer
from zarr.codecs import GzipCodec

from zarrscape.grid import Grid
from zarrscape.kinds import KindInfo, kind_info, pick_scale
from zarrscape.pyramid import COARSEN_METHODS, NO_DATA, TILE_SIZE, coarsen, level_shapes, pack, stats, unpack
from zarrscape.readers import (
    BandStack,
    MappedRaster,
    Raster,
    array_raster,
    choose_resampling,
    height_factor,
    open_bands,
    open_raster,
    source_cell,
)
from zarrscape.readers import band_names as name_bands
from zarrscape.readers import base_grid as choose_base_grid
from zarrscape.readers import layer_grid as choose_layer_grid

FORMAT_VERSION = "0.1"
DESCRIPTION_FILE = "zarrscape.json"
BUILD_FOLDER = "_build"  # unfinished layer builds: progress, settings and temporary full-precision levels
REBUILD_FOLDER = "_rebuild"  # a layer being rebuilt is written here, then swapped in when finished
# the add_layer choices a recipe keeps, and the extra ones of Store.create
LAYER_CHOICES = (
    "kind", "resolution", "resampling", "coarsen", "levels", "classes", "colormap", "range", "date", "band", "bands",
    "band_names", "views", "nodata", "units", "vertical_units", "scale", "offset", "precision", "precise", "label",
)  # fmt: skip
VIEW_TYPES = {1: "band", 2: "normalized_difference", 3: "rgb"}  # a band layer's views, by how many bands they use
LAYER_DEFAULTS = {"bands": "all", "band_names": None, "views": None}  # for recipes saved before band layers
BASE_CHOICES = (
    "base_kind", "crs", "resolution", "bounds", "bounds_crs", "resampling", "band", "nodata", "units",
    "vertical_units", "scale", "offset", "precision", "precise", "label",
)  # fmt: skip
BASE_KEY = "base"
SAMPLE_SIZE = 1_000_000  # cells sampled for the colour statistics (min and max are exact)
PIECE_SIZE = 4096  # a worker reads, packs and writes this many cells per side at a time
BYTES_PER_PIECE_CELL = 40  # a worker's peak memory per cell of its piece (measured: about 32 bytes)
# a layer whose scanned values fit in this much memory (and in an eighth of the machine's) is read only once: the scan
# keeps its blocks for level 0; a bigger layer is read again, piece by piece, in bounded memory
KEEP_SCAN_BYTES = 2 * 1024**3
EMPTY_TILE = 2**64 - 1  # a sharding-index entry for a tile that isn't stored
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
        compression_level: int = 1,
        precision: float | str = "auto",
        precise: bool = True,
        transform: ValuesFunction | None = None,
        label: str | None = None,
        workers: int | None = None,
    ) -> "Store":
        """Make a new store with its base map.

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
            The store's CRS, always projected in metres: "auto" = the file's own when it is in metres,
            else the local UTM zone (degrees and feet); "native" = the file's own; or any EPSG code / WKT.
        resolution : default "native"
            The base's cell size: "native" (the file's own; after a reprojection, GDAL's suggestion rounded down to
            1, 2, 2.5 or 5 x 10^n m), metres, ``"2x"`` (coarser than native) or ``"1/2"`` (finer).
        bounds : (xmin, ymin, xmax, ymax), optional
            Crop to this area, in ``bounds_crs``.
        bounds_crs : default "store"
            The CRS of ``bounds``: "store" (the store's CRS), "lonlat", or any EPSG code / WKT.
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
            the band's unit tag or the vertical CRS; when neither says and the map is in feet, it is an error.
        scale, offset, title, precision, precise, transform, label, workers
            As in :meth:`add_layer`; ``title`` is shown by the viewer.
        overwrite : bool, default False
            Replace an existing zarrscape store (or an empty folder) at ``path``; otherwise that is an error. Any
            other folder is never deleted.
        tiles_per_shard : int, default 64
            The most tiles per shard side (a power of two): 64 gives shards of up to 16,384 cells a side. Each array
            uses the largest size up to this that still gives it at least 16 shards, so small arrays are written by
            many workers at once; smaller shards mean more files.
        compression_level : int, default 1
            gzip level, 1 (fast, larger) to 9 (slow, smaller). Level 1 compresses about 5 x faster than 6 and its
            files are only 1-3 % bigger.

        Returns
        -------
        Store

        Raises
        ------
        ValueError
            For a base without a CRS, a CRS that isn't projected metres, a bad resolution or resampling, an existing
            store without ``overwrite`` (or a folder that isn't a store), a bad ``tiles_per_shard`` or
            ``compression_level``, or the errors of :meth:`add_layer`.

        Examples
        --------
        >>> import tempfile
        >>> grid = Grid(32611, (10.0, 0.0, 600000.0, 0.0, -10.0, 5000000.0), (100, 90))
        >>> store = Store.create(tempfile.mkdtemp() + "/site.zarr", (np.full((100, 90), 2000.0), grid), title="Flat")
        >>> store.ground, store.grid.shape
        ('base', (100, 90))
        >>> Store.create("site.zarr", "dem.tif", resolution=2.0, title="My site")  # doctest: +SKIP
        """
        store_path = Path(path)
        if tiles_per_shard < 1 or tiles_per_shard & (tiles_per_shard - 1):
            raise ValueError(f"tiles_per_shard must be a power of two (1, 2, 4, ..., 64), got {tiles_per_shard}")
        if not 1 <= compression_level <= 9:
            raise ValueError(f"compression_level must be 1 to 9, got {compression_level}")
        if base_kind == "bands":
            raise ValueError("the base is one band (e.g. terrain); add several bands with add_layer(kind='bands')")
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
                rasters=[raster],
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

        Examples
        --------
        >>> import tempfile
        >>> grid = Grid(32611, (10.0, 0.0, 600000.0, 0.0, -10.0, 5000000.0), (100, 90))
        >>> path = tempfile.mkdtemp() + "/site.zarr"
        >>> _ = Store.create(path, (np.full((100, 90), 2000.0), grid), title="Flat")
        >>> Store.open(path).title
        'Flat'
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
        bands: Any = "all",
        band_names: list[str] | None = None,
        views: dict[str, Any] | None = None,
        nodata: Any = "file",
        units: str | None = "file",
        vertical_units: str = "file",
        scale: float = 1.0,
        offset: float = 0.0,
        precision: float | str = "auto",
        precise: bool | None = None,
        transform: ValuesFunction | None = None,
        label: str | None = None,
        workers: int | None = None,
        resume: bool = True,
    ) -> None:
        """Add a layer on top of the base.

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
            terrain, continuous, difference, coherence, fraction, phase, categorical or bands; it sets the defaults.
            Phase values outside -pi to pi are wrapped into that range (the same angles). Categorical values must be
            whole numbers. "bands" keeps several bands: its ``source`` is a multi-band file or URL, a 3D
            DataArray, or a list of single-band sources (paths, URLs, ``(path, band)``, ``(array, Grid)``); each band
            gets its own int16 step and statistics.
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
            Which band of a multi-band file (one-band kinds).
        bands : default "all"
            kind "bands": the bands of a multi-band file to keep, counted from 1, e.g. ``[4, 3, 2]``.
        band_names : list of str, optional
            kind "bands": a name per band; default: the file's band descriptions or file names, else "band 1", ...
        views : dict, optional
            kind "bands": ways to show it, ``{name: [band names]}``: 1 name = that band with a colour scale; 2 = the
            normalised difference (a - b) / (a + b), e.g. a snow index; 3 = red, green and blue. Default: "true
            colour" when bands are named red, green and blue.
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
        precise : bool, optional
            Keep a full-precision copy of level 0: the source's own values and type when nothing changes
            them (an exact copy, or a method that keeps source values), else floats. Default: yes, except for band
            layers, whose copy (if asked for) is float64 with NaN for no data, whatever the files' type.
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

        Examples
        --------
        >>> import tempfile
        >>> grid = Grid(32611, (10.0, 0.0, 600000.0, 0.0, -10.0, 5000000.0), (100, 90))
        >>> store = Store.create(tempfile.mkdtemp() + "/site.zarr", (np.full((100, 90), 2000.0), grid))
        >>> store.add_layer("snow", np.full((100, 90), 1.5), date="2021-03-15", units="m")
        >>> [layer["key"] for layer in store.layers]
        ['base', 'snow@2021-03-15']
        >>> store.add_layer("depth", "depth.tif", resolution="native", colormap="blues")  # doctest: +SKIP
        >>> store.add_layer("landsat", "landsat.tif", kind="bands", bands=[4, 3, 2])  # doctest: +SKIP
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
            bands=bands,
            band_names=band_names,
            views=views,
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
        bands: Any,
        band_names: list[str] | None,
        views: dict[str, Any] | None,
        nodata: Any,
        units: str | None,
        vertical_units: str,
        scale: float,
        offset: float,
        precision: float | str,
        precise: bool | None,
        transform: ValuesFunction | None,
        label: str | None,
        workers: int | None,
        resume: bool,
        replacing: bool,
    ) -> None:
        """Open a layer's source, map it onto its grid and build it (see :meth:`add_layer`)."""
        is_band_layer = kind == "bands"
        if not is_band_layer and (bands != "all" or band_names is not None or views is not None):
            raise ValueError("bands, band_names and views are for band layers (kind='bands')")
        rasters = _open_layer_source(source, kind=kind, band=band, bands=bands, grid=self._grid)
        try:
            for raster in rasters:
                _set_nodata(raster, nodata)
            info = kind_info(kind)
            grid, resolution_note = _grid_of_bands(rasters, self._grid, resolution)
            methods = []
            resampling_notes = []
            for raster in rasters:
                method, note = choose_resampling(resampling, info, source_cell(raster, self._grid.crs), grid.cell[0])
                methods.append(method)
                resampling_notes.append(note)
            names = name_bands(rasters, band_names) if is_band_layer else None
            chosen_views = _views(views, names) if names is not None else None
            values: MappedRaster | BandStack = (
                BandStack(rasters, grid, methods) if is_band_layer else MappedRaster(rasters[0], grid, methods[0])
            )
            resampling_note = (
                resampling_notes[0]
                if len(set(resampling_notes)) == 1
                else "; ".join(f"{name}: {note}" for name, note in zip(names or [], resampling_notes, strict=True))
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
                "bands": bands if isinstance(bands, str) else [int(number) for number in bands],
                "band_names": None if band_names is None else [str(name) for name in band_names],
                "views": None if views is None else {str(view): _view_bands(chosen) for view, chosen in views.items()},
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
                values,
                rasters=rasters,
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
                precise=(not is_band_layer) if precise is None else precise,
                transform=transform,
                label=label,
                workers=workers,
                resume=resume,
                restart_hint="pass resume=False to start over",
                notes={"resolution": resolution_note, "resampling": resampling_note},
                arguments=arguments,
                replacing=replacing,
                band_names=names,
                views=chosen_views,
            )
        finally:
            for raster in rasters:
                raster.close()

    def _add(
        self,
        name: str,
        values: MappedRaster | BandStack,
        *,
        rasters: list[Raster],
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
        band_names: list[str] | None = None,
        views: dict[str, dict[str, Any]] | None = None,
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
            metres_per_unit, height_note = height_factor(rasters[0], vertical_units)
            layer_units: str | None = "m"
        else:
            metres_per_unit, height_note = 1.0, None
            layer_units = rasters[0].units if units == "file" else units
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
            precise_dtype = np.dtype(source_dtype.name)  # e.g. ">f8" becomes "float64"
        else:
            precise_dtype = np.dtype("float64")

        def prepare(block: NDArray[Any]) -> NDArray[np.float64]:
            """Turn source values into layer values: no data to NaN, then metres, scale, offset and the transform.

            Works on one float64 copy of the block, in place, skipping steps that change nothing (x 1, + 0).
            """
            numbers = np.array(block, dtype=np.float64)  # always a copy: the source block itself stays as it was
            if block_nodata is not None:
                numbers[block == block_nodata] = np.nan
            if total_scale != 1.0:
                numbers *= total_scale
            if offset != 0.0:
                numbers += offset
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
            "source": rasters[0].name if len(rasters) == 1 else [raster.name for raster in rasters],
            "source_file": rasters[0].identity if len(rasters) == 1 else [raster.identity for raster in rasters],
            "band": arguments["band"] if band_names is None else [raster.band for raster in rasters],
            **notes,
            "kind": kind,
            "coarsen": method,
            "levels": "auto" if level_cells is None else level_cells,
            "cell": layer_grid.cell[0],
            "precision": precision,
            "nodata": rasters[0].nodata if len(rasters) == 1 else [raster.nodata for raster in rasters],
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
            band_names=band_names,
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
        layer["classes"] = (
            _class_list(classes, builder.class_values, rasters[0].classes) if kind == "categorical" else None
        )
        if band_names is None:
            layer["range"] = list(colour_range) if colour_range is not None else _default_range(info, layer["stats"])
        else:
            # each band's own colour range (its brightness stretch in RGB views); the layer as a whole has none
            for band in layer["bands"]:
                band["range"] = list(colour_range) if colour_range is not None else _default_range(info, band["stats"])
            layer.update({"scale_factor": None, "add_offset": None, "stats": None, "range": None, "views": views})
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
        """Put a rebuilt layer in place of the old one.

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

        Examples
        --------
        >>> store.rebuild_layer("depth", resolution=6.0)  # doctest: +SKIP
        >>> store.rebuild_layer("depth", source="depth_v2.tif")  # doctest: +SKIP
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
        source = changes.pop("source", _saved_source(arguments["source"]))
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
        (``<path>.rebuild``) and swapped in when it is finished; only then is the old one deleted. A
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

        Examples
        --------
        >>> store.rebuild(resolution=5.0)  # doctest: +SKIP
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
                sources.get(layer["key"], _saved_source(arguments["source"])),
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
            source = sources.get(key, _saved_source(layer["recipe"]["arguments"]["source"]))
            try:
                rasters = _open_layer_source(
                    source, kind=choices["kind"], band=choices["band"], bands=choices["bands"], grid=new_base
                )
                try:
                    grid, _ = _grid_of_bands(rasters, new_base, choices["resolution"])
                    _level_cells(choices["levels"], grid.cell[0])
                finally:
                    for raster in rasters:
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

        Examples
        --------
        >>> import tempfile
        >>> grid = Grid(32611, (10.0, 0.0, 600000.0, 0.0, -10.0, 5000000.0), (100, 90))
        >>> store = Store.create(tempfile.mkdtemp() + "/site.zarr", (np.full((100, 90), 2000.0), grid))
        >>> store.set_ground(None)  # a flat map: no 3D terrain
        >>> store.ground is None
        True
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

        Examples
        --------
        >>> import tempfile
        >>> grid = Grid(32611, (10.0, 0.0, 600000.0, 0.0, -10.0, 5000000.0), (100, 90))
        >>> store = Store.create(tempfile.mkdtemp() + "/site.zarr", (np.full((100, 90), 2000.0), grid))
        >>> store.add_layer("snow", np.full((100, 90), 1.5))
        >>> store.remove_layer("snow")
        >>> [layer["key"] for layer in store.layers]
        ['base']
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
        band: str | int | None = None,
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
        band : str or int, optional
            A band layer's band, by name or number (counted from 0); default: every band.

        Returns
        -------
        numpy.ndarray
            Display tiles as float64 with NaN for no data; the precise copy in its own dtype. A band layer read without
            ``band`` gives (band, rows, cols).

        Raises
        ------
        ValueError
            For a level that doesn't exist, ``precise`` on a layer without a precise copy or with ``level`` > 0, or a
            band the layer doesn't have (or ``band`` on a one-band layer).

        Examples
        --------
        >>> import tempfile
        >>> grid = Grid(32611, (10.0, 0.0, 600000.0, 0.0, -10.0, 5000000.0), (100, 90))
        >>> store = Store.create(tempfile.mkdtemp() + "/site.zarr", (np.full((100, 90), 2000.0), grid))
        >>> store.add_layer("snow", np.full((100, 90), 1.5))
        >>> values = store.read("snow")
        >>> values.shape, float(values[0, 0])
        ((100, 90), 1.5)
        >>> float(store.read("snow", precise=True)[0, 0])  # the full-precision copy
        1.5
        """
        layer = self._layer(key)
        rows, cols = window if window is not None else (slice(None), slice(None))
        band_numbers = self._band_numbers(layer, band)
        if precise:
            if layer["precise"] is None:
                raise ValueError(f"layer {key!r} has no precise copy (it was added with precise=False)")
            if level != 0:
                raise ValueError("the precise copy is level 0 only")
            precise_array = zarr.open_array(self._path / layer["precise"]["path"], mode="r")
            if band_numbers is None:
                exact: NDArray[Any] = np.asarray(precise_array[rows, cols])
            else:
                exact = np.stack([np.asarray(precise_array[number, rows, cols]) for number in band_numbers])
                exact = exact[0] if band is not None else exact
            return exact
        if not 0 <= level < len(layer["levels"]):
            raise ValueError(f"layer {key!r} has levels 0 to {len(layer['levels']) - 1}, not {level}")
        level_array = zarr.open_array(self._path / layer["levels"][level]["path"], mode="r")
        if band_numbers is None:
            return unpack(np.asarray(level_array[rows, cols]), layer["scale_factor"], layer["add_offset"])
        values = np.stack(
            [
                unpack(
                    np.asarray(level_array[number, rows, cols]),
                    layer["bands"][number]["scale_factor"],
                    layer["bands"][number]["add_offset"],
                )
                for number in band_numbers
            ]
        )
        return values[0] if band is not None else values

    @staticmethod
    def _band_numbers(layer: dict[str, Any], band: str | int | None) -> list[int] | None:
        """Pick the bands a read wants: None for a one-band layer, else band numbers (all bands without ``band``)."""
        bands = layer.get("bands")
        if not bands:
            if band is not None:
                raise ValueError(f"layer {layer['key']!r} has one band; band= is for band layers")
            return None
        names = [entry["name"] for entry in bands]
        if band is None:
            return list(range(len(names)))
        if isinstance(band, str):
            if band not in names:
                raise ValueError(f"layer {layer['key']!r} has no band {band!r}; its bands are {names}")
            return [names.index(band)]
        if isinstance(band, bool) or not 0 <= band < len(names):
            raise ValueError(f"layer {layer['key']!r} has bands 0 to {len(names) - 1}, not {band!r}")
        return [int(band)]

    def validate(self) -> list[str]:
        """Check the store; returns the problems found (an empty list = valid).

        Checks that every listed level and precise copy exists with its listed shape and type, that the levels match
        the layer's grid, that every layer lines up with the base and lies inside it, that the ground is a terrain
        layer, that no build was left unfinished, and that a random sample of shards reads back (Zarr checks each
        shard index's checksum).

        Examples
        --------
        >>> import tempfile
        >>> grid = Grid(32611, (10.0, 0.0, 600000.0, 0.0, -10.0, 5000000.0), (100, 90))
        >>> store = Store.create(tempfile.mkdtemp() + "/site.zarr", (np.full((100, 90), 2000.0), grid))
        >>> store.validate()
        []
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
        bands = len(layer["bands"]) if layer.get("bands") else None
        arrays = [(f"level {number}", level, "int16") for number, level in enumerate(layer["levels"])]
        if layer["precise"] is not None:
            arrays.append(("precise copy", layer["precise"], layer["precise"]["dtype"]))
        for name, entry, dtype in arrays:
            problem = self._array_problem(entry, dtype, bands)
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

    def _array_problem(self, entry: dict[str, Any], dtype: str, bands: int | None) -> str | None:
        """Check one listed array: it opens, has the listed shape, type and shard size, and a sample of shards reads.

        A band layer's arrays have the band count before the listed (rows, cols).
        """
        try:
            array = zarr.open_array(self._path / entry["path"], mode="r")
        except Exception as error:  # any failure to open is a problem to report
            return f"can't be opened ({error})"
        expected_shape = entry["shape"] if bands is None else [bands, *entry["shape"]]
        if list(array.shape) != expected_shape:
            return f"shape {list(array.shape)}, listed as {expected_shape}"
        if array.dtype != np.dtype(dtype):
            return f"type {array.dtype}, not {dtype}"
        shard_tiles = (array.shards or array.chunks)[-1] // TILE_SIZE
        if shard_tiles != entry.get("tiles_per_shard", self._description["tiles_per_shard"]):
            return f"{shard_tiles} tiles per shard, listed as {entry.get('tiles_per_shard')}"
        try:
            _read_sample_of_shards(array)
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
            step_text = f"{layer['scale_factor']:g}" if layer.get("scale_factor") is not None else "per band"
            lines.append(
                f"{layer['key']:<28} {layer['kind']:<12} {cell_text:<22} {len(cells):>6} {step_text:>10} "
                f"{precise_text:>9}"
            )
            if layer.get("bands"):
                lines.append(f"{'':<4}bands: {', '.join(entry['name'] for entry in layer['bands'])}")
                for view, chosen in (layer.get("views") or {}).items():
                    lines.append(f"{'':<4}view {view!r}: {chosen['type']} of {', '.join(chosen['bands'])}")
        return "\n".join(lines)

    # ------------------------------------------------------------------ the description file
    def _write_description(self) -> None:
        """Write ``zarrscape.json`` with a new build number (atomically) and refresh Zarr's consolidated metadata."""
        self._description["build"] = _new_build()
        # longitude and latitude over the base, for the viewer's readout (the browser can't convert coordinates)
        self._description["base"].setdefault("lonlat", lonlat_table(self._grid))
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
    """What the scan found in one band of one piece of a layer."""

    lowest: float
    highest: float
    valid_cells: int
    sample: NDArray[np.float64]
    classes: set[float]

    @classmethod
    def empty(cls) -> "_PieceScan":
        """Make the scan of a piece (or band) without any data."""
        return cls(math.inf, -math.inf, 0, np.array([], dtype=np.float64), set())


class _ShardFile:
    """One shard file being written by one worker: tiles appended as they are made, the index added at the end.

    The bytes are exactly what Zarr's sharding codec writes (each tile's raw little-endian values, gzip'd; then
    (offset, nbytes) as uint64 per tile in C order and the index's crc32c), so any Zarr reader reads it. The file is
    written under a temporary name and renamed into place only when complete: a crash never leaves a shard that looks
    finished. Compressing here, in the worker, lets every core work at once.
    """

    def __init__(self, path: Path, tiles_per_shard: int, compression_level: int) -> None:
        """Start writing the shard that will live at ``path``."""
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex}.partial")
        self.file = self.temporary.open("wb")
        self.index = np.full((tiles_per_shard, tiles_per_shard, 2), EMPTY_TILE, dtype="<u8")
        self.position = 0
        self.compression_level = compression_level

    def add(self, tile_row: int, tile_col: int, tile: NDArray[Any]) -> None:
        """Compress and append one full 256 x 256 tile (its place in the shard: row and column of tiles)."""
        compressor = zlib.compressobj(self.compression_level, zlib.DEFLATED, 31)  # 31: the gzip format
        raw = np.ascontiguousarray(tile, dtype=tile.dtype.newbyteorder("<")).tobytes()
        encoded = compressor.compress(raw) + compressor.flush()
        self.file.write(encoded)
        self.index[tile_row, tile_col] = (self.position, len(encoded))
        self.position += len(encoded)

    def finish(self) -> None:
        """Write the index, make it durable and move the shard into place (a shard without tiles isn't written)."""
        if self.position == 0:
            self.file.close()
            self.temporary.unlink()
            self.path.unlink(missing_ok=True)
            return
        index = self.index.tobytes()
        self.file.write(index + int(google_crc32c.value(index)).to_bytes(4, "little"))
        self.file.flush()
        os.fsync(self.file.fileno())
        self.file.close()
        os.replace(self.temporary, self.path)

    def abandon(self) -> None:
        """Drop an unfinished shard (after a failure)."""
        self.file.close()
        self.temporary.unlink(missing_ok=True)


class _TemporaryLevel:
    """A level's full-precision values, kept until the levels made from it are built: one ``.npy`` file per chunk.

    Plain files keep every worker busy (no shared writer). A chunk is exactly what one piece writes, so no two
    workers write the same file; a chunk without data isn't written, and reads as NaN.
    """

    def __init__(self, folder: Path, shape: tuple[int, int, int], chunk: int) -> None:
        """Use ``folder`` for a (band, rows, cols) level stored in square chunks of ``chunk`` cells."""
        self.folder = folder
        self.shape = shape
        self.chunk = chunk

    def save(self, row: int, col: int, values: NDArray[np.float64]) -> Path | None:
        """Write the chunk whose top-left cell is (row, col); None (and nothing written) if it has no data."""
        if not np.isfinite(values).any():
            return None
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / f"{row // self.chunk}_{col // self.chunk}.npy"
        np.save(path, values)
        return path

    def read(self, rows: slice, cols: slice) -> NDArray[np.float64]:
        """Read a (band, rows, cols) block, gathered from the chunks it covers."""
        block = np.full((self.shape[0], rows.stop - rows.start, cols.stop - cols.start), np.nan)
        for chunk_row in range(rows.start // self.chunk, (rows.stop - 1) // self.chunk + 1):
            for chunk_col in range(cols.start // self.chunk, (cols.stop - 1) // self.chunk + 1):
                path = self.folder / f"{chunk_row}_{chunk_col}.npy"
                if not path.is_file():
                    continue
                values = np.load(path)
                top = chunk_row * self.chunk
                left = chunk_col * self.chunk
                row_start = max(rows.start, top)
                row_stop = min(rows.stop, top + values.shape[1])
                col_start = max(cols.start, left)
                col_stop = min(cols.stop, left + values.shape[2])
                block[
                    :, row_start - rows.start : row_stop - rows.start, col_start - cols.start : col_stop - cols.start
                ] = values[:, row_start - top : row_stop - top, col_start - left : col_stop - left]
        return block

    def has_data(self, rows: slice, cols: slice) -> bool:
        """Whether any chunk under the block was written."""
        return any(
            (self.folder / f"{chunk_row}_{chunk_col}.npy").is_file()
            for chunk_row in range(rows.start // self.chunk, (rows.stop - 1) // self.chunk + 1)
            for chunk_col in range(cols.start // self.chunk, (cols.stop - 1) // self.chunk + 1)
        )


class _Stopped(Exception):
    """A worker stopping early because another one failed."""


class _LayerBuilder:
    """Build one layer: scan it, write level 0 (+ precise copy), then each coarser level, shard by shard.

    A layer has one or more bands. Blocks are always handled as (band, rows, cols); a single-band layer's arrays are
    2D (rows, cols), a band layer's are 3D (band, rows, cols) with one band per tile. Each level has its
    own shard size, so a medium-sized layer still spreads over every worker.
    """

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
        band_names: list[str] | None = None,
        folder: str | None = None,
    ) -> None:
        """Gather what the build needs (see :meth:`Store.add_layer`).

        ``band_names`` makes a band layer (3D arrays); without it the layer has one band (2D arrays). ``folder`` is
        where the arrays are written, if not the layer's own folder (a rebuild writes beside it); the description
        lists them under the layer's key.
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
        self.band_names = band_names
        self.band_count = 1 if band_names is None else len(band_names)
        self.compression_level = store._description["compression_level"]
        self.build_folder = store.path / BUILD_FOLDER / key
        self.class_values: list[float] = []
        self.fingerprints: list[str] = []
        self.progress_lock = threading.Lock()
        # the scan's blocks, kept for level 0 when the whole layer fits; the source's own values are kept
        # too only for an integer precise copy (a float one is made from the prepared values)
        self.keep_source = precise_dtype is not None and np.issubdtype(precise_dtype, np.integer)
        cell_bytes = self.band_count * (8 + (np.dtype(values.dtype).itemsize if self.keep_source else 0))
        self.keep_scan = layer_grid.shape[0] * layer_grid.shape[1] * cell_bytes <= min(
            KEEP_SCAN_BYTES, _total_memory() // 8
        )
        self.kept: dict[tuple[int, int], tuple[NDArray[Any], NDArray[np.float64]]] = {}
        # each level's cells, as a whole multiple of level 0's: 1, 2, 4, ... (auto) or the user's list
        self.explicit_levels = level_cells is not None
        if level_cells is None:
            self.factors = [2**number for number in range(len(level_shapes(layer_grid.shape)))]
        else:
            self.factors = [round(cell / level_cells[0]) for cell in level_cells]
        rows, cols = layer_grid.shape
        self.shapes = [(math.ceil(rows / factor), math.ceil(cols / factor)) for factor in self.factors]
        largest = store._description["tiles_per_shard"]
        self.tiles_per_shard = [_tiles_per_shard(shape, largest) for shape in self.shapes]
        self.shard_sizes = [tiles * TILE_SIZE for tiles in self.tiles_per_shard]
        self.piece_sizes = [min(PIECE_SIZE, size) for size in self.shard_sizes]
        self.workers = workers or _default_workers(self.piece_sizes[0], self.band_count)

    # ---- the whole build
    def build(self, resume: bool) -> dict[str, Any]:
        """Run the whole build and return the layer's description (without the user-facing fields)."""
        fresh = self._start(resume)
        try:
            found = self._scan()
            scales = []
            for band in found:
                if self.info.name == "phase":
                    # coarser levels hold circular means, anywhere in -pi to pi: the step must fit all of it
                    scales.append(pick_scale(np.array([-math.pi, math.pi]), "phase", self.precision))
                else:
                    scales.append(pick_scale(np.array([band.lowest, band.highest]), self.info.name, self.precision))
            self._check_scan(fresh, found, scales)
        except Exception:
            if fresh:
                # nothing was written yet: leave no unfinished build behind
                shutil.rmtree(self.build_folder, ignore_errors=True)
                _remove_if_empty(self.store.path / BUILD_FOLDER)
            raise
        self.class_values = sorted(found[0].classes)
        # the consolidated metadata is a snapshot from before this layer's arrays existed: read the folder itself
        root = zarr.open_group(self.store.path, mode="a", zarr_format=3, use_consolidated=False)
        level_paths = [f"{self.key}/{number}" for number in range(len(self.shapes))]
        array_paths = [f"{self.folder}/{number}" for number in range(len(self.shapes))]
        for number in range(len(self.shapes)):
            self._array(root, array_paths[number], number, "int16", NO_DATA, scales, no_data=NO_DATA)
        precise_entry = None
        if self.precise_dtype is not None:
            precise_fill = _precise_fill(self.precise_dtype, self.nodata)
            integer_nodata = np.issubdtype(self.precise_dtype, np.integer) and self.nodata is not None
            # floats mark no data with NaN; integers only when the source had a no-data value
            self._array(
                root,
                f"{self.folder}/precise",
                0,
                self.precise_dtype,
                precise_fill,
                None,
                no_data=precise_fill if integer_nodata else None,
            )
            precise_entry = {
                "path": f"{self.key}/precise",
                "dtype": str(self.precise_dtype),
                "cell": self.layer_grid.cell[0],
                "shape": list(self.shapes[0]),
                "tiles_per_shard": self.tiles_per_shard[0],
                "nodata": precise_fill if integer_nodata else None,
            }
        if self.explicit_levels:
            self._write_level(0, array_paths, scales)
            for number in range(1, len(self.shapes)):
                self._write_explicit_level(number, array_paths[number], scales)
        else:
            for number in range(len(self.shapes)):
                self._write_level(number, array_paths, scales)
        shutil.rmtree(self.build_folder, ignore_errors=True)
        _remove_if_empty(self.store.path / BUILD_FOLDER)
        cells = self.layer_grid.shape[0] * self.layer_grid.shape[1]
        summaries = [band.summary(cells) for band in found]
        description: dict[str, Any] = {
            "grid": self.layer_grid.to_json(),
            "levels": [
                {
                    "path": level_paths[number],
                    "cell": self.layer_grid.cell[0] * self.factors[number],
                    "shape": list(shape),
                    "tiles_per_shard": self.tiles_per_shard[number],
                }
                for number, shape in enumerate(self.shapes)
            ],
            "precise": precise_entry,
        }
        if self.band_names is None:
            description.update({"scale_factor": scales[0][0], "add_offset": scales[0][1], "stats": summaries[0]})
        else:
            description["bands"] = [
                {"name": name, "scale_factor": scale, "add_offset": offset, "stats": summary}
                for name, (scale, offset), summary in zip(self.band_names, scales, summaries, strict=True)
            ]
        return description

    # ---- resuming
    def _start(self, resume: bool) -> bool:
        """Start fresh (returns True), or check an unfinished build of this layer has the same settings and resume it.

        Resuming also clears any half-written file a hard stop left behind (shards are written as ``*.partial`` files,
        then renamed), and ends a progress line a crash cut short, so the next line isn't joined to it.
        """
        settings_file = self.build_folder / "settings.json"
        settings = {
            "recipe": self.recipe,
            "shape": list(self.values.shape),
            "dtype": str(np.dtype(self.values.dtype)),
            "bands": self.band_names,
            "grid": self.layer_grid.to_json(),
            "precise_dtype": None if self.precise_dtype is None else str(self.precise_dtype),
            "shard_sizes": self.shard_sizes,
            "piece_sizes": self.piece_sizes,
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
            progress = self.build_folder / "progress.txt"
            if progress.is_file() and not progress.read_bytes().endswith(b"\n") and progress.stat().st_size:
                with progress.open("a", encoding="utf-8") as ending:
                    ending.write("\n")
            return False
        shutil.rmtree(self.build_folder, ignore_errors=True)
        shutil.rmtree(self.store.path / self.folder, ignore_errors=True)
        self.build_folder.mkdir(parents=True)
        settings_file.write_text(json.dumps(settings), encoding="utf-8")
        return True

    def _check_scan(self, fresh: bool, found: list["_BandScan"], scales: list[tuple[float, float]]) -> None:
        """Save what the scan found, or, when resuming, check the values haven't changed since the build began."""
        record = {
            "bands": [
                {
                    "lowest": band.lowest if band.valid_cells else None,
                    "highest": band.highest if band.valid_cells else None,
                    "valid_cells": band.valid_cells,
                    "classes": sorted(band.classes),
                }
                for band in found
            ],
            "scales": scales,
            "fingerprints": self.fingerprints,
        }
        scan_file = self.build_folder / "scan.json"
        if fresh or not scan_file.is_file():
            scan_file.write_text(json.dumps(record), encoding="utf-8")
            return
        if json.loads(scan_file.read_text(encoding="utf-8")) != json.loads(json.dumps(record)):
            raise ValueError(
                f"layer {self.key!r}'s values changed since its unfinished build began; {self.restart_hint}"
            )

    def _done_shards(self) -> set[str]:
        """List the shards already written (one line each in progress.txt).

        Only whole lines count: a line cut short by a crash (no newline yet) could name another shard.
        """
        progress = self.build_folder / "progress.txt"
        if not progress.is_file():
            return set()
        whole_lines = progress.read_text(encoding="utf-8", errors="replace").split("\n")[:-1]
        return {line for line in whole_lines if line}

    def _sync_progress(self) -> None:
        """Make sure every recorded shard is on the disk (once per level, before that level's inputs are deleted)."""
        with self.progress_lock:
            _sync(self.build_folder / "progress.txt")

    def _mark_done(self, shard_name: str) -> None:
        """Record one finished shard.

        The shard's files are already on the disk (synced), so this line needs no sync of its own: losing it in a
        crash only means writing that shard again, from inputs that are kept until the whole level's lines are synced
        (:meth:`_sync_progress`). Syncing every line, under the lock, made the workers wait in turn.
        """
        with self.progress_lock, (self.build_folder / "progress.txt").open("a", encoding="utf-8") as progress:
            progress.write(shard_name + "\n")

    # ---- reading blocks
    def _source_block(self, rows: slice, cols: slice) -> tuple[NDArray[Any], NDArray[np.float64]]:
        """Read one block of the source as (band, rows, cols): its own values, and the layer's values (prepared).

        A block the scan kept is handed over instead (once; its memory is freed as level 0 uses it).
        """
        kept = self.kept.pop((rows.start, cols.start), None)
        if kept is not None:
            return kept
        source = np.asarray(self.values[rows, cols])
        if source.ndim == 2:
            source = source[np.newaxis]
        if len(source) == 1:
            prepared = self.prepare(source[0])[np.newaxis]  # no stacking copy for one band
        else:
            prepared = np.stack([self.prepare(band) for band in source])
        return source, prepared

    def _pieces_of_level(self, number: int) -> list[tuple[slice, slice]]:
        """List a level's pieces, shard by shard."""
        return [
            piece
            for shard in _blocks(self.shapes[number], self.shard_sizes[number])
            for piece in _pieces(shard, self.piece_sizes[number])
        ]

    # ---- the passes
    def _scan(self) -> list["_BandScan"]:
        """Read the source once: each band's exact range, valid cells, colour sample, and categories' classes."""
        total_cells = self.layer_grid.shape[0] * self.layer_grid.shape[1]
        share = min(1.0, SAMPLE_SIZE / total_cells)
        categorical = self.info.name == "categorical"

        # a resumed build doesn't keep the blocks of level-0 shards it already wrote
        done = self._done_shards()
        shard_size = self.shard_sizes[0]

        def scan_piece(piece: tuple[slice, slice]) -> tuple[list[_PieceScan], str]:
            rows, cols = piece
            if not self._piece_has_data(0, rows, cols):
                return [_PieceScan.empty() for _ in range(self.band_count)], ""
            source, block = self._source_block(rows, cols)
            if np.isinf(block).any():
                raise ValueError(f"layer {self.key!r} contains infinity; use NaN or nodata for no data")
            shard_name = f"0 {rows.start - rows.start % shard_size} {cols.start - cols.start % shard_size}"
            if self.keep_scan and shard_name not in done:
                kept_source = source if self.keep_source else source[:0]  # an empty stand-in when not needed
                self.kept[(rows.start, cols.start)] = (kept_source, block)
            fingerprint = hashlib.blake2b(np.ascontiguousarray(block).data, digest_size=16).hexdigest()
            scans = []
            for band_number, band in enumerate(block):
                with_data = band[np.isfinite(band)]
                if with_data.size == 0:
                    scans.append(_PieceScan.empty())
                    continue
                classes: set[float] = set()
                if categorical:
                    not_whole = with_data[with_data != np.round(with_data)]
                    if not_whole.size:
                        raise ValueError(
                            f"categorical layer {self.key!r} has values that aren't whole numbers "
                            f"(e.g. {not_whole[0]:g})"
                        )
                    classes = set(np.unique(with_data).tolist())
                    if len(classes) > 65_533:
                        raise ValueError(f"layer {self.key!r} has more classes than int16 holds")
                # a sample that doesn't depend on which worker read which piece first
                seed = [rows.start, cols.start] if self.band_count == 1 else [rows.start, cols.start, band_number]
                generator = np.random.default_rng(seed)
                take = min(with_data.size, max(1, math.ceil(with_data.size * share)))
                sample = generator.choice(with_data, size=take, replace=False)
                scans.append(
                    _PieceScan(float(with_data.min()), float(with_data.max()), int(with_data.size), sample, classes)
                )
            return scans, fingerprint

        found = _in_parallel(self.workers, scan_piece, self._pieces_of_level(0), threading.Event())
        self.fingerprints = [fingerprint for _, fingerprint in found]
        bands = []
        for band_number in range(self.band_count):
            pieces = [scans[band_number] for scans, _ in found]
            classes: set[float] = set()
            for piece in pieces:
                classes.update(piece.classes)
                if len(classes) > 65_533:
                    raise ValueError(f"layer {self.key!r} has more classes than int16 holds")
            valid_cells = sum(piece.valid_cells for piece in pieces)
            bands.append(
                _BandScan(
                    lowest=min((piece.lowest for piece in pieces), default=math.inf) if valid_cells else math.nan,
                    highest=max((piece.highest for piece in pieces), default=-math.inf) if valid_cells else math.nan,
                    valid_cells=valid_cells,
                    sample=np.concatenate([piece.sample for piece in pieces]),
                    classes=classes,
                )
            )
        return bands

    def _array(
        self,
        root: zarr.Group,
        path: str,
        level: int,
        dtype: Any,
        fill: Any,
        scales: list[tuple[float, float]] | None,
        *,
        no_data: int | None = None,
    ) -> None:
        """Create one sharded array (unless a resumed build made it already): 2D, or 3D for a band layer.

        ``no_data`` (a code meaning "no data") is also written as the standard ``_FillValue`` attribute, which
        xarray reads as missing values (for Zarr v3 it doesn't take the array's fill value as one).
        """
        if _exists(root, path):
            return
        shard = self.shard_sizes[level]
        cell = self.layer_grid.cell[0] * self.factors[level]
        attributes: dict[str, Any] = {"cell": cell}
        if no_data is not None:
            attributes["_FillValue"] = int(no_data)
        if self.band_names is None:
            shape: tuple[int, ...] = self.shapes[level]
            chunks: tuple[int, ...] = (TILE_SIZE, TILE_SIZE)
            shards: tuple[int, ...] = (shard, shard)
            dimension_names: tuple[str, ...] = (f"y{level}", f"x{level}")
            if scales is not None:
                attributes.update({"scale_factor": scales[0][0], "add_offset": scales[0][1]})
            else:
                attributes.update({"scale_factor": 1.0, "add_offset": 0.0})
        else:
            # one band per tile: the viewer fetches only the bands it shows
            shape = (self.band_count, *self.shapes[level])
            chunks = (1, TILE_SIZE, TILE_SIZE)
            shards = (1, shard, shard)
            dimension_names = ("band", f"y{level}", f"x{level}")
            attributes["band_names"] = self.band_names
            if scales is not None:
                # not CF's scale_factor / add_offset: those are one number per array
                attributes["band_scale_factors"] = [scale for scale, _ in scales]
                attributes["band_add_offsets"] = [offset for _, offset in scales]
        root.create_array(
            name=path,
            shape=shape,
            dtype=dtype,
            chunks=chunks,
            shards=shards,
            compressors=GzipCodec(level=self.compression_level),
            fill_value=fill,
            dimension_names=dimension_names,
            attributes=attributes,
            config={"write_empty_chunks": False},
        )

    def _temporary(self, level: int) -> _TemporaryLevel:
        """Give a level's full-precision values: made by the level below (auto pyramid), or level 0's own (explicit)."""
        chunk = self.piece_sizes[0] if self.explicit_levels else self.piece_sizes[level - 1] // 2
        return _TemporaryLevel(self.build_folder / f"level{level}", (self.band_count, *self.shapes[level]), chunk)

    def _write_level(self, number: int, array_paths: list[str], scales: list[tuple[float, float]]) -> None:
        """Write one level shard by shard (piece by piece inside each), and the full-precision input of the next."""
        precise_path = f"{self.folder}/precise" if self.precise_dtype is not None and number == 0 else None
        has_next = number + 1 < len(self.shapes)
        if self.explicit_levels:
            # every explicit level is made from level 0's full-precision values, kept as they are
            next_level = self._temporary(0) if has_next else None
        else:
            next_level = self._temporary(number + 1) if has_next else None
        this_level = None if number == 0 else self._temporary(number)

        def write_piece(
            rows: slice, cols: slice, shard: tuple[slice, slice], files: dict[str, list[_ShardFile]]
        ) -> list[Path]:
            """Write one piece of this level into its shard's files; returns the temporary files it wrote."""
            if this_level is None:
                # level 0 comes from the source itself
                source, block = self._source_block(rows, cols)
                if precise_path is not None and self.precise_dtype is not None:
                    if np.issubdtype(self.precise_dtype, np.integer):
                        exact = np.asarray(source, dtype=self.precise_dtype)
                    else:
                        exact = block.astype(self.precise_dtype)
                    _add_tiles(
                        files["precise"], exact, rows, cols, shard, _precise_fill(self.precise_dtype, self.nodata)
                    )
            else:
                # coarser levels come from the full-precision values of the level below
                block = this_level.read(rows, cols)
            codes = np.stack([pack(band, scale, offset) for band, (scale, offset) in zip(block, scales, strict=True)])
            _add_tiles(files["display"], codes, rows, cols, shard, NO_DATA)
            if next_level is None:
                return []
            if self.explicit_levels:
                saved = next_level.save(rows.start, cols.start, block)
            else:
                coarser = np.stack([coarsen(band, self.method) for band in block])
                saved = next_level.save(rows.start // 2, cols.start // 2, coarser)
            return [] if saved is None else [saved]

        def open_files(corner: tuple[int, int]) -> dict[str, list[_ShardFile]]:
            files = {"display": self._shard_files(array_paths[number], number, corner)}
            if precise_path is not None:
                files["precise"] = self._shard_files(precise_path, number, corner)
            return files

        self._write_shards(number, write_piece, open_files)
        if this_level is not None:
            # this level's full-precision values were only needed to build it and the next one; its progress lines
            # must be on the disk first, or a power cut could lose them and leave nothing to rewrite its shards from
            self._sync_progress()
            shutil.rmtree(this_level.folder, ignore_errors=True)

    def _write_explicit_level(self, number: int, path: str, scales: list[tuple[float, float]]) -> None:
        """Write one level of an explicit list: each cell the ``coarsen`` of its whole group of level-0 cells.

        Each piece reads level 0's full-precision values in square parts of at most ``PART_SOURCE_CELLS`` cells per
        band, so memory stays bounded for any factor.
        """
        full = self._temporary(0)
        factor = self.factors[number]
        side = max(1, math.isqrt(PART_SOURCE_CELLS // (factor * factor)))  # coarse cells per part side

        def write_piece(
            rows: slice, cols: slice, shard: tuple[slice, slice], files: dict[str, list[_ShardFile]]
        ) -> list[Path]:
            block = np.full((self.band_count, rows.stop - rows.start, cols.stop - cols.start), np.nan)
            for row_start in range(rows.start, rows.stop, side):
                row_stop = min(row_start + side, rows.stop)
                for col_start in range(cols.start, cols.stop, side):
                    col_stop = min(col_start + side, cols.stop)
                    source = full.read(
                        slice(row_start * factor, min(row_stop * factor, self.shapes[0][0])),
                        slice(col_start * factor, min(col_stop * factor, self.shapes[0][1])),
                    )
                    for band_number, band in enumerate(source):
                        block[
                            band_number,
                            row_start - rows.start : row_stop - rows.start,
                            col_start - cols.start : col_stop - cols.start,
                        ] = coarsen(band, self.method, factor)
            codes = np.stack([pack(band, scale, offset) for band, (scale, offset) in zip(block, scales, strict=True)])
            _add_tiles(files["display"], codes, rows, cols, shard, NO_DATA)
            return []

        self._write_shards(number, write_piece, lambda corner: {"display": self._shard_files(path, number, corner)})

    def _write_shards(
        self,
        number: int,
        write_piece: Callable[[slice, slice, tuple[slice, slice], dict[str, list[_ShardFile]]], list[Path]],
        open_files: Callable[[tuple[int, int]], dict[str, list[_ShardFile]]],
    ) -> None:
        """Write every shard of a level on the workers, each shard by one worker, and record each finished shard."""
        done = self._done_shards()
        stop = threading.Event()
        shard_size = self.shard_sizes[number]

        def write_shard(shard: tuple[slice, slice]) -> None:
            rows, cols = shard
            shard_name = f"{number} {rows.start} {cols.start}"
            if shard_name in done or stop.is_set():
                return
            files = open_files((rows.start // shard_size, cols.start // shard_size))
            every_file = [file for group in files.values() for file in group]
            temporaries: list[Path] = []
            try:
                for piece_rows, piece_cols in _pieces(shard, self.piece_sizes[number]):
                    if stop.is_set():
                        raise _Stopped
                    if self._piece_has_data(number, piece_rows, piece_cols):
                        temporaries += write_piece(piece_rows, piece_cols, shard, files)
                for file in every_file:
                    file.finish()
            except _Stopped:
                for file in every_file:
                    file.abandon()
                return
            except BaseException:
                for file in every_file:
                    file.abandon()
                raise
            # the next level's values reach the disk before the shard is recorded as done
            for path in temporaries:
                _sync(path)
            self._mark_done(shard_name)

        _in_parallel(self.workers, write_shard, list(_blocks(self.shapes[number], shard_size)), stop)

    def _piece_has_data(self, level: int, rows: slice, cols: slice) -> bool:
        """Whether a piece of a level can hold any data (pieces outside a source's area are skipped).

        Level 0 asks the source (a mapped raster knows its area); a coarser level checks whether any of the
        full-precision chunks it is made from was written (a chunk without data isn't).
        """
        if level == 0:
            check = getattr(self.values, "may_have_data", None)
            return True if check is None else bool(check(rows, cols))
        if self.explicit_levels:
            factor = self.factors[level]
            first_rows, first_cols = self.shapes[0]
            return self._temporary(0).has_data(
                slice(rows.start * factor, min(rows.stop * factor, first_rows)),
                slice(cols.start * factor, min(cols.stop * factor, first_cols)),
            )
        return self._temporary(level).has_data(rows, cols)

    def _shard_files(self, array_path: str, level: int, corner: tuple[int, int]) -> list[_ShardFile]:
        """Start the files of one shard of an array: one, or one per band for a band layer."""
        folder = self.store.path / array_path / "c"
        place = [str(corner[0]), str(corner[1])]
        paths = (
            [folder.joinpath(*place)]
            if self.band_names is None
            else [folder.joinpath(str(band), *place) for band in range(self.band_count)]
        )
        return [_ShardFile(path, self.tiles_per_shard[level], self.compression_level) for path in paths]


@dataclass
class _BandScan:
    """What the scan found in one band of a layer."""

    lowest: float
    highest: float
    valid_cells: int
    sample: NDArray[np.float64]
    classes: set[float]

    def summary(self, cells: int) -> dict[str, float | None]:
        """Summarise the band for the viewer: colour range, exact min and max, and its share of cells with data."""
        summary = stats(self.sample)
        summary["min"] = self.lowest if self.valid_cells else None
        summary["max"] = self.highest if self.valid_cells else None
        summary["valid_fraction"] = self.valid_cells / cells
        return summary


LONLAT_POINTS = 17  # the lon/lat table over the base: 17 x 17 points (a site's lon/lat is near linear between them)


def lonlat_table(grid: Grid, points: int = LONLAT_POINTS) -> dict[str, Any]:
    """Longitude and latitude at a regular ``points`` x ``points`` grid over a base, for the viewer's readout.

    The points run from the base's north-west corner to its south-east corner (row by row, north first); the viewer
    interpolates between them. Degrees, to 8 decimals (about a millimetre).

    Examples
    --------
    >>> table = lonlat_table(Grid(32611, (10.0, 0.0, 500000.0, 0.0, -10.0, 4900000.0), (100, 100)), points=2)
    >>> table["shape"], table["lon"][0], table["lat"][0]
    ([2, 2], -117.0, 44.25323752)
    """
    to_lonlat = Transformer.from_crs(grid.crs, "EPSG:4326", always_xy=True)
    west, _, _, north = grid.bounds
    width = grid.shape[1] * grid.cell[0]
    height = grid.shape[0] * grid.cell[1]
    steps = np.linspace(0.0, 1.0, points)
    east = np.tile(west + steps * width, points)
    northing = np.repeat(north - steps * height, points)
    lon, lat = to_lonlat.transform(east, northing)
    return {
        "shape": [points, points],
        "lon": [round(float(value), 8) for value in lon],
        "lat": [round(float(value), 8) for value in lat],
    }


def _add_tiles(
    files: list[_ShardFile], block: NDArray[Any], rows: slice, cols: slice, shard: tuple[slice, slice], fill: Any
) -> None:
    """Add a piece's tiles to its shard's files (one per band), padding edge tiles with ``fill`` as Zarr does.

    A tile that is all ``fill`` isn't stored: it reads back as ``fill`` (Zarr's empty chunk).
    """
    shard_rows, shard_cols = shard
    for band_number, band in enumerate(block):
        for top in range(rows.start, rows.stop, TILE_SIZE):
            for left in range(cols.start, cols.stop, TILE_SIZE):
                part = band[
                    top - rows.start : top - rows.start + TILE_SIZE, left - cols.start : left - cols.start + TILE_SIZE
                ]
                tile = np.full((TILE_SIZE, TILE_SIZE), fill, dtype=block.dtype)
                tile[: part.shape[0], : part.shape[1]] = part
                empty = np.isnan(tile).all() if isinstance(fill, float) and math.isnan(fill) else (tile == fill).all()
                if not empty:
                    files[band_number].add(
                        (top - shard_rows.start) // TILE_SIZE, (left - shard_cols.start) // TILE_SIZE, tile
                    )


def _tiles_per_shard(shape: tuple[int, int], largest: int) -> int:
    """Choose an array's tiles per shard: enough shards to keep every worker busy.

    The largest power of two up to ``largest`` that still gives at least 16 shards, and at least 1.

    Examples
    --------
    >>> _tiles_per_shard((5000, 5000), 64), _tiles_per_shard((100_000, 100_000), 64), _tiles_per_shard((300, 300), 64)
    (4, 64, 1)
    """
    tile_rows = math.ceil(shape[0] / TILE_SIZE)
    tile_cols = math.ceil(shape[1] / TILE_SIZE)
    tiles = largest
    while tiles > 1 and math.ceil(tile_rows / tiles) * math.ceil(tile_cols / tiles) < 16:
        tiles //= 2
    return tiles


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


def _rebuildable_band(item: Any) -> Any:
    """Keep one source of a band layer's list: a path or URL, or ``[path, band]`` (the band as a plain number)."""
    if not (isinstance(item, tuple) and len(item) == 2):
        return _rebuildable(item)
    path = _rebuildable(item[0])
    if path is None or not isinstance(item[1], numbers.Integral) or isinstance(item[1], bool | np.bool_):
        return None  # e.g. (array, Grid): given again at a rebuild
    return [path, int(item[1])]


def _saved_source(saved: Any) -> Any:
    """Turn a recipe's saved source back into what add_layer takes (a list's ``[path, band]`` pairs become tuples)."""
    if isinstance(saved, list):
        return [tuple(item) if isinstance(item, list) else item for item in saved]
    return saved


def _layer_choices(arguments: dict[str, Any]) -> dict[str, Any]:
    """Turn a recipe's saved choices back into add_layer's keyword arguments."""
    choices = {name: arguments.get(name, LAYER_DEFAULTS.get(name)) for name in LAYER_CHOICES}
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


def _rebuildable(source: Any) -> Any:
    """Keep the source for the recipe if it is a path or URL, or a list of them (``(path, band)`` pairs too).

    Anything else (arrays, DataArrays) can't be saved; a rebuild asks for it again. A local path is kept as a full
    path, so a rebuild from another folder still finds the same file.
    """
    if isinstance(source, list):
        kept = [_rebuildable_band(item) for item in source]
        return None if any(item is None for item in kept) else kept
    if not isinstance(source, str | Path):
        return None
    text = str(source)
    if "://" in text or text.startswith("/vsi") or not Path(text).exists():
        return text
    return str(Path(text).resolve())


def _grid_of_bands(rasters: list[Raster], base: Grid, resolution: Any) -> tuple[Grid, str]:
    """Choose a layer's grid: the first band sets the cells; the grid reaches the far edges of every band.

    Every layer grid starts at the base's top-left corner, so the union of the bands' grids is the largest number of
    rows and of columns. Each band must overlap the base (as a one-band layer must).
    """
    grid, note = choose_layer_grid(rasters[0], base, resolution=resolution)
    rows, cols = grid.shape
    for raster in rasters[1:]:
        band_grid, _ = choose_layer_grid(raster, base, resolution=grid.cell[0])
        rows = max(rows, band_grid.shape[0])
        cols = max(cols, band_grid.shape[1])
    return Grid(grid.crs, grid.transform, (rows, cols)), note


def _open_layer_source(source: Any, *, kind: str, band: int, bands: Any, grid: Grid) -> list[Raster]:
    """Open a layer's source: its bands for kind "bands", else one band (an array without a CRS must be on ``grid``)."""
    if kind == "bands":
        return open_bands(source, bands=bands)
    single = open_raster(source, band=band)
    return [single if single is not None else array_raster(_plain_array(source, grid), grid)]


def _view_bands(chosen: Any) -> list[str]:
    """Read one view's band names (a single name, or a list of them)."""
    return [chosen] if isinstance(chosen, str) else [str(name) for name in chosen]


def _views(views: dict[str, Any] | None, names: list[str]) -> dict[str, dict[str, Any]]:
    """Check a band layer's views: 1 band name = that band, 2 = their normalised difference, 3 = red, green, blue.

    Without views, "true colour" when bands are named red, green and blue.

    Raises
    ------
    ValueError
        For a view of no band or more than 3, or a band name the layer doesn't have.

    Examples
    --------
    >>> _views({"snow index": ["green", "swir"]}, ["green", "swir"])
    {'snow index': {'type': 'normalized_difference', 'bands': ['green', 'swir']}}
    """
    if views is None:
        by_lower_case = {name.lower(): name for name in names}
        if not {"red", "green", "blue"} <= set(by_lower_case):
            return {}
        colours = [by_lower_case[colour] for colour in ("red", "green", "blue")]
        return {"true colour": {"type": "rgb", "bands": colours}}
    checked = {}
    for view, chosen in views.items():
        bands = _view_bands(chosen)
        if len(bands) not in VIEW_TYPES:
            raise ValueError(
                f"view {view!r} uses {len(bands)} bands; a view uses 1, 2 (an index) or 3 (red, green, blue)"
            )
        unknown = [band for band in bands if band not in names]
        if unknown:
            raise ValueError(f"view {view!r} names bands this layer doesn't have: {unknown}; its bands are {names}")
        if len(set(bands)) != len(bands):
            raise ValueError(f"view {view!r} uses a band twice: {bands}")
        checked[str(view)] = {"type": VIEW_TYPES[len(bands)], "bands": bands}
    return checked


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


def _default_workers(piece_size: int, bands: int = 1) -> int:
    """Choose the worker count: the CPU count - 1, but no more than fit in half the machine's memory.

    A worker holds one piece of every band at once.
    """
    wanted = max(1, (os.cpu_count() or 1) - 1)
    per_worker = piece_size * piece_size * BYTES_PER_PIECE_CELL * bands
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


def _read_sample_of_shards(array: zarr.Array[Any]) -> None:
    """Read the first tile of up to 5 shards chosen at random (Zarr checks each shard index's checksum).

    A band layer's array has one shard per band and place; the sample picks both at random.
    """
    shard_size = (array.shards or array.chunks)[-1]
    rows, cols = array.shape[-2:]
    bands = array.shape[0] if array.ndim == 3 else 1
    corners = [
        (band, row, col)
        for band in range(bands)
        for row in range(0, rows, shard_size)
        for col in range(0, cols, shard_size)
    ]
    for band, row, col in random.sample(corners, min(5, len(corners))):
        tile = (slice(row, min(row + TILE_SIZE, rows)), slice(col, min(col + TILE_SIZE, cols)))
        array[(band, *tile) if array.ndim == 3 else tile]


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
