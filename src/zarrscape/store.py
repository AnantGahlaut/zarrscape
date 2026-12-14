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
from zarr.codecs import GzipCodec

from zarrscape.grid import Grid
from zarrscape.kinds import KindInfo, kind_info, pick_scale
from zarrscape.pyramid import COARSEN_METHODS, NO_DATA, TILE_SIZE, coarsen, level_shapes, pack, stats, unpack

FORMAT_VERSION = "0.1"
DESCRIPTION_FILE = "zarrscape.json"
BUILD_FOLDER = "_build"  # unfinished layer builds: progress, settings and temporary full-precision levels
BASE_KEY = "base"
SAMPLE_SIZE = 1_000_000  # cells sampled for the colour statistics (min and max are exact)
PIECE_SIZE = 4096  # a worker reads, packs and writes this many cells per side at a time
BYTES_PER_PIECE_CELL = 40  # a worker's peak memory per cell of its piece (measured: about 32 bytes)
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


Source = Values | tuple[Values, Grid]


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
        base: Source,
        *,
        base_kind: str = "terrain",
        title: str | None = None,
        overwrite: bool = False,
        tiles_per_shard: int = 64,
        compression_level: int = 6,
        nodata: float | None = None,
        units: str | None = None,
        scale: float = 1.0,
        offset: float = 0.0,
        precision: float | str = "auto",
        precise: bool = True,
        transform: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None = None,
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
        base : (array, Grid)
            The base map and its grid. The grid must be projected, in metres, with square cells (PLAN D18); every
            later layer lines up with it.
        base_kind : str, default "terrain"
            The base's kind. A terrain base becomes the 3D ground.
        title : str, optional
            A title for the viewer.
        overwrite : bool, default False
            Replace an existing zarrscape store (or an empty folder) at ``path``; otherwise that is an error. Any
            other folder is never deleted.
        tiles_per_shard : int, default 64
            Tiles per shard side (a power of two): 64 gives 16,384-cell shards. Smaller shards mean more files.
        compression_level : int, default 6
            gzip level, 1 (fast, larger) to 9 (slow, smaller).
        nodata, units, scale, offset, precision, precise, transform, label, workers
            As in :meth:`add_layer`.

        Returns
        -------
        Store

        Raises
        ------
        ValueError
            For a base grid that isn't projected metres with square cells, an existing store without ``overwrite``
            (or a folder that isn't a store), or a bad ``tiles_per_shard`` or ``compression_level``.
        """
        store_path = Path(path)
        _, base_grid = _array_and_grid(base, None)
        _check_base_grid(base_grid)
        if tiles_per_shard < 1 or tiles_per_shard & (tiles_per_shard - 1):
            raise ValueError(f"tiles_per_shard must be a power of two (1, 2, 4, ..., 64), got {tiles_per_shard}")
        if not 1 <= compression_level <= 9:
            raise ValueError(f"compression_level must be 1 to 9, got {compression_level}")
        description = _unfinished_creation(store_path) if not overwrite else None
        if description is not None:
            # a create that stopped part-way: finish it with the same settings
            if (
                description["tiles_per_shard"] != tiles_per_shard
                or description["compression_level"] != compression_level
                or Grid.from_json(description["base"]["grid"]) != base_grid
            ):
                raise ValueError(
                    f"{store_path} is an unfinished store made with different settings; pass overwrite=True to start "
                    "over"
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
            base,
            kind=base_kind,
            date=None,
            coarsen_method="auto",
            classes=None,
            colormap=None,
            colour_range=None,
            nodata=nodata,
            units=units,
            scale=scale,
            offset=offset,
            precision=precision,
            precise=precise,
            transform=transform,
            label=label or "Base",
            workers=workers,
            resume=True,
            restart_hint="pass overwrite=True to start over",
        )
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
        source: Source,
        *,
        kind: str = "continuous",
        date: str | None = None,
        coarsen: str = "auto",
        classes: dict[float, tuple[str, str]] | None = None,
        colormap: str | None = None,
        range: tuple[float, float] | None = None,  # the plan's name for it, though it hides Python's range here
        nodata: float | None = None,
        units: str | None = None,
        scale: float = 1.0,
        offset: float = 0.0,
        precision: float | str = "auto",
        precise: bool = True,
        transform: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None = None,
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
        source : array or (array, Grid)
            The values: a NumPy array, a ``zarr.Array`` (read block by block), or anything 2D that slices like one.
            An array alone is on the base grid; with a grid, the grid must line up with the base (the same top-left
            corner, cells a whole number of times, or 1 / a whole number of times, as wide) and lie inside it.
        kind : str, default "continuous"
            terrain, continuous, difference, coherence, fraction, phase or categorical; it sets the defaults. Phase
            values outside -pi to pi are wrapped into that range (the same angles). Categorical values must be
            whole numbers.
        date : str, optional
            ``YYYY-MM-DD``.
        coarsen : str, default "auto"
            How coarser levels are made (``zarrscape.pyramid.COARSEN_METHODS``); "auto" = the kind's.
        classes : dict, optional
            Categorical: ``{value: (name, colour)}``; default: the values found, in a 20-colour palette.
        colormap : str, optional
            The colour scale; default: the kind's.
        range : tuple of float, optional
            The colour range; default: the kind's fixed range, else the 2nd to 98th percentile (symmetric about 0
            for differences).
        nodata : float, optional
            A value in the array meaning "no data" (NaN always means no data). For integer arrays it must be a
            whole number the array's type can hold.
        units : str, optional
            The values' units; default: the kind's.
        scale, offset : float
            ``value = array value * scale + offset``, applied first.
        precision : float or "auto"
            The int16 step for the display tiles (``zarrscape.kinds.pick_scale``).
        precise : bool, default True
            Keep a full-precision copy of level 0 (PLAN D14): the array's own values and type when ``scale``,
            ``offset`` and ``transform`` don't change them, else float64.
        transform : callable, optional
            A function applied to every block of values (after ``scale`` and ``offset``); it isn't saved with the
            store.
        label : str, optional
            The name the viewer shows; default: ``key``.
        workers : int, optional
            Threads building at the same time; default: the CPU count - 1, as many as fit in half the memory.
        resume : bool, default True
            Continue a build of this layer that stopped part-way (it must have the same settings and values);
            False starts it over.

        Raises
        ------
        ValueError
            For a bad key or date, a key that exists already (use :meth:`remove_layer` first), a grid that doesn't
            line up with the base or reaches outside it, a bad coarsen method, nodata or precision, values that
            changed since an unfinished build, or the errors of ``zarrscape.kinds.pick_scale``.
        """
        if key.lower() == BASE_KEY:
            raise ValueError(f"{BASE_KEY!r} is the base's key; choose another name")
        self._add(
            key,
            source,
            kind=kind,
            date=date,
            coarsen_method=coarsen,
            classes=classes,
            colormap=colormap,
            colour_range=range,
            nodata=nodata,
            units=units,
            scale=scale,
            offset=offset,
            precision=precision,
            precise=precise,
            transform=transform,
            label=label,
            workers=workers,
            resume=resume,
            restart_hint="pass resume=False to start over",
        )

    def _add(
        self,
        name: str,
        source: Source,
        *,
        kind: str,
        date: str | None,
        coarsen_method: str,
        classes: dict[float, tuple[str, str]] | None,
        colormap: str | None,
        colour_range: tuple[float, float] | None,
        nodata: float | None,
        units: str | None,
        scale: float,
        offset: float,
        precision: float | str,
        precise: bool,
        transform: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None,
        label: str | None,
        workers: int | None,
        resume: bool,
        restart_hint: str,
    ) -> None:
        """Build one layer (the base or any other) and list it in the description."""
        # NumPy numbers (np.float32(0.5), np.int64(-9999)) become plain Python numbers, so zarrscape.json can hold them
        nodata = _plain(nodata)
        scale = _plain(scale)
        offset = _plain(offset)
        precision = _plain(precision)
        colour_range = None if colour_range is None else (float(colour_range[0]), float(colour_range[1]))
        if classes is not None:
            classes = {float(value): (str(class_name), str(colour)) for value, (class_name, colour) in classes.items()}
        key = _layer_key(name, date)
        if any(layer["key"].lower() == key.lower() for layer in self._description["layers"]):
            raise ValueError(f"layer {key!r} exists already; remove it first (remove_layer) to replace it")
        info = kind_info(kind)
        method = info.coarsen if coarsen_method == "auto" else coarsen_method
        if method not in COARSEN_METHODS:
            raise ValueError(f"coarsen must be 'auto' or one of {', '.join(COARSEN_METHODS)}; got {coarsen_method!r}")
        if not (math.isfinite(scale) and math.isfinite(offset)):
            raise ValueError(f"scale and offset must be finite, got {scale} and {offset}")
        # check the precision now, before anything is written (pick_scale raises for a bad one)
        pick_scale(np.array([0.0]), kind, precision)
        values, layer_grid = _array_and_grid(source, self._grid)
        factor = self._grid.factor_to(layer_grid)
        _check_inside(layer_grid, self._grid)
        source_dtype = np.dtype(values.dtype)
        _check_nodata(nodata, source_dtype)
        values_unchanged = scale == 1.0 and offset == 0.0 and transform is None
        # the precise copy keeps the source's own values and type, unless scale, offset or transform change them
        # (a phase layer's integers may be wrapped, so they become floats too)
        keeps_source_type = np.issubdtype(source_dtype, np.floating) or kind != "phase"
        if not precise:
            precise_dtype = None
        elif values_unchanged and keeps_source_type:
            precise_dtype = source_dtype
        else:
            precise_dtype = np.dtype("float64")

        def prepare(block: NDArray[Any]) -> NDArray[np.float64]:
            """Turn source values into layer values: no data to NaN, then scale, offset and the transform."""
            numbers = np.asarray(block, dtype=np.float64)
            if nodata is not None:
                numbers = np.where(numbers == nodata, np.nan, numbers)
            numbers = numbers * scale + offset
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

        recipe = {
            "source": "array",
            "kind": kind,
            "coarsen": method,
            "cell": layer_grid.cell[0],
            "precision": precision,
            "nodata": nodata,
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
            nodata=nodata,
            recipe=recipe,
            workers=workers,
            restart_hint=restart_hint,
        )
        layer = builder.build(resume=resume)
        layer.update(
            {
                "key": key,
                "name": name,
                "date": date,
                "kind": kind,
                "label": label or name,
                "units": units if units is not None else info.units,
                "factor_to_base": str(factor),
                "recipe": recipe,
            }
        )
        layer["colormap"] = colormap or info.colormap
        layer["classes"] = _class_list(classes, builder.class_values) if kind == "categorical" else None
        layer["range"] = list(colour_range) if colour_range is not None else _default_range(info, layer["stats"])
        self._description["layers"].append(layer)
        try:
            self._write_description()
        except BaseException:
            # the store on disk doesn't list the layer, so neither does this object
            self._description["layers"].remove(layer)
            raise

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
                else:
                    advice = "rerun add_layer (resume=True) to finish it"
                problems.append(f"layer {unfinished.name!r} has an unfinished build: {advice}, or delete {unfinished}")
        return problems

    def _layer_problems(self, layer: dict[str, Any]) -> list[str]:
        """Check one layer (see :meth:`validate`)."""
        problems: list[str] = []
        key = layer["key"]
        layer_grid = Grid.from_json(layer["grid"])
        expected_shapes = [list(shape) for shape in level_shapes(layer_grid.shape)]
        listed_shapes = [level["shape"] for level in layer["levels"]]
        if listed_shapes != expected_shapes:
            problems.append(f"layer {key!r}: levels listed as {listed_shapes}, but its grid gives {expected_shapes}")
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
        text = json.dumps(self._description, indent=1)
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
        recipe: dict[str, Any],
        workers: int | None,
        restart_hint: str,
    ) -> None:
        """Gather what the build needs (see :meth:`Store.add_layer`)."""
        self.store = store
        self.key = key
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
        self.piece_size = min(PIECE_SIZE, self.shard_size)
        self.workers = workers or _default_workers(self.piece_size)
        self.compression_level = store._description["compression_level"]
        self.build_folder = store.path / BUILD_FOLDER / key
        self.class_values: list[float] = []
        self.progress_lock = threading.Lock()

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
        shapes = level_shapes(self.layer_grid.shape)
        # the consolidated metadata is a snapshot from before this layer's arrays existed: read the folder itself
        root = zarr.open_group(self.store.path, mode="a", zarr_format=3, use_consolidated=False)
        level_paths = [f"{self.key}/{number}" for number in range(len(shapes))]
        for number, shape in enumerate(shapes):
            self._array(root, level_paths[number], shape, "int16", NO_DATA, number, scale, offset)
        precise_entry = None
        if self.precise_dtype is not None:
            precise_fill = _precise_fill(self.precise_dtype, self.nodata)
            self._array(root, f"{self.key}/precise", shapes[0], self.precise_dtype, precise_fill, 0, 1.0, 0.0)
            integer_nodata = np.issubdtype(self.precise_dtype, np.integer) and self.nodata is not None
            precise_entry = {
                "path": f"{self.key}/precise",
                "dtype": str(self.precise_dtype),
                "cell": self.layer_grid.cell[0],
                "shape": list(shapes[0]),
                "nodata": precise_fill if integer_nodata else None,
            }
        for number, shape in enumerate(shapes):
            self._write_level(root, number, shape, level_paths, shapes, scale, offset)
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
                {"path": level_paths[number], "cell": self.layer_grid.level(number).cell[0], "shape": list(shape)}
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
        }
        if resume and settings_file.is_file():
            if json.loads(settings_file.read_text(encoding="utf-8")) != json.loads(json.dumps(settings)):
                raise ValueError(
                    f"an unfinished build of layer {self.key!r} used different settings; {self.restart_hint}"
                )
            for folder in (self.store.path / self.key, self.build_folder):
                for leftover in folder.rglob("*.partial"):
                    leftover.unlink()
            return False
        shutil.rmtree(self.build_folder, ignore_errors=True)
        shutil.rmtree(self.store.path / self.key, ignore_errors=True)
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
            block = self.prepare(np.asarray(self.values[rows, cols]))
            if np.isinf(block).any():
                raise ValueError(f"layer {self.key!r} contains infinity; use NaN or nodata for no data")
            with_data = block[np.isfinite(block)]
            if with_data.size == 0:
                return _PieceScan(math.inf, -math.inf, 0, np.array([], dtype=np.float64), set())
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
            return _PieceScan(float(with_data.min()), float(with_data.max()), int(with_data.size), sample, classes)

        pieces = [
            piece
            for shard in _blocks(self.layer_grid.shape, self.shard_size)
            for piece in _pieces(shard, self.piece_size)
        ]
        found = _in_parallel(self.workers, scan_piece, pieces, threading.Event())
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
            attributes={"scale_factor": scale, "add_offset": offset, "cell": self.layer_grid.level(level).cell[0]},
            config={"write_empty_chunks": False},
        )

    def _temporary(self, level: int, shape: tuple[int, int]) -> zarr.Array[Any]:
        """Open (or make) the full-precision values of a level, kept until the next level is built from them.

        They are a separate Zarr array inside ``_build/``, outside the store's hierarchy, so Zarr's consolidated
        metadata never lists them. One chunk holds exactly one coarsened piece, so no two workers share a chunk.
        """
        path = self.build_folder / f"level{level}"
        if (path / "zarr.json").is_file():
            return zarr.open_array(store=str(path), mode="r+")
        chunk = self.piece_size // 2
        return zarr.create_array(
            store=str(path), shape=shape, dtype="float64", chunks=(chunk, chunk), fill_value=np.nan
        )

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
        precise = _get_array(root, f"{self.key}/precise") if self.precise_dtype is not None and number == 0 else None
        has_next = number + 1 < len(shapes)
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
                written.append(self._shard_file(f"{self.key}/precise", rows, cols))
            if next_values is not None:
                coarser = coarsen(block, self.method)
                row_start = rows.start // 2
                col_start = cols.start // 2
                next_values[row_start : row_start + coarser.shape[0], col_start : col_start + coarser.shape[1]] = (
                    coarser
                )
                chunk = self.piece_size // 2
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
                if piece_name in done:
                    continue
                write_piece(rows, cols)
                self._mark_done(piece_name)

        _in_parallel(self.workers, write_shard, list(_blocks(shape, self.shard_size)), stop)
        if this_values is not None:
            # this level's full-precision values were only needed to build it and the next one
            shutil.rmtree(self.build_folder / f"level{number}", ignore_errors=True)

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


def _array_and_grid(source: Source, base_grid: Grid | None) -> tuple[Values, Grid]:
    """Split a source into its values and grid (values alone are on the base grid).

    Arrays that slice (NumPy, ``zarr.Array``, zarrscape readers) are kept as they are, so they are read block by
    block; anything else (e.g. nested lists) becomes a NumPy array.
    """
    if isinstance(source, tuple):
        if len(source) != 2 or not isinstance(source[1], Grid):
            raise ValueError("a source is an array, or (array, Grid)")
        values = _as_values(source[0])
        grid = source[1]
    else:
        if base_grid is None:
            raise ValueError("the base needs its grid: base=(array, Grid)")
        values = _as_values(source)
        grid = base_grid
    if len(values.shape) != 2:
        raise ValueError(f"a layer is a 2D array, got {len(values.shape)} dimensions")
    if tuple(values.shape) != grid.shape:
        raise ValueError(f"the array's shape {tuple(values.shape)} doesn't match its grid's {grid.shape}")
    dtype = np.dtype(values.dtype)
    if not (np.issubdtype(dtype, np.floating) or np.issubdtype(dtype, np.integer)):
        raise ValueError(f"layer values must be numbers, got {dtype}")
    return values, grid


def _as_values(candidate: Any) -> Values:
    """Keep anything that slices like an array as it is; make anything else a NumPy array."""
    if hasattr(candidate, "shape") and hasattr(candidate, "dtype") and hasattr(candidate, "__getitem__"):
        values: Values = candidate
        return values
    array: NDArray[Any] = np.asarray(candidate)
    return array


def _check_nodata(nodata: float | None, dtype: np.dtype[Any]) -> None:
    """Check a nodata value can occur in an integer array (any number can be compared with floats)."""
    if nodata is None or not np.issubdtype(dtype, np.integer):
        return
    limits = np.iinfo(dtype)
    if not (math.isfinite(nodata) and nodata == math.floor(nodata) and limits.min <= nodata <= limits.max):
        raise ValueError(
            f"nodata {nodata} can't occur in {dtype} values (they are whole numbers {limits.min} to {limits.max})"
        )


def _check_base_grid(grid: Grid) -> None:
    """Check that the base is projected, in metres, with square cells (PLAN D18)."""
    if grid.is_geographic:
        raise ValueError("the base must be projected, in metres; this grid is in degrees (choose e.g. Grid.utm_crs)")
    if grid.metres_per_unit != 1.0:
        raise ValueError(f"the base must be in metres; this CRS's unit is {grid.metres_per_unit:g} m")
    if not math.isclose(grid.cell[0], grid.cell[1], rel_tol=1e-9):
        raise ValueError(f"the base needs square cells, got {grid.cell}")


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
    """Allow ``overwrite`` to delete only a zarrscape store or an empty folder, never anything else."""
    if store_path.is_dir() and ((store_path / DESCRIPTION_FILE).is_file() or not any(store_path.iterdir())):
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


def _class_list(classes: dict[float, tuple[str, str]] | None, found: list[float]) -> list[dict[str, Any]]:
    """List the classes of a categorical layer: the user's, or the values found in a 20-colour palette."""
    if classes is not None:
        return [{"value": value, "name": name, "color": colour} for value, (name, colour) in sorted(classes.items())]
    return [
        {"value": value, "name": str(int(value)), "color": CLASS_COLOURS[number % len(CLASS_COLOURS)]}
        for number, value in enumerate(found)
    ]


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
