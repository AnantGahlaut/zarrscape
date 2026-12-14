"""The store: a folder of layers on one base grid, each a pyramid of int16 tiles, written as Zarr v3 with sharding.

Layout (see ``docs/format.md`` and TASKS.md A3)::

    site.zarr/
      zarr.json            the root group, with Zarr's consolidated metadata
      zarrscape.json       everything the viewer needs, in one small file
      base/                the main map: levels 0, 1, ... (int16) and precise/ (full precision, level 0)
      <key>/ or <key>@<date>/

Layers are built one shard-sized block at a time, so memory stays bounded whatever the layer's size, and coarser
levels are made from the full-precision values of the level below (never from rounded int16 codes). A build that
stops part-way resumes where it stopped.
"""

import json
import math
import os
import re
import shutil
import warnings
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import zarr
from numpy.typing import NDArray
from zarr.codecs import GzipCodec

from zarrscape.grid import Grid
from zarrscape.kinds import KindInfo, kind_info, pick_scale
from zarrscape.pyramid import NO_DATA, TILE_SIZE, coarsen, level_shapes, pack, stats, unpack

FORMAT_VERSION = "0.1"
DESCRIPTION_FILE = "zarrscape.json"
BUILD_FOLDER = "_build"  # unfinished layer builds: progress, recipe and temporary full-precision levels
BASE_KEY = "base"
SAMPLE_SIZE = 1_000_000  # cells sampled for the colour statistics (min and max are exact)
KEY_PATTERN = re.compile(r"[A-Za-z0-9_.-]+")
# the 20-colour palette for categorical layers without their own colours
CLASS_COLOURS = (
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    "#aec7e8", "#ffbb78", "#98df8a", "#ff9896", "#c5b0d5", "#c49c94", "#f7b6d2", "#c7c7c7", "#dbdb8d", "#9edae5",
)  # fmt: skip

Source = NDArray[Any] | tuple[NDArray[Any], Grid]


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
            Replace an existing store at ``path``; otherwise that is an error.
        tiles_per_shard : int, default 64
            Tiles per shard side (a power of two): 64 gives 16,384-cell shards. Smaller shards mean smaller build
            blocks and more files.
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
            For a base grid that isn't projected metres with square cells, an existing store without ``overwrite``,
            or a bad ``tiles_per_shard`` or ``compression_level``.
        """
        store_path = Path(path)
        _, base_grid = _array_and_grid(base, None)
        _check_base_grid(base_grid)
        if tiles_per_shard < 1 or tiles_per_shard & (tiles_per_shard - 1):
            raise ValueError(f"tiles_per_shard must be a power of two (1, 2, 4, ..., 64), got {tiles_per_shard}")
        if not 1 <= compression_level <= 9:
            raise ValueError(f"compression_level must be 1 to 9, got {compression_level}")
        if store_path.exists():
            if not overwrite:
                raise ValueError(f"{store_path} already exists; pass overwrite=True to replace it")
            shutil.rmtree(store_path)
        zarr.open_group(store_path, mode="w", zarr_format=3)
        description: dict[str, Any] = {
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
            resume=False,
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
            The layer's name: letters, digits, ``_``, ``.`` and ``-``. With a ``date``, it is stored as
            ``key@YYYY-MM-DD``, and layers sharing a name get a date picker in the viewer.
        source : array or (array, Grid)
            The values. An array alone is on the base grid; with a grid, the grid must line up with the base
            (cells a whole number of times, or 1 / a whole number of times, as wide) and lie inside it.
        kind : str, default "continuous"
            terrain, continuous, difference, coherence, fraction, phase or categorical; it sets the defaults.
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
            A value in the array meaning "no data" (NaN always means no data).
        units : str, optional
            The values' units; default: the kind's.
        scale, offset : float
            ``value = array value * scale + offset``, applied first.
        precision : float or "auto"
            The int16 step for the display tiles (``zarrscape.kinds.pick_scale``).
        precise : bool, default True
            Keep a full-precision copy of level 0 (PLAN D14).
        transform : callable, optional
            A function applied to every block of values (after ``scale`` and ``offset``); not saved, so
            :meth:`rebuild_layer` needs it again.
        label : str, optional
            The name the viewer shows; default: ``key``.
        workers : int, optional
            Threads building blocks at the same time; default: the CPU count.
        resume : bool, default True
            Continue a build of this layer that stopped part-way; False starts it over.

        Raises
        ------
        ValueError
            For a bad key or date, a key that exists already (use :meth:`remove_layer` first), a reserved key, a grid
            that doesn't line up with the base or reaches outside it, or the errors of
            ``zarrscape.kinds.pick_scale``.
        """
        if key == BASE_KEY:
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
    ) -> None:
        """Build one layer (the base or any other) and list it in the description."""
        key = _layer_key(name, date)
        info = kind_info(kind)
        method = info.coarsen if coarsen_method == "auto" else coarsen_method
        if any(layer["key"] == key for layer in self._description["layers"]):
            raise ValueError(f"layer {key!r} exists already; remove it first (remove_layer) to replace it")
        values, layer_grid = _array_and_grid(source, self._grid)
        factor = self._grid.factor_to(layer_grid)
        _check_inside(layer_grid, self._grid)
        if not (math.isfinite(scale) and math.isfinite(offset)):
            raise ValueError(f"scale and offset must be finite, got {scale} and {offset}")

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
            precise=precise,
            keep_source_dtype=(nodata is None or np.issubdtype(values.dtype, np.integer))
            and scale == 1.0
            and offset == 0.0
            and transform is None,
            nodata=nodata,
            recipe=recipe,
            workers=workers,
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
        self._write_description()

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
        shutil.rmtree(self._path / key, ignore_errors=True)
        self._description["layers"].remove(layer)
        if self._description["ground"] == key:
            self._description["ground"] = None
        self._write_description()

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

        Checks that every listed level exists with its listed shape and int16 type, that every layer lines up with
        the base and lies inside it, that the ground is a terrain layer, that no build was left unfinished, and that
        a sample of shards reads back (Zarr checks each shard index's checksum).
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
                problems.append(
                    f"layer {unfinished.name!r} has an unfinished build: rerun add_layer (resume=True) or delete "
                    f"{unfinished}"
                )
        return problems

    def _layer_problems(self, layer: dict[str, Any]) -> list[str]:
        """Check one layer (see :meth:`validate`)."""
        problems: list[str] = []
        key = layer["key"]
        for level_number, level in enumerate(layer["levels"]):
            try:
                level_array = zarr.open_array(self._path / level["path"], mode="r")
            except Exception as error:  # any failure to open is a problem to report
                problems.append(f"layer {key!r} level {level_number}: can't be opened ({error})")
                continue
            if list(level_array.shape) != level["shape"]:
                problems.append(
                    f"layer {key!r} level {level_number}: shape {list(level_array.shape)}, listed as {level['shape']}"
                )
                continue
            if level_array.dtype != np.dtype("int16"):
                problems.append(f"layer {key!r} level {level_number}: type {level_array.dtype}, not int16")
                continue
            try:
                _read_sample_of_shards(level_array, self._description["tiles_per_shard"])
            except Exception as error:  # a damaged shard can fail in many ways
                problems.append(f"layer {key!r} level {level_number}: a shard can't be read ({error})")
        layer_grid = Grid.from_json(layer["grid"])
        if not self._grid.aligned(layer_grid):
            problems.append(f"layer {key!r} doesn't line up with the base grid")
        else:
            try:
                _check_inside(layer_grid, self._grid)
            except ValueError as error:
                problems.append(f"layer {key!r}: {error}")
        return problems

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
        temporary = self._path / (DESCRIPTION_FILE + ".tmp")
        temporary.write_text(json.dumps(self._description, indent=1), encoding="utf-8")
        os.replace(temporary, self._path / DESCRIPTION_FILE)
        with warnings.catch_warnings():
            # zarr-python warns that consolidated metadata is not yet in the Zarr v3 spec; zarrscape uses it on purpose
            warnings.simplefilter("ignore", UserWarning)
            zarr.consolidate_metadata(self._path)


class _LayerBuilder:
    """Build one layer block by block: scan, write level 0 (+ precise copy), then each coarser level."""

    def __init__(
        self,
        *,
        store: Store,
        key: str,
        values: NDArray[Any],
        prepare: Callable[[NDArray[Any]], NDArray[np.float64]],
        layer_grid: Grid,
        info: KindInfo,
        method: str,
        precision: float | str,
        precise: bool,
        keep_source_dtype: bool,
        nodata: float | None,
        recipe: dict[str, Any],
        workers: int | None,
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
        self.precise = precise
        self.keep_source_dtype = keep_source_dtype
        self.nodata = nodata
        self.recipe = recipe
        self.workers = workers or os.cpu_count() or 1
        self.shard_size = store._description["tiles_per_shard"] * TILE_SIZE
        self.compression_level = store._description["compression_level"]
        self.build_folder = store.path / BUILD_FOLDER / key
        self.class_values: list[float] = []

    def build(self, resume: bool) -> dict[str, Any]:
        """Run the whole build and return the layer's description (without the user-facing fields)."""
        self._start(resume)
        lowest, highest, sample, valid_cells, class_values = self._scan()
        self.class_values = class_values
        scale, offset = pick_scale(np.array([lowest, highest]), self.info.name, self.precision)
        shapes = level_shapes(self.layer_grid.shape)
        # the consolidated metadata is a snapshot from before this layer's arrays existed: read the folder itself
        root = zarr.open_group(self.store.path, mode="a", zarr_format=3, use_consolidated=False)
        level_paths = [f"{self.key}/{number}" for number in range(len(shapes))]
        for number, shape in enumerate(shapes):
            self._array(root, level_paths[number], shape, "int16", NO_DATA, number, scale, offset)
        precise_entry = None
        if self.precise:
            precise_dtype = self.values.dtype if self.keep_source_dtype else np.dtype("float64")
            precise_fill = _precise_fill(precise_dtype, self.nodata)
            self._array(root, f"{self.key}/precise", shapes[0], precise_dtype, precise_fill, 0, 1.0, 0.0)
            precise_entry = {
                "path": f"{self.key}/precise",
                "dtype": str(precise_dtype),
                "cell": self.layer_grid.cell[0],
                "shape": list(shapes[0]),
                "nodata": None if np.issubdtype(precise_dtype, np.floating) else precise_fill,
            }
        for number, shape in enumerate(shapes):
            self._write_level(root, number, shape, level_paths, shapes, scale, offset)
        shutil.rmtree(self.build_folder, ignore_errors=True)
        _remove_if_empty(self.store.path / BUILD_FOLDER)
        summary = stats(sample)
        summary["min"] = lowest if valid_cells else None
        summary["max"] = highest if valid_cells else None
        summary["valid_fraction"] = valid_cells / (self.values.shape[0] * self.values.shape[1])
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
    def _start(self, resume: bool) -> None:
        """Start fresh, or check that an unfinished build of this layer is the same build before resuming it."""
        recipe_file = self.build_folder / "recipe.json"
        signature = {
            "recipe": self.recipe,
            "shape": list(self.values.shape),
            "dtype": str(self.values.dtype),
            "grid": self.layer_grid.to_json(),
        }
        if resume and recipe_file.is_file():
            if json.loads(recipe_file.read_text(encoding="utf-8")) != json.loads(json.dumps(signature)):
                raise ValueError(
                    f"an unfinished build of layer {self.key!r} used different settings; pass resume=False to start "
                    "over"
                )
            return
        shutil.rmtree(self.build_folder, ignore_errors=True)
        shutil.rmtree(self.store.path / self.key, ignore_errors=True)
        self.build_folder.mkdir(parents=True)
        recipe_file.write_text(json.dumps(signature), encoding="utf-8")

    def _done_blocks(self) -> set[str]:
        """List the blocks already written (one line each in progress.txt)."""
        progress = self.build_folder / "progress.txt"
        if not progress.is_file():
            return set()
        return {line for line in progress.read_text(encoding="utf-8").splitlines() if line}

    def _mark_done(self, block_name: str) -> None:
        """Record one finished block (appended, flushed and synced, so a crash never loses a finished block)."""
        with (self.build_folder / "progress.txt").open("a", encoding="utf-8") as progress:
            progress.write(block_name + "\n")
            progress.flush()
            os.fsync(progress.fileno())

    # ---- the passes
    def _scan(self) -> tuple[float, float, NDArray[np.float64], int, list[float]]:
        """Read the source once: exact range, valid cells, a sample for colours, and the classes of categories."""
        lowest = math.inf
        highest = -math.inf
        valid_cells = 0
        samples: list[NDArray[np.float64]] = []
        class_values: set[float] = set()
        total_cells = self.values.shape[0] * self.values.shape[1]
        random = np.random.default_rng(seed=0)
        for rows, cols in _blocks(self.values.shape, self.shard_size):
            block = self.prepare(self.values[rows, cols])
            if np.isinf(block).any():
                raise ValueError(f"layer {self.key!r} contains infinity; use NaN or nodata for no data")
            with_data = block[np.isfinite(block)]
            if with_data.size == 0:
                continue
            valid_cells += with_data.size
            lowest = min(lowest, float(with_data.min()))
            highest = max(highest, float(with_data.max()))
            share = min(1.0, SAMPLE_SIZE / total_cells)
            take = min(with_data.size, max(1, math.ceil(with_data.size * share)))
            samples.append(random.choice(with_data, size=take, replace=False))
            if self.info.name == "categorical":
                class_values.update(np.unique(with_data).tolist())
                if len(class_values) > 65_533:
                    raise ValueError(f"layer {self.key!r} has more classes than int16 holds")
        if valid_cells == 0:
            lowest = highest = math.nan
        sample = np.concatenate(samples) if samples else np.array([], dtype=np.float64)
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

    def _temporary(self, root: zarr.Group, level: int, shape: tuple[int, int]) -> zarr.Array[Any]:
        """Open (or make) the full-precision values of a level, kept until the next level is built from them."""
        path = f"{BUILD_FOLDER}/{self.key}/level{level}"
        if _exists(root, path):
            return _get_array(root, path)
        chunk = min(2048, self.shard_size // 2) if self.shard_size > 1 else 1
        return root.create_array(name=path, shape=shape, dtype="float64", chunks=(chunk, chunk), fill_value=np.nan)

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
        """Write one level block by block, and the full-precision input of the next level."""
        display = _get_array(root, level_paths[number])
        precise = _get_array(root, f"{self.key}/precise") if self.precise and number == 0 else None
        has_next = number + 1 < len(shapes)
        next_values = self._temporary(root, number + 1, shapes[number + 1]) if has_next else None
        this_values = None if number == 0 else self._temporary(root, number, shape)
        done = self._done_blocks()

        def write_block(rows: slice, cols: slice) -> None:
            """Write one block of this level; it touches no other block's shard or chunk."""
            block_name = f"{number} {rows.start} {cols.start}"
            if block_name in done:
                return
            if this_values is None:
                # level 0 comes from the source itself
                source_block = self.values[rows, cols]
                block = self.prepare(source_block)
                if precise is not None:
                    precise[rows, cols] = (
                        np.asarray(source_block, dtype=precise.dtype) if self.keep_source_dtype else block
                    )
            else:
                # coarser levels come from the full-precision values of the level below
                block = np.asarray(this_values[rows, cols], dtype=np.float64)
            display[rows, cols] = pack(block, scale, offset)
            if next_values is not None:
                coarser = coarsen(block, self.method)
                row_start = rows.start // 2
                col_start = cols.start // 2
                next_values[row_start : row_start + coarser.shape[0], col_start : col_start + coarser.shape[1]] = (
                    coarser
                )
            self._mark_done(block_name)

        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            jobs = [pool.submit(write_block, rows, cols) for rows, cols in _blocks(shape, self.shard_size)]
            for job in jobs:
                job.result()
        if this_values is not None:
            # this level's full-precision values were only needed to build it and the next one
            shutil.rmtree(self.build_folder / f"level{number}", ignore_errors=True)


# ---------------------------------------------------------------------- helpers
def _new_build() -> str:
    """Make a new build number: the UTC time to the microsecond."""
    return datetime.now(UTC).strftime("%Y%m%d-%H%M%S.%f")


def _layer_key(name: str, layer_date: str | None) -> str:
    """Check a layer's name and date and give its key (``name`` or ``name@YYYY-MM-DD``)."""
    if not KEY_PATTERN.fullmatch(name):
        raise ValueError(f"layer names use letters, digits, '_', '.' and '-' only; got {name!r}")
    if layer_date is None:
        return name
    try:
        date.fromisoformat(layer_date)
    except ValueError as error:
        raise ValueError(f"date must be YYYY-MM-DD, got {layer_date!r}") from error
    if len(layer_date) != 10:
        raise ValueError(f"date must be YYYY-MM-DD, got {layer_date!r}")
    return f"{name}@{layer_date}"


def _array_and_grid(source: Source, base_grid: Grid | None) -> tuple[NDArray[Any], Grid]:
    """Split a source into its array and grid (an array alone is on the base grid)."""
    if isinstance(source, tuple):
        if len(source) != 2 or not isinstance(source[1], Grid):
            raise ValueError("a source is an array, or (array, Grid)")
        values = np.asarray(source[0])
        grid = source[1]
    else:
        if base_grid is None:
            raise ValueError("the base needs its grid: base=(array, Grid)")
        values = np.asarray(source)
        grid = base_grid
    if values.ndim != 2:
        raise ValueError(f"a layer is a 2D array, got {values.ndim} dimensions")
    if values.shape != grid.shape:
        raise ValueError(f"the array's shape {values.shape} doesn't match its grid's {grid.shape}")
    if not (np.issubdtype(values.dtype, np.floating) or np.issubdtype(values.dtype, np.integer)):
        raise ValueError(f"layer values must be numbers, got {values.dtype}")
    return values, grid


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


def _blocks(shape: tuple[int, ...], size: int) -> Iterator[tuple[slice, slice]]:
    """Walk an array in square blocks (rows first)."""
    rows, cols = shape[0], shape[1]
    for row_start in range(0, rows, size):
        for col_start in range(0, cols, size):
            yield slice(row_start, min(row_start + size, rows)), slice(col_start, min(col_start + size, cols))


def _precise_fill(dtype: np.dtype[Any], nodata: float | None) -> Any:
    """Choose the fill value of a precise copy: NaN for floats; the nodata value (or 0) for integers."""
    if np.issubdtype(dtype, np.floating):
        return np.nan
    return int(nodata) if nodata is not None else 0


def _class_list(classes: dict[float, tuple[str, str]] | None, found: list[float]) -> list[dict[str, Any]]:
    """List the classes of a categorical layer: the user's, or the values found in a 20-colour palette."""
    if classes is not None:
        return [
            {"value": float(value), "name": name, "color": colour} for value, (name, colour) in sorted(classes.items())
        ]
    return [
        {"value": value, "name": f"{value:g}", "color": CLASS_COLOURS[number % len(CLASS_COLOURS)]}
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


def _read_sample_of_shards(level_array: zarr.Array[Any], tiles_per_shard: int) -> None:
    """Read the first tile of up to 5 shards spread over a level (Zarr checks each shard index's checksum)."""
    shard_size = tiles_per_shard * TILE_SIZE
    rows, cols = level_array.shape
    shard_rows = range(0, rows, shard_size)
    shard_cols = range(0, cols, shard_size)
    corners = [(row, col) for row in shard_rows for col in shard_cols]
    step = max(1, len(corners) // 5)
    for row, col in corners[::step][:5]:
        level_array[row : min(row + TILE_SIZE, rows), col : min(col + TILE_SIZE, cols)]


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
