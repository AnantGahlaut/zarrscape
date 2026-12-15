"""Readers: open any raster and map it onto a grid, one block at a time.

A *raster* is one band of values in its own geometry: a file or URL that GDAL opens (GeoTIFF, COG, NetCDF, .img,
VRT, ...), a Zarr array or an xarray DataArray with a CRS, or an array with its :class:`~zarrscape.grid.Grid`.
:func:`open_raster` opens it without reading its values. :class:`MappedRaster` shows it on a target grid: slicing it
reads only the source cells that block needs and, unless the grids already line up, reprojects them with GDAL
(through rasterio) using the chosen resampling method (PLAN sections 1b-1c, D17-D23).

Blocks are computed independently, so the store's workers can build any block in any order. Every block of a
layer uses the same resampling scale (GDAL's ``XSCALE`` / ``YSCALE``), so a layer built block by block matches one
reprojected in a single piece to floating-point noise, and is bit-identical however many workers build it.
"""

import base64
import json
import math
import numbers
import re
import threading
import xml.etree.ElementTree as ElementTree
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import zarr
from numpy.typing import NDArray
from pyproj import CRS, Transformer
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.warp import calculate_default_transform, reproject, transform_bounds
from rasterio.windows import Window

from zarrscape.grid import Grid
from zarrscape.kinds import KindInfo

PHASE_MEAN = "phase-mean"  # the circular mean: average cos and sin, then take the angle (not a GDAL method)
# GDAL's methods that reproject (gauss is for overviews only and reproject refuses it), and the circular mean
RESAMPLING_METHODS = (*(method.name for method in Resampling if method.name != "gauss"), PHASE_MEAN)
# methods whose results are always values of the source (so integers stay integers)
VALUE_PRESERVING = frozenset({"nearest", "mode", "min", "max", "med", "q1", "q3"})
FOOT = 0.3048
US_SURVEY_FOOT = 1200 / 3937
METRE_WORDS = ("m", "metre", "meter", "metres", "meters")
DECIMETRE_WORDS = ("dm", "decimetre", "decimeter", "decimetres", "decimeters")
CENTIMETRE_WORDS = ("cm", "centimetre", "centimeter", "centimetres", "centimeters")
MILLIMETRE_WORDS = ("mm", "millimetre", "millimeter", "millimetres", "millimeters")
FOOT_WORDS = ("ft", "foot", "feet", "ftus")
X_NAMES = ("x", "lon", "longitude", "easting", "east")
Y_NAMES = ("y", "lat", "latitude", "northing", "north")
DENSIFY_POINTS = 101  # points along each edge when bounds are moved to another CRS (edges curve)
WARP_MEMORY_MB = 512
# a reprojected block reads at most about this many source cells at a time (going coarser, each target cell needs
# many source cells, so a block is reprojected in parts)
MAX_SOURCE_CELLS = 16_777_216


@dataclass
class Raster:
    """One band of a raster in its own geometry, opened without reading its values.

    ``transform`` maps (col, row) cell corners to ``crs`` coordinates; after :func:`open_raster` rows run north to
    south and columns west to east (rotation is allowed). ``read(row_start, row_stop, col_start, col_stop)`` reads a
    window that lies inside the raster.
    """

    crs: CRS
    transform: Affine
    shape: tuple[int, int]
    dtype: np.dtype[Any]
    nodata: float | None
    units: str | None
    vertical_crs_metres: float | None  # metres per height unit of the vertical CRS, if it has one
    classes: dict[float, tuple[str | None, str | None]] | None  # value: (name, colour) from the file
    name: str  # for messages and recipes: a path, "zarr array 'sst'", "xarray DataArray 'sst'", ...
    description: str | None  # the band's own name in the file (e.g. GDAL's band description), if it has one
    identity: dict[str, Any] | None  # path, size and modified time of a local file (None for anything else)
    read: Callable[[int, int, int, int], NDArray[Any]]
    close: Callable[[], None]
    band: int = 1  # which band of the file (part of a build's fingerprint: two bands of one file differ)

    @property
    def is_north_up(self) -> bool:
        """Whether the cells are axis-aligned (no rotation)."""
        return bool(self.transform.b == 0 and self.transform.d == 0)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """(xmin, ymin, xmax, ymax) of the raster's four corners, in its own CRS."""
        rows, cols = self.shape
        corners = [self.transform @ (col, row) for col in (0, cols) for row in (0, rows)]
        xs = [corner[0] for corner in corners]
        ys = [corner[1] for corner in corners]
        return min(xs), min(ys), max(xs), max(ys)


# ---------------------------------------------------------------------- opening
def open_raster(source: Any, *, band: int = 1) -> Raster | None:
    """Open a source as a :class:`Raster`, or return None for an array with no geometry (it is on the base grid).

    Parameters
    ----------
    source
        A path or URL GDAL opens; a path to a Zarr array (a folder with ``zarr.json`` or ``.zarray``); a
        ``zarr.Array`` (with a CRS in its attributes, else None); a 2D xarray ``DataArray`` with a CRS; or
        ``(array, Grid)``. Anything else (e.g. a NumPy array) gives None.
    band : int, default 1
        The band of a multi-band file (1 = the first).

    Raises
    ------
    ValueError
        For a file or Zarr path without a CRS, a band that doesn't exist, or a DataArray that isn't 2D or has no
        CRS.
    """
    if isinstance(source, tuple) and len(source) == 2 and isinstance(source[1], Grid):
        return array_raster(source[0], source[1])
    if isinstance(source, str | Path):
        return open_file(source, band=band)
    if isinstance(source, zarr.Array):
        return _zarr_raster(source, _parent_group(source), str(source.path or "zarr array"), required=False)
    if type(source).__name__ == "DataArray" and type(source).__module__.startswith("xarray"):
        return _xarray_raster(source)
    return None


def open_file(source: str | Path, *, band: int = 1) -> Raster:
    """Open a path or URL as a :class:`Raster`: a Zarr array's folder, or anything GDAL opens.

    Raises
    ------
    ValueError
        As in :func:`open_raster`.

    Examples
    --------
    >>> dem = open_file("https://example.com/dem.tif")  # doctest: +SKIP
    >>> dem.crs, dem.shape  # doctest: +SKIP
    """
    path = Path(source)
    if path.is_dir() and ((path / "zarr.json").is_file() or (path / ".zarray").is_file()):
        return _zarr_path_raster(path)
    return _gdal_raster(str(source), band)


def open_bands(source: Any, *, bands: Any = "all") -> list[Raster]:
    """Open the bands of a band layer, each as its own :class:`Raster` (PLAN D29).

    Parameters
    ----------
    source
        A multi-band file or URL; a 3D xarray DataArray (a band dimension, then y and x); or a list of single-band
        sources: paths or URLs (band 1), ``(path, band)`` pairs, ``(array, Grid)`` pairs or 2D DataArrays.
    bands : default "all"
        For a multi-band file or DataArray: "all", or the band numbers to keep, counted from 1 (e.g. ``[4, 3, 2]``).

    Raises
    ------
    ValueError
        For a source that isn't one of these, a band that doesn't exist, or ``bands`` with a list of sources.

    Examples
    --------
    >>> rasters = open_bands("landsat.tif", bands=[4, 3, 2])  # doctest: +SKIP
    """
    if isinstance(source, list):
        if bands != "all":
            raise ValueError("bands= picks the bands of one file; with a list of sources, list just the ones you want")
        return _open_each(source)
    if type(source).__name__ == "DataArray" and type(source).__module__.startswith("xarray") and source.ndim == 3:
        band_name = _xarray_band_dimension(source)
        picked = _band_numbers(bands, source.sizes[band_name], "the DataArray")
        rasters = _open_each([source.isel({band_name: number - 1}) for number in picked])
        for raster, number in zip(rasters, picked, strict=True):
            # the band coordinate's labels name the bands ("red", ...); numbers, or no labels, give "band <n>"
            label = source.coords[band_name].values[number - 1].item() if band_name in source.coords else number
            raster.description = label if isinstance(label, str) else f"band {label}"
        return rasters
    if isinstance(source, str | Path):
        environment = {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR"} if "://" in str(source) else {}
        with rasterio.Env(**environment), rasterio.open(source) as dataset:
            count = dataset.count
        # a band the file doesn't name is called by its number in the file ("band 4"), whatever was picked
        return _open_each([(source, number) for number in _band_numbers(bands, count, str(source))], one_file=True)
    raise ValueError(
        "a band layer's source is a multi-band file or URL, a 3D xarray DataArray, or a list of single-band sources"
    )


def _file_stem(source: str | Path) -> str:
    """Give a file's or URL's name without its folder, suffix or query (".../B03.tif?x=1" gives "B03")."""
    return Path(str(source).split("?")[0]).stem


def _xarray_band_dimension(data_array: Any) -> str:
    """Find a 3D DataArray's band dimension: the one that isn't y or x by name, else the first."""
    dims = [str(dim) for dim in data_array.dims]
    spatial = [dim for dim in dims if dim.lower() in X_NAMES or dim.lower() in Y_NAMES]
    others = [dim for dim in dims if dim not in spatial]
    return others[0] if len(spatial) == 2 and len(others) == 1 else dims[0]


def _band_numbers(bands: Any, count: int, name: str) -> list[int]:
    """Check which bands to keep (counted from 1)."""
    if isinstance(bands, str):
        if bands != "all":
            raise ValueError(f"bands must be 'all' or a list of band numbers; got {bands!r}")
        return list(range(1, count + 1))
    picked = [int(number) for number in bands]
    if not picked or any(not 1 <= number <= count for number in picked):
        raise ValueError(f"{name} has bands 1 to {count}; got {list(bands)}")
    return picked


def _open_each(sources: list[Any], one_file: bool = False) -> list[Raster]:
    """Open single-band sources (``(path, band)``, paths, ``(array, Grid)``, DataArrays); close all on failure.

    A band its file doesn't name is called "<file> band <n>", or "band <n>" when all come from ``one_file``.
    """
    rasters: list[Raster] = []
    try:
        for item in sources:
            pair = isinstance(item, tuple) and len(item) == 2
            whole = pair and isinstance(item[1], numbers.Integral) and not isinstance(item[1], bool | np.bool_)
            if pair and isinstance(item[0], str | Path) and whole:
                file_band = open_file(item[0], band=int(item[1]))  # NumPy integers too
                # a band the file doesn't name: its file and number (several files can each have a band 1)
                place = "" if one_file else f"{_file_stem(item[0])} "
                file_band.description = file_band.description or f"{place}band {file_band.band}"
                rasters.append(file_band)
                continue
            raster = open_raster(item)
            if raster is None:
                raise ValueError(
                    f"{type(item).__name__} has no place on Earth: give a file, (array, Grid), or a DataArray with "
                    "a CRS"
                )
            if raster.description is None and isinstance(item, str | Path):
                raster.description = _file_stem(item)  # e.g. "B03" for ".../B03.tif"
            if raster.description is None and type(item).__name__ == "DataArray" and isinstance(item.name, str):
                raster.description = item.name
            rasters.append(raster)
    except BaseException:
        for raster in rasters:
            raster.close()
        raise
    return rasters


def band_names(rasters: list[Raster], chosen: list[str] | None) -> list[str]:
    """Name each band: the user's names, else the file's own (band descriptions, file names), else "band <n>".

    Names are made unique ("red", "red 2", ...).

    Raises
    ------
    ValueError
        If ``chosen`` doesn't have one name per band, or repeats a name.

    Examples
    --------
    >>> band_names([], None)
    []
    """
    if chosen is not None:
        names = [str(name) for name in chosen]
        if len(names) != len(rasters):
            raise ValueError(f"band_names has {len(names)} names for {len(rasters)} bands")
        if len(set(names)) != len(names):
            raise ValueError(f"band_names repeats a name: {names}")
        return names
    names = []
    for number, raster in enumerate(rasters, start=1):
        name = raster.description or f"band {number}"
        candidate = name
        copy = 2
        while candidate in names:
            candidate = f"{name} {copy}"
            copy += 1
        names.append(candidate)
    return names


def _gdal_raster(path: str, band: int) -> Raster:
    """Open one band of anything GDAL reads (each worker thread gets its own handle: GDAL handles aren't shared)."""
    # for a URL, GDAL would otherwise list the remote folder looking for side files: slow, and not needed
    environment = {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR"} if "://" in path else {}
    with rasterio.Env(**environment), rasterio.open(path) as dataset:
        if not 1 <= band <= dataset.count:
            raise ValueError(f"{path} has bands 1 to {dataset.count}, not {band}")
        if dataset.crs is None:
            raise ValueError(f"{path} has no coordinate reference system; set one first (e.g. gdal_edit.py -a_srs)")
        full_crs = CRS.from_user_input(dataset.crs.to_wkt())
        dtype = np.dtype(dataset.dtypes[band - 1])
        nodata = dataset.nodatavals[band - 1]
        unit_tag = dataset.units[band - 1] or None
        band_description = dataset.descriptions[band - 1] or None
        try:
            colours = dataset.colormap(band)
        except ValueError:
            colours = None
        transform = dataset.transform
        shape = (dataset.height, dataset.width)
    handles: list[Any] = []
    lock = threading.Lock()
    local = threading.local()

    def read(row_start: int, row_stop: int, col_start: int, col_stop: int) -> NDArray[Any]:
        dataset = getattr(local, "dataset", None)
        if dataset is None:
            with rasterio.Env(**environment):
                dataset = rasterio.open(path)
            local.dataset = dataset
            with lock:
                handles.append(dataset)
        window = Window(col_start, row_start, col_stop - col_start, row_stop - row_start)
        values: NDArray[Any] = dataset.read(band, window=window)
        return values

    def close() -> None:
        with lock:
            for handle in handles:
                handle.close()
            handles.clear()

    local_file = Path(path)
    identity = None
    if local_file.is_file():
        status = local_file.stat()
        identity = {"path": str(local_file.resolve()), "size": status.st_size, "modified_ns": status.st_mtime_ns}
    raster = Raster(
        crs=_horizontal(full_crs),
        transform=transform,
        shape=shape,
        dtype=dtype,
        nodata=None if nodata is None or math.isnan(nodata) else float(nodata),
        units=unit_tag,
        vertical_crs_metres=_vertical_crs_metres(full_crs),
        classes=_gdal_classes(colours, local_file, band),
        name=path,
        description=band_description,
        identity=identity,
        read=read,
        band=band,
        close=close,
    )
    return _north_up(raster)


def _zarr_path_raster(path: Path) -> Raster:
    """Open a Zarr array by its folder (its parent folder may be the group holding its coordinates)."""
    metadata = path / "zarr.json"
    is_group = (path / ".zgroup").is_file() or (
        metadata.is_file() and json.loads(metadata.read_text(encoding="utf-8")).get("node_type") == "group"
    )
    if is_group:
        raise ValueError(f"{path} is a Zarr group; give the path of one array in it")
    parent = None
    if (path.parent / "zarr.json").is_file() or (path.parent / ".zgroup").is_file():
        parent = zarr.open_group(path.parent, mode="r")
        array = parent[path.name]
    else:
        array = zarr.open_array(path, mode="r")
    raster = _zarr_raster(_as_array(array, str(path)), parent, str(path), required=True)
    assert raster is not None  # required=True raises instead of returning None
    return raster


def _zarr_raster(array: zarr.Array[Any], parent: zarr.Group | None, name: str, required: bool) -> Raster | None:
    """Make a raster of a Zarr array whose attributes (or its xarray-style coordinates) give its CRS and cells."""
    if len(array.shape) != 2:
        raise ValueError(f"{name} has {len(array.shape)} dimensions; a layer is 2D")
    attributes = dict(array.attrs)
    dimensions = _zarr_dimension_names(array)
    crs = _crs_from_attributes(attributes)
    grid_mapping = attributes.get("grid_mapping")
    mapping_attributes: dict[str, Any] = {}
    if parent is not None and isinstance(grid_mapping, str) and grid_mapping in parent:
        mapping_attributes = dict(parent[grid_mapping].attrs)
        crs = crs or _crs_from_attributes(mapping_attributes)
        if crs is None and mapping_attributes.get("grid_mapping_name"):
            crs = CRS.from_cf(mapping_attributes)
    # the coordinates first (as xarray does): a GeoTransform attribute can be left over from before a slice
    transform = None
    if parent is not None and dimensions is not None:
        y_name, x_name = dimensions
        if y_name in parent and x_name in parent:
            y_values = _get_array(parent, y_name)[:]
            x_values = _get_array(parent, x_name)[:]
            transform = _transform_from_coordinates(np.asarray(y_values), np.asarray(x_values))
    transform = transform or _transform_from_attributes(attributes) or _transform_from_attributes(mapping_attributes)
    if crs is None and dimensions is not None and _are_lat_lon(dimensions):
        crs = CRS.from_epsg(4326)
    if crs is None or transform is None:
        if required:
            raise ValueError(
                f"{name} has no CRS and cells in its attributes ('crs_wkt' / 'spatial_ref' / 'crs' and "
                "'GeoTransform' / 'transform', or x/y coordinate arrays beside it); pass (array, Grid) instead"
            )
        return None

    def read(row_start: int, row_stop: int, col_start: int, col_stop: int) -> NDArray[Any]:
        values: NDArray[Any] = np.asarray(array[row_start:row_stop, col_start:col_stop])
        return values

    units = attributes.get("units")
    raster = Raster(
        crs=_horizontal(crs),
        transform=transform,
        shape=(int(array.shape[0]), int(array.shape[1])),
        dtype=np.dtype(array.dtype),
        nodata=_nodata_from_attributes(attributes, np.dtype(array.dtype)),
        units=str(units) if units is not None else None,
        vertical_crs_metres=_vertical_crs_metres(crs),
        classes=None,
        name=name,
        description=None,
        identity=None,
        read=read,
        close=lambda: None,
    )
    return _north_up(raster)


def _xarray_raster(data_array: Any) -> Raster:
    """Make a raster of a 2D xarray DataArray (CRS from rioxarray's ``spatial_ref`` or CF ``grid_mapping``)."""
    name = f"xarray DataArray {data_array.name!r}"
    if data_array.ndim != 2:
        raise ValueError(f"{name} has dimensions {data_array.dims}; a layer is 2D (select one time or band first)")
    y_name, x_name = _xarray_dimensions(data_array)
    ordered = data_array.transpose(y_name, x_name)
    mapping_name = data_array.attrs.get("grid_mapping") or data_array.encoding.get("grid_mapping")
    if mapping_name is None and "spatial_ref" in data_array.coords:
        mapping_name = "spatial_ref"
    mapping_attributes = dict(data_array.coords[mapping_name].attrs) if mapping_name in data_array.coords else {}
    crs = _crs_from_attributes(mapping_attributes) or _crs_from_attributes(dict(data_array.attrs))
    if crs is None and mapping_attributes.get("grid_mapping_name"):
        crs = CRS.from_cf(mapping_attributes)
    if crs is None and _are_lat_lon((y_name, x_name)):
        crs = CRS.from_epsg(4326)
    if crs is None:
        raise ValueError(
            f"{name} has no CRS: write one (e.g. with rioxarray, data_array.rio.write_crs(32611)) or pass (array, Grid)"
        )
    transform = None
    if y_name in data_array.coords and x_name in data_array.coords:
        transform = _transform_from_coordinates(
            np.asarray(data_array.coords[y_name].values), np.asarray(data_array.coords[x_name].values)
        )
    transform = transform or _transform_from_attributes(mapping_attributes)
    if transform is None:
        raise ValueError(f"{name} has no evenly spaced x / y coordinates or GeoTransform to place its cells")
    values = ordered.data

    def read(row_start: int, row_stop: int, col_start: int, col_stop: int) -> NDArray[Any]:
        block: NDArray[Any] = np.asarray(values[row_start:row_stop, col_start:col_stop])
        return block

    units = data_array.attrs.get("units")
    nodata = _nodata_from_attributes(dict(data_array.attrs), np.dtype(data_array.dtype))
    if nodata is None and np.issubdtype(data_array.dtype, np.integer):
        nodata = _nodata_from_attributes(dict(data_array.encoding), np.dtype(data_array.dtype))
    raster = Raster(
        crs=_horizontal(crs),
        transform=transform,
        shape=(int(ordered.shape[0]), int(ordered.shape[1])),
        dtype=np.dtype(data_array.dtype),
        nodata=nodata,
        units=str(units) if units is not None else None,
        vertical_crs_metres=_vertical_crs_metres(crs),
        classes=None,
        name=name,
        description=None,
        identity=None,
        read=read,
        close=lambda: None,
    )
    return _north_up(raster)


def array_raster(values: Any, grid: Grid) -> Raster:
    """Make a raster of an array (NumPy, ``zarr.Array``, anything that slices) and its grid."""
    array = values if hasattr(values, "shape") and hasattr(values, "__getitem__") else np.asarray(values)
    if len(array.shape) != 2 or tuple(array.shape) != grid.shape:
        raise ValueError(f"the array's shape {tuple(array.shape)} doesn't match its grid's {grid.shape}")

    def read(row_start: int, row_stop: int, col_start: int, col_stop: int) -> NDArray[Any]:
        block: NDArray[Any] = np.asarray(array[row_start:row_stop, col_start:col_stop])
        return block

    return Raster(
        crs=grid.crs,
        transform=Affine(*grid.transform),
        shape=grid.shape,
        dtype=np.dtype(array.dtype),
        nodata=None,
        units=None,
        vertical_crs_metres=None,
        classes=None,
        name="array",
        description=None,
        identity=None,
        read=read,
        close=lambda: None,
    )


def _north_up(raster: Raster) -> Raster:
    """Flip a raster stored south-up (or east-to-west) so its rows run north to south and columns west to east."""
    if not raster.is_north_up:
        return raster
    a, _, c, _, e, f = raster.transform[:6]
    rows, cols = raster.shape
    flip_rows = e > 0
    flip_cols = a < 0
    if not (flip_rows or flip_cols):
        return raster
    original = raster.read
    new_c = c + a * cols if flip_cols else c
    new_f = f + e * rows if flip_rows else f

    def read(row_start: int, row_stop: int, col_start: int, col_stop: int) -> NDArray[Any]:
        source_rows = (rows - row_stop, rows - row_start) if flip_rows else (row_start, row_stop)
        source_cols = (cols - col_stop, cols - col_start) if flip_cols else (col_start, col_stop)
        block = original(source_rows[0], source_rows[1], source_cols[0], source_cols[1])
        if flip_rows:
            block = block[::-1, :]
        if flip_cols:
            block = block[:, ::-1]
        return np.ascontiguousarray(block)

    raster.transform = Affine(abs(a), 0.0, new_c, 0.0, -abs(e), new_f)
    raster.read = read
    return raster


# ---------------------------------------------------------------------- what a raster says about itself
def _horizontal(crs: CRS) -> CRS:
    """Take the horizontal part of a CRS (a compound CRS with heights has a horizontal and a vertical part)."""
    if crs.is_compound:
        return crs.sub_crs_list[0]
    return crs


def _vertical_crs_metres(crs: CRS | None) -> float | None:
    """Find the metres per height unit of a compound CRS's vertical part (None without one)."""
    if crs is not None and crs.is_compound and len(crs.sub_crs_list) > 1:
        return float(crs.sub_crs_list[1].axis_info[0].unit_conversion_factor)
    return None


def unit_metres(text: str) -> float | None:
    """Read a height unit as metres per unit: "m", "ft", "US survey foot", "Foot (International)", ...; else None.

    Examples
    --------
    >>> unit_metres("Foot (International)"), unit_metres("ft US") == 1200 / 3937, unit_metres("metres")
    (0.3048, True, 1.0)
    """
    words = re.sub(r"[^a-z]+", " ", text.lower()).split()
    if not words:
        return None
    if any(word in FOOT_WORDS for word in words) or words[:2] == ["us", "survey"]:
        is_us_survey = "us" in words or "ftus" in words or "survey" in words
        return US_SURVEY_FOOT if is_us_survey else FOOT
    first = words[0]
    if first in METRE_WORDS:
        return 1.0
    if first in DECIMETRE_WORDS:
        return 0.1
    if first in CENTIMETRE_WORDS:
        return 0.01
    if first in MILLIMETRE_WORDS:
        return 0.001
    return None


def height_factor(raster: Raster, vertical_units: str) -> tuple[float, str]:
    """Find how to turn a terrain raster's heights into metres (PLAN D21, D25); also a note for the recipe.

    The order: the user's ``vertical_units``; else the band's unit tag; else the vertical CRS; else metres, unless
    the map is in feet.

    Raises
    ------
    ValueError
        For a ``vertical_units`` zarrscape doesn't recognise; a unit tag it doesn't recognise (and no vertical CRS);
        or no stated unit at all on a map in feet (a DEM in feet read as metres would be 3.28 times too tall).
    """
    choices = "'m', 'ft', 'us-ft', 'dm', 'cm' or 'mm'"
    if vertical_units != "file":
        factor = unit_metres(vertical_units)
        if factor is None:
            raise ValueError(f"vertical_units must be 'file' or a unit such as {choices}; got {vertical_units!r}")
        return factor, vertical_units
    from_tag = unit_metres(raster.units) if raster.units else None
    if from_tag is not None:
        return from_tag, f"file -> {raster.units!r} = {from_tag:g} m"
    if raster.vertical_crs_metres is not None:
        return raster.vertical_crs_metres, f"file -> vertical CRS, {raster.vertical_crs_metres:g} m per unit"
    if raster.units:
        raise ValueError(
            f"{raster.name} says its heights are in {raster.units!r}, which zarrscape doesn't recognise; pass "
            f"vertical_units ({choices})"
        )
    horizontal = None if raster.crs.is_geographic else float(raster.crs.axis_info[0].unit_conversion_factor)
    if horizontal is not None and horizontal != 1.0:
        raise ValueError(
            f"{raster.name} doesn't say its height unit and its map coordinates are in feet; heights may be in feet "
            "too. Pass vertical_units='ft' (or 'us-ft') or vertical_units='m'."
        )
    return 1.0, "file -> m (not stated)"


def _gdal_classes(
    colours: dict[int, tuple[int, ...]] | None, path: Path, band: int
) -> dict[float, tuple[str | None, str | None]] | None:
    """Read a file's classes: colours from its colour table, names from its ``.aux.xml`` (GDAL's side file)."""
    names = _category_names(path, band)
    if colours is None and not names:
        return None
    classes: dict[float, tuple[str | None, str | None]] = {}
    for value, colour in (colours or {}).items():
        red, green, blue = colour[:3]
        classes[float(value)] = (names.get(float(value)), f"#{red:02x}{green:02x}{blue:02x}")
    for named_value, name in names.items():
        if named_value not in classes:
            classes[named_value] = (name, None)
    return classes


def _category_names(path: Path, band: int) -> dict[float, str]:
    """Read category names from GDAL's ``.aux.xml``: a CategoryNames list or a raster attribute table."""
    side_file = path.with_name(path.name + ".aux.xml")
    if not side_file.is_file():
        return {}
    root = ElementTree.parse(side_file).getroot()
    names: dict[float, str] = {}
    for band_element in root.iter("PAMRasterBand"):
        if band_element.get("band", "1") != str(band):
            continue
        category_list = band_element.find("CategoryNames")
        if category_list is not None:
            for value, category in enumerate(category_list.iter("Category")):
                if category.text:
                    names[float(value)] = category.text
        table = band_element.find("GDALRasterAttributeTable")
        if table is not None:
            names.update(_attribute_table_names(table))
    return names


def _attribute_table_names(table: ElementTree.Element) -> dict[float, str]:
    """Read value -> name from a GDAL raster attribute table (usage 2 = name; 0 / 5 = the value column)."""
    fields = table.findall("FieldDefn")
    usages = [field.findtext("Usage", "0") for field in fields]
    field_names = [(field.findtext("Name") or "").lower() for field in fields]
    if "2" in usages:
        name_column = usages.index("2")
    elif "name" in field_names or "class_name" in field_names:
        name_column = field_names.index("name") if "name" in field_names else field_names.index("class_name")
    else:
        return {}
    value_column = (
        usages.index("5") if "5" in usages else (field_names.index("value") if "value" in field_names else None)
    )
    names: dict[float, str] = {}
    for row in table.findall("Row"):
        cells = [cell.text or "" for cell in row.findall("F")]
        value = float(cells[value_column]) if value_column is not None else float(row.get("index", "0"))
        if cells[name_column]:
            names[value] = cells[name_column]
    return names


def _crs_from_attributes(attributes: dict[str, Any]) -> CRS | None:
    """Find a CRS in Zarr or xarray attributes (WKT, an EPSG code, or STAC's ``proj:`` keys)."""
    for key in ("crs_wkt", "spatial_ref", "proj:wkt2", "crs", "proj:epsg", "proj:code", "epsg"):
        if key in attributes and attributes[key] not in (None, ""):
            return CRS.from_user_input(attributes[key])
    return None


def _transform_from_attributes(attributes: dict[str, Any]) -> Affine | None:
    """Find the cell transform in attributes: GDAL's GeoTransform string, or rasterio's 6 numbers."""
    geo_transform = attributes.get("GeoTransform")
    if geo_transform is not None:
        numbers = [float(number) for number in str(geo_transform).split()]
        return Affine.from_gdal(*numbers[:6])
    for key in ("transform", "proj:transform"):
        if key in attributes:
            numbers = [float(number) for number in attributes[key]][:6]
            return Affine(*numbers)
    return None


def _transform_from_coordinates(y_values: NDArray[Any], x_values: NDArray[Any]) -> Affine | None:
    """Make the cell transform from evenly spaced cell-centre coordinates (None if they aren't evenly spaced)."""
    steps = []
    for values in (x_values, y_values):
        if values.ndim != 1 or values.size < 2 or not np.issubdtype(values.dtype, np.number):
            return None
        exact = values.astype(np.float64)
        step = float((exact[-1] - exact[0]) / (values.size - 1))
        # coordinates stored as float32 (common in NetCDF) are only that precise
        stored_precision = (
            float(np.finfo(values.dtype).eps) * float(np.abs(exact).max())
            if np.issubdtype(values.dtype, np.floating)
            else 0.0
        )
        tolerance = max(1e-6 * abs(step), 4 * stored_precision)
        if step == 0 or np.abs(np.diff(exact) - step).max() > tolerance:
            return None
        steps.append(step)
    x_step, y_step = steps
    first_x = float(x_values[0])
    first_y = float(y_values[0])
    return Affine(x_step, 0.0, first_x - x_step / 2, 0.0, y_step, first_y - y_step / 2)


def _nodata_from_attributes(attributes: dict[str, Any], dtype: np.dtype[Any]) -> float | None:
    """Find a nodata value in attributes (``nodata``, CF's ``_FillValue`` or ``missing_value``).

    xarray writes a float ``_FillValue`` into Zarr v3 attributes as base64 text of its bytes; that is decoded too.
    """
    for key in ("nodata", "_FillValue", "missing_value"):
        value = attributes.get(key)
        if value is None:
            continue
        if isinstance(value, str):
            try:
                number = float(value)
            except ValueError:
                try:
                    number = float(
                        np.frombuffer(base64.b64decode(value, validate=True), dtype=dtype.newbyteorder("<"))[0]
                    )
                except (ValueError, IndexError) as error:
                    raise ValueError(f"the {key} attribute {value!r} isn't a number; pass nodata= yourself") from error
        else:
            number = float(np.asarray(value).reshape(-1)[0])
        if not math.isnan(number):
            return number
    return None


def _zarr_dimension_names(array: zarr.Array[Any]) -> tuple[str, str] | None:
    """Find the (y, x) dimension names of a Zarr array: Zarr v3's dimension_names or xarray's _ARRAY_DIMENSIONS."""
    names: Any = getattr(array.metadata, "dimension_names", None) or array.attrs.get("_ARRAY_DIMENSIONS")
    if not isinstance(names, list | tuple) or len(names) != 2 or not all(isinstance(name, str) for name in names):
        return None
    return str(names[0]), str(names[1])


def _get_array(group: zarr.Group, name: str) -> zarr.Array[Any]:
    """Get a member of a group that must be an array."""
    return _as_array(group[name], name)


def _as_array(node: Any, name: str) -> zarr.Array[Any]:
    """Check a Zarr node is an array."""
    if not isinstance(node, zarr.Array):
        raise ValueError(f"{name} is a Zarr group; give the path of one array in it")
    return node


def _parent_group(array: zarr.Array[Any]) -> zarr.Group | None:
    """Open the group holding a Zarr array (where xarray keeps its coordinates), if it has one."""
    path = str(array.path or "")
    if not path:
        return None
    parent_path = path.rsplit("/", 1)[0] if "/" in path else ""
    try:
        return zarr.open_group(store=array.store, path=parent_path, mode="r")
    except Exception:  # no group above it: an array stored on its own
        return None


def _xarray_dimensions(data_array: Any) -> tuple[str, str]:
    """Find which dimension is y and which is x (by name; else the order: y first)."""
    dims = [str(dim) for dim in data_array.dims]
    lowered = [dim.lower() for dim in dims]
    x_matches = [dims[index] for index, dim in enumerate(lowered) if dim in X_NAMES]
    y_matches = [dims[index] for index, dim in enumerate(lowered) if dim in Y_NAMES]
    if len(x_matches) == 1 and len(y_matches) == 1:
        return y_matches[0], x_matches[0]
    return dims[0], dims[1]


def _are_lat_lon(dimensions: tuple[str, str]) -> bool:
    """Whether (y, x) dimension names say latitude and longitude."""
    y_name, x_name = (name.lower() for name in dimensions)
    return y_name in ("lat", "latitude") and x_name in ("lon", "longitude")


# ---------------------------------------------------------------------- choosing grids
def nice_cell(size: float) -> float:
    """Round a cell size down to a nice number: 1, 2, 2.5 or 5 times a power of ten (PLAN D19).

    Examples
    --------
    >>> nice_cell(26.87)
    25.0
    >>> nice_cell(0.93)
    0.5
    """
    if not (math.isfinite(size) and size > 0):
        raise ValueError(f"a cell size must be a positive number, got {size}")
    power = 10.0 ** math.floor(math.log10(size))
    best = power
    for multiple in (1.0, 2.0, 2.5, 5.0, 10.0):
        candidate = float(f"{multiple * power:.12g}")
        if candidate <= size * (1 + 1e-12):
            best = candidate
    return best


def parse_factor(text: str) -> Fraction | None:
    """Read a relative resolution: ``"2x"`` (cells twice as wide) or ``"1/4"`` (a quarter as wide); else None."""
    coarser = re.fullmatch(r"\s*(\d+)\s*x\s*", text, flags=re.IGNORECASE)
    if coarser and int(coarser.group(1)) > 0:
        return Fraction(int(coarser.group(1)))
    finer = re.fullmatch(r"\s*1\s*/\s*(\d+)\s*", text)
    if finer and int(finer.group(1)) > 0:
        return Fraction(1, int(finer.group(1)))
    return None


def choose_crs(raster: Raster, crs: Any) -> tuple[CRS, str]:
    """Choose the base's CRS (PLAN D18, D20): "auto" = the raster's own if in metres, else the local UTM zone.

    Raises
    ------
    ValueError
        If the chosen CRS isn't projected in metres.
    """
    own_unit = None if raster.crs.is_geographic else float(raster.crs.axis_info[0].unit_conversion_factor)
    if crs == "auto":
        if own_unit == 1.0:
            return raster.crs, f"auto -> {_crs_label(raster.crs)} (the file's own)"
        lon, lat = _centre_lon_lat(raster)
        utm = Grid.utm_crs(lon, lat)
        return utm, f"auto -> {_crs_label(utm)} (local UTM)"
    chosen = raster.crs if crs == "native" else CRS.from_user_input(crs)
    if chosen.is_geographic or float(chosen.axis_info[0].unit_conversion_factor) != 1.0:
        raise ValueError(
            f"the base must be projected in metres (PLAN D18); {_crs_label(chosen)} isn't. Use crs='auto' or a "
            "metre-based CRS."
        )
    return chosen, f"{crs} -> {_crs_label(chosen)}"


def _crs_label(crs: CRS) -> str:
    """Name a CRS briefly: EPSG:32611, or its name."""
    epsg = crs.to_epsg(min_confidence=100)
    return f"EPSG:{epsg}" if epsg else crs.name


def _centre_lon_lat(raster: Raster) -> tuple[float, float]:
    """Find the longitude and latitude of a raster's centre."""
    rows, cols = raster.shape
    x, y = raster.transform @ (cols / 2, rows / 2)
    to_lon_lat = Transformer.from_crs(raster.crs, CRS.from_epsg(4326), always_xy=True)
    lon, lat = to_lon_lat.transform(x, y)
    return float(lon), float(lat)


def source_cell(raster: Raster, target_crs: CRS) -> float:
    """Measure the raster's cell in ``target_crs`` units: its own if the CRS is the same, else GDAL's suggestion."""
    a, b, _, d, e, _ = raster.transform[:6]
    if raster.crs == target_crs and raster.is_north_up:
        return math.sqrt(abs(a * e))
    rows, cols = raster.shape
    if raster.is_north_up:
        left, bottom, right, top = raster.bounds
        suggested, _, _ = calculate_default_transform(raster.crs, target_crs, cols, rows, left, bottom, right, top)
        return float(abs(suggested.a))
    # a rotated raster: the lengths of one cell's sides, moved to the target CRS at the raster's centre
    to_target = Transformer.from_crs(raster.crs, target_crs, always_xy=True)
    centre = raster.transform @ (cols / 2, rows / 2)
    along_row = raster.transform @ (cols / 2 + 1, rows / 2)
    along_col = raster.transform @ (cols / 2, rows / 2 + 1)
    x0, y0 = to_target.transform(*centre)
    x1, y1 = to_target.transform(*along_row)
    x2, y2 = to_target.transform(*along_col)
    return math.sqrt(math.hypot(x1 - x0, y1 - y0) * math.hypot(x2 - x0, y2 - y0))


def footprint(raster: Raster, target_crs: CRS) -> tuple[float, float, float, float]:
    """Find the raster's bounds in ``target_crs`` (edges densified, so curved edges are covered)."""
    if raster.crs == target_crs:
        return raster.bounds
    bounds = transform_bounds(raster.crs, target_crs, *raster.bounds, densify_pts=DENSIFY_POINTS)
    return float(bounds[0]), float(bounds[1]), float(bounds[2]), float(bounds[3])


def base_grid(
    raster: Raster,
    *,
    crs: Any = "auto",
    resolution: Any = "native",
    bounds: tuple[float, float, float, float] | None = None,
    bounds_crs: Any = "store",
) -> tuple[Grid, dict[str, Any]]:
    """Choose the base's grid for a raster (PLAN 1b, D18, D19, D23); also notes for the recipe.

    A raster already in the chosen CRS, north-up with square cells, keeps its own top-left corner (so its own
    cells line up exactly); any other grid has its corners snapped to whole cells of the chosen size.

    Raises
    ------
    ValueError
        For a CRS that isn't projected metres, or a resolution that isn't "native", a positive number of metres,
        ``"<n>x"`` or ``"1/<n>"``.
    """
    target_crs, crs_note = choose_crs(raster, crs)
    a, _, c, _, e, f = raster.transform[:6]
    own_lattice = raster.crs == target_crs and raster.is_north_up and math.isclose(abs(a), abs(e), rel_tol=1e-9)
    native = abs(a) if own_lattice else nice_cell(source_cell(raster, target_crs))
    cell, resolution_note = _cell_from_resolution(resolution, native)
    if bounds is None:
        area = footprint(raster, target_crs)
    else:
        area = _bounds_in(bounds, bounds_crs, target_crs)
    if own_lattice:
        # whole cells of the chosen size, counted from the raster's own top-left corner
        col_start = math.floor((area[0] - c) / cell + 1e-9)
        col_stop = math.ceil((area[2] - c) / cell - 1e-9)
        row_start = math.floor((f - area[3]) / cell + 1e-9)
        row_stop = math.ceil((f - area[1]) / cell - 1e-9)
        grid = Grid(
            target_crs,
            (cell, 0.0, c + col_start * cell, 0.0, -cell, f - row_start * cell),
            (max(1, row_stop - row_start), max(1, col_stop - col_start)),
        )
    else:
        grid = Grid.from_bounds(target_crs, area, cell)
    return grid, {"crs": crs_note, "resolution": resolution_note}


def _cell_from_resolution(resolution: Any, native: float) -> tuple[float, str]:
    """Turn a base resolution choice into a cell size (and a note)."""
    if resolution == "native":
        return native, f"native -> {native:g} m"
    if isinstance(resolution, str):
        factor = parse_factor(resolution)
        if factor is None:
            raise ValueError(
                f"resolution must be 'native', metres, '<n>x' (coarser) or '1/<n>' (finer); got {resolution!r}"
            )
        cell = native * float(factor)
        return cell, f"{resolution} of native {native:g} m -> {cell:g} m"
    cell = float(resolution)
    if not (math.isfinite(cell) and cell > 0):
        raise ValueError(f"resolution must be a positive number of metres, got {resolution!r}")
    return cell, f"{cell:g} m"


def _bounds_in(
    bounds: tuple[float, float, float, float], bounds_crs: Any, target_crs: CRS
) -> tuple[float, float, float, float]:
    """Move crop bounds from ``bounds_crs`` ("store", "lonlat", or any CRS) to the target CRS."""
    left, bottom, right, top = (float(number) for number in bounds)
    if not (left < right and bottom < top):
        raise ValueError(f"bounds are (xmin, ymin, xmax, ymax) with xmin < xmax and ymin < ymax; got {bounds}")
    if bounds_crs == "store":
        return left, bottom, right, top
    source_crs = CRS.from_epsg(4326) if bounds_crs == "lonlat" else CRS.from_user_input(bounds_crs)
    moved = transform_bounds(source_crs, target_crs, left, bottom, right, top, densify_pts=DENSIFY_POINTS)
    return float(moved[0]), float(moved[1]), float(moved[2]), float(moved[3])


def layer_grid(raster: Raster, base: Grid, *, resolution: Any = "base") -> tuple[Grid, str]:
    """Choose a layer's grid on the base.

    The grid has the base's top-left corner, cells the base's times or divided by a whole number, and enough rows and
    columns to reach the raster's far edges (inside the base).

    Raises
    ------
    ValueError
        For a resolution that isn't a whole-number multiple or fraction of the base's cell, or a raster that doesn't
        overlap the base.
    """
    base_cell = base.cell[0]
    if resolution == "base":
        factor = Fraction(1)
        note = f"base -> {base_cell:g} m"
    elif resolution == "native":
        ratio = source_cell(raster, base.crs) / base_cell
        # the nearest whole multiple or fraction (halves round up, to the coarser choice)
        factor = (
            Fraction(max(1, math.floor(ratio + 0.5)))
            if ratio >= 1
            else Fraction(1, max(1, math.floor(1 / ratio + 0.5)))
        )
        note = f"native -> {base_cell * float(factor):g} m (the base's {factor})"
    elif isinstance(resolution, str):
        parsed = parse_factor(resolution)
        if parsed is None:
            raise ValueError(
                f"resolution must be 'base', 'native', metres, '<n>x' or '1/<n>' of the base; got {resolution!r}"
            )
        factor = parsed
        note = f"{resolution} of the base -> {base_cell * float(factor):g} m"
    else:
        factor = _factor_from_metres(float(resolution), base_cell)
        note = f"{float(resolution):g} m"
    grid = base.scaled(factor)
    cell = grid.cell[0]
    left, bottom, right, top = footprint(raster, base.crs)
    base_left, _, _, base_top = base.bounds
    rows = min(grid.shape[0], math.ceil((base_top - bottom) / cell - 1e-9))
    cols = min(grid.shape[1], math.ceil((right - base_left) / cell - 1e-9))
    base_bounds = base.bounds
    overlaps = left < base_bounds[2] and right > base_bounds[0] and bottom < base_bounds[3] and top > base_bounds[1]
    if not overlaps or rows < 1 or cols < 1:
        raise ValueError(f"{raster.name} doesn't overlap the base (its area {(left, bottom, right, top)})")
    return Grid(base.crs, grid.transform, (rows, cols)), note


def _factor_from_metres(cell: float, base_cell: float) -> Fraction:
    """Find the factor for a layer cell in metres: the base's cell times or divided by a whole number."""
    if not (math.isfinite(cell) and cell > 0):
        raise ValueError(f"resolution must be a positive number of metres, got {cell}")
    ratio = cell / base_cell
    if ratio >= 1 and math.isclose(ratio, round(ratio), rel_tol=1e-9):
        return Fraction(round(ratio))
    if ratio < 1 and math.isclose(1 / ratio, round(1 / ratio), rel_tol=1e-9):
        return Fraction(1, round(1 / ratio))
    below = base_cell * math.floor(ratio) if ratio >= 1 else base_cell / math.ceil(1 / ratio)
    above = base_cell * math.ceil(ratio) if ratio >= 1 else base_cell / math.floor(1 / ratio)
    raise ValueError(
        f"a layer's cells must be the base's ({base_cell:g} m) times or divided by a whole number; {cell:g} m isn't "
        f"(the nearest are {below:g} m and {above:g} m)"
    )


def choose_resampling(resampling: str, info: KindInfo, from_cell: float, to_cell: float) -> tuple[str, str]:
    """Pick the resampling method: the user's, or "auto" = the kind's method for finer or coarser cells.

    Raises
    ------
    ValueError
        For a name that isn't a GDAL method or ``"phase-mean"``.
    """
    if resampling != "auto":
        if resampling not in RESAMPLING_METHODS:
            raise ValueError(f"resampling must be 'auto' or one of {', '.join(RESAMPLING_METHODS)}; got {resampling!r}")
        return resampling, resampling
    coarser = to_cell > from_cell * (1 + 1e-9)
    method = info.resampling_coarser if coarser else info.resampling_finer
    direction = "coarser" if coarser else "finer or the same"
    return method, f"auto -> {method} ({direction}: {from_cell:g} m to {to_cell:g} m)"


# ---------------------------------------------------------------------- mapping onto a grid
class MappedRaster:
    """A raster seen on a target grid: ``mapped[rows, cols]`` reads that block of the target grid.

    When the raster's cells already are the target's (same CRS, size and corners on whole cells), blocks are read
    exactly as stored. Otherwise each block reads the source window it needs (plus a margin for the method's
    kernel) and reprojects it with GDAL.

    ``dtype`` and ``nodata`` describe the blocks: the source's own type where the values stay source values
    (an exact copy, or ``nearest`` / ``mode`` / ``min`` / ``max`` / ``med`` / ``q1`` / ``q3``), else floats. No data
    is ``nodata`` (when not None) or NaN.
    """

    def __init__(self, raster: Raster, target: Grid, resampling: str) -> None:
        """Prepare the mapping (nothing is read yet)."""
        self.raster = raster
        self.target = target
        self.resampling = resampling
        self.shape = target.shape
        self.offsets = _lines_up(raster, target)
        source_dtype = raster.dtype
        keeps_values = self.offsets is not None or resampling in VALUE_PRESERVING
        fully_inside = self.offsets is not None and _inside(self.offsets, target.shape, raster.shape)
        if np.issubdtype(source_dtype, np.floating) and resampling != PHASE_MEAN:
            self.dtype = source_dtype
            self.nodata = raster.nodata if keeps_values else None
        elif keeps_values and (raster.nodata is not None or fully_inside):
            self.dtype = source_dtype
            self.nodata = raster.nodata
        else:
            self.dtype = np.dtype("float64")
            self.nodata = None
        if self.nodata is not None:
            self.fill: Any = self.nodata
        elif np.issubdtype(self.dtype, np.floating):
            self.fill = np.nan
        else:
            # integers without nodata only when every cell is read from the source, so the fill is never seen
            self.fill = 0
        self.area = footprint(raster, target.crs)
        self.x_scale, self.y_scale = (1.0, 1.0) if self.offsets is not None else _resampling_scales(raster, target)
        self.margin = math.ceil(4 * max(1.0, 1 / self.x_scale, 1 / self.y_scale)) + 2
        # target cells per side of the parts a block is reprojected in, so each part's source window stays small
        source_cells_per_cell = max(1.0, 1 / self.x_scale) * max(1.0, 1 / self.y_scale)
        self.part_size = max(1, math.isqrt(int(MAX_SOURCE_CELLS / source_cells_per_cell)))

    def may_have_data(self, rows: slice, cols: slice) -> bool:
        """Whether a block can hold any data (False when it lies wholly outside the raster's area)."""
        left, bottom, right, top = self._block_bounds(rows, cols)
        reach = 2 * self.target.cell[0]
        area_left, area_bottom, area_right, area_top = self.area
        return (
            left < area_right + reach
            and right > area_left - reach
            and bottom < area_top + reach
            and top > area_bottom - reach
        )

    def __getitem__(self, key: tuple[slice, slice]) -> NDArray[Any]:
        """Read one block of the target grid (rows, cols)."""
        rows, cols = (_whole_slice(part, size) for part, size in zip(key, self.shape, strict=True))
        height = rows.stop - rows.start
        width = cols.stop - cols.start
        block: NDArray[Any] = np.full((height, width), self.fill, dtype=self.dtype)
        if height == 0 or width == 0 or not self.may_have_data(rows, cols):
            return block
        if self.offsets is not None:
            self._read_exact(rows, cols, block)
        else:
            self._reproject(rows, cols, block)
        return block

    def _read_exact(self, rows: slice, cols: slice, block: NDArray[Any]) -> None:
        """Copy the source cells as they are (the grids line up)."""
        row_offset, col_offset = self.offsets or (0, 0)
        source_rows, source_cols = self.raster.shape
        row_start = max(rows.start + row_offset, 0)
        row_stop = min(rows.stop + row_offset, source_rows)
        col_start = max(cols.start + col_offset, 0)
        col_stop = min(cols.stop + col_offset, source_cols)
        if row_start >= row_stop or col_start >= col_stop:
            return
        values = self.raster.read(row_start, row_stop, col_start, col_stop)
        block[
            row_start - row_offset - rows.start : row_stop - row_offset - rows.start,
            col_start - col_offset - cols.start : col_stop - col_offset - cols.start,
        ] = values

    def _reproject(self, rows: slice, cols: slice, block: NDArray[Any]) -> None:
        """Reproject a block in parts small enough that each reads about ``MAX_SOURCE_CELLS`` source cells."""
        part = self.part_size
        for row_start in range(rows.start, rows.stop, part):
            for col_start in range(cols.start, cols.stop, part):
                part_rows = slice(row_start, min(row_start + part, rows.stop))
                part_cols = slice(col_start, min(col_start + part, cols.stop))
                if not self.may_have_data(part_rows, part_cols):
                    continue
                values = np.full(
                    (part_rows.stop - part_rows.start, part_cols.stop - part_cols.start), self.fill, dtype=self.dtype
                )
                self._reproject_part(part_rows, part_cols, values)
                block[
                    row_start - rows.start : part_rows.stop - rows.start,
                    col_start - cols.start : part_cols.stop - cols.start,
                ] = values

    def _reproject_part(self, rows: slice, cols: slice, block: NDArray[Any]) -> None:
        """Reproject the source window one part of a block needs into it."""
        window = self._source_window(rows, cols)
        if window is None:
            return
        row_start, row_stop, col_start, col_stop = window
        values = self.raster.read(row_start, row_stop, col_start, col_stop)
        source_transform = self.raster.transform @ Affine.translation(col_start, row_start)
        block_transform = Affine(*self.target.transform) @ Affine.translation(cols.start, rows.start)
        common = {
            "src_transform": source_transform,
            "src_crs": self.raster.crs,
            "dst_transform": block_transform,
            "dst_crs": self.target.crs,
            "tolerance": 0,
            "num_threads": 1,
            "warp_mem_limit": WARP_MEMORY_MB,
            "XSCALE": self.x_scale,
            "YSCALE": self.y_scale,
        }
        if self.resampling == PHASE_MEAN:
            angles = self._as_floats(values)
            mean_cos = np.full(block.shape, np.nan)
            mean_sin = np.full(block.shape, np.nan)
            for part, result in ((np.cos(angles), mean_cos), (np.sin(angles), mean_sin)):
                reproject(part, result, src_nodata=np.nan, dst_nodata=np.nan, resampling=Resampling.average, **common)
            block[...] = np.arctan2(mean_sin, mean_cos)
            return
        method = Resampling[self.resampling]
        if self.dtype == self.raster.dtype and self.nodata is not None and not np.issubdtype(self.dtype, np.floating):
            # source values stay source values: warp in the source's own type
            reproject(values, block, src_nodata=self.nodata, dst_nodata=self.nodata, resampling=method, **common)
            return
        result = np.full(block.shape, np.nan)
        reproject(self._as_floats(values), result, src_nodata=np.nan, dst_nodata=np.nan, resampling=method, **common)
        if self.nodata is not None:
            result = np.where(np.isnan(result), self.nodata, result)
        block[...] = result.astype(self.dtype)

    def _as_floats(self, values: NDArray[Any]) -> NDArray[np.float64]:
        """Turn values into float64 with no data as NaN."""
        floats = np.asarray(values, dtype=np.float64)
        if self.raster.nodata is not None:
            floats = np.where(floats == self.raster.nodata, np.nan, floats)
        return floats

    def _block_bounds(self, rows: slice, cols: slice) -> tuple[float, float, float, float]:
        """(xmin, ymin, xmax, ymax) of a block of the target grid."""
        cell = self.target.cell[0]
        _, _, left, _, _, top = self.target.transform
        return (
            left + cols.start * cell,
            top - rows.stop * cell,
            left + cols.stop * cell,
            top - rows.start * cell,
        )

    def _source_window(self, rows: slice, cols: slice) -> tuple[int, int, int, int] | None:
        """Find the source rows and columns a block needs, with a margin for the kernel (None if it needs none)."""
        bounds = self._block_bounds(rows, cols)
        if self.raster.crs != self.target.crs:
            # only blocks near the source's area get here (may_have_data), so the move is well defined
            bounds = transform_bounds(self.target.crs, self.raster.crs, *bounds, densify_pts=DENSIFY_POINTS)
        to_pixels = ~self.raster.transform
        corners = [to_pixels @ (x, y) for x in (bounds[0], bounds[2]) for y in (bounds[1], bounds[3])]
        source_rows, source_cols = self.raster.shape
        col_start = max(0, math.floor(min(corner[0] for corner in corners)) - self.margin)
        col_stop = min(source_cols, math.ceil(max(corner[0] for corner in corners)) + self.margin)
        row_start = max(0, math.floor(min(corner[1] for corner in corners)) - self.margin)
        row_stop = min(source_rows, math.ceil(max(corner[1] for corner in corners)) + self.margin)
        if row_start >= row_stop or col_start >= col_stop:
            return None
        return row_start, row_stop, col_start, col_stop


class BandStack:
    """Several rasters seen on one target grid as one source of (band, rows, cols) blocks, for a band layer.

    Each band is mapped onto the grid with its own resampling method (bands can come at different cell sizes, e.g.
    Sentinel-2's 10 m and 20 m bands); blocks are float64 with NaN for no data.
    """

    def __init__(self, rasters: list[Raster], target: Grid, methods: list[str]) -> None:
        """Map each raster onto ``target`` with its method."""
        self.bands = [MappedRaster(raster, target, method) for raster, method in zip(rasters, methods, strict=True)]
        self.target = target
        self.shape = target.shape
        self.dtype = np.dtype("float64")
        self.nodata = None

    def may_have_data(self, rows: slice, cols: slice) -> bool:
        """Whether any band can have data in the block."""
        return any(band.may_have_data(rows, cols) for band in self.bands)

    def __getitem__(self, key: tuple[slice, slice]) -> NDArray[np.float64]:
        """Read one block of every band: (band, rows, cols)."""
        blocks = []
        for band in self.bands:
            block = np.asarray(band[key], dtype=np.float64)
            if band.nodata is not None:
                block[block == band.nodata] = np.nan
            blocks.append(block)
        return np.stack(blocks)


def _lines_up(raster: Raster, target: Grid) -> tuple[int, int] | None:
    """Find where the target's first cell is in the raster, if their cells line up; else None.

    The cells line up when the CRS and cell size are the same and the corners are whole cells apart. The result is
    (row, col) and may be negative.
    """
    if raster.crs != target.crs or not raster.is_north_up:
        return None
    a, _, c, _, e, f = raster.transform[:6]
    cell = target.cell[0]
    if not (math.isclose(a, cell, rel_tol=1e-9) and math.isclose(-e, cell, rel_tol=1e-9)):
        return None
    _, _, target_left, _, _, target_top = target.transform
    col_offset = (target_left - c) / cell
    row_offset = (f - target_top) / cell
    if abs(col_offset - round(col_offset)) > 1e-6 or abs(row_offset - round(row_offset)) > 1e-6:
        return None
    return round(row_offset), round(col_offset)


def _inside(offsets: tuple[int, int], target_shape: tuple[int, int], source_shape: tuple[int, int]) -> bool:
    """Whether every target cell lies inside the source (so no cell needs filling)."""
    row_offset, col_offset = offsets
    return (
        row_offset >= 0
        and col_offset >= 0
        and row_offset + target_shape[0] <= source_shape[0]
        and col_offset + target_shape[1] <= source_shape[1]
    )


def _resampling_scales(raster: Raster, target: Grid) -> tuple[float, float]:
    """Measure GDAL's XSCALE and YSCALE (target cells per source cell along x and y) once.

    They are measured at the centre of the target area, so every block of a layer uses the same kernel size.
    """
    left, bottom, right, top = footprint(raster, target.crs)
    grid_left, grid_bottom, grid_right, grid_top = target.bounds
    x = (max(left, grid_left) + min(right, grid_right)) / 2
    y = (max(bottom, grid_bottom) + min(top, grid_top)) / 2
    cell = target.cell[0]
    to_source = Transformer.from_crs(target.crs, raster.crs, always_xy=True)
    to_pixels = ~raster.transform
    centre = to_pixels @ to_source.transform(x, y)
    east = to_pixels @ to_source.transform(x + cell, y)
    north = to_pixels @ to_source.transform(x, y + cell)
    x_scale = 1 / math.hypot(east[0] - centre[0], east[1] - centre[1])
    y_scale = 1 / math.hypot(north[0] - centre[0], north[1] - centre[1])
    return x_scale, y_scale


def _whole_slice(part: slice, size: int) -> slice:
    """Fill in a slice's start and stop (steps aren't supported)."""
    start, stop, step = part.indices(size)
    if step != 1:
        raise ValueError("blocks are read with plain slices (no steps)")
    return slice(start, max(start, stop))
