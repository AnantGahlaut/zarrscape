# Building a store

A store is a folder holding a **base** map and any number of **layers** on top of it. Every layer is mapped onto the
base's grid, so all of them line up cell for cell (or at a whole multiple or fraction of the base's cell).

## The base

```python
import zarrscape as zs

store = zs.Store.create("site.zarr", "dem.tif", title="My site")
```

The base is usually an elevation model: a **terrain** base becomes the 3D ground the viewer draws everything on. The
choices that shape the whole store are made here:

| Choice | Default | Meaning |
| --- | --- | --- |
| `crs` | `"auto"` | The store's projection, always in metres. `"auto"` keeps the file's own when it is in metres, and otherwise uses the local UTM zone; `"native"` keeps the file's own; or any EPSG code or WKT. |
| `resolution` | `"native"` | The base's cell size: the file's own, a number of metres, `"2x"` (twice as coarse) or `"1/2"` (twice as fine). |
| `bounds`, `bounds_crs` | the whole file | Crop to `(xmin, ymin, xmax, ymax)`, in the store's CRS, `"lonlat"`, or any CRS. |
| `resampling` | `"auto"` | How the file is mapped when it moves: bilinear going finer, average going coarser (nearest and mode for categories), or any GDAL method. |
| `vertical_units` | `"file"` | Height units of a terrain base (`"m"`, `"ft"`, `"us-ft"`). Heights in feet become metres; a map in feet with no height unit is an error rather than a guess. |
| `base_kind` | `"terrain"` | Another kind gives a flat map instead of 3D terrain. |

For example, a 20 m base cropped to a box given in longitude and latitude:

```python
small = zs.Store.create(
    "site_20m.zarr",
    "dem.tif",
    resolution=20.0,
    bounds=(-115.725, 45.125, -115.67, 45.145),
    bounds_crs="lonlat",
    title="My site, 20 m",
)
print(small.grid.cell, small.grid.shape)
```

## Sources

Anything below works as a base or a layer:

- **A path or URL** to any file GDAL reads: GeoTIFF, Cloud-Optimized GeoTIFF, NetCDF, `.img`, VRT, and files on the
  web (`https://...`), read in blocks.
- **An xarray `DataArray`** with a CRS (for example from rioxarray).
- **A Zarr array**, by path or as a `zarr.Array`.
- **A NumPy array with its grid**, as `(array, zs.Grid(crs, transform, shape))`. A layer that is already on the base
  grid can be a plain NumPy array:

```python
import numpy as np

heights = store.read("base")  # the base's values, as a NumPy array on its grid
store.add_layer("above_2100", np.where(heights > 2100, heights - 2100, np.nan), units="m")
```

NaN always means no data. A file's own no-data value is used too (`nodata="file"`), or give one with `nodata=`.

## Opening, changing and checking a store

```python
store = zs.Store.open("site.zarr")
print([layer["key"] for layer in store.layers])
store.remove_layer("above_2100")
print(store.validate())  # [] when everything is in order
```

- `store.read(key, level=0)` gives a layer's values as a NumPy array (`precise=True`: the full-precision copy;
  `window=`: only part of it).
- `store.describe()` prints the grid and every layer, `store.validate()` lists any problems.
- `store.set_ground(key)` chooses which terrain layer is the 3D ground; `store.set_ground(None)` makes a flat map.
- `store.rebuild_layer(key, **changes)` and `store.rebuild(resolution=...)` remake layers from the recipes the store
  keeps (see [Large stores](large-stores.md)).
