# zarrscape

See your gridded data on 3D terrain, from a whole river basin down to a single cell.

![The North Fork Payette River near McCall, Idaho, on four linked maps: aerial photos from 2025, 2021 and 2011, and lidar elevation.](https://raw.githubusercontent.com/AnantGahlaut/zarrscape/main/docs/images/north-fork-payette.jpg)

*The North Fork Payette River near McCall, Idaho, on four linked maps. Clockwise from the top left: a 2025 aerial photo
with 33 cm cells, 1 m lidar elevation, and aerial photos from 2011 and 2021. Move one map and the others follow. Data:
USGS 3DEP and USDA NAIP.*

zarrscape turns your files into one tiled [Zarr v3](https://zarr.dev) store, and its viewer fetches only the tiles in
view. Large sites open quickly, and layers with different cell sizes line up on the same ground.

- **Build** from GeoTIFF, COG, NetCDF or any file GDAL reads, an xarray `DataArray`, a Zarr array or a NumPy array.
  Builds run in parallel, in bounded memory, and resume where they stopped.
- **View** any layer draped on the terrain, on up to four linked maps. Tap a cell for its exact value, latitude and
  longitude.
- **Publish** (experimental) as a folder of plain files for GitHub Pages, S3 or any web server. There is no tile server
  to run.

## Install

```
pip install zarrscape
```

Python 3.12 or newer. The viewer runs in any browser with WebGL 2; with Chrome or Edge installed it opens as an app
window.

## Try it

```
zarrscape demo
```

This builds a made-up mountain with snow, a model, land cover and a satellite image, and opens it. There is nothing to
download.

## Use it

```python
import zarrscape as zs

store = zs.Store.create("site.zarr", "dem.tif", title="My site")  # the base map: the 3D terrain
store.add_layer("snow_depth", "snow_depth.tif", units="m")  # any file GDAL reads, mapped onto the base
store.add_layer("model", "model.tif", units="m")
error = store.read("model") - store.read("snow_depth")  # NumPy arrays on the base grid
store.add_layer("error", error, kind="difference", label="Model minus LiDAR")

zs.view(store, layers=["snow_depth", "error"])  # two linked maps in an app window
zs.publish(store, "site_web")  # the viewer and the store as plain files, ready to upload
```

Layers can have dates, several bands, classes, and their own cell size, colours and range.

![Banner Summit, Idaho: airborne LiDAR snow depth on 15 March 2021, draped on the 3 m LiDAR terrain.](https://raw.githubusercontent.com/AnantGahlaut/zarrscape/main/docs/images/home.png)

*Airborne LiDAR snow depth at Banner Summit, Idaho, on 15 March 2021. Build it yourself with
`zarrscape.examples.banner_summit("banner.zarr")`.*

## In the viewer

| | |
| --- | --- |
| Drag | turn around the middle of the map |
| Right-drag, Shift + drag, two fingers | move |
| Wheel, pinch | zoom towards the cursor |
| Tap | the cell's value, latitude and longitude (Esc hides it) |
| A map's layer name, or L | choose its layer; add a linked map, or close one |
| R | back to the whole site |
| + / - | stretch the heights more or less |
| F | full screen |

## Learn more

- [Getting started](https://github.com/AnantGahlaut/zarrscape/blob/main/docs/getting-started.md)
- Guides: [building](https://github.com/AnantGahlaut/zarrscape/blob/main/docs/guide/building.md),
  [layers](https://github.com/AnantGahlaut/zarrscape/blob/main/docs/guide/layers.md),
  [viewing](https://github.com/AnantGahlaut/zarrscape/blob/main/docs/guide/viewing.md),
  [publishing](https://github.com/AnantGahlaut/zarrscape/blob/main/docs/guide/publishing.md),
  [large stores](https://github.com/AnantGahlaut/zarrscape/blob/main/docs/guide/large-stores.md) and the
  [command line](https://github.com/AnantGahlaut/zarrscape/blob/main/docs/guide/command-line.md)
- [The store format](https://github.com/AnantGahlaut/zarrscape/blob/main/docs/format.md): standard Zarr v3 with
  sharding, so zarr-python and xarray open a store directly

## Status

This is an early release. The store format and `zs.publish` may still change in 0.2, and a store then has to be built
again from its sources, so keep them. Bugs and ideas are welcome in the
[issues](https://github.com/AnantGahlaut/zarrscape/issues).

## License

MIT. See [LICENSE](https://github.com/AnantGahlaut/zarrscape/blob/main/LICENSE).
