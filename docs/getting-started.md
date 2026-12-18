# Getting started

## Install

```
pip install zarrscape
```

zarrscape needs Python 3.12 or newer. It installs NumPy, zarr, rasterio and pyproj. The viewer runs in any browser
with WebGL 2; with Chrome or Edge installed it opens as an app window of its own.

## Try the demo

```
zarrscape demo
```

This builds a made-up 4 km mountain at 2 m (nothing to download): its terrain, snow depth on three dates, a model of
the snow and its error, land cover and a four-band satellite image. Then it opens the viewer. Drag to turn, scroll
to zoom, tap the ground for a value, and click the layer name (top right) to choose another layer. Close the window
when you're done; the demo cleans up after itself.

<figure markdown="span">
  ![The demo site: snow depth on 15 March 2021, draped on the terrain.](images/demo.png)
  <figcaption>The demo site: snow depth on 15 March 2021, draped on the terrain.</figcaption>
</figure>

## Your first store

A store starts from a **base**: the map every other layer lines up with. A terrain base (an elevation model) becomes
the 3D ground.

```python
import zarrscape as zs

store = zs.Store.create("site.zarr", "dem.tif", title="My site")
```

zarrscape reads the file, keeps its projection when it is in metres (or picks the local UTM zone when it is in
degrees or feet), and writes the base as tiles in several levels of detail. Then add layers on top:

```python
store.add_layer("snow_depth", "snow_depth.tif", units="m", date="2021-03-15")
store.add_layer("landcover", "landcover.tif", kind="categorical")
print(store.describe())
```

Each layer is mapped onto the base grid, whatever its own projection and cell size. Show it:

```python
zs.view(store, layer="snow_depth")
```

The store is a folder (`site.zarr`). Open it again later with `zs.Store.open("site.zarr")`, view it from the
command line with `zarrscape view site.zarr`, or [publish it](guide/publishing.md) for others to see.
