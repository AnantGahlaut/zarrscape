# Layers

```python
store.add_layer("snow_depth", "snow_depth.tif", units="m", date="2021-03-15")
```

A layer has a **key** (its name, or `name@YYYY-MM-DD` with a date), a **kind**, and the choices its kind gives
defaults for.

## Kinds

The kind sets how a layer is mapped onto the base, how its coarser levels are made, its colours and how precisely it
is stored. Every default can be changed per layer.

| Kind | For | Coarser levels | Colours | Stored to |
| --- | --- | --- | --- | --- |
| `continuous` (default) | any measured or modelled value | mean | viridis, 2nd to 98th percentile | the finest round step that fits |
| `difference` | errors, changes (centred on 0) | mean | diverging, symmetric about 0 | the finest round step that fits |
| `terrain` | elevation (a layer can be the ground too) | mean | terrain | 0.1 m |
| `coherence` | radar coherence, 0 to 1 | mean | greys, 0 to 1 | 0.0001 |
| `fraction` | cover fractions, 0 to 1 | mean | greens, 0 to 1 | 0.0001 |
| `phase` | wrapped phase, -π to π (values outside are wrapped) | circular mean | cyclic | 0.0001 rad |
| `categorical` | classes (whole numbers) | most common class | one colour per class | exact |
| `bands` | several bands, e.g. a satellite image | mean | per band, RGB or an index | per band |

<figure markdown="span">
  ![Four kinds as linked maps: continuous (snow depth), difference (a model minus the snow), categorical (land cover) and bands (a true-colour image).](../images/kinds.png)
  <figcaption>Four kinds as linked maps: continuous (snow depth), difference (a model minus the snow), categorical (land cover) and bands (a true-colour image).</figcaption>
</figure>

!!! note "Unwrapped phase"
    An unwrapped phase change can pass ±π: store it as a `difference`, not as `phase`, which would wrap it.

## Dates

Layers can share a name with different dates; the viewer then offers each date for that name.

```python
store.add_layer("snow", "snow_depth.tif", date="2021-03-15", units="m")
store.add_layer("snow", "snow_depth_feb.tif", date="2021-02-15", units="m")
print([layer["key"] for layer in store.layers if layer["name"] == "snow"])
```

## Categories

A categorical layer keeps its class codes exactly. Its classes' names and colours come from the file's colour table
and category names, or from `classes=`:

```python
store.add_layer(
    "landcover_named",
    "landcover.tif",
    kind="categorical",
    classes={1: ("Forest", "#2d6a2d"), 2: ("Meadow", "#c8d98a"), 3: ("Rock", "#9a9a9a")},
)
```

## Bands

A `bands` layer keeps several bands, each with its own storage step. **Views** say how to show them: one band with a
colour scale, two as a normalised difference `(a - b) / (a + b)`, or three as red, green and blue.

```python
store.add_layer(
    "image",
    "image.tif",
    kind="bands",
    band_names=["red", "green", "blue", "nir"],
    views={"true colour": ["red", "green", "blue"], "vegetation index": ["nir", "red"]},
)
```

Bands named red, green and blue get a "true colour" view by default. `bands=[4, 3, 2]` keeps only some bands of a
file; a list of single-band files (or `(array, grid)` pairs) makes one layer too.

## Resolution and levels

A layer is stored at the base's cell size by default. `resolution="native"` keeps (near) its own; a number of metres
or `"2x"` / `"1/4"` chooses another, always a whole multiple or fraction of the base's cell.

Coarser levels halve the detail each time, down to one tile. To match levels used elsewhere, list their cell sizes;
each is made from the full-precision values of level 0:

```python
store.add_layer("snow_levels", "snow_depth.tif", units="m", levels=[10, 20, 50, 100])
```

## Precision

The viewer's tiles hold 16-bit integers: `value = code × step + offset`. zarrscape picks the step from the kind and
the data's range (`precision="auto"`); `precision=0.01` asks for exactly 1 cm steps. Next to the tiles each layer
keeps a **full-precision copy** of level 0 in the source's own type (`precise=True`, the default except for band
layers): tapping a cell in the viewer shows that exact value, and `store.read(key, precise=True)` returns it.

## Other choices

- `colormap=` and `range=(low, high)`: the colour scale and its ends. Scales: viridis, blues, greens, greys, terrain,
  diverging, cyclic.
- `label=` (the name shown in the viewer) and `units=`.
- `transform=`: a function applied to every block of values, e.g. `transform=lambda depth: depth * 100` for
  centimetres. It isn't saved in the store, so a rebuild needs it again.
- `coarsen=`: how coarser levels are made: mean, median, min, max, mode, nearest or phase-mean.
