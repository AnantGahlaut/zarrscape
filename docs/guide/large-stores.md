# Large stores

zarrscape has no size limit: a store can be terabytes. Building reads and writes in blocks, so memory stays the same
whatever the size, and the viewer only ever fetches the tiles in view. One of the package's tests builds a 20 GB
raster in under 2 GB of memory (about 10 minutes on a laptop).

## Parallel builds

Layers are built by several workers at once: by default one fewer than the computer's cores, and only as many as
fit in half its memory. Choose with `workers=`:

```python
store.add_layer("snow_fast", "snow_depth.tif", units="m", workers=4)
```

Each worker owns whole shard files, so no two ever write the same file.

## Resuming

A build that stops part-way (a crash, a full disk, Ctrl+C) resumes where it stopped: run the same `add_layer` (or
`Store.create`) again with the same settings. A changed setting or changed source values are caught and refused;
`resume=False` starts the layer over.

## Rebuilding

Every layer keeps its **recipe**: its source and choices. `rebuild_layer` remakes one with some choices changed; the
new layer is written beside the old one and swapped in when finished, so a failure leaves the old one as it was.

```python
store.rebuild_layer("snow_fast", levels=[10, 40, 160])
```

`store.rebuild(resolution=...)` remakes the whole store at a new base resolution. Layers made from NumPy arrays, or
with a `transform` function, need those again (`source=`, or `sources=` and `transforms=` for `rebuild`), since an
array or a function isn't saved in the store.

## Shards and compression

Tiles of 256 × 256 cells are grouped into shard files of up to 64 × 64 tiles (`tiles_per_shard`), so a big store is
a few thousand files rather than millions. Small arrays get smaller shards, so their builds still use every worker.
Tiles are gzipped at level 1 by default (`compression_level`, 1 to 9): about 5 times faster to write than level 6,
for files only 1-3 % bigger.

## Viewing big stores

The viewer draws about one data cell per screen pixel, from the store's coarser levels when zoomed out, so a big
store opens quickly. `zs.view(store, resolution=1.0)` forces a cell size instead; it warns when the
whole store at that size needs more tiles than the graphics card holds (`tiles=`), since then only the nearest
tiles get it.

<figure markdown="span">
  ![The package's 1,000 km test scene, zoomed to its 1 cm cells: the text at the bottom right gives the cell size.](../images/giant.png)
  <figcaption>The package's 1,000 km test scene, zoomed to its 1 cm cells: the text at the bottom right gives the cell size.</figcaption>
</figure>
