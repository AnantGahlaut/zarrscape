# Viewing

```python
zs.view(store)
```

`zs.view` starts a small web server on your computer (it answers only this computer) and opens the viewer: in an
app window of its own when Chrome, Edge, Chromium or Brave is installed, otherwise in a browser tab. The server
stops once every viewer page is closed. `store` can be a store, its folder, or the address of a published store
(`https://...`).

## What is shown

What the viewer shows first is chosen in code. Everything can still be changed in the viewer itself.

```python
zs.view(store, layer="snow@2021-03-15", shading="sun", sun=(225, 30))
```

| Option | Meaning |
| --- | --- |
| `layer` | The layer draped on the terrain: `"name"` (the latest date), `"name@YYYY-MM-DD"`, or `"name:view"` for a band layer's view or band (`"image:true colour"`). Default: the first layer after the base. |
| `layers` | Up to 4 layers as **linked maps** that share one camera: side by side, stacked, or in a 2 × 2 grid. |
| `shading` | `"soft"` (default), `"strong"`, `"flat"` (the colours exactly) or `"sun"` (light from `sun`). |
| `sun`, `light` | The sun's direction and height in degrees, e.g. `(225, 30)`, and its strength, 0 to 1. |
| `exaggeration` | How much heights are stretched; default: more for flatter sites. |
| `detail` | Cells per screen point: 1 (default; on a 2× screen a cell spans about 2 × 2 device pixels), 2 (sharper, more tiles), 0.5 (lighter on a slow computer). |
| `resolution` | Force one cell size in metres (the nearest tiles get it first). |
| `tiles` | How many tiles the graphics card holds, 64 to 2048 (default 2048, 256 MB, fewer if the card holds fewer). |
| `menu`, `legend`, `info`, `scale`, `north` | Show or hide each map's layer name and menu, colour bar, text, the scale bar, the north arrow. |

Linked maps, for comparing a measurement with a model:

```python
zs.view(store, layers=["snow@2021-03-15", "landcover"])
```

<figure markdown="span">
  ![Linked maps of Banner Summit: LiDAR snow depth and the NAIP aerial image, on one camera.](../images/linked.png)
  <figcaption>Linked maps of Banner Summit, Idaho: LiDAR snow depth on 15 March 2021 (left) and the NAIP aerial image of September 2021 (right), on one camera. The deep drifts lie on the ridge's lee side, and the plowed road shows in both.</figcaption>
</figure>

## Shading

| Soft (the default) | Sun from the south-west, 25° high |
| --- | --- |
| ![Soft shading](../images/shading-soft.png) | ![Shading from the sun](../images/shading-sun.png) |

`shading="strong"` deepens the shadows of the soft shading; `shading="flat"` shows the colours exactly, with no
shading at all.

## In the viewer

| | |
| --- | --- |
| Drag | turn around the middle of the map |
| Right-drag, Shift + drag, two fingers | move |
| Wheel, pinch | zoom towards the cursor |
| Tap | the cell's exact value, latitude and longitude; it stays on its place as you move (Esc hides it) |
| A map's layer name, or L | choose its layer; the split icon adds a linked map, the x closes one |
| R | back to the whole site |
| + / - | stretch the heights more or less |
| F | full screen |

<figure markdown="span">
  ![A tapped cell: its exact value, latitude and longitude, pinned to its place on the ground.](../images/tap.png)
  <figcaption>A tapped cell: its exact value, latitude and longitude, pinned to its place on the ground.</figcaption>
</figure>

The text at the bottom right of each map gives the cell size of the data; zoomed out, it also gives the coarser
cells being drawn ("showing 40 m"). Zoomed in, every value is exact.

## Where it opens

- `window="tab"` opens a tab of your default browser instead of an app window.
- `inline=True` shows the viewer inside a Jupyter notebook cell.
- `block=` waits until the viewer is closed (the default when run as a script) or returns at once (the default in
  an interactive session or a notebook).

To serve a store without opening anything (for another browser, or another program), use `zs.serve`:

```python
with zs.serve(store) as server:
    print(server.view_url)  # open this address in a browser
```
