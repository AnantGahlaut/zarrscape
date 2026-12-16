# The zarrscape viewer

Plain JavaScript modules (no build step, no npm dependencies) that stream a zarrscape store's tiles onto 3D terrain
with WebGL2. They ship inside the Python package; `zarrscape.view()` serves them next to a store.

- `store.js` reads a store over HTTP: `zarrscape.json`, each shard's index once, then single tiles by byte range.
- `tiles.js` chooses the patches to draw (a quadtree, about one data cell per screen pixel).
- `render.js` draws them: one shared mesh lifted on the GPU from a pool of tiles, with hillshade.
- `engine.js` loads tiles, keeps the pool and draws up to four linked maps with one camera.
- `camera.js` and `input.js` move the camera with a mouse or touch.
- `overlay.js` and `readout.js` draw what sits over the picture: each map's layer name, colour bar and resolution,
  the scale bar and north arrow, and a tapped cell's exact value.
- `main.js` reads the options from the page's address and starts everything.

The headless checks in `tests/viewer/` exercise all of it in Chrome.
