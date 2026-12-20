# The zarrscape viewer

Plain JavaScript modules (no build step, no npm dependencies) that stream a zarrscape store's tiles onto 3D terrain
with WebGL2. They ship inside the Python package; `zarrscape.view()` serves them next to a store.

Reading and drawing:

- `store.js` reads a store over HTTP: `zarrscape.json`, each shard's index once, then single tiles by byte range.
- `tiles.js` chooses the patches to draw (a quadtree, about one data cell per screen point; the near ground first).
- `tilepool.js` loads tiles (a few at a time, the most wanted first) and keeps them in a fixed pool of GPU slots.
- `ground.js` keeps ground tiles on the CPU: the height under the camera and under the cursor.
- `colours.js` works out how a layer is coloured (one band, RGB, a normalised difference, classes).
- `shaders.js` holds the GLSL; `render.js` the WebGL program, the patch mesh and the tile texture.
- `engine.js` puts it together: up to four linked maps with one camera, drawn far to near in depth slices.
- `camera.js` and `input.js` move the camera with a mouse or touch.

What sits over the picture:

- `overlay.js` places it all and handles the hidden keys.
- `panels.js` (each map's layer picker from `picker.js`, colour bar and resolution), `compass.js` (the north arrow
  and scale bar), `pin.js` (a tapped value, pinned to the ground) with `readout.js` (the values) and `format.js`.
- `main.js` reads the options from the page's address (a published folder: from `zarrscape-page.json`, which the
  address can override) and starts everything.

The headless checks in `tests/viewer/` exercise all of it in Chrome.
