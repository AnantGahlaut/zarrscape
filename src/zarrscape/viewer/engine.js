// The engine: from a store and a camera to pixels. Each frame, for each map on screen (up to 4 linked maps share
// one camera), it chooses the patches to draw (tiles.js), asks for the tiles they need (nearest first, a few at a
// time, cancelling ones no longer wanted, trying failed ones again later), keeps tiles in the GPU pool (the oldest
// unused one makes room), and draws every patch whose tiles are there, or its nearest ready parent.

import { add, Camera, FIELD_OF_VIEW, project, scale } from "./camera.js";
import { hexColour, RAMP_NAMES } from "./ramps.js";
import { Renderer, SHADING, VIEW_BAND, VIEW_CLASSES, VIEW_DIFFERENCE, VIEW_HEIGHT, VIEW_RGB } from "./render.js";
import { NO_DATA, StoreReader, TILE_SIZE } from "./store.js";
import { chooseLevel, drawablePatches, makePatch, Patches, selectPatches, tilesCovering } from "./tiles.js";

const REQUESTS_AT_ONCE = 8;
const FORGET_AFTER_FRAMES = 30; // a tile not wanted for this many frames is cancelled
const KEPT_GROUND_TILES = 384; // ground tiles also kept on the CPU (heights under the camera), the least used go first
const SKIRT_SHARE = 0.03; // where a patch meets one at another level, its skirt hangs this share of its edge below it
const SKIRT_CELLS = 2; // where it meets one at its own level, this many of its cells (the edges differ by millimetres)
const MOVING_PIXEL_RATIO = 1.25; // while the camera moves, draw at most this many pixels per CSS pixel
const SHARPEN_AFTER_MS = 250; // and draw sharp again this long after it stops
const UPLOAD_MS_PER_FRAME = 4; // tiles go to the GPU for at most this long per frame (the rest next frame), so
// many tiles arriving together don't stall a frame; but always at least this many, so slow frames still load
const UPLOADS_AT_LEAST = 8;
const DEPTH_SLICE_RATIO = 1000; // a view is drawn in slices of distance, each at most this much farther than near
// (the depth buffer is then precise in each, from 1 cm up close to a 1,000 km horizon; nothing writes its own depth,
// so the GPU skips hidden pixels before shading them)
const POOL_SHARE_FOR_CHOSEN = 0.55; // the chosen patches' tiles fill at most this share of the pool (fallbacks too)
const RETRY_FIRST_MS = 500; // a tile that failed is asked for again after this, doubling each time
const RETRY_MOST_MS = 30000;
const REPORT_AFTER_FAILURES = 3; // a tile failing this often is reported (and still retried)
const MAX_ERRORS_KEPT = 50;
export const MAX_MAPS = 4;

/** Everything needed to show one store. */
export class Engine {
  /**
   * @param {HTMLCanvasElement} canvas
   * @param {object} options store (address), layers (keys, one per map), shading, sun ([direction, height]
   *   degrees), light, exaggeration ("auto" or a number), resolution (a forced cell size), pool (tile slots),
   *   checks (keep the drawn picture readable, for the headless checks)
   */
  constructor(canvas, options) {
    this.canvas = canvas;
    this.options = options;
    const gl = canvas.getContext("webgl2", { antialias: true, preserveDrawingBuffer: Boolean(options.checks) });
    if (!gl) {
      throw new Error("this browser has no WebGL2");
    }
    this.gl = gl;
    this.renderer = new Renderer(gl, options.pool || 512);
    this.reader = new StoreReader(options.store);
    this.camera = new Camera();
    this.pool = new Map(); // tile key -> {slot, used}: tiles on the GPU
    this.freeSlots = Array.from({ length: this.renderer.slots }, (_, slot) => this.renderer.slots - 1 - slot);
    this.empty = new Set(); // tiles known to hold no data (a missing shard, an empty index entry)
    this.inFlight = new Map(); // tile key -> {controller, wanted}
    this.waiting = new Map(); // tile key -> {codes, request}: arrived, waiting for its turn to go to the GPU
    this.failures = new Map(); // tile key -> {count, retryAt, message}
    this.wanted = new Map(); // tile key -> {request, priority}, rebuilt every frame
    this.groundTiles = new Map(); // tile key -> {codes, request} (CPU copies of ground tiles)
    this.tileHeights = new Map(); // ground tile key -> [lowest, highest] height of its cells, metres (null: no data)
    this.lastMap = 0; // the map last touched (the layer list drapes its choice there)
    this.fetches = new Map(); // tile key -> how many times it was fetched (for the checks)
    this.maps = [];
    this.frame = 0;
    this.dirty = true;
    this.lastMoved = -Infinity;
    this.sharpenTimer = null;
    this.stats = { frames: [], drawn: 0, deepest: 0, chosen: 0, slotsUsed: 0, requests: 0, errors: [], ready: false };
  }

  /** Read the store and set up the maps, the patches and the camera. */
  async open() {
    const description = await this.reader.open();
    this.description = description;
    const base = description.base;
    this.baseCell = base.transform[0];
    this.extent = [base.shape[1] * this.baseCell, base.shape[0] * this.baseCell];
    // the ground gives the 3D shape; a store without one (a flat map) is drawn flat
    this.ground = description.ground ? this.reader.layer(description.ground) : null;
    this.groundSource = this.ground ? { id: `${this.ground.key}#`, layer: this.ground, band: null } : null;
    this.heights = this.ground ? statsRange(this.ground) : [0, 0];
    this.heightReference = this.heights[0];
    this.setExaggeration(this.ground ? exaggerationFor(this.options.exaggeration, this.heights, this.extent) : 1);
    this.setLayers(this.options.layers?.length ? this.options.layers : [undefined]);
    this.resetView();
    this.camera.maxDistance = Math.max(...this.extent) * 20;
    return description;
  }

  /** Stretch heights by a factor (1 = true heights; a flat map stays flat). */
  setExaggeration(factor) {
    const camera = this.camera;
    const before = this.exaggeration;
    this.exaggeration = this.ground ? factor : 1;
    this.heightRange = [0, (this.heights[1] - this.heights[0]) * this.exaggeration];
    const span = Math.max(this.heightRange[1], this.baseCell);
    this.selectionHeights = [-span * 0.05, span * 1.05];
    if (before) camera.target[1] *= this.exaggeration / before; // the target keeps its place on the ground
    this.dirty = true;
  }

  /** Back to the first view: the whole map from the south-west. */
  resetView() {
    this.camera.frame(this.extent[0], this.extent[1], this.heightRange[1] * 0.3);
    this.dirty = true;
  }

  /** Choose the layers of the maps (one per map, up to 4): keys, "key:view", or undefined for the default. */
  setLayers(choices) {
    this.maps = choices.slice(0, MAX_MAPS).map((choice) => this.makeMap(choice));
    this.setupPatches();
    this.dirty = true;
  }

  /** Add a linked map showing a layer (at most MAX_MAPS); it becomes the map last touched. */
  addMap(choice) {
    if (this.maps.length >= MAX_MAPS) return false;
    this.setLayers([...this.maps.map((map) => map.choice), choice]);
    this.lastMap = this.maps.length - 1;
    return true;
  }

  /** Close a linked map (the last one stays). */
  removeMap(index) {
    if (this.maps.length < 2) return false;
    this.setLayers(this.maps.filter((_, number) => number !== index).map((map) => map.choice));
    this.lastMap = Math.min(this.lastMap, this.maps.length - 1);
    return true;
  }

  /** Choose one map's layer. */
  setLayer(choice, mapIndex = 0) {
    this.maps[mapIndex] = this.makeMap(choice);
    this.setupPatches();
    this.dirty = true;
  }

  makeMap(choice) {
    const layers = this.description.layers;
    const fallback = layers.find((layer) => layer.key !== this.ground?.key)?.key ?? layers[0].key;
    const chosen = choice || fallback;
    // "key:view": the view's name may itself hold a colon, the key never does
    const split = chosen.indexOf(":");
    const key = split < 0 ? chosen : chosen.slice(0, split);
    const viewName = split < 0 ? null : chosen.slice(split + 1);
    const layer = this.reader.layer(key);
    const colour = colourPlan(layer, viewName, this.ground);
    if (colour.unknownRamp) console.warn(`zarrscape: unknown colour map ${colour.unknownRamp}; using viridis`);
    return { layer, colour, choice: chosen, chosen: [], drawn: [] };
  }

  /** The sources of tiles of a map: the ground (unless the map is flat), then each band its colours use. */
  sources(map) {
    return [...(this.groundSource ? [this.groundSource] : []), ...map.colour.sources];
  }

  setupPatches() {
    const all = this.maps.flatMap((map) => this.sources(map));
    this.patches = new Patches({
      extentEast: this.extent[0],
      extentSouth: this.extent[1],
      baseCell: this.baseCell,
      finestCell: Math.min(...all.map((source) => source.layer.levels[0].cell)),
    });
    this.camera.minDistance = Math.min(...all.map((source) => source.layer.levels[0].cell)) * 2;
    // each map's chosen patches may need this many tiles (the rest of the pool is for fallbacks and arrivals)
    this.budget = Math.max(16, Math.floor((this.renderer.slots * POOL_SHARE_FOR_CHOSEN) / this.maps.length));
  }

  /** Where each map goes in the drawing buffer: [x, y from the bottom, width, height]. */
  layout(width, height) {
    const count = this.maps.length;
    if (count === 1) return [[0, 0, width, height]];
    if (count === 2) {
      if (width >= height) {
        const half = Math.floor(width / 2);
        return [[0, 0, half, height], [half, 0, width - half, height]];
      }
      const half = Math.floor(height / 2);
      return [[0, height - half, width, half], [0, 0, width, height - half]];
    }
    const halfWidth = Math.floor(width / 2);
    const halfHeight = Math.floor(height / 2);
    const quarters = [
      [0, height - halfHeight, halfWidth, halfHeight],
      [halfWidth, height - halfHeight, width - halfWidth, halfHeight],
      [0, 0, halfWidth, height - halfHeight],
      [halfWidth, 0, width - halfWidth, height - halfHeight],
    ];
    return quarters.slice(0, count);
  }

  /** Draw a frame if anything changed. */
  render() {
    const started = performance.now();
    // fewer pixels while the camera moves (smooth on big screens), sharp again once it stops
    const moving = performance.now() - this.lastMoved < SHARPEN_AFTER_MS;
    const ratio = moving ? Math.min(window.devicePixelRatio || 1, MOVING_PIXEL_RATIO) : window.devicePixelRatio || 1;
    const width = Math.max(1, Math.round(this.canvas.clientWidth * ratio));
    const height = Math.max(1, Math.round(this.canvas.clientHeight * ratio));
    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width;
      this.canvas.height = height;
      this.dirty = true;
    }
    if (!this.dirty || !this.patches) {
      return false;
    }
    this.dirty = false;
    this.frame += 1;
    const sceneSize = Math.max(...this.extent);
    this.keepAboveGround();
    const rectangles = this.layout(width, height);
    this.rectangles = rectangles;
    // choose each map's patches, and ask for their tiles (with each one's parent: its fallback while it loads)
    this.wanted.clear();
    let deepestChosen = 0;
    this.maps.forEach((map, index) => {
      const rectangle = rectangles[index];
      map.chosen = selectPatches({
        patches: this.patches,
        camera: this.camera,
        aspect: rectangle[2] / rectangle[3],
        heightPixels: rectangle[3],
        heightRange: this.selectionHeights,
        pixelsPerCell: this.options.pixelsPerCell || 1.0,
        forcedCell: this.options.resolution > 0 ? this.options.resolution : null,
        drawable: (patch) => this.drawable(map, patch),
        cost: (patch) => this.cost(map, patch),
        budget: this.budget,
      });
      for (const patch of map.chosen) {
        // a patch whose colours would need more than 2 x 2 tiles (a layer whose levels stop early, seen from far
        // away) shows the terrain alone, in the "no colour" grey
        patch.groundOnly = !patch.drawable && this.groundDrawable(patch);
        if (patch.groundOnly) {
          this.wantSource(this.groundSource, patch, patch.distance / this.patches.size(patch.depth));
          continue;
        }
        if (!patch.drawable) continue;
        this.want(map, patch, patch.distance / this.patches.size(patch.depth));
        deepestChosen = Math.max(deepestChosen, patch.depth);
        if (patch.depth > 0) {
          const parent = makePatch(patch.depth - 1, patch.row >> 1, patch.col >> 1);
          if (this.drawable(map, parent)) this.want(map, parent, -1 / (1 + patch.depth));
        }
      }
    });
    this.wantGroundUnderEye(deepestChosen);
    this.load();
    this.uploadWaiting();
    // draw each map
    const eye = this.camera.eye();
    const { forward } = this.camera.axes();
    const limits = this.camera.depthRange(sceneSize);
    let deepest = 0;
    this.maps.forEach((map, index) => {
      const rectangle = rectangles[index];
      const aspect = rectangle[2] / rectangle[3];
      map.drawn = drawablePatches(map.chosen, (patch) => this.ready(map, patch));
      const skirts = this.skirtsFor(map.drawn);
      this.renderer.clear(rectangle);
      this.renderer.setRamp(map.colour.ramp); // each map its own colour ramp (only uploaded when it changes)
      map.viewProjection = this.camera.viewProjection(aspect, sceneSize); // for placing points (depth plays no part)
      const frame = {
        heightReference: this.heightReference,
        exaggeration: this.exaggeration,
        eyeY: eye[1],
        groundCode: this.ground ? [this.ground.scale_factor, this.ground.add_offset] : [1, 0],
        flat: !this.ground,
        view: map.colour.view,
        colourCodes: map.colour.codes,
        colourRanges: map.colour.ranges,
        classes: map.colour.classes,
        shading: SHADING[this.options.shading] ?? SHADING.soft,
        sun: sunDirection(this.options.sun),
        light: this.options.light ?? 0.8,
      };
      // the patches nearest first (the GPU then skips what they hide), with their distances along the view
      const order = map.drawn
        .map((patch) => ({ patch, span: this.patchSpan(patch, eye, forward) }))
        .sort((a, b) => a.span[0] - b.span[0]);
      const draws = order.map(({ patch }) => {
        const [east0, south0] = this.patches.bounds(patch);
        deepest = Math.max(deepest, patch.depth);
        return {
          origin: [east0 - eye[0], south0 - eye[2]],
          size: this.patches.size(patch.depth),
          skirts: skirts.get(patch.key),
          ground: this.groundSource ? this.groundSlotsFor(patch) : noGround(this.patches.cell(patch.depth)),
          colour: patch.groundOnly ? noColour(this.patches.cell(patch.depth)) : this.colourSlotsFor(map, patch),
        };
      });
      // far slices first; each nearer one is drawn over it with a fresh depth buffer
      for (const [near, far] of depthSlices(order.map(({ span }) => span), limits)) {
        this.renderer.clearDepth(rectangle);
        const range = { near, far };
        this.renderer.beginView({ ...frame, viewProjection: new Float32Array(this.camera.viewProjection(aspect, sceneSize, range)) });
        order.forEach(({ span }, index) => {
          if (span[1] >= near && span[0] <= far) this.renderer.drawPatch(draws[index]);
        });
      }
    });
    this.gl.bindVertexArray(null);
    this.gl.viewport(0, 0, width, height);
    // no redrawing while nothing changes: each tile that arrives (or fails) asks for the next frame itself
    const stats = this.stats;
    const waitingFor = [...this.wanted.keys()].filter((key) => !this.pool.has(key) && !this.empty.has(key));
    const failing = waitingFor.filter((key) => this.failures.has(key));
    stats.drawn = this.maps.reduce((sum, map) => sum + map.drawn.length, 0);
    stats.chosen = this.maps.reduce((sum, map) => sum + map.chosen.length, 0);
    stats.undrawable = this.maps.reduce((sum, map) => sum + map.chosen.filter((patch) => !patch.drawable).length, 0);
    const shown = (patch) => patch.drawable || patch.groundOnly;
    stats.deepest = deepest;
    stats.slotsUsed = this.pool.size;
    stats.slotsMax = this.renderer.slots;
    stats.requests = this.reader.requests;
    stats.bytes = this.reader.bytes;
    stats.failing = failing.length;
    stats.mostFetches = Math.max(0, ...this.fetches.values());
    stats.ready =
      stats.drawn > 0 &&
      this.maps.every((map) => map.drawn.length === map.chosen.filter(shown).length) &&
      waitingFor.length === 0 &&
      this.inFlight.size === 0;
    const cells = this.maps.flatMap((map) => map.drawn.map((patch) => this.patches.cell(patch.depth)));
    stats.cell = cells.length ? Math.min(...cells) : null;
    stats.frames.push({ at: started, ms: performance.now() - started });
    if (stats.frames.length > 600) stats.frames.shift();
    return true;
  }

  /**
   * How far each drawn patch's skirts hang below its north, east, south and west edges. Two neighbouring patches
   * work out their shared edge each from its own cells, so the edges don't quite meet: a skirt hides the crack (a
   * short one at the same level, a longer one where the levels differ). Only where a neighbour is drawn, so the edge
   * of the data and of the map show no walls.
   */
  skirtsFor(drawn) {
    const drawnKeys = new Set(drawn.map((patch) => patch.key));
    const finerDrawn = new Set(); // patches with something finer drawn inside them
    for (const patch of drawn) {
      for (let depth = patch.depth - 1, row = patch.row >> 1, col = patch.col >> 1; depth >= 0; depth--, row >>= 1, col >>= 1) {
        finerDrawn.add(`${depth}/${row}/${col}`);
      }
    }
    const coarserDrawn = (depth, row, col) => {
      for (let up = depth - 1, upRow = row >> 1, upCol = col >> 1; up >= 0; up--, upRow >>= 1, upCol >>= 1) {
        if (drawnKeys.has(`${up}/${upRow}/${upCol}`)) return true;
      }
      return false;
    };
    const skirts = new Map();
    for (const patch of drawn) {
      const levels = this.ground ? this.patches.size(patch.depth) * SKIRT_SHARE * Math.min(1, this.exaggeration) : 0;
      const same = this.ground ? this.patches.cell(patch.depth) * SKIRT_CELLS * Math.max(1, this.exaggeration) : 0;
      const across = [[-1, 0], [0, 1], [1, 0], [0, -1]].map(([down, right]) => {
        const row = patch.row + down;
        const col = patch.col + right;
        if (row < 0 || col < 0) return 0;
        const key = `${patch.depth}/${row}/${col}`;
        if (drawnKeys.has(key)) return same;
        return finerDrawn.has(key) || coarserDrawn(patch.depth, row, col) ? levels : 0;
      });
      skirts.set(patch.key, new Float32Array(across));
    }
    return skirts;
  }

  /** The camera moved: draw now at fewer pixels, and sharp again once it stops. */
  moved() {
    this.lastMoved = performance.now();
    this.dirty = true;
    clearTimeout(this.sharpenTimer);
    this.sharpenTimer = setTimeout(() => {
      this.dirty = true;
    }, SHARPEN_AFTER_MS + 20);
  }

  /** Which level and tiles of a source a patch uses (null when the source has no tiles there). */
  tilePlan(source, patch) {
    const cell = this.patches.cell(patch.depth);
    const levels = source.layer.levels;
    const levelIndex = chooseLevel(levels, cell);
    const level = levels[levelIndex];
    const [east0, south0, east1, south1] = this.patches.bounds(patch);
    const covered = tilesCovering(level, east0, south0, east1, south1);
    if (covered === null) return null;
    const tiles = [];
    for (let row = covered.row0; row <= covered.row1; row++) {
      for (let col = covered.col0; col <= covered.col1; col++) {
        tiles.push({ key: `${source.id}|${levelIndex}|${row}|${col}`, source, level, levelIndex, row, col });
      }
    }
    return { level, levelIndex, covered, tiles };
  }

  /** The lowest and highest world y of a ground tile's cells (null when it has no data). */
  heightsOf(codes) {
    let lowest = Infinity;
    let highest = -Infinity;
    for (let index = 0; index < codes.length; index++) {
      const code = codes[index];
      if (code <= NO_DATA + 1) continue;
      if (code < lowest) lowest = code;
      if (code > highest) highest = code;
    }
    if (lowest > highest) return null;
    const toMetres = (code) => code * this.ground.scale_factor + this.ground.add_offset;
    return [toMetres(lowest), toMetres(highest)];
  }

  /**
   * A patch's nearest and farthest distance along the view: its box, from its ground's lowest (skirts included) to
   * its highest (from its ground tiles and the ring around them; the whole map's range while its own aren't known).
   */
  patchSpan(patch, eye, forward) {
    const [east0, south0, east1, south1] = this.patches.bounds(patch);
    let low = Infinity;
    let high = -Infinity;
    let known = Boolean(this.groundSource);
    const plan = this.groundSource ? this.tilePlan(this.groundSource, patch) : null;
    if (plan) {
      for (let row = plan.covered.row0 - 1; row <= plan.covered.row1 + 1; row++) {
        for (let col = plan.covered.col0 - 1; col <= plan.covered.col1 + 1; col++) {
          const key = `${this.groundSource.id}|${plan.levelIndex}|${row}|${col}`;
          const own = row >= plan.covered.row0 && row <= plan.covered.row1 && col >= plan.covered.col0 && col <= plan.covered.col1;
          if (!this.tileHeights.has(key)) {
            if (own && !this.empty.has(key)) known = false;
            continue;
          }
          const heights = this.tileHeights.get(key);
          if (heights) {
            low = Math.min(low, (heights[0] - this.heightReference) * this.exaggeration);
            high = Math.max(high, (heights[1] - this.heightReference) * this.exaggeration);
          }
        }
      }
    }
    if (!known || !(low <= high)) {
      low = this.selectionHeights[0];
      high = this.selectionHeights[1];
    }
    low -= this.patches.size(patch.depth) * SKIRT_SHARE;
    let nearest = Infinity;
    let farthest = -Infinity;
    for (const east of [east0, east1]) {
      for (const y of [low, high]) {
        for (const south of [south0, south1]) {
          const along = (east - eye[0]) * forward[0] + (y - eye[1]) * forward[1] + (south - eye[2]) * forward[2];
          nearest = Math.min(nearest, along);
          farthest = Math.max(farthest, along);
        }
      }
    }
    return [nearest, farthest];
  }

  /** Whether a map can draw a patch at all: no source needs more than 2 x 2 tiles under it. */
  drawable(map, patch) {
    for (const source of this.sources(map)) {
      const plan = this.tilePlan(source, patch);
      if (plan && (plan.covered.row1 - plan.covered.row0 > 1 || plan.covered.col1 - plan.covered.col0 > 1)) {
        return false;
      }
    }
    return true;
  }

  /** Whether the terrain alone can be drawn on a patch (no more than 2 x 2 of its tiles; always, without one). */
  groundDrawable(patch) {
    if (!this.groundSource) return false; // a flat map has nothing to show without its colours
    const plan = this.tilePlan(this.groundSource, patch);
    return !plan || (plan.covered.row1 - plan.covered.row0 <= 1 && plan.covered.col1 - plan.covered.col0 <= 1);
  }

  /** How many tiles a map needs for a patch (each source counted once; the terrain's alone if that's all it shows). */
  cost(map, patch) {
    const seen = new Set();
    let tiles = 0;
    const sources = this.drawable(map, patch) ? this.sources(map) : this.groundSource ? [this.groundSource] : [];
    for (const source of sources) {
      if (seen.has(source.id)) continue;
      seen.add(source.id);
      const plan = this.tilePlan(source, patch);
      if (plan) tiles += Math.min(plan.tiles.length, 4);
    }
    return Math.max(1, tiles);
  }

  /** Ask for the tiles a map needs for a patch (lower priority numbers first). */
  want(map, patch, priority) {
    for (const source of this.sources(map)) {
      this.wantSource(source, patch, priority);
    }
  }

  wantSource(source, patch, priority) {
    const plan = this.tilePlan(source, patch);
    if (plan === null) return;
    for (const tile of plan.tiles) {
      const known = this.wanted.get(tile.key);
      if (!known || priority < known.priority) {
        this.wanted.set(tile.key, { request: tile, priority });
      }
    }
  }

  /** Ask for the ground under the eye too (it keeps the camera above the terrain, yet is often out of view). */
  wantGroundUnderEye(depth) {
    if (!this.groundSource) return;
    const eye = this.camera.eye();
    const size = this.patches.size(depth);
    const east = Math.min(Math.max(eye[0], 0), this.extent[0] - 1e-6);
    const south = Math.min(Math.max(eye[2], 0), this.extent[1] - 1e-6);
    this.wantSource(this.groundSource, makePatch(depth, Math.floor(south / size), Math.floor(east / size)), -0.5);
  }

  /**
   * Whether a map can draw a patch now: it can be drawn at all (or shows the terrain alone), and every tile it
   * needs is on the GPU or known empty.
   */
  ready(map, patch) {
    let sources = this.sources(map);
    if (patch.groundOnly) sources = [this.groundSource];
    else if (!this.drawable(map, patch)) return false;
    for (const source of sources) {
      const plan = this.tilePlan(source, patch);
      if (plan === null) continue;
      for (const tile of plan.tiles) {
        if (!this.pool.has(tile.key) && !this.empty.has(tile.key)) return false;
      }
    }
    return true;
  }

  /** The shader's view of one source's tiles on a patch: slots (2 x 2, -1 = no data), counts, corner, cell. */
  slotsFor(source, patch) {
    const plan = this.tilePlan(source, patch);
    if (plan === null) {
      return noTiles(this.patches.cell(patch.depth));
    }
    const slots = [-1, -1, -1, -1];
    for (const tile of plan.tiles) {
      const entry = this.pool.get(tile.key);
      if (entry) {
        entry.used = this.frame;
        slots[(tile.row - plan.covered.row0) * 2 + (tile.col - plan.covered.col0)] = entry.slot;
      }
    }
    const [east0, south0] = this.patches.bounds(patch);
    const tileMetres = TILE_SIZE * plan.level.cell;
    return {
      slots,
      tiles: [plan.covered.col1 - plan.covered.col0 + 1, plan.covered.row1 - plan.covered.row0 + 1],
      corner: [plan.covered.col0 * tileMetres - east0, plan.covered.row0 * tileMetres - south0],
      cell: plan.level.cell,
    };
  }

  /**
   * The ground's tiles on a patch for the shader: its own (up to 2 x 2) and the ring around them, 4 x 4 slots row by
   * row from the ring's north-west tile (-1 = no data, -2 = not held), with the own tiles' count, corner and cell.
   */
  groundSlotsFor(patch) {
    const plan = this.tilePlan(this.groundSource, patch);
    if (plan === null) return noGround(this.patches.cell(patch.depth));
    const { level, levelIndex, covered } = plan;
    const tileRows = Math.ceil(level.shape[0] / TILE_SIZE);
    const tileCols = Math.ceil(level.shape[1] / TILE_SIZE);
    const slots = new Int32Array(16).fill(-2);
    for (let down = 0; down < 4; down++) {
      for (let across = 0; across < 4; across++) {
        const row = covered.row0 - 1 + down;
        const col = covered.col0 - 1 + across;
        if (row > covered.row1 + 1 || col > covered.col1 + 1) continue;
        if (row < 0 || col < 0 || row >= tileRows || col >= tileCols) {
          slots[down * 4 + across] = -1; // beyond the level: no data
          continue;
        }
        const key = `${this.groundSource.id}|${levelIndex}|${row}|${col}`;
        const entry = this.pool.get(key);
        if (entry) {
          entry.used = this.frame;
          slots[down * 4 + across] = entry.slot;
        } else if (this.empty.has(key)) {
          slots[down * 4 + across] = -1;
        }
      }
    }
    const [east0, south0] = this.patches.bounds(patch);
    const tileMetres = TILE_SIZE * level.cell;
    return {
      slots,
      tiles: [covered.col1 - covered.col0 + 1, covered.row1 - covered.row0 + 1],
      corner: [covered.col0 * tileMetres - east0, covered.row0 * tileMetres - south0],
      cell: level.cell,
    };
  }

  /** A map's colour tiles on a patch, for the shader (3 bands x 4 slots, sharing one level and corner). */
  colourSlotsFor(map, patch) {
    const bands = map.colour.sources.length ? map.colour.sources : this.groundSource ? [this.groundSource] : [];
    const parts = bands.map((source) => this.slotsFor(source, patch));
    const slots = new Int32Array(12).fill(-1);
    parts.forEach((part, band) => slots.set(part.slots, band * 4));
    const first = parts[0] || noTiles(this.patches.cell(patch.depth));
    return { slots, tiles: first.tiles, corner: first.corner, cell: first.cell };
  }

  /** Start the most wanted tiles that aren't loading yet; cancel the ones nobody wants any more. */
  load() {
    const now = performance.now();
    for (const [key, request] of this.inFlight) {
      if (this.wanted.has(key)) {
        request.wanted = this.frame;
      } else if (this.frame - request.wanted > FORGET_AFTER_FRAMES) {
        request.controller.abort();
        this.inFlight.delete(key);
      }
    }
    if (this.inFlight.size >= REQUESTS_AT_ONCE) return;
    const waiting = [...this.wanted.entries()]
      .filter(([key]) => !this.pool.has(key) && !this.empty.has(key) && !this.inFlight.has(key) && !this.waiting.has(key))
      .filter(([key]) => !(this.failures.get(key)?.retryAt > now))
      .sort((a, b) => a[1].priority - b[1].priority);
    for (const [key, { request }] of waiting.slice(0, REQUESTS_AT_ONCE - this.inFlight.size)) {
      const controller = new AbortController();
      this.inFlight.set(key, { controller, wanted: this.frame });
      this.fetches.set(key, (this.fetches.get(key) || 0) + 1);
      this.reader
        .tile(request.level, request.row, request.col, request.source.band, controller.signal)
        .then((codes) => {
          this.failures.delete(key);
          this.arrived(key, request, codes);
        })
        .catch((error) => {
          if (error.name !== "AbortError") this.failed(key, error);
        })
        .finally(() => {
          if (this.inFlight.get(key)?.controller === controller) this.inFlight.delete(key);
          this.dirty = true;
          this.load(); // the next wanted tile at once, not at the next frame (frames may be slow)
        });
    }
  }

  /** A tile failed (the network, a server error): ask again later, waiting longer each time; report it if it keeps on. */
  failed(key, error) {
    const count = (this.failures.get(key)?.count || 0) + 1;
    const delay = Math.min(RETRY_MOST_MS, RETRY_FIRST_MS * 2 ** (count - 1));
    const message = String(error.message || error);
    this.failures.set(key, { count, retryAt: performance.now() + delay, message });
    if (count === REPORT_AFTER_FAILURES && this.stats.errors.length < MAX_ERRORS_KEPT) {
      this.stats.errors.push(message);
    }
    setTimeout(() => {
      this.dirty = true;
    }, delay + 10);
  }

  /** A tile came: noted as empty, or queued for the GPU (uploadWaiting puts it in the pool at the next frame). */
  arrived(key, request, codes) {
    if (codes === null) {
      this.empty.add(key);
      return;
    }
    if (this.pool.has(key)) return; // it came twice (a cancelled request that finished anyway)
    if (request.source === this.groundSource) {
      this.tileHeights.set(key, this.heightsOf(codes));
      this.groundTiles.set(key, { codes, request });
      if (this.groundTiles.size > KEPT_GROUND_TILES) {
        this.groundTiles.delete(this.groundTiles.keys().next().value);
      }
    }
    this.waiting.set(key, { codes, request });
  }

  /** Put a tile into a free slot, or the slot of the tile unused the longest; false if every slot is in use now. */
  place(key, codes) {
    let slot = this.freeSlots.pop();
    if (slot === undefined) {
      let oldestKey = null;
      let oldestUse = Infinity;
      for (const [poolKey, entry] of this.pool) {
        if (entry.used < oldestUse && entry.used < this.frame) {
          oldestUse = entry.used;
          oldestKey = poolKey;
        }
      }
      if (oldestKey === null) return false;
      slot = this.pool.get(oldestKey).slot;
      this.pool.delete(oldestKey);
      this.tileHeights.delete(oldestKey);
    }
    this.renderer.upload(slot, codes);
    this.pool.set(key, { slot, used: this.frame });
    return true;
  }

  /**
   * Put the tiles that came into the pool, the most wanted first, for at most UPLOAD_MS_PER_FRAME (the rest at the
   * next frame); tiles no longer wanted are dropped.
   */
  uploadWaiting() {
    const started = performance.now();
    const queue = [];
    for (const [key, entry] of this.waiting) {
      if (this.wanted.has(key)) queue.push([this.wanted.get(key).priority, key, entry]);
      else this.waiting.delete(key);
    }
    queue.sort((a, b) => a[0] - b[0]);
    let uploaded = 0;
    for (const [, key, { codes }] of queue) {
      if (uploaded >= UPLOADS_AT_LEAST && performance.now() - started > UPLOAD_MS_PER_FRAME) {
        this.dirty = true; // the rest next frame
        return;
      }
      if (this.place(key, codes)) {
        this.waiting.delete(key);
        uploaded += 1;
      } // else every slot is in use this frame
    }
  }

  /**
   * The ground's height (world y) at a point, from the finest ground tile held there; null if none. With `touch`,
   * that tile goes to the back of the line of tiles to drop (for the ground under the camera, not for every look).
   */
  groundY(east, south, touch = false) {
    if (!this.ground) return 0;
    let best = null;
    for (const [key, held] of this.groundTiles) {
      const { codes, request } = held;
      const cell = request.level.cell;
      const col = Math.floor(east / cell) - request.col * TILE_SIZE;
      const row = Math.floor(south / cell) - request.row * TILE_SIZE;
      if (col < 0 || row < 0 || col >= TILE_SIZE || row >= TILE_SIZE) continue;
      const code = codes[row * TILE_SIZE + col];
      if (code <= NO_DATA + 1) continue;
      if (best === null || cell < best.cell) {
        best = { key, held, cell, y: (code * this.ground.scale_factor + this.ground.add_offset - this.heightReference) * this.exaggeration };
      }
    }
    if (best === null) return null;
    if (touch) {
      this.groundTiles.delete(best.key);
      this.groundTiles.set(best.key, best.held);
    }
    return best.y;
  }

  /**
   * Never let the eye go under the ground (up close, the ground beside the eye can be higher than under the
   * target): the camera is lifted. The target is never moved onto the ground (that made the view jump whenever finer
   * terrain arrived); turning and zooming find the ground under the screen themselves. The target also stays over
   * the map (or near it).
   */
  keepAboveGround() {
    const camera = this.camera;
    const margin = 0.25 * Math.max(...this.extent);
    camera.target[0] = Math.min(Math.max(camera.target[0], -margin), this.extent[0] + margin);
    camera.target[2] = Math.min(Math.max(camera.target[2], -margin), this.extent[1] + margin);
    this.groundY(camera.target[0], camera.target[2], true); // keeps the ground there held
    const eye = camera.eye();
    const underEye = this.groundY(eye[0], eye[2], true);
    const clearance = camera.distance * 0.05;
    if (underEye !== null && eye[1] < underEye + clearance) {
      camera.target[1] += underEye + clearance - eye[1];
    }
  }

  /** Turn around the ground at the middle of the map under a screen point from now on (if the ground is there). */
  pivotAtMiddle(x, y) {
    const ray = this.viewRay(x, y);
    if (ray === null) return;
    const [left, bottom, width, height] = this.rectangles[ray.map];
    const box = this.canvas.getBoundingClientRect();
    const ratio = box.width / Math.max(this.canvas.width, 1);
    const middle = this.pick((left + width / 2) * ratio, (this.canvas.height - bottom - height / 2) * ratio);
    if (middle?.onGround) this.camera.pivotAt(middle.point);
  }

  /** The camera's ray through a screen point (CSS pixels from the canvas's top-left): {direction, map}, or null. */
  viewRay(x, y) {
    const box = this.canvas.getBoundingClientRect();
    const ratio = this.canvas.width / Math.max(box.width, 1);
    const bufferX = x * ratio;
    const bufferY = this.canvas.height - y * ratio; // from the bottom, as the map rectangles are
    const rectangles = this.rectangles || [[0, 0, this.canvas.width, this.canvas.height]];
    const index = rectangles.findIndex(
      ([left, bottom, width, height]) =>
        bufferX >= left && bufferX < left + width && bufferY >= bottom && bufferY < bottom + height,
    );
    if (index < 0) return null;
    const [left, bottom, width, height] = rectangles[index];
    const viewX = ((bufferX - left) / width) * 2 - 1;
    const viewY = ((bufferY - bottom) / height) * 2 - 1;
    return { direction: this.camera.ray(viewX, viewY, width / height), map: index };
  }

  /**
   * The point of the terrain under a screen point (CSS pixels from the canvas's top-left): {point, map, onGround},
   * or null when the ray misses. Found along the ray using the ground tiles held; on a level plane through the
   * camera's target if none are there (onGround false).
   */
  pick(x, y) {
    const ray = this.viewRay(x, y);
    if (ray === null) return null;
    const { direction, map: index } = ray;
    const eye = this.camera.eye();
    const reach = this.camera.distance * 50 + Math.max(...this.extent);
    let step = this.camera.distance / 200;
    let before = 0;
    for (let along = step; along < reach; along += step) {
      const point = add(eye, scale(direction, along));
      const ground = this.groundY(point[0], point[2]);
      if (ground !== null && point[1] <= ground) {
        // halve the gap to the surface a few times
        let low = before;
        let high = along;
        for (let round = 0; round < 24; round++) {
          const middle = (low + high) / 2;
          const at = add(eye, scale(direction, middle));
          const height = this.groundY(at[0], at[2]);
          if (height !== null && at[1] <= height) high = middle;
          else low = middle;
        }
        return { point: add(eye, scale(direction, high)), map: index, onGround: true };
      }
      before = along;
      step *= 1.02; // longer steps further away
    }
    const onPlane = this.camera.pointOnPlane(direction, this.camera.target[1]);
    return onPlane ? { point: onPlane, map: index, onGround: false } : null;
  }

  /** Where a world point lands on the screen, in CSS pixels from the canvas's top-left (null behind the camera). */
  screenPoint(point, mapIndex = 0) {
    const map = this.maps[mapIndex];
    if (!map?.viewProjection || !this.rectangles) return null;
    const eye = this.camera.eye();
    const landed = project(map.viewProjection, [point[0] - eye[0], point[1] - eye[1], point[2] - eye[2]]);
    if (landed === null) return null;
    const [left, bottom, width, height] = this.rectangles[mapIndex];
    const box = this.canvas.getBoundingClientRect();
    const ratio = box.width / Math.max(this.canvas.width, 1);
    const bufferX = left + ((landed[0] + 1) / 2) * width;
    const bufferY = bottom + ((landed[1] + 1) / 2) * height;
    return [bufferX * ratio, (this.canvas.height - bufferY) * ratio];
  }
}

/**
 * The slices of distance a view is drawn in, far first: from the nearest patch to the farthest (within what the
 * camera can see), each at most DEPTH_SLICE_RATIO deep, overlapping a little so no pixel falls between two.
 */
export function depthSlices(spans, limits) {
  if (!spans.length) return [];
  const nearest = Math.max(limits.near, Math.min(...spans.map((span) => span[0])));
  const farthest = Math.min(limits.far, Math.max(nearest * 1.01, ...spans.map((span) => span[1])));
  const count = Math.max(1, Math.ceil(Math.log(farthest / nearest) / Math.log(DEPTH_SLICE_RATIO) - 1e-9));
  const step = (farthest / nearest) ** (1 / count);
  const slices = [];
  for (let number = count - 1; number >= 0; number--) {
    const near = nearest * step ** number;
    const far = nearest * step ** (number + 1);
    slices.push([number === 0 ? near : near / 1.001, number === count - 1 ? far : far * 1.001]);
  }
  return slices;
}

function noTiles(cell) {
  return { slots: [-1, -1, -1, -1], tiles: [1, 1], corner: [0, 0], cell };
}

function noGround(cell) {
  return { slots: new Int32Array(16).fill(-1), tiles: [1, 1], corner: [0, 0], cell };
}

function noColour(cell) {
  return { slots: new Int32Array(12).fill(-1), tiles: [1, 1], corner: [0, 0], cell };
}

/** A band's or layer's colour range: its own, else its statistics' low and high, else 0 to 1. */
function rangeOf(entry) {
  if (entry.range) return entry.range;
  const stats = entry.stats || {};
  const low = stats.p2 ?? stats.min ?? 0;
  const high = stats.p98 ?? stats.max ?? low + 1;
  return [low, high > low ? high : low + 1];
}

/** How a layer's colours are made: the view, the tile sources (bands), their codes and ranges, the ramp. */
export function colourPlan(layer, viewName, ground) {
  const bandSource = (index) => ({ id: `${layer.key}#${index ?? ""}`, layer, band: index });
  if (ground && layer.key === ground.key && !layer.bands) {
    return { view: VIEW_HEIGHT, sources: [], codes: pad([[1, 0]]), ranges: pad([rangeOf(layer)]), ramp: "terrain", classes: null };
  }
  if (layer.bands) {
    const names = layer.bands.map((band) => band.name);
    const views = layer.views || {};
    const name = viewName ?? Object.keys(views)[0] ?? null;
    const chosen = name === null ? { type: "band", bands: [names[0]] } : views[name] ?? (names.includes(name) ? { type: "band", bands: [name] } : null);
    if (chosen === null) {
      throw new Error(`layer ${layer.key} has no view or band ${name}; its views are ${Object.keys(views).join(", ")}`);
    }
    const indexes = chosen.bands.map((band) => names.indexOf(band));
    const bands = indexes.map((index) => layer.bands[index]);
    const plan = {
      sources: indexes.map(bandSource),
      codes: pad(bands.map((band) => [band.scale_factor, band.add_offset])),
      ranges: pad(bands.map(rangeOf)),
      classes: null,
      viewName: name,
      viewType: chosen.type,
    };
    if (chosen.type === "rgb") return { ...plan, view: VIEW_RGB, ramp: "greys" };
    if (chosen.type === "normalized_difference") return { ...plan, view: VIEW_DIFFERENCE, ramp: "greys" };
    return { ...plan, view: VIEW_BAND, ramp: layer.colormap || "greys" };
  }
  const known = !layer.colormap || RAMP_NAMES.includes(layer.colormap);
  const plan = {
    sources: [bandSource(null)],
    codes: pad([[layer.scale_factor, layer.add_offset]]),
    ranges: pad([rangeOf(layer)]),
    ramp: known ? layer.colormap || "viridis" : "viridis",
    unknownRamp: known ? null : layer.colormap,
    classes: null,
  };
  if (layer.kind === "categorical" && layer.classes) {
    return {
      ...plan,
      view: VIEW_CLASSES,
      classes: layer.classes.map((entry) => ({ value: entry.value, colour: hexColour(entry.color || "#888888") })),
    };
  }
  return { ...plan, view: VIEW_BAND };
}

function pad(list) {
  const out = list.map((pair) => [Number(pair[0]), Number(pair[1])]);
  while (out.length < 3) out.push([0, 1]);
  return out;
}

/** The ground's lowest and highest height (metres), from its statistics or colour range. */
function statsRange(layer) {
  const stats = layer.stats || {};
  const low = stats.min ?? stats.p2 ?? layer.range?.[0] ?? 0;
  const high = stats.max ?? stats.p98 ?? layer.range?.[1] ?? low + 1;
  return [low, Math.max(high, low + 1e-6)];
}

/** "auto": more exaggeration for flatter sites (relief small next to the width), between 1 and 4. */
function exaggerationFor(choice, heights, extent) {
  if (typeof choice === "number" && choice > 0) return choice;
  const relief = Math.max(heights[1] - heights[0], 1e-6);
  return Math.min(4, Math.max(1, (0.12 * Math.max(...extent)) / relief));
}

/** The direction towards the sun from [direction, height] in degrees (direction from north, clockwise). */
export function sunDirection(sun) {
  const [direction, height] = sun || [315, 45]; // default: from the north-west, 45 degrees up
  const azimuth = (direction * Math.PI) / 180;
  const elevation = (height * Math.PI) / 180;
  // x = east, y = up, z = south
  return [Math.sin(azimuth) * Math.cos(elevation), Math.sin(elevation), -Math.cos(azimuth) * Math.cos(elevation)];
}

export { FIELD_OF_VIEW };
