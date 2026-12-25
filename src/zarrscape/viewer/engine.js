// The engine: from a store and a camera to pixels. Each frame, for each map on screen (up to 4 linked maps share one
// camera), it chooses the patches to draw (tiles.js), asks the tile pool for the tiles they need (tilepool.js), and
// draws every patch whose tiles are there, or its nearest ready parent, far slices of the view first.

import { add, Camera, project, scale } from "./camera.js";
import { colourPlan } from "./colours.js";
import { GroundCache } from "./ground.js";
import { POOL_TILES, Renderer } from "./render.js";
import { SHADING } from "./shaders.js";
import { StoreReader, TILE_SIZE } from "./store.js";
import { TilePool } from "./tilepool.js";
import { chooseLevel, drawablePatches, makePatch, Patches, selectPatches, tilesCovering } from "./tiles.js";

export const MAX_MAPS = 4;
const SKIRT_SHARE = 0.03; // where a patch meets one at another level, its skirt hangs this share of its edge below it
const SKIRT_CELLS = 2; // where it meets one at its own level, this many of its cells (the edges differ by millimetres)
const MOVING_PIXEL_RATIO = 1.25; // while the camera moves, draw at most this many pixels per CSS pixel...
const SHARPEN_AFTER_MS = 250; // ...and sharp again this long after it stops
// a view is drawn in slices of distance, each at most this much farther than near: the depth buffer is precise in
// each (1 cm up close, a 1,000 km horizon), and nothing writes its own depth, so the GPU skips hidden pixels
const DEPTH_SLICE_RATIO = 1000;
const POOL_SHARE_FOR_CHOSEN = 0.55; // the chosen patches' tiles fill at most this share of the pool (fallbacks too)
// while tiles are loading, a frame for arrived tiles alone (not for a moved camera) waits this many times the last
// frame's cost: slow drawing (software rendering) holds the page up, and drawing too often then starves the loading
// until tiles pass their time limit; on a GPU that is a few hundredths of a second
const ARRIVAL_FRAME_SPACING = 4;
const ARRIVAL_FRAME_WAIT_MOST_MS = 30000;

/** Everything needed to show one store. */
export class Engine {
  /**
   * @param {HTMLCanvasElement} canvas
   * @param {object} options store (its address), layers (one per map), shading, sun ([direction, height] in
   *   degrees), light, exaggeration ("auto" or a number), resolution (a forced cell size), pixelsPerCell, pool (tile
   *   slots), checks (keep the drawn picture readable, for the headless checks)
   */
  constructor(canvas, options) {
    this.canvas = canvas;
    this.options = options;
    const gl = canvas.getContext("webgl2", { antialias: true, preserveDrawingBuffer: Boolean(options.checks) });
    if (!gl) throw new Error("this browser has no WebGL2");
    this.gl = gl;
    this.renderer = new Renderer(gl, options.pool || POOL_TILES);
    this.reader = new StoreReader(options.store);
    this.camera = new Camera();
    this.tiles = new TilePool({
      reader: this.reader,
      renderer: this.renderer,
      onArrival: (key, request, codes) => {
        if (request.source === this.groundSource) this.groundCache.add(key, request, codes);
      },
      onDrop: (key) => this.groundCache?.forget(key),
      onChange: () => {
        this.tilesChanged = true;
      },
    });
    this.maps = [];
    this.lastMap = 0; // the map last touched (the layer drop-down's key opens its menu)
    this.frame = 0;
    this.drawRatio = 1; // drawing-buffer pixels per screen point (set as the canvas is sized)
    this.dirty = true; // draw at the next chance: the camera, the maps or the canvas changed
    this.tilesChanged = false; // tiles arrived: draw soon (see ARRIVAL_FRAME_SPACING)
    this.lastFrameAt = -Infinity;
    this.frameCost = 0; // how long the last frame took, from one drawn frame to the next chance to draw
    this.lastMoved = -Infinity;
    this.sharpenTimer = null;
    this.stats = { frames: [], drawn: 0, deepest: 0, chosen: 0, slotsUsed: 0, requests: 0, errors: this.tiles.errors, ready: false };
  }

  // ---- setting up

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
    this.groundCache = this.ground ? new GroundCache(this.ground) : null;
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
    const before = this.exaggeration;
    this.exaggeration = this.ground ? factor : 1;
    this.heightRange = [0, (this.heights[1] - this.heights[0]) * this.exaggeration];
    const span = Math.max(this.heightRange[1], this.baseCell);
    this.selectionHeights = [-span * 0.05, span * 1.05];
    if (before) this.camera.target[1] *= this.exaggeration / before; // the target keeps its place on the ground
    this.dirty = true;
  }

  /** Back to the first view: the whole map from the south-west. */
  resetView() {
    this.camera.frame(this.extent[0], this.extent[1], this.heightRange[1] * 0.3);
    this.dirty = true;
  }

  /** Choose the layers of the maps (one per map, up to MAX_MAPS): keys, "key:view", or undefined for the default. */
  setLayers(choices) {
    this.maps = choices.slice(0, MAX_MAPS).map((choice) => this.makeMap(choice));
    this.lastMap = Math.min(this.lastMap, this.maps.length - 1);
    this.setupPatches();
  }

  /** Choose one map's layer. */
  setLayer(choice, mapIndex = 0) {
    this.maps[mapIndex] = this.makeMap(choice);
    this.setupPatches();
  }

  /** Add a linked map showing a layer (at most MAX_MAPS); it becomes the map last touched. */
  addMap(choice) {
    if (this.maps.length >= MAX_MAPS) return false;
    this.setLayers([...this.maps.map((map) => map.choice), choice]);
    this.lastMap = this.maps.length - 1;
    return true;
  }

  /** Close a linked map (the last one stays); the map last touched stays the same map. */
  removeMap(index) {
    if (this.maps.length < 2) return false;
    if (this.lastMap > index) this.lastMap -= 1;
    this.setLayers(this.maps.filter((_, number) => number !== index).map((map) => map.choice));
    return true;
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
    // a map's choice is always the layer's full key ("snow" alone is its latest date: "snow@2021-03-15"), and a band
    // layer's is named with its view or band ("image" alone is its first view: "image:true colour")
    const canonical = layer.bands ? `${layer.key}:${colour.viewName}` : layer.key;
    return { layer, colour, choice: canonical, chosen: [], splits: new Set(), drawn: [], viewProjection: null };
  }

  /** The sources of a map's tiles: the ground (unless the map is flat), then each band its colours use. */
  sources(map) {
    return [...(this.groundSource ? [this.groundSource] : []), ...map.colour.sources];
  }

  setupPatches() {
    const finest = Math.min(...this.maps.flatMap((map) => this.sources(map)).map((source) => source.layer.levels[0].cell));
    this.patches = new Patches({ extentEast: this.extent[0], extentSouth: this.extent[1], baseCell: this.baseCell, finestCell: finest });
    this.camera.minDistance = finest * 2;
    // each map's chosen patches may need this many tiles (the rest of the pool is for fallbacks and arrivals)
    this.budget = Math.max(16, Math.floor((this.tiles.slots * POOL_SHARE_FOR_CHOSEN) / this.maps.length));
    this.dirty = true;
  }

  /** Where each map goes in a drawing buffer: [x, y from the bottom, width, height]. */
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

  /** Where each map is on the page now, in CSS pixels from the canvas's top-left: [left, top, width, height]. */
  mapBoxes() {
    const box = this.canvas.getBoundingClientRect();
    return this.layout(box.width, box.height).map(([left, bottom, width, height]) => [left, box.height - bottom - height, width, height]);
  }

  // ---- each frame

  /** Draw a frame if anything changed; true when one was drawn. */
  render() {
    const started = performance.now();
    if (this.drewLastTime) this.frameCost = started - this.lastFrameAt;
    this.drewLastTime = false;
    const [width, height] = this.fitCanvas();
    if (!this.patches || !(this.dirty || this.arrivalsDue(started))) return false;
    this.dirty = false;
    this.tilesChanged = false;
    this.drewLastTime = true;
    this.lastFrameAt = started;
    this.frame += 1;
    this.keepAboveGround();
    this.rectangles = this.layout(width, height);
    const wanted = this.choose();
    this.tiles.update(wanted, this.frame);
    let deepest = 0;
    this.maps.forEach((map, index) => {
      deepest = Math.max(deepest, this.drawMap(map, this.rectangles[index]));
    });
    this.gl.bindVertexArray(null);
    this.gl.viewport(0, 0, width, height);
    this.updateStats(started, deepest);
    return true;
  }

  /** Whether arrived tiles should be drawn now: some came, and none is loading or the last frame was long enough ago. */
  arrivalsDue(now) {
    if (!this.tilesChanged) return false;
    const wait = Math.min(ARRIVAL_FRAME_WAIT_MOST_MS, this.frameCost * ARRIVAL_FRAME_SPACING);
    return !this.tiles.busy || now - this.lastFrameAt >= wait;
  }

  /** Size the drawing buffer to the canvas (fewer pixels while the camera moves); its width and height. */
  fitCanvas() {
    const moving = performance.now() - this.lastMoved < SHARPEN_AFTER_MS;
    const pixelRatio = window.devicePixelRatio || 1;
    const ratio = moving ? Math.min(pixelRatio, MOVING_PIXEL_RATIO) : pixelRatio;
    this.drawRatio = ratio; // drawing-buffer pixels per screen point now
    const width = Math.max(1, Math.round(this.canvas.clientWidth * ratio));
    const height = Math.max(1, Math.round(this.canvas.clientHeight * ratio));
    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width;
      this.canvas.height = height;
      this.dirty = true;
    }
    return [width, height];
  }

  /** Choose each map's patches; the tiles they need (with each patch's parent: its stand-in while it loads). */
  choose() {
    const wanted = new Map();
    let deepestChosen = 0;
    this.maps.forEach((map, index) => {
      const [, , width, height] = this.rectangles[index];
      // detail is chosen per screen point (CSS pixel), not per drawing-buffer pixel: the same while the camera moves
      // (a smaller buffer is drawn then) as when it stops, and on a 2x screen a data cell spans about 2 x 2 device
      // pixels (a quarter of the tiles; the detail option asks for finer)
      const { chosen, split } = selectPatches({
        patches: this.patches,
        camera: this.camera,
        aspect: width / height,
        heightPixels: height / this.drawRatio,
        heightRange: this.selectionHeights,
        pixelsPerCell: this.options.pixelsPerCell || 1.0,
        forcedCell: this.options.resolution > 0 ? this.options.resolution : null,
        drawable: (patch) => this.drawable(map, patch),
        cost: (patch) => this.cost(map, patch),
        budget: this.budget,
        heldSplits: map.splits,
      });
      map.chosen = chosen;
      map.splits = split; // the next view keeps these split a while (see selectPatches)
      for (const patch of map.chosen) {
        const priority = patch.distance / this.patches.size(patch.depth);
        // a patch whose colours would need more than 2 x 2 tiles (a layer whose levels stop early, seen from far
        // away) shows the terrain alone, in the "no colour" grey
        patch.groundOnly = !patch.drawable && this.groundDrawable(patch);
        if (patch.groundOnly) {
          this.want(wanted, [this.groundSource], patch, priority);
        } else if (patch.drawable) {
          this.want(wanted, this.sources(map), patch, priority);
          deepestChosen = Math.max(deepestChosen, patch.depth);
          if (patch.depth > 0) {
            const parent = makePatch(patch.depth - 1, patch.row >> 1, patch.col >> 1);
            if (this.drawable(map, parent)) this.want(wanted, this.sources(map), parent, -1 / (1 + patch.depth));
          }
        }
      }
    });
    // the ground under the eye too (it keeps the camera above the terrain, yet is often out of view)
    if (this.groundSource) {
      const eye = this.camera.eye();
      const size = this.patches.size(deepestChosen);
      const east = Math.min(Math.max(eye[0], 0), this.extent[0] - 1e-6);
      const south = Math.min(Math.max(eye[2], 0), this.extent[1] - 1e-6);
      this.want(wanted, [this.groundSource], makePatch(deepestChosen, Math.floor(south / size), Math.floor(east / size)), -0.5);
    }
    return wanted;
  }

  /** Add the tiles of some sources on a patch to the wanted tiles (lower priority numbers first). */
  want(wanted, sources, patch, priority) {
    for (const source of sources) {
      for (const tile of this.tilePlan(source, patch)?.tiles ?? []) {
        const known = wanted.get(tile.key);
        if (!known || priority < known.priority) wanted.set(tile.key, { request: tile, priority });
      }
    }
  }

  /** Draw one map's ready patches, nearest first, in far-to-near slices of distance; the deepest patch drawn. */
  drawMap(map, rectangle) {
    const sceneSize = Math.max(...this.extent);
    const aspect = rectangle[2] / rectangle[3];
    const eye = this.camera.eye();
    const { forward } = this.camera.axes();
    map.drawn = drawablePatches(map.chosen, (patch) => this.ready(map, patch));
    map.viewProjection = this.camera.viewProjection(aspect, sceneSize); // for placing points (depth plays no part)
    this.renderer.clear(rectangle);
    this.renderer.setRamp(map.colour.ramp);
    const skirts = this.skirtsFor(map.drawn);
    const order = map.drawn
      .map((patch) => ({ patch, span: this.patchSpan(patch, eye, forward) }))
      .sort((a, b) => a.span[0] - b.span[0]);
    const draws = order.map(({ patch }) => this.patchDraw(map, patch, eye, skirts.get(patch.key)));
    const view = {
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
    for (const [near, far] of depthSlices(order.map(({ span }) => span), this.camera.depthRange(sceneSize))) {
      this.renderer.clearDepth(rectangle);
      const viewProjection = new Float32Array(this.camera.viewProjection(aspect, sceneSize, { near, far }));
      this.renderer.beginView({ ...view, viewProjection });
      order.forEach(({ span }, index) => {
        if (span[1] >= near && span[0] <= far) this.renderer.drawPatch(draws[index]);
      });
    }
    return Math.max(0, ...map.drawn.map((patch) => patch.depth));
  }

  /** What the renderer needs to draw one patch: where, how big, its skirts, its ground and colour tiles. */
  patchDraw(map, patch, eye, skirts) {
    const [east0, south0] = this.patches.bounds(patch);
    const cell = this.patches.cell(patch.depth);
    return {
      origin: [east0 - eye[0], south0 - eye[2]],
      size: this.patches.size(patch.depth),
      skirts,
      ground: this.groundSource ? this.groundSlots(patch) : noGround(cell),
      colour: patch.groundOnly ? noColour(cell) : this.colourSlots(map, patch),
    };
  }

  updateStats(started, deepest) {
    const stats = this.stats;
    const pending = this.tiles.pending();
    const shown = (patch) => patch.drawable || patch.groundOnly;
    stats.drawn = this.maps.reduce((sum, map) => sum + map.drawn.length, 0);
    stats.chosen = this.maps.reduce((sum, map) => sum + map.chosen.length, 0);
    stats.undrawable = this.maps.reduce((sum, map) => sum + map.chosen.filter((patch) => !patch.drawable).length, 0);
    stats.deepest = deepest;
    stats.slotsUsed = this.tiles.onGpu.size;
    stats.slotsMax = this.tiles.slots;
    stats.requests = this.reader.requests;
    stats.bytes = this.reader.bytes;
    stats.failing = pending.failing;
    stats.mostFetches = this.tiles.mostFetches;
    stats.ready =
      stats.drawn > 0 &&
      this.maps.every((map) => map.drawn.length === map.chosen.filter(shown).length) &&
      pending.count === 0 &&
      !this.tiles.busy;
    const cells = this.maps.flatMap((map) => map.drawn.map((patch) => this.patches.cell(patch.depth)));
    stats.cell = cells.length ? Math.min(...cells) : null;
    stats.frames.push({ at: started, ms: performance.now() - started });
    if (stats.frames.length > 600) stats.frames.shift();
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

  // ---- the tiles of a patch

  /** Which level and tiles of a source a patch uses (null when the source has no tiles there). */
  tilePlan(source, patch) {
    const levels = source.layer.levels;
    const levelIndex = chooseLevel(levels, this.patches.cell(patch.depth));
    const level = levels[levelIndex];
    const [east0, south0, east1, south1] = this.patches.bounds(patch);
    const covered = tilesCovering(level, east0, south0, east1, south1);
    if (covered === null) return null;
    const tiles = [];
    for (let row = covered.row0; row <= covered.row1; row++) {
      for (let col = covered.col0; col <= covered.col1; col++) {
        tiles.push({ key: tileKey(source, levelIndex, row, col), source, level, levelIndex, row, col });
      }
    }
    return { level, levelIndex, covered, tiles };
  }

  /** Whether a map can draw a patch at all: no source needs more than 2 x 2 tiles under it. */
  drawable(map, patch) {
    return this.sources(map).every((source) => fitsTwoByTwo(this.tilePlan(source, patch)));
  }

  /** Whether the terrain alone can be drawn on a patch (a flat map has nothing to show without its colours). */
  groundDrawable(patch) {
    return Boolean(this.groundSource) && fitsTwoByTwo(this.tilePlan(this.groundSource, patch));
  }

  /** How many tiles a map needs for a patch (each source counted once; the terrain's alone if that's all it shows). */
  cost(map, patch) {
    const sources = this.drawable(map, patch) ? this.sources(map) : this.groundSource ? [this.groundSource] : [];
    const unique = [...new Map(sources.map((source) => [source.id, source])).values()];
    const tiles = unique.reduce((sum, source) => sum + Math.min(this.tilePlan(source, patch)?.tiles.length ?? 0, 4), 0);
    return Math.max(1, tiles);
  }

  /** Whether a map can draw a patch now: it can be drawn (or shows the terrain alone) and its tiles are ready. */
  ready(map, patch) {
    let sources = this.sources(map);
    if (patch.groundOnly) sources = [this.groundSource];
    else if (!this.drawable(map, patch)) return false;
    return sources.every((source) => (this.tilePlan(source, patch)?.tiles ?? []).every((tile) => this.tiles.ready(tile.key)));
  }

  /** One source's tiles on a patch for the shader: 2 x 2 slots (-1 = no data), how many across and down, corner, cell. */
  slotsOf(source, patch) {
    const plan = this.tilePlan(source, patch);
    if (plan === null) return noTiles(this.patches.cell(patch.depth));
    const slots = [-1, -1, -1, -1];
    for (const tile of plan.tiles) {
      const slot = this.tiles.slot(tile.key);
      if (slot !== null) slots[(tile.row - plan.covered.row0) * 2 + (tile.col - plan.covered.col0)] = slot;
    }
    return { slots, ...this.tilePlacement(plan, patch) };
  }

  /**
   * The ground's tiles on a patch for the shader: its own (up to 2 x 2) and the ring around them, 4 x 4 slots row by
   * row from the ring's north-west tile (-1 = no data, -2 = not held), with the own tiles' count, corner and cell.
   */
  groundSlots(patch) {
    const plan = this.tilePlan(this.groundSource, patch);
    if (plan === null) return noGround(this.patches.cell(patch.depth));
    const { level, levelIndex, covered } = plan;
    const tileRows = Math.ceil(level.shape[0] / TILE_SIZE);
    const tileCols = Math.ceil(level.shape[1] / TILE_SIZE);
    const slots = new Int32Array(16).fill(-2);
    for (let row = covered.row0 - 1; row <= covered.row1 + 1; row++) {
      for (let col = covered.col0 - 1; col <= covered.col1 + 1; col++) {
        const at = (row - covered.row0 + 1) * 4 + (col - covered.col0 + 1);
        const outside = row < 0 || col < 0 || row >= tileRows || col >= tileCols;
        const slot = outside ? -1 : this.tiles.slot(tileKey(this.groundSource, levelIndex, row, col));
        slots[at] = slot ?? -2;
      }
    }
    return { slots, ...this.tilePlacement(plan, patch) };
  }

  /** A map's colour tiles on a patch for the shader: 3 bands x 4 slots, sharing one level and corner. */
  colourSlots(map, patch) {
    const bands = map.colour.sources.length ? map.colour.sources : [this.groundSource];
    const parts = bands.map((source) => this.slotsOf(source, patch));
    const slots = new Int32Array(12).fill(-1);
    parts.forEach((part, band) => slots.set(part.slots, band * 4));
    const { tiles, corner, cell } = parts[0];
    return { slots, tiles, corner, cell };
  }

  /** Where a patch's tiles lie: how many across and down, their north-west corner from the patch's, their cell. */
  tilePlacement(plan, patch) {
    const [east0, south0] = this.patches.bounds(patch);
    const { level, covered } = plan;
    const tileMetres = TILE_SIZE * level.cell;
    return {
      tiles: [covered.col1 - covered.col0 + 1, covered.row1 - covered.row0 + 1],
      corner: [covered.col0 * tileMetres - east0, covered.row0 * tileMetres - south0],
      cell: level.cell,
    };
  }

  // ---- the geometry of patches

  /**
   * How far each drawn patch's skirts hang below its north, east, south and west edges. Two neighbouring patches work
   * out their shared edge each from its own cells, so the edges may not quite meet: a skirt hides the crack (a short
   * one at the same level, a longer one where the levels differ). Only where a neighbour is drawn, so the edge of the
   * data and of the map show no walls.
   */
  skirtsFor(drawn) {
    const drawnKeys = new Set(drawn.map((patch) => patch.key));
    const hasFinerDrawn = new Set(); // patches with something finer drawn inside them
    for (const patch of drawn) {
      for (const ancestor of ancestors(patch)) hasFinerDrawn.add(ancestor.key);
    }
    const coarserDrawn = (neighbour) => ancestors(neighbour).some((ancestor) => drawnKeys.has(ancestor.key));
    const skirts = new Map();
    for (const patch of drawn) {
      const betweenLevels = this.ground ? this.patches.size(patch.depth) * SKIRT_SHARE * Math.min(1, this.exaggeration) : 0;
      const sameLevel = this.ground ? this.patches.cell(patch.depth) * SKIRT_CELLS * Math.max(1, this.exaggeration) : 0;
      const lengths = [[-1, 0], [0, 1], [1, 0], [0, -1]].map(([down, right]) => {
        if (patch.row + down < 0 || patch.col + right < 0) return 0;
        const neighbour = makePatch(patch.depth, patch.row + down, patch.col + right);
        if (drawnKeys.has(neighbour.key)) return sameLevel;
        return hasFinerDrawn.has(neighbour.key) || coarserDrawn(neighbour) ? betweenLevels : 0;
      });
      skirts.set(patch.key, new Float32Array(lengths));
    }
    return skirts;
  }

  /** How far a patch's skirts can hang (between levels, or at the same level). */
  longestSkirt(patch) {
    if (!this.ground) return 0;
    const betweenLevels = this.patches.size(patch.depth) * SKIRT_SHARE * Math.min(1, this.exaggeration);
    const sameLevel = this.patches.cell(patch.depth) * SKIRT_CELLS * Math.max(1, this.exaggeration);
    return Math.max(betweenLevels, sameLevel);
  }

  /**
   * A patch's nearest and farthest distance along the view: its box, from its ground's lowest (skirts included) to
   * its highest, known from its ground tiles and the ring around them (the whole map's range until its own arrive).
   */
  patchSpan(patch, eye, forward) {
    let [low, high] = this.patchHeights(patch) ?? this.selectionHeights;
    low -= this.longestSkirt(patch);
    const [east0, south0, east1, south1] = this.patches.bounds(patch);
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

  /** A patch's lowest and highest ground (world y), from its tiles and the ring around them; null when not known. */
  patchHeights(patch) {
    const plan = this.groundSource ? this.tilePlan(this.groundSource, patch) : null;
    if (!plan) return null;
    const { covered, levelIndex } = plan;
    let low = Infinity;
    let high = -Infinity;
    for (let row = covered.row0 - 1; row <= covered.row1 + 1; row++) {
      for (let col = covered.col0 - 1; col <= covered.col1 + 1; col++) {
        const key = tileKey(this.groundSource, levelIndex, row, col);
        const range = this.groundCache.range(key);
        const own = row >= covered.row0 && row <= covered.row1 && col >= covered.col0 && col <= covered.col1;
        if (range === undefined && own && !this.tiles.empty.has(key)) return null; // its own ground isn't known yet
        if (range) {
          low = Math.min(low, this.worldY(range[0]));
          high = Math.max(high, this.worldY(range[1]));
        }
      }
    }
    return low <= high ? [low, high] : null;
  }

  /** The cell size of a map's colours drawn at a point (from the patch drawn there), or null. */
  drawnCell(map, east, south) {
    const patch = map.drawn.find((each) => {
      const [east0, south0, east1, south1] = this.patches.bounds(each);
      return east >= east0 && east < east1 && south >= south0 && south < south1;
    });
    const source = map.colour.sources[0] ?? this.groundSource;
    if (!patch || !source || patch.groundOnly) return null;
    return this.tilePlan(source, patch)?.level.cell ?? null;
  }

  // ---- the ground and the camera

  /** A height in metres as world y (heights above the reference, exaggerated). */
  worldY(metres) {
    return (metres - this.heightReference) * this.exaggeration;
  }

  /** The ground's height (world y) at a point from the finest ground tile held there; null if none (0 on a flat map). */
  groundY(east, south, touch = false) {
    if (!this.ground) return 0;
    const metres = this.groundCache.heightAt(east, south, touch);
    return metres === null ? null : this.worldY(metres);
  }

  /**
   * Never let the eye go under the ground (up close, the ground beside the eye can be higher than under the target):
   * the camera is lifted. The target is never moved onto the ground (that made the view jump whenever finer terrain
   * arrived); turning and zooming find the ground under the screen themselves. The target stays over the map.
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
    if (underEye !== null && eye[1] < underEye + clearance) camera.target[1] += underEye + clearance - eye[1];
  }

  /** Turn around the ground at the middle of the map under a screen point from now on (if the ground is there). */
  pivotAtMiddle(x, y) {
    const ray = this.viewRay(x, y);
    if (ray === null) return;
    const [left, top, width, height] = this.mapBoxes()[ray.map];
    const middle = this.pick(left + width / 2, top + height / 2);
    if (middle?.onGround) this.camera.pivotAt(middle.point);
  }

  /** The camera's ray through a screen point (CSS pixels from the canvas's top-left): {direction, map}, or null. */
  viewRay(x, y) {
    const boxes = this.mapBoxes();
    const index = boxes.findIndex(([left, top, width, height]) => x >= left && x < left + width && y >= top && y < top + height);
    if (index < 0) return null;
    const [left, top, width, height] = boxes[index];
    const viewX = ((x - left) / width) * 2 - 1;
    const viewY = 1 - ((y - top) / height) * 2;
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
    const { direction, map } = ray;
    const eye = this.camera.eye();
    const reach = this.camera.distance * 50 + Math.max(...this.extent);
    const groundAlong = (along) => {
      const point = add(eye, scale(direction, along));
      return this.groundY(point[0], point[2]);
    };
    const under = (along) => {
      const ground = groundAlong(along);
      return ground !== null && eye[1] + direction[1] * along <= ground;
    };
    let step = this.camera.distance / 200;
    let before = 0;
    for (let along = step; along < reach; along += step) {
      if (under(along)) {
        let low = before;
        if (groundAlong(before) === null) {
          // the ray came from beyond the data: find where it enters. Entering below the surface, it passed under the
          // data's edge, where nothing is drawn (no walls there): it sees no ground
          let outside = before;
          let inside = along;
          for (let round = 0; round < 24; round++) {
            const middle = (outside + inside) / 2;
            if (groundAlong(middle) === null) outside = middle;
            else inside = middle;
          }
          if (under(inside)) break;
          low = inside;
        }
        // halve the gap to the surface a few times
        let high = along;
        for (let round = 0; round < 24; round++) {
          const middle = (low + high) / 2;
          if (under(middle)) high = middle;
          else low = middle;
        }
        return { point: add(eye, scale(direction, high)), map, onGround: true };
      }
      before = along;
      step *= 1.02; // longer steps further away
    }
    const onPlane = this.camera.pointOnPlane(direction, this.camera.target[1]);
    return onPlane ? { point: onPlane, map, onGround: false } : null;
  }

  /** Where a world point lands on the screen, in CSS pixels from the canvas's top-left (null behind the camera). */
  screenPoint(point, mapIndex = 0) {
    const map = this.maps[mapIndex];
    if (!map?.viewProjection) return null;
    const eye = this.camera.eye();
    const landed = project(map.viewProjection, [point[0] - eye[0], point[1] - eye[1], point[2] - eye[2]]);
    if (landed === null) return null;
    const [left, top, width, height] = this.mapBoxes()[mapIndex];
    return [left + ((landed[0] + 1) / 2) * width, top + ((1 - landed[1]) / 2) * height];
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

/** The direction towards the sun from [direction, height] in degrees (direction from north, clockwise). */
export function sunDirection(sun) {
  const [direction, height] = sun || [315, 45]; // default: from the north-west, 45 degrees up
  const azimuth = (direction * Math.PI) / 180;
  const elevation = (height * Math.PI) / 180;
  // x = east, y = up, z = south
  return [Math.sin(azimuth) * Math.cos(elevation), Math.sin(elevation), -Math.cos(azimuth) * Math.cos(elevation)];
}

function tileKey(source, levelIndex, row, col) {
  return `${source.id}|${levelIndex}|${row}|${col}`;
}

/** Whether a source's tiles on a patch fit the shader's 2 x 2 (or the source has none there). */
function fitsTwoByTwo(plan) {
  return !plan || (plan.covered.row1 - plan.covered.row0 <= 1 && plan.covered.col1 - plan.covered.col0 <= 1);
}

/** A patch's ancestors, its parent first. */
function ancestors(patch) {
  const found = [];
  for (let depth = patch.depth - 1, row = patch.row >> 1, col = patch.col >> 1; depth >= 0; depth--, row >>= 1, col >>= 1) {
    found.push(makePatch(depth, row, col));
  }
  return found;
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
