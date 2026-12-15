// The engine: from a store and a camera to pixels. Each frame it chooses the patches to draw (tiles.js), asks for
// the tiles they need (nearest first, a few at a time, cancelling ones no longer wanted), keeps tiles in the GPU
// pool (the oldest unused one makes room), and draws every patch whose tiles are there, or its nearest ready parent.

import { Camera, project } from "./camera.js";
import { hexColour } from "./ramps.js";
import { Renderer, SHADING, VIEW_BAND, VIEW_CLASSES, VIEW_DIFFERENCE, VIEW_HEIGHT, VIEW_RGB } from "./render.js";
import { NO_DATA, StoreReader, TILE_SIZE } from "./store.js";
import { chooseLevel, drawablePatches, makePatch, Patches, selectPatches, tilesCovering } from "./tiles.js";

const REQUESTS_AT_ONCE = 8;
const FORGET_AFTER_FRAMES = 30; // a tile not wanted for this many frames is cancelled
const KEPT_GROUND_TILES = 384; // ground tiles also kept on the CPU (heights under the camera), the least used go first
const SKIRT_SHARE = 0.03; // skirts hang this share of a patch's edge below it
const MOVING_PIXEL_RATIO = 1.25; // while the camera moves, draw at most this many pixels per CSS pixel
const SHARPEN_AFTER_MS = 250; // and draw sharp again this long after it stops

/** Everything needed to show one store. */
export class Engine {
  /**
   * @param {HTMLCanvasElement} canvas
   * @param {object} options store (address), layer, shading, sun ([direction, height] degrees), light,
   *   exaggeration ("auto" or a number), slots
   */
  constructor(canvas, options) {
    this.canvas = canvas;
    this.options = options;
    const gl = canvas.getContext("webgl2", { antialias: true, preserveDrawingBuffer: true });
    if (!gl) {
      throw new Error("this browser has no WebGL2");
    }
    this.gl = gl;
    this.renderer = new Renderer(gl, options.slots || 512);
    this.reader = new StoreReader(options.store);
    this.camera = new Camera();
    this.pool = new Map(); // tile key -> {slot, used}: tiles on the GPU
    this.freeSlots = Array.from({ length: this.renderer.slots }, (_, slot) => this.renderer.slots - 1 - slot);
    this.empty = new Set(); // tiles known to hold no data
    this.inFlight = new Map(); // tile key -> {controller, wanted}
    this.wanted = new Map(); // tile key -> {request, priority}, rebuilt every frame
    this.groundTiles = new Map(); // tile key -> codes (CPU copies of ground tiles)
    this.frame = 0;
    this.dirty = true;
    this.lastMoved = -Infinity;
    this.sharpenTimer = null;
    this.stats = { frames: [], drawn: 0, deepest: 0, chosen: 0, slotsUsed: 0, requests: 0, errors: [], ready: false };
  }

  /** Read the store and set up the layer, the patches and the camera. */
  async open() {
    const description = await this.reader.open();
    this.description = description;
    const base = description.base;
    this.baseCell = base.transform[0];
    this.extent = [base.shape[1] * this.baseCell, base.shape[0] * this.baseCell];
    this.ground = this.reader.layer(description.ground || description.layers[0].key);
    this.groundSource = { id: `${this.ground.key}#`, layer: this.ground, band: null };
    this.setLayer(this.options.layer);
    const heights = statsRange(this.ground);
    this.heightReference = heights[0];
    this.exaggeration = exaggerationFor(this.options.exaggeration, heights, this.extent);
    this.heightRange = [0, (heights[1] - heights[0]) * this.exaggeration];
    const span = Math.max(this.heightRange[1], 1);
    this.selectionHeights = [-span * 0.05, span * 1.05];
    this.camera.frame(this.extent[0], this.extent[1], this.heightRange[1] * 0.3);
    this.camera.maxDistance = Math.max(...this.extent) * 20;
    this.camera.minDistance = Math.min(...this.sources().map((source) => source.layer.levels[0].cell)) * 2;
    this.setupPatches();
    return description;
  }

  /** Choose the layer draped on the terrain: a key, "key:view" for a band layer, or none (the terrain's height). */
  setLayer(choice) {
    const layers = this.description.layers;
    let key = choice || layers.find((layer) => layer.key !== this.ground.key)?.key || this.ground.key;
    let viewName = null;
    if (key.includes(":")) {
      [key, viewName] = key.split(":");
    }
    const layer = this.reader.layer(key);
    this.layer = layer;
    this.colour = colourPlan(layer, viewName, this.ground);
    this.renderer.setRamp(this.colour.ramp);
    if (this.patches) this.setupPatches();
    this.dirty = true;
  }

  /** The sources of tiles: the ground, then each band the colours use. */
  sources() {
    return [this.groundSource, ...this.colour.sources];
  }

  setupPatches() {
    const sources = this.sources();
    this.patches = new Patches({
      extentEast: this.extent[0],
      extentSouth: this.extent[1],
      baseCell: this.baseCell,
      finestCell: Math.min(...sources.map((source) => source.layer.levels[0].cell)),
      coarsestCell: Math.min(...sources.map((source) => source.layer.levels.at(-1).cell)),
    });
    // a patch can need up to 2 x 2 tiles of each source; keep the patches within the pool, with room for fallbacks
    const slotsPerPatch = new Set(sources.map((source) => source.id)).size;
    this.maxPatches = Math.max(16, Math.floor(this.renderer.slots / (slotsPerPatch * 1.6)));
  }

  /** Draw a frame if anything changed. */
  render() {
    const started = performance.now();
    const gl = this.gl;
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
    const aspect = width / height;
    const sceneSize = Math.max(...this.extent);
    this.keepTargetOnGround();
    const chosen = selectPatches({
      patches: this.patches,
      camera: this.camera,
      aspect,
      heightPixels: height,
      heightRange: this.selectionHeights,
      pixelsPerCell: this.options.pixelsPerCell || 1.0,
      forcedCell: this.options.resolution > 0 ? this.options.resolution : null,
      maxPatches: this.maxPatches,
    });
    this.wanted.clear();
    for (const patch of chosen) {
      this.want(patch, patch.distance / this.patches.size(patch.depth));
      // its parent is the fallback while it loads: ask for it first (it is coarse, and shared)
      if (patch.depth > this.patches.minDepth) {
        this.want(makePatch(patch.depth - 1, patch.row >> 1, patch.col >> 1), -1 / (1 + patch.depth));
      }
    }
    this.load();
    const drawn = drawablePatches(chosen, (patch) => this.ready(patch));
    // draw
    this.renderer.clear([0, 0, width, height]);
    const eye = this.camera.eye();
    const { far } = this.camera.depthRange(sceneSize);
    const viewProjection = this.camera.viewProjection(aspect, sceneSize);
    this.lastViewProjection = viewProjection;
    this.renderer.beginView({
      viewProjection: new Float32Array(viewProjection),
      heightReference: this.heightReference,
      exaggeration: this.exaggeration,
      eyeY: eye[1],
      logDepth: 2 / Math.log2(far + 1),
      groundCode: [this.ground.scale_factor, this.ground.add_offset],
      view: this.colour.view,
      colourCodes: this.colour.codes,
      colourRanges: this.colour.ranges,
      classes: this.colour.classes,
      shading: SHADING[this.options.shading] ?? SHADING.soft,
      sun: sunDirection(this.options.sun),
      light: this.options.light ?? 0.8,
    });
    let deepest = 0;
    for (const patch of drawn) {
      const [east0, south0] = this.patches.bounds(patch);
      const size = this.patches.size(patch.depth);
      this.renderer.drawPatch({
        origin: [east0 - eye[0], south0 - eye[2]],
        size,
        skirt: size * SKIRT_SHARE * Math.min(1, this.exaggeration),
        ground: this.slotsFor(this.groundSource, patch),
        colour: this.colourSlotsFor(patch),
      });
      deepest = Math.max(deepest, patch.depth);
    }
    gl.bindVertexArray(null);
    // no redrawing while nothing changes: each tile that arrives (or fails) asks for the next frame itself, so the
    // computer isn't kept busy drawing the same picture while tiles load
    const stats = this.stats;
    stats.drawn = drawn.length;
    stats.chosen = chosen.length;
    stats.deepest = deepest;
    stats.slotsUsed = this.pool.size;
    stats.slotsMax = this.renderer.slots;
    stats.requests = this.reader.requests;
    stats.bytes = this.reader.bytes;
    stats.ready = drawn.length > 0 && drawn.length === chosen.length && this.inFlight.size === 0;
    stats.cell = drawn.length ? Math.min(...drawn.map((patch) => this.patches.cell(patch.depth))) : null;
    stats.frames.push({ at: started, ms: performance.now() - started });
    if (stats.frames.length > 600) stats.frames.shift();
    return true;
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

  /** Ask for the tiles a patch needs (lower priority numbers first). */
  want(patch, priority) {
    for (const source of this.sources()) {
      const plan = this.tilePlan(source, patch);
      if (plan === null) continue;
      for (const tile of plan.tiles) {
        const known = this.wanted.get(tile.key);
        if (!known || priority < known.priority) {
          this.wanted.set(tile.key, { request: tile, priority });
        }
      }
    }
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
    for (let row = covered.row0; row <= Math.min(covered.row1, covered.row0 + 1); row++) {
      for (let col = covered.col0; col <= Math.min(covered.col1, covered.col0 + 1); col++) {
        tiles.push({ key: `${source.id}|${levelIndex}|${row}|${col}`, source, level, levelIndex, row, col });
      }
    }
    return { level, levelIndex, covered, tiles };
  }

  /** Whether every tile a patch needs is on the GPU, or known to hold no data. */
  ready(patch) {
    for (const source of this.sources()) {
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
    const slots = [-1, -1, -1, -1];
    if (plan === null) {
      return { slots, tiles: [1, 1], corner: [0, 0], cell: this.patches.cell(patch.depth) };
    }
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
      tiles: [Math.min(2, plan.covered.col1 - plan.covered.col0 + 1), Math.min(2, plan.covered.row1 - plan.covered.row0 + 1)],
      corner: [plan.covered.col0 * tileMetres - east0, plan.covered.row0 * tileMetres - south0],
      cell: plan.level.cell,
    };
  }

  /** The colour sources' tiles on a patch, for the shader (3 bands x 4 slots, sharing one level and corner). */
  colourSlotsFor(patch) {
    const bands = this.colour.sources.length ? this.colour.sources : [this.groundSource];
    const parts = bands.map((source) => this.slotsFor(source, patch));
    const slots = new Int32Array(12).fill(-1);
    parts.forEach((part, band) => slots.set(part.slots, band * 4));
    return { slots, tiles: parts[0].tiles, corner: parts[0].corner, cell: parts[0].cell };
  }

  /** Start the most wanted tiles that aren't loading yet; cancel the ones nobody wants any more. */
  load() {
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
      .filter(([key]) => !this.pool.has(key) && !this.empty.has(key) && !this.inFlight.has(key))
      .sort((a, b) => a[1].priority - b[1].priority);
    for (const [key, { request }] of waiting.slice(0, REQUESTS_AT_ONCE - this.inFlight.size)) {
      const controller = new AbortController();
      this.inFlight.set(key, { controller, wanted: this.frame });
      this.reader
        .tile(request.level, request.row, request.col, request.source.band, controller.signal)
        .then((codes) => this.arrived(key, request, codes))
        .catch((error) => {
          if (error.name !== "AbortError") {
            this.stats.errors.push(String(error.message || error));
            this.empty.add(key); // don't ask again and again
          }
        })
        .finally(() => {
          if (this.inFlight.get(key)?.controller === controller) this.inFlight.delete(key);
          this.dirty = true;
        });
    }
  }

  /** A tile came: into the pool (the oldest unused tile makes room), or noted as empty. */
  arrived(key, request, codes) {
    if (codes === null) {
      this.empty.add(key);
      return;
    }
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
      if (oldestKey === null) return; // every slot is in use this frame: drop it (it is asked for again later)
      slot = this.pool.get(oldestKey).slot;
      this.pool.delete(oldestKey);
    }
    this.renderer.upload(slot, codes);
    this.pool.set(key, { slot, used: this.frame });
    if (request.source === this.groundSource) {
      this.groundTiles.set(key, { codes, request });
      if (this.groundTiles.size > KEPT_GROUND_TILES) {
        this.groundTiles.delete(this.groundTiles.keys().next().value);
      }
    }
  }

  /** The ground's height (world y) at a point, from the finest ground tile held there; null if none. */
  groundY(east, south) {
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
    // the tile used goes to the back of the line, so the tiles under the camera are the last to be dropped
    this.groundTiles.delete(best.key);
    this.groundTiles.set(best.key, best.held);
    return best.y;
  }

  /**
   * Keep the camera's target on the ground under it, so turning and zooming happen around the terrain, and never
   * let the eye go under the ground (up close, the ground beside the eye can be higher than under the target).
   */
  keepTargetOnGround() {
    const camera = this.camera;
    const y = this.groundY(camera.target[0], camera.target[2]);
    if (y !== null) camera.target[1] = y;
    const eye = camera.eye();
    const underEye = this.groundY(eye[0], eye[2]);
    const clearance = camera.distance * 0.05;
    if (underEye !== null && eye[1] < underEye + clearance) {
      camera.target[1] += underEye + clearance - eye[1];
    }
  }

  /** Where a world point lands on the screen, in pixels from the top-left (null behind the camera); for checks. */
  screenPoint(point) {
    if (!this.lastViewProjection) return null;
    const eye = this.camera.eye();
    const landed = project(this.lastViewProjection, [point[0] - eye[0], point[1] - eye[1], point[2] - eye[2]]);
    if (landed === null) return null;
    return [((landed[0] + 1) / 2) * this.canvas.clientWidth, ((1 - landed[1]) / 2) * this.canvas.clientHeight];
  }
}

/** How a layer's colours are made: the view, the tile sources (bands), their codes and ranges, the ramp. */
export function colourPlan(layer, viewName, ground) {
  const bandSource = (index) => ({ id: `${layer.key}#${index ?? ""}`, layer, band: index });
  if (layer.key === ground.key && !layer.bands) {
    return { view: VIEW_HEIGHT, sources: [], codes: [[1, 0], [1, 0], [1, 0]], ranges: pad([layer.range]), ramp: "terrain", classes: null };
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
      ranges: pad(bands.map((band) => band.range)),
      classes: null,
    };
    if (chosen.type === "rgb") return { ...plan, view: VIEW_RGB, ramp: "greys" };
    if (chosen.type === "normalized_difference") return { ...plan, view: VIEW_DIFFERENCE, ramp: "greys" };
    return { ...plan, view: VIEW_BAND, ramp: layer.colormap || "greys" };
  }
  const plan = {
    sources: [bandSource(null)],
    codes: pad([[layer.scale_factor, layer.add_offset]]),
    ranges: pad([layer.range || [layer.stats?.p2 ?? 0, layer.stats?.p98 ?? 1]]),
    ramp: layer.colormap || "viridis",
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
