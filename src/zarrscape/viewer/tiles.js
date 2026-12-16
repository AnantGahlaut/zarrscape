// Choosing what to draw: the map is covered by square patches (a quadtree over the base grid). A patch is split in
// four while its cells look bigger than a pixel, the blurriest first, up to a fixed number of patches. Each patch
// draws each layer from the level whose cells suit it, so terrain and colours can have different cell sizes.
//
// Positions are metres from the base grid's top-left corner: east and south (see camera.js).

import { FIELD_OF_VIEW } from "./camera.js";
import { TILE_SIZE } from "./store.js";

/**
 * The level of a layer to draw on a patch of this cell size: the finest level whose cells are at least as large
 * (so one patch never needs more than 2 x 2 of its tiles), or level 0 when the patch wants finer cells than the
 * layer has, or the coarsest level when it wants coarser ones. `levels` are finest first, each with a `cell`.
 */
export function chooseLevel(levels, cell) {
  for (let index = 0; index < levels.length; index++) {
    if (levels[index].cell >= cell * (1 - 1e-9)) {
      return index;
    }
  }
  return levels.length - 1;
}

/**
 * The tiles of a level under an area (metres east and south, from the base's corner): {row0, row1, col0, col1}
 * (inclusive), or null when the level has no tiles there.
 */
export function tilesCovering(level, east0, south0, east1, south1) {
  const tileMetres = TILE_SIZE * level.cell;
  const tileRows = Math.ceil(level.shape[0] / TILE_SIZE);
  const tileCols = Math.ceil(level.shape[1] / TILE_SIZE);
  // an edge that lands on a tile boundary, give or take rounding, belongs to one tile only
  const first = (metres) => Math.floor(metres / tileMetres + 1e-9 * Math.max(1, Math.abs(metres / tileMetres)));
  const last = (metres) => Math.floor(metres / tileMetres - 1e-9 * Math.max(1, Math.abs(metres / tileMetres)));
  const col0 = Math.max(0, first(east0));
  const row0 = Math.max(0, first(south0));
  const col1 = Math.min(tileCols - 1, last(east1));
  const row1 = Math.min(tileRows - 1, last(south1));
  if (col1 < col0 || row1 < row0) {
    return null;
  }
  return { row0, row1, col0, col1 };
}

/** The quadtree of patches over a base grid. */
export class Patches {
  /**
   * @param {object} spec
   * @param {number} spec.extentEast the base's width, metres
   * @param {number} spec.extentSouth the base's height, metres
   * @param {number} spec.baseCell the base's cell size, metres (patch edges then line up with the base's tiles)
   * @param {number} spec.finestCell the finest cell of any layer drawn (patches never get finer)
   */
  constructor({ extentEast, extentSouth, baseCell, finestCell }) {
    this.extentEast = extentEast;
    this.extentSouth = extentSouth;
    let rootSize = TILE_SIZE * baseCell;
    while (rootSize < Math.max(extentEast, extentSouth)) {
      rootSize *= 2;
    }
    this.rootSize = rootSize;
    this.maxDepth = Math.max(0, Math.ceil(Math.log2(rootSize / (TILE_SIZE * finestCell)) - 1e-9));
  }

  /** A patch's edge length, metres. */
  size(depth) {
    return this.rootSize / 2 ** depth;
  }

  /** The cell size a patch is drawn at: its edge over 256. */
  cell(depth) {
    return this.size(depth) / TILE_SIZE;
  }

  /** A patch's area: [east0, south0, east1, south1]. */
  bounds(patch) {
    const size = this.size(patch.depth);
    return [patch.col * size, patch.row * size, (patch.col + 1) * size, (patch.row + 1) * size];
  }

  /** Whether a patch overlaps the base at all. */
  overlapsBase(patch) {
    const [east0, south0] = this.bounds(patch);
    return east0 < this.extentEast && south0 < this.extentSouth;
  }

  /** A patch's four children that overlap the base. */
  children(patch) {
    const out = [];
    for (const [down, across] of [[0, 0], [0, 1], [1, 0], [1, 1]]) {
      const child = makePatch(patch.depth + 1, patch.row * 2 + down, patch.col * 2 + across);
      if (this.overlapsBase(child)) {
        out.push(child);
      }
    }
    return out;
  }
}

export function makePatch(depth, row, col) {
  return { depth, row, col, key: `${depth}/${row}/${col}` };
}

/**
 * Choose the patches to draw for a view: start from the whole base, and split the patch whose cells look biggest
 * on screen, again and again, until every patch's cells are about a pixel or the tile budget is spent. A patch that
 * can't be drawn (it would need more than 2 x 2 tiles of some layer) is split first. Patches outside the view are
 * dropped.
 * @param {object} options
 * @param {Patches} options.patches
 * @param {import("./camera.js").Camera} options.camera
 * @param {number} options.aspect the view's width over its height
 * @param {number} options.heightPixels the view's height in pixels
 * @param {[number, number]} options.heightRange the lowest and highest world y the terrain can reach
 * @param {number} [options.pixelsPerCell] split while a cell looks bigger than this many pixels
 * @param {number|null} [options.forcedCell] split every patch down to this cell size instead (metres; the nearest
 *   first, as far as the budget allows)
 * @param {(patch: object) => boolean} [options.drawable] whether a patch can be drawn at all
 * @param {(patch: object) => number} [options.cost] how many tiles a patch needs
 * @param {number} [options.budget] the most tiles all chosen patches may need together
 * @returns {Array<object>} the patches (each with `error`: its cells' size on screen, pixels)
 */
export function selectPatches({
  patches,
  camera,
  aspect,
  heightPixels,
  heightRange,
  pixelsPerCell = 1.0,
  forcedCell = null,
  drawable = () => true,
  cost = () => 1,
  budget = 300,
}) {
  const eye = camera.eye();
  const planes = camera.frustumPlanes(aspect);
  const focalPixels = heightPixels / (2 * Math.tan(FIELD_OF_VIEW / 2));
  const measure = (patch) => {
    const [east0, south0, east1, south1] = patches.bounds(patch);
    const low = [east0 - eye[0], heightRange[0] - eye[1], south0 - eye[2]];
    const high = [east1 - eye[0], heightRange[1] - eye[1], south1 - eye[2]];
    if (!boxInside(planes, low, high)) {
      return null;
    }
    const distance = Math.max(boxDistance(low, high), 1e-6);
    patch.error = (patches.cell(patch.depth) * focalPixels) / distance;
    patch.distance = distance;
    return patch;
  };
  const root = measure(makePatch(0, 0, 0));
  if (root === null) {
    return [];
  }
  // a patch that can't be drawn is split first; then the blurriest (with a forced cell size, the nearest)
  const priority = (patch) => {
    if (!patch.drawable) return Infinity;
    return forcedCell === null ? patch.error : 1 / (patch.distance + 1e-9);
  };
  const prepare = (patch) => {
    patch.drawable = drawable(patch);
    patch.cost = cost(patch);
    return patch;
  };
  const heap = new MaxHeap(priority);
  heap.push(prepare(root));
  const chosen = [];
  let spent = root.cost;
  while (heap.size > 0) {
    const patch = heap.pop();
    const tooCoarse = forcedCell === null ? patch.error > pixelsPerCell : patches.cell(patch.depth) > forcedCell * (1 + 1e-9);
    if ((!patch.drawable || tooCoarse) && patch.depth < patches.maxDepth) {
      const children = patches.children(patch).map(measure).filter((child) => child !== null).map(prepare);
      const after = spent - patch.cost + children.reduce((sum, child) => sum + child.cost, 0);
      if (after <= budget) {
        spent = after;
        for (const child of children) {
          heap.push(child);
        }
        continue;
      }
    }
    chosen.push(patch); // one that can't be drawn stays empty: the budget can't afford the detail it needs
  }
  return chosen;
}

/**
 * The patches to draw now: each chosen patch whose tiles have arrived, else its nearest ancestor whose tiles have,
 * never a patch and one of its descendants together. `isReady(patch)` says whether a patch can be drawn.
 */
export function drawablePatches(chosen, isReady) {
  // the tree of chosen patches and their ancestors
  const childrenOf = new Map();
  const chosenKeys = new Set(chosen.map((patch) => patch.key));
  let root = null;
  for (const patch of chosen) {
    let child = patch;
    while (child.depth > 0) {
      const parent = makePatch(child.depth - 1, child.row >> 1, child.col >> 1);
      const siblings = childrenOf.get(parent.key);
      if (siblings) {
        if (!siblings.some((known) => known.key === child.key)) siblings.push(child);
        break; // the rest of the way up is known already
      }
      childrenOf.set(parent.key, [child]);
      child = parent;
    }
    if (child.depth === 0) root = root || child;
  }
  if (root === null) {
    return [];
  }
  // a patch is covered when it is ready itself, or every one of its children is covered
  const cover = (patch) => {
    const children = chosenKeys.has(patch.key) ? null : childrenOf.get(patch.key);
    if (children) {
      const covered = children.map(cover);
      if (covered.every((part) => part !== null)) {
        return covered.flat();
      }
    }
    return isReady(patch) ? [patch] : null;
  };
  // at the top, draw whatever is ready (nothing above it is drawn, so nothing overlaps)
  const bestEffort = (patch) => {
    const covered = cover(patch);
    if (covered !== null) {
      return covered;
    }
    const children = chosenKeys.has(patch.key) ? null : childrenOf.get(patch.key);
    return children ? children.flatMap(bestEffort) : [];
  };
  return bestEffort(root);
}

/** Whether a box (relative to the eye) is at least partly inside every plane. */
function boxInside(planes, low, high) {
  for (const [a, b, c, d] of planes) {
    // the corner furthest along the plane's normal
    const x = a >= 0 ? high[0] : low[0];
    const y = b >= 0 ? high[1] : low[1];
    const z = c >= 0 ? high[2] : low[2];
    if (a * x + b * y + c * z + d < 0) {
      return false;
    }
  }
  return true;
}

/** The distance from the eye (the origin) to the nearest point of a box. */
function boxDistance(low, high) {
  const dx = Math.max(low[0], 0, -high[0]);
  const dy = Math.max(low[1], 0, -high[1]);
  const dz = Math.max(low[2], 0, -high[2]);
  return Math.hypot(dx, dy, dz);
}

/** A binary heap that pops the item with the largest priority first. */
class MaxHeap {
  constructor(priority) {
    this.priority = priority;
    this.items = [];
  }

  get size() {
    return this.items.length;
  }

  push(item) {
    const items = this.items;
    items.push(item);
    let index = items.length - 1;
    while (index > 0) {
      const parent = (index - 1) >> 1;
      if (this.priority(items[parent]) >= this.priority(items[index])) break;
      [items[parent], items[index]] = [items[index], items[parent]];
      index = parent;
    }
  }

  pop() {
    const items = this.items;
    const top = items[0];
    const last = items.pop();
    if (items.length > 0) {
      items[0] = last;
      let index = 0;
      for (;;) {
        const left = index * 2 + 1;
        const right = left + 1;
        let largest = index;
        if (left < items.length && this.priority(items[left]) > this.priority(items[largest])) largest = left;
        if (right < items.length && this.priority(items[right]) > this.priority(items[largest])) largest = right;
        if (largest === index) break;
        [items[largest], items[index]] = [items[index], items[largest]];
        index = largest;
      }
    }
    return top;
  }
}
