// What the engine keeps of the ground on the CPU: copies of ground tiles, for the height under the camera and for
// finding the point under the cursor; and each ground tile's lowest and highest height, for how far a patch reaches
// along the view.

import { NO_DATA, TILE_SIZE } from "./store.js";

const KEPT_TILES = 384; // ground tiles kept on the CPU; the least used is dropped first

export class GroundCache {
  /** @param {object} layer the ground layer's entry in zarrscape.json */
  constructor(layer) {
    this.layer = layer;
    this.tiles = new Map(); // key -> {codes, request}, the least used first
    this.places = new Map(); // "level|row|col" -> the same, to find a tile's neighbours
    this.ranges = new Map(); // key -> [lowest, highest] metres, or null for a tile without data
  }

  /** Keep a ground tile that arrived. */
  add(key, request, codes) {
    const held = { codes, request };
    this.ranges.set(key, this.rangeOf(codes));
    this.tiles.set(key, held);
    this.places.set(place(request.levelIndex, request.row, request.col), held);
    if (this.tiles.size > KEPT_TILES) {
      const [oldKey, old] = this.tiles.entries().next().value;
      this.tiles.delete(oldKey);
      const oldPlace = place(old.request.levelIndex, old.request.row, old.request.col);
      if (this.places.get(oldPlace) === old) this.places.delete(oldPlace); // unless a newer copy took its place
    }
  }

  /** Forget a tile's height range (it left the GPU, or never reached it). */
  forget(key) {
    this.ranges.delete(key);
  }

  /** A tile's lowest and highest height in metres: null without data, undefined when not known. */
  range(key) {
    return this.ranges.get(key);
  }

  /**
   * The height (metres) at a point (metres east and south of the base's corner), as the terrain is drawn there:
   * interpolated between the four nearest cell centres of the finest level held, from those that have data; null
   * where the cell there has no data or no tile is held. With `touch`, that tile is kept longest (for the ground
   * under the camera, not for every look).
   */
  heightAt(east, south, touch = false) {
    let finest = null;
    let finestKey = null;
    for (const [key, held] of this.tiles) {
      const { level, row, col } = held.request;
      const cellCol = Math.floor(east / level.cell) - col * TILE_SIZE;
      const cellRow = Math.floor(south / level.cell) - row * TILE_SIZE;
      if (cellCol < 0 || cellRow < 0 || cellCol >= TILE_SIZE || cellRow >= TILE_SIZE) continue;
      if (held.codes[cellRow * TILE_SIZE + cellCol] <= NO_DATA + 1) continue;
      if (finest === null || level.cell < finest.request.level.cell) {
        finest = held;
        finestKey = key;
      }
    }
    if (finest === null) return null;
    if (touch) {
      this.tiles.delete(finestKey);
      this.tiles.set(finestKey, finest);
    }
    const { level, levelIndex } = finest.request;
    const across = east / level.cell - 0.5;
    const down = south / level.cell - 0.5;
    const firstCol = Math.floor(across);
    const firstRow = Math.floor(down);
    const shareAcross = across - firstCol;
    const shareDown = down - firstRow;
    let total = 0;
    let weight = 0;
    for (const [rowStep, colStep] of [[0, 0], [0, 1], [1, 0], [1, 1]]) {
      const code = this.codeAt(levelIndex, firstRow + rowStep, firstCol + colStep);
      if (code === null) continue;
      const part = (colStep ? shareAcross : 1 - shareAcross) * (rowStep ? shareDown : 1 - shareDown);
      total += this.metres(code) * part;
      weight += part;
    }
    return weight > 1e-9 ? total / weight : null;
  }

  /** The code of a cell of a level (rows and columns of cells from the corner), or null without data or tile. */
  codeAt(levelIndex, row, col) {
    if (row < 0 || col < 0) return null;
    const held = this.places.get(place(levelIndex, Math.floor(row / TILE_SIZE), Math.floor(col / TILE_SIZE)));
    if (!held) return null;
    const code = held.codes[(row % TILE_SIZE) * TILE_SIZE + (col % TILE_SIZE)];
    return code <= NO_DATA + 1 ? null : code;
  }

  rangeOf(codes) {
    let lowest = Infinity;
    let highest = -Infinity;
    for (let index = 0; index < codes.length; index++) {
      const code = codes[index];
      if (code <= NO_DATA + 1) continue;
      if (code < lowest) lowest = code;
      if (code > highest) highest = code;
    }
    return lowest > highest ? null : [this.metres(lowest), this.metres(highest)];
  }

  metres(code) {
    return code * this.layer.scale_factor + this.layer.add_offset;
  }
}

function place(levelIndex, row, col) {
  return `${levelIndex}|${row}|${col}`;
}
