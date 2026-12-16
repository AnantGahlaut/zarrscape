// The tap readout: the exact value of the cell under a tap (from the layer's precise copy when it has one, else its
// display tile), with its units, and the place's longitude and latitude (from base.lonlat; map coordinates for a
// store without it).

import { NO_DATA, TILE_SIZE } from "./store.js";
import { VIEW_DIFFERENCE, VIEW_HEIGHT } from "./render.js";

/**
 * What a tap on a map at a world point shows: {title, values: [text], place: text}, or null outside the map.
 * @param {import("./engine.js").Engine} engine
 * @param {number} mapIndex
 * @param {number[]} point the world point tapped (east, height, south)
 */
export async function readout(engine, mapIndex, point) {
  const [east, , south] = point;
  if (east < 0 || south < 0 || east >= engine.extent[0] || south >= engine.extent[1]) return null;
  const map = engine.maps[mapIndex];
  const layer = map.colour.view === VIEW_HEIGHT ? engine.ground : map.layer;
  const place = placeText(engine, east, south);
  const title = layer.label || layer.name || layer.key;
  if (layer.bands) {
    const values = await Promise.all(layer.bands.map((band, index) => cellValue(engine, layer, index, east, south)));
    const lines = layer.bands.map((band, index) => `${band.name} ${valueText(values[index], band.scale_factor)}`);
    if (map.colour.view === VIEW_DIFFERENCE) {
      const names = layer.bands.map((band) => band.name);
      const [a, b] = layer.views[map.colour.viewName].bands.map((name) => values[names.indexOf(name)]);
      const index = a === null || b === null || a + b <= 0 ? null : Math.min(1, Math.max(-1, (a - b) / (a + b)));
      lines.push(`${map.colour.viewName} ${index === null ? "no value" : index.toFixed(3)}`);
    }
    return { title, values: [lines.join(" · ")], place, raw: values };
  }
  const value = await cellValue(engine, layer, null, east, south);
  let text;
  if (value === null) {
    text = "no data";
  } else if (layer.kind === "categorical" && layer.classes) {
    const found = layer.classes.find((entry) => entry.value === value);
    text = found ? `${found.name} (${value})` : String(value);
  } else {
    text = `${valueText(value, layer.precise ? null : layer.scale_factor, layer.precise?.dtype)}${layer.units ? ` ${layer.units}` : ""}`;
  }
  return { title, values: [text], place, raw: value };
}

/** One cell's value: from the precise copy (its own type) for a layer that has one, else the display tile. */
export async function cellValue(engine, layer, band, east, south) {
  const precise = band === null && layer.precise ? layer.precise : null;
  const level = precise ?? layer.levels[0];
  const col = Math.floor(east / level.cell);
  const row = Math.floor(south / level.cell);
  if (row < 0 || col < 0 || row >= level.shape[0] || col >= level.shape[1]) return null;
  const tile = await engine.reader.tile(level, Math.floor(row / TILE_SIZE), Math.floor(col / TILE_SIZE), band);
  if (tile === null) return null;
  const stored = tile[(row % TILE_SIZE) * TILE_SIZE + (col % TILE_SIZE)];
  if (precise) {
    if (Number.isNaN(stored) || (precise.nodata !== null && precise.nodata !== undefined && stored === precise.nodata)) return null;
    return stored;
  }
  if (stored <= NO_DATA + 1) return null;
  const scale = band === null ? layer.scale_factor : layer.bands[band].scale_factor;
  const offset = band === null ? layer.add_offset : layer.bands[band].add_offset;
  return stored * scale + offset;
}

/**
 * A value as text: a float32 with the fewest digits that give it back exactly (as Python prints it), a float64 or
 * an integer as it is, a display value to its storage step.
 */
export function valueText(value, step = null, dtype = null) {
  if (value === null) return "no data";
  if (dtype === "float32") {
    for (let digits = 1; digits <= 9; digits++) {
      const text = Number(value.toPrecision(digits));
      if (Math.fround(text) === value) return String(text);
    }
  }
  if (step) {
    const decimals = Math.max(0, Math.min(10, -Math.floor(Math.log10(step) + 1e-9)));
    return value.toFixed(decimals);
  }
  return String(value);
}

/** Where a point is: latitude and longitude, or map coordinates (with the CRS) when the store has no table. */
export function placeText(engine, east, south) {
  const base = engine.description.base;
  const table = base.lonlat;
  if (table) {
    const [rows, cols] = table.shape;
    const across = Math.min(Math.max((east / engine.extent[0]) * (cols - 1), 0), cols - 1);
    const down = Math.min(Math.max((south / engine.extent[1]) * (rows - 1), 0), rows - 1);
    const col = Math.min(Math.floor(across), cols - 2);
    const row = Math.min(Math.floor(down), rows - 2);
    const shareAcross = across - col;
    const shareDown = down - row;
    const at = (values) => {
      const top = values[row * cols + col] * (1 - shareAcross) + values[row * cols + col + 1] * shareAcross;
      const bottom = values[(row + 1) * cols + col] * (1 - shareAcross) + values[(row + 1) * cols + col + 1] * shareAcross;
      return top * (1 - shareDown) + bottom * shareDown;
    };
    // about one cell's worth of decimals (a degree of latitude is 111 km)
    const decimals = Math.min(8, Math.max(5, Math.ceil(-Math.log10(engine.baseCell / 111000))));
    const lat = at(table.lat);
    const lon = at(table.lon);
    return `${Math.abs(lat).toFixed(decimals)}° ${lat >= 0 ? "N" : "S"}, ${Math.abs(lon).toFixed(decimals)}° ${lon >= 0 ? "E" : "W"}`;
  }
  const [cellX, , left, , cellY, top] = base.transform;
  const x = left + east * Math.sign(cellX);
  const y = top + south * Math.sign(cellY);
  const crs = base.grid?.epsg ? `EPSG:${base.grid.epsg}` : "map";
  return `x ${x.toFixed(2)}, y ${y.toFixed(2)} (${crs})`;
}
