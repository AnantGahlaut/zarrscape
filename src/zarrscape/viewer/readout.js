// The values under a tap: a cell's exact value (from the layer's precise copy when it has one, else its display
// tile), as Python would print it, with its units; and the place's longitude and latitude (from base.lonlat; map
// coordinates for a store without it).

import { pythonText } from "./format.js";
import { VIEW_DIFFERENCE, VIEW_HEIGHT } from "./shaders.js";
import { NO_DATA, TILE_SIZE } from "./store.js";

/**
 * What a tap on a map shows at a point (metres east and south of the base's corner): {title, values: [line],
 * place, raw}, or null outside the map. `raw` holds the numbers shown (for the checks).
 * @param {import("./engine.js").Engine} engine
 * @param {object} map one of engine.maps
 */
export async function readout(engine, map, east, south) {
  if (east < 0 || south < 0 || east >= engine.extent[0] || south >= engine.extent[1]) return null;
  const layer = map.colour.view === VIEW_HEIGHT ? engine.ground : map.layer;
  const title = layer.label || layer.name || layer.key;
  const place = placeText(engine, east, south);
  if (layer.bands) {
    const cells = await Promise.all(layer.bands.map((_, band) => cellValue(engine, layer, band, east, south)));
    const parts = layer.bands.map((band, index) => `${band.name} ${cells[index]?.text ?? "no data"}`);
    if (map.colour.view === VIEW_DIFFERENCE) {
      const names = layer.bands.map((band) => band.name);
      const [a, b] = layer.views[map.colour.viewName].bands.map((name) => cells[names.indexOf(name)]?.value ?? null);
      const index = a === null || b === null || a + b <= 0 ? null : Math.min(1, Math.max(-1, (a - b) / (a + b)));
      parts.push(`${map.colour.viewName} ${index === null ? "no value" : index.toFixed(3)}`);
    }
    return { title, values: [parts.join(" · ")], place, raw: cells.map((cell) => cell?.value ?? null) };
  }
  const cell = await cellValue(engine, layer, null, east, south);
  let text;
  if (cell === null) {
    text = "no data";
  } else if (layer.kind === "categorical" && layer.classes) {
    const found = layer.classes.find((entry) => entry.value === cell.value);
    text = found ? `${found.name} (${cell.text})` : cell.text;
  } else {
    text = `${cell.text}${layer.units ? ` ${layer.units}` : ""}`;
  }
  return { title, values: [text], place, raw: cell?.value ?? null };
}

/**
 * One cell's value, {value, text}, or null where it has no data: from the precise copy (its own type, printed as
 * Python prints it) when the layer has one, else from the display tile (printed to its storage step).
 */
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
    const value = Number(stored); // 64-bit integers arrive as BigInt
    if (Number.isNaN(value) || (precise.nodata !== null && precise.nodata !== undefined && value === precise.nodata)) return null;
    return { value, text: typeof stored === "bigint" ? stored.toString() : pythonText(value, precise.dtype) };
  }
  if (stored <= NO_DATA + 1) return null;
  const scale = band === null ? layer.scale_factor : layer.bands[band].scale_factor;
  const offset = band === null ? layer.add_offset : layer.bands[band].add_offset;
  const value = stored * scale + offset;
  const decimals = Math.max(0, Math.min(10, -Math.floor(Math.log10(scale) + 1e-9)));
  return { value, text: value.toFixed(decimals) };
}

/** Where a point is: latitude and longitude, or map coordinates (with the CRS) when the store has no table. */
export function placeText(engine, east, south) {
  const base = engine.description.base;
  const table = base.lonlat;
  if (!table) {
    const [cellX, , left, , cellY, top] = base.transform;
    const x = left + east * Math.sign(cellX);
    const y = top + south * Math.sign(cellY);
    const crs = base.grid?.epsg ? `EPSG:${base.grid.epsg}` : "map";
    return `x ${x.toFixed(2)}, y ${y.toFixed(2)} (${crs})`;
  }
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
