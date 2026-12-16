// What sits over each map: its layer picker (top-right), its colour bar (bottom-left) and its resolution
// (bottom-right: the data's cell size, and the coarser cells drawn at the middle of the view when zoomed out).

import { lengthText, rangeText } from "./format.js";
import { layerPicker } from "./picker.js";
import { rampGradient } from "./ramps.js";
import { VIEW_CLASSES, VIEW_DIFFERENCE, VIEW_HEIGHT, VIEW_RGB } from "./shaders.js";

const RGB_TINTS = ["#ff5a5a", "#5aff7a", "#5a9bff"];

/** Every layer that can be shown: each layer and date, each view of a band layer (the ground's own colours too). */
export function layerEntries(description) {
  const entries = [];
  for (const layer of description.layers) {
    if (layer.bands) {
      const views = Object.keys(layer.views || {});
      for (const view of views.length ? views : layer.bands.map((band) => band.name)) {
        entries.push({ choice: `${layer.key}:${view}`, text: `${layerName(layer)} · ${view}` });
      }
    } else {
      entries.push({ choice: layer.key, text: layerName(layer) });
    }
  }
  return entries;
}

/** A map's layer as the picker names it: its label, date and view (or band). */
export function mapEntry(engine, map) {
  const layer = shownLayer(engine, map);
  const view = layer.bands && map.colour.viewName ? ` · ${map.colour.viewName}` : "";
  return { choice: map.choice, text: `${layerName(layer)}${view}` };
}

export class MapPanel {
  /**
   * @param {import("./engine.js").Engine} engine
   * @param {object} map one of engine.maps
   * @param {object} parts what to show: picker (null, or layerPicker's spec without `current`), legend, info
   */
  constructor(engine, map, parts) {
    this.engine = engine;
    this.map = map;
    this.element = document.createElement("div");
    this.element.className = "map";
    if (parts.picker) this.element.appendChild(layerPicker({ ...parts.picker, current: mapEntry(engine, map) }));
    if (parts.legend) this.element.appendChild(legend(engine, map));
    this.info = parts.info ? infoLine(engine, map, !parts.picker) : null;
    if (this.info) this.element.appendChild(this.info.element);
  }

  /** Put the panel over its map: [left, top, width, height] in CSS pixels. */
  place([left, top, width, height]) {
    const style = this.element.style;
    style.left = `${left}px`;
    style.top = `${top}px`;
    style.width = `${width}px`;
    style.height = `${height}px`;
  }

  /** Show the cell size drawn at the middle of the view (null: unknown), when it is coarser than the data's. */
  showCells(drawnCell) {
    if (!this.info) return;
    const coarser = drawnCell !== null && drawnCell > this.info.dataCell * (1 + 1e-9);
    const text = this.info.name + (coarser ? `showing ${lengthText(drawnCell)} · ` : "") + this.info.cells;
    if (this.info.element.textContent !== text) this.info.element.textContent = text;
  }
}

/** A map's colour bar: the ramp with its low and high values and units, the classes, or the bands shown. */
function legend(engine, map) {
  const colour = map.colour;
  const layer = shownLayer(engine, map);
  const box = element("div", "legend panel");
  if (colour.view === VIEW_CLASSES) {
    for (const entry of colour.classes) {
      const name = layer.classes.find((each) => each.value === entry.value)?.name ?? String(entry.value);
      box.appendChild(swatchRow(`rgb(${entry.colour.map((value) => Math.round(value * 255)).join(",")})`, name));
    }
    return box;
  }
  if (colour.view === VIEW_RGB) {
    layer.views[colour.viewName].bands.forEach((name, index) => box.appendChild(swatchRow(RGB_TINTS[index], name)));
    return box;
  }
  const difference = colour.view === VIEW_DIFFERENCE;
  if (difference) box.appendChild(textElement("div", "name", colour.viewName));
  const bar = element("div", "ramp");
  bar.style.background = rampGradient(colour.ramp);
  const [low, high] = difference ? [-1, 1] : colour.ranges[0];
  const units = difference ? "" : layer.units || (colour.view === VIEW_HEIGHT ? "m" : "");
  const ends = element("div", "ends");
  ends.append(textElement("span", "low", rangeText(low)), textElement("span", "high", `${rangeText(high)}${units ? ` ${units}` : ""}`));
  box.append(bar, ends);
  return box;
}

/**
 * A map's line of text: its resolution (one cell size, or the colour's and the terrain's when they differ; "forced"
 * when set in code), led by the layer's name when no picker shows it. Returns {element, name, cells, dataCell}: the
 * cells drawn are put between the name and the cell sizes as the view changes.
 */
function infoLine(engine, map, withName) {
  const layer = shownLayer(engine, map);
  const dataCell = layer.levels[0].cell;
  const terrainCell = engine.ground?.levels[0].cell;
  const cells = [];
  if (terrainCell === undefined || Math.abs(dataCell - terrainCell) < 1e-9) cells.push(lengthText(dataCell));
  else cells.push(`colour ${lengthText(dataCell)}`, `terrain ${lengthText(terrainCell)}`);
  if (engine.options.resolution > 0) cells.push(`forced ${lengthText(engine.options.resolution)}`);
  const name = withName ? `${mapEntry(engine, map).text} · ` : "";
  const line = textElement("div", "info panel", name + cells.join(" · "));
  return { element: line, name, cells: cells.join(" · "), dataCell };
}

/** The layer a map's colours come from (the ground, when the map shows the terrain's own heights). */
function shownLayer(engine, map) {
  return map.colour.view === VIEW_HEIGHT ? engine.ground : map.layer;
}

function layerName(layer) {
  return `${layer.label || layer.name || layer.key}${layer.date ? ` · ${layer.date}` : ""}`;
}

function swatchRow(colour, name) {
  const row = element("div", "class");
  const swatch = element("span", "swatch");
  swatch.style.background = colour;
  row.append(swatch, document.createTextNode(name));
  return row;
}

function element(tag, className) {
  const made = document.createElement(tag);
  made.className = className;
  return made;
}

function textElement(tag, className, text) {
  const made = element(tag, className);
  made.textContent = text;
  return made;
}
