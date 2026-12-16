// What is drawn over the picture (PLAN D34: minimal, set up in code). For each map: its layer's name (top-right; a
// click opens a drop-down to show another layer there, add one as a linked map, or close this map), a small colour
// bar (bottom-left) and its resolution (bottom-right: the data's, and the cells drawn at the middle of the view when
// a coarser level is shown there, as when zoomed out). For the whole screen: one north arrow and one scale bar
// (top-left). A tapped cell's value stays pinned to its place on the ground. Hidden keys: L (the drop-down of the
// map last touched), R (reset the view), F (full screen), + / - (height exaggeration), Esc (close what is open).

import { MAX_MAPS } from "./engine.js";
import { rampGradient } from "./ramps.js";
import { readout } from "./readout.js";
import { VIEW_CLASSES, VIEW_DIFFERENCE, VIEW_HEIGHT, VIEW_RGB } from "./render.js";

const SCALE_PIXELS = [60, 130]; // the scale bar's length on the screen stays in this range
const EXAGGERATION_STEP = 1.25;
const SPLIT_ICON =
  '<svg viewBox="0 0 16 16" width="13" height="13"><rect x="1.5" y="2.5" width="13" height="11" rx="1.5"/><line x1="8" y1="2.5" x2="8" y2="13.5"/></svg>';
const CLOSE_ICON = '<svg viewBox="0 0 16 16" width="11" height="11"><line x1="3" y1="3" x2="13" y2="13"/><line x1="13" y1="3" x2="3" y2="13"/></svg>';

/** Build the overlay for an engine; returns {update(), tap(x, y), rebuildMaps(), element}. */
export function createOverlay(root, engine, options) {
  const box = element("div", "overlay");
  root.appendChild(box);
  const compass = element("div", "compass panel");
  const arrow = element("div", "arrow");
  arrow.innerHTML = '<svg viewBox="0 0 24 24" width="22" height="22"><path d="M12 2 L17 20 L12 16 L7 20 Z"/></svg><span>N</span>';
  const scale = element("div", "scale");
  const scaleBar = element("div", "bar");
  const scaleText = element("span", "length");
  scale.append(scaleBar, scaleText);
  compass.append(arrow, scale);
  arrow.hidden = !options.north;
  scale.hidden = !options.scale;
  compass.hidden = !options.north && !options.scale;
  box.appendChild(compass);
  const label = element("div", "readout panel");
  label.hidden = true;
  box.appendChild(label);
  const entries = layerEntries(engine);
  const pickers = options.menu !== false; // each map's name and drop-down (on unless turned off in code)
  let mapBoxes = [];
  let layout = "";
  let openMenu = -1; // the map whose drop-down is open
  let pinned = null; // the tapped place: {point, map}

  /** Rebuild each map's name, colour bar and resolution (after a layer, a map or the layout changed). */
  function rebuildMaps() {
    for (const old of mapBoxes) old.remove();
    mapBoxes = engine.maps.map((map, index) => {
      const mapBox = element("div", "map");
      mapBox.dataset.map = String(index);
      if (pickers) mapBox.appendChild(picker(index));
      if (options.legend) mapBox.appendChild(legend(engine, map));
      if (options.info) mapBox.appendChild(infoLine(engine, map, !pickers));
      box.insertBefore(mapBox, compass);
      return mapBox;
    });
    if (openMenu >= engine.maps.length) openMenu = -1;
    if (pinned && pinned.map >= engine.maps.length) unpin();
    layout = "";
  }

  /** A map's layer name; a click opens its drop-down of every layer. */
  function picker(index) {
    const map = engine.maps[index];
    const holder = element("div", "picker");
    const name = element("button", "name panel");
    name.type = "button";
    const current = entries.find((entry) => entry.choice === map.choice);
    name.textContent = current ? current.text : map.choice;
    name.dataset.choice = map.choice;
    if (entries.length > 1 || engine.maps.length > 1) {
      name.appendChild(element("span", "caret"));
      name.addEventListener("click", (event) => {
        event.stopPropagation();
        engine.lastMap = index;
        toggleMenu(index);
      });
    }
    holder.appendChild(name);
    if (openMenu === index) holder.appendChild(menu(index));
    return holder;
  }

  /** The drop-down: every layer (show it here), a split icon for those not on screen (add a linked map), and an x on
   * this map's own layer to close the map (when 2 or more are shown). */
  function menu(index) {
    const map = engine.maps[index];
    const list = element("div", "menu panel");
    const shown = new Set(engine.maps.map((each) => each.choice));
    for (const entry of entries) {
      const row = element("div", "row");
      row.dataset.choice = entry.choice;
      const choose = element("button", "choose");
      choose.type = "button";
      choose.textContent = entry.text;
      if (entry.choice === map.choice) row.classList.add("chosen");
      choose.addEventListener("click", (event) => {
        event.stopPropagation();
        openMenu = -1;
        engine.setLayer(entry.choice, index);
        rebuildMaps();
      });
      row.appendChild(choose);
      if (entry.choice === map.choice && engine.maps.length > 1) {
        row.appendChild(iconButton("close", CLOSE_ICON, "close this map", () => {
          openMenu = -1;
          engine.removeMap(index);
          rebuildMaps();
        }));
      } else if (!shown.has(entry.choice) && engine.maps.length < MAX_MAPS) {
        row.appendChild(iconButton("split", SPLIT_ICON, "add as a linked map", () => {
          openMenu = -1;
          engine.addMap(entry.choice);
          rebuildMaps();
        }));
      }
      list.appendChild(row);
    }
    list.addEventListener("pointerdown", (event) => event.stopPropagation());
    list.addEventListener("wheel", (event) => event.stopPropagation(), { passive: true });
    return list;
  }

  function toggleMenu(index) {
    openMenu = openMenu === index ? -1 : index;
    rebuildMaps();
  }

  /** Place the map boxes and the pinned value, turn the north arrow and size the scale bar (every frame drawn). */
  function update() {
    const rectangles = engine.rectangles;
    if (!rectangles) return;
    const canvasBox = engine.canvas.getBoundingClientRect();
    const ratio = canvasBox.width / Math.max(engine.canvas.width, 1);
    const signature = JSON.stringify(rectangles) + canvasBox.width + "x" + canvasBox.height;
    if (signature !== layout) {
      layout = signature;
      rectangles.forEach(([left, bottom, width, height], index) => {
        const style = mapBoxes[index]?.style;
        if (!style) return;
        style.left = `${left * ratio}px`;
        style.top = `${(engine.canvas.height - bottom - height) * ratio}px`;
        style.width = `${width * ratio}px`;
        style.height = `${height * ratio}px`;
      });
    }
    if (pinned) {
      const at = engine.screenPoint(pinned.point, pinned.map);
      const rectangle = rectangles[pinned.map];
      const inside =
        at &&
        at[0] >= rectangle[0] * ratio &&
        at[0] <= (rectangle[0] + rectangle[2]) * ratio &&
        at[1] >= (engine.canvas.height - rectangle[1] - rectangle[3]) * ratio &&
        at[1] <= (engine.canvas.height - rectangle[1]) * ratio;
      label.hidden = !inside;
      if (inside) {
        label.style.left = `${at[0]}px`;
        label.style.top = `${at[1]}px`;
      }
    }
    const target = engine.camera.target;
    engine.maps.forEach((map, index) => {
      const info = mapBoxes[index]?.querySelector(".info");
      if (!info) return;
      const shown = shownCell(engine, map, target);
      const dataCell = (map.colour.view === VIEW_HEIGHT ? engine.ground : map.layer).levels[0].cell;
      const showing = shown !== null && shown > dataCell * (1 + 1e-9) ? `showing ${lengthText(shown)} · ` : "";
      const text = info.dataset.name + showing + info.dataset.cells;
      if (info.textContent !== text) info.textContent = text;
    });
    const centre = engine.screenPoint(target, 0);
    if (!centre) return;
    // north is towards smaller "south" (z); the arrow points where north lies on the screen
    const reach = engine.camera.distance * 0.05;
    const north = engine.screenPoint([target[0], target[1], target[2] - reach], 0);
    if (north) {
      const angle = Math.atan2(north[0] - centre[0], centre[1] - north[1]);
      arrow.firstChild.style.transform = `rotate(${angle}rad)`;
      arrow.dataset.angle = angle.toFixed(4);
    }
    // the scale: metres per pixel along the screen's horizontal at the middle of the view (like a web map's, exact
    // there; a tilted view shrinks towards the horizon)
    const right = engine.camera.axes().right;
    const level = Math.hypot(right[0], right[2]) || 1;
    const side = engine.screenPoint([target[0] + (right[0] / level) * reach, target[1], target[2] + (right[2] / level) * reach], 0);
    if (side) {
      const pixelsPerMetre = Math.hypot(side[0] - centre[0], side[1] - centre[1]) / reach;
      const length = roundLength(SCALE_PIXELS[0] / pixelsPerMetre, SCALE_PIXELS[1] / pixelsPerMetre);
      scaleBar.style.width = `${length * pixelsPerMetre}px`;
      scaleText.textContent = lengthText(length);
      scale.dataset.metres = String(length);
      scale.dataset.pixels = (length * pixelsPerMetre).toFixed(2);
    }
  }

  /** Show the value under a tap (CSS pixels from the canvas's top-left), pinned to that place on the ground. */
  async function tap(x, y) {
    if (openMenu >= 0) {
      openMenu = -1;
      rebuildMaps();
      return;
    }
    const hit = engine.pick(x, y);
    if (!hit?.onGround) {
      unpin();
      return;
    }
    const shown = await readout(engine, hit.map, hit.point);
    if (!shown) {
      unpin();
      return;
    }
    label.replaceChildren(
      ...[shown.title, ...shown.values, shown.place].map((text, index) => {
        const line = element("div", index === 0 ? "title" : index === shown.values.length + 1 ? "place" : "value");
        line.textContent = text;
        return line;
      }),
    );
    label.dataset.raw = JSON.stringify(shown.raw);
    pinned = { point: hit.point, map: hit.map };
    label.hidden = false;
    layout = "";
    update();
  }

  function unpin() {
    pinned = null;
    label.hidden = true;
  }

  window.addEventListener("keydown", (event) => {
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    const key = event.key.toLowerCase();
    if (key === "l" && pickers) {
      toggleMenu(Math.min(engine.lastMap, engine.maps.length - 1));
    } else if (key === "escape") {
      if (openMenu >= 0) toggleMenu(openMenu);
      else unpin();
    } else if (key === "r") {
      engine.resetView();
    } else if (key === "f") {
      if (document.fullscreenElement) document.exitFullscreen();
      else document.documentElement.requestFullscreen?.();
    } else if (key === "+" || key === "=") {
      engine.setExaggeration(engine.exaggeration * EXAGGERATION_STEP);
    } else if (key === "-" || key === "_") {
      engine.setExaggeration(engine.exaggeration / EXAGGERATION_STEP);
    }
  });

  rebuildMaps();
  return { update, tap, rebuildMaps, element: box };
}

/** Every choice of what to drape: each layer and date, each view of a band layer; the ground's own colours too. */
export function layerEntries(engine) {
  const entries = [];
  for (const layer of engine.description.layers) {
    const name = layer.label || layer.name || layer.key;
    const date = layer.date ? ` · ${layer.date}` : "";
    if (layer.bands) {
      const views = Object.keys(layer.views || {});
      for (const view of views.length ? views : layer.bands.map((band) => band.name)) {
        entries.push({ choice: `${layer.key}:${view}`, text: `${name}${date} · ${view}`, ground: false });
      }
    } else {
      entries.push({ choice: layer.key, text: `${name}${date}`, ground: layer.key === engine.ground?.key });
    }
  }
  return entries;
}

/** The cell size of a map's colours drawn under a point (the patch there and the level it uses), or null. */
function shownCell(engine, map, point) {
  const patch = map.drawn.find((each) => {
    const [east0, south0, east1, south1] = engine.patches.bounds(each);
    return point[0] >= east0 && point[0] < east1 && point[2] >= south0 && point[2] < south1;
  });
  const source = map.colour.sources[0] ?? engine.groundSource;
  if (!patch || !source || patch.groundOnly) return null;
  const plan = engine.tilePlan(source, patch);
  return plan ? plan.level.cell : null;
}

/** A map's colour bar: the ramp with its low and high values and units, the classes, or the bands shown. */
function legend(engine, map) {
  const colour = map.colour;
  const layer = colour.view === VIEW_HEIGHT ? engine.ground : map.layer;
  const box = element("div", "legend panel");
  if (colour.view === VIEW_CLASSES) {
    for (const entry of colour.classes) {
      const row = element("div", "class");
      const swatch = element("span", "swatch");
      swatch.style.background = `rgb(${entry.colour.map((value) => Math.round(value * 255)).join(",")})`;
      const name = layer.classes.find((each) => each.value === entry.value)?.name ?? String(entry.value);
      row.append(swatch, document.createTextNode(name));
      box.appendChild(row);
    }
    return box;
  }
  if (colour.view === VIEW_RGB) {
    const names = layer.views[colour.viewName].bands;
    ["#ff5a5a", "#5aff7a", "#5a9bff"].forEach((tint, index) => {
      const row = element("div", "class");
      const swatch = element("span", "swatch");
      swatch.style.background = tint;
      row.append(swatch, document.createTextNode(names[index]));
      box.appendChild(row);
    });
    return box;
  }
  const difference = colour.view === VIEW_DIFFERENCE;
  if (difference) box.appendChild(textElement("div", "name", colour.viewName));
  const bar = element("div", "ramp");
  bar.style.background = rampGradient(colour.ramp);
  const ends = element("div", "ends");
  const [low, high] = difference ? [-1, 1] : colour.ranges[0];
  const units = difference ? "" : layer.units || (colour.view === VIEW_HEIGHT ? "m" : "");
  ends.append(textElement("span", "low", numberText(low)), textElement("span", "high", `${numberText(high)}${units ? ` ${units}` : ""}`));
  box.append(bar, ends);
  return box;
}

/**
 * A map's line of text: its resolution (one cell size, or the colour's and the terrain's when they differ; "forced"
 * when set in code); with the layer, date and view first when no name is shown at the top.
 */
function infoLine(engine, map, withName) {
  const colour = map.colour;
  const layer = colour.view === VIEW_HEIGHT ? engine.ground : map.layer;
  const parts = [];
  if (withName) {
    parts.push(layer.label || layer.name || layer.key);
    if (layer.date) parts.push(layer.date);
    if (layer.bands && colour.viewName) parts.push(colour.viewName);
  }
  const colourCell = layer.levels[0].cell;
  const terrainCell = engine.ground?.levels[0].cell;
  if (terrainCell === undefined || Math.abs(colourCell - terrainCell) < 1e-9) parts.push(lengthText(colourCell));
  else parts.push(`colour ${lengthText(colourCell)}`, `terrain ${lengthText(terrainCell)}`);
  if (engine.options.resolution > 0) parts.push(`forced ${lengthText(engine.options.resolution)}`);
  const line = textElement("div", "info panel", parts.join(" · "));
  // the name part and the cells part, kept apart so the cells drawn can go between them as the view changes
  const named = withName ? parts.length - cellParts(engine, layer) : 0;
  line.dataset.name = named ? `${parts.slice(0, named).join(" · ")} · ` : "";
  line.dataset.cells = parts.slice(named).join(" · ");
  return line;
}

/** How many parts of a map's text describe its cell sizes (one, or colour and terrain), and a forced size. */
function cellParts(engine, layer) {
  const terrainCell = engine.ground?.levels[0].cell;
  const same = terrainCell === undefined || Math.abs(layer.levels[0].cell - terrainCell) < 1e-9;
  return (same ? 1 : 2) + (engine.options.resolution > 0 ? 1 : 0);
}

/** The longest round length (1, 2 or 5 times a power of ten metres) between two lengths. */
export function roundLength(shortest, longest) {
  let best = null;
  for (let power = Math.floor(Math.log10(shortest)) - 1; power <= Math.ceil(Math.log10(longest)); power++) {
    for (const lead of [1, 2, 5]) {
      const length = lead * 10 ** power;
      if (length >= shortest * (1 - 1e-9) && length <= longest * (1 + 1e-9)) best = length;
    }
  }
  return best ?? shortest;
}

/** A length as text: "1 cm", "50 cm", "3 m", "1.5 km". */
export function lengthText(metres) {
  const tidy = (value) => String(Number(value.toPrecision(3)));
  if (metres >= 1000) return `${tidy(metres / 1000)} km`;
  if (metres >= 1) return `${tidy(metres)} m`;
  if (metres >= 0.01) return `${tidy(metres * 100)} cm`;
  return `${tidy(metres * 1000)} mm`;
}

/** A legend number: three significant digits, no trailing zeros. */
function numberText(value) {
  if (value === 0) return "0";
  return String(Number(value.toPrecision(3)));
}

function iconButton(className, svg, title, action) {
  const button = element("button", `icon ${className}`);
  button.type = "button";
  button.title = title;
  button.innerHTML = svg;
  button.addEventListener("click", (event) => {
    event.stopPropagation();
    action();
  });
  return button;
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
