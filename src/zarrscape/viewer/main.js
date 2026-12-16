// The viewer page: read the options from the address, open the store, draw, and let the camera move.
// Options (all optional except store): store; layer (once per linked map, up to 4); shading (soft, strong, flat,
// sun); sun ("direction,height" in degrees); light (0 to 1); exaggeration (a number); resolution (a forced cell
// size, metres); detail (1: about one data cell per pixel; 2 finer, 0.5 coarser); tiles (how many the GPU holds);
// menu (0 hides each map's layer name and drop-down); legend, info, scale, north (0 hides them); stats (1 shows
// frame times); checks (1 keeps the drawn picture readable, for the headless checks).

import { Engine } from "./engine.js";
import { attachControls } from "./input.js";
import { Overlay } from "./overlay.js";

const options = readOptions(new URLSearchParams(location.search));

// tell zarrscape this page is open: it stops its local server once every viewer page is closed
if (["127.0.0.1", "localhost"].includes(location.hostname)) {
  new EventSource("/_zarrscape/presence");
}

async function start() {
  const canvas = document.getElementById("view");
  const engine = new Engine(canvas, options);
  window.__zarrscape = engine; // the headless checks read the engine's stats and move its camera
  await engine.open();
  document.title = `${engine.description.title || "store"} · zarrscape`;
  const overlay = new Overlay(document.body, engine, options);
  window.__zarrscapeOverlay = overlay; // the headless checks use it too
  attachControls(canvas, engine, { tap: (x, y) => overlay.tap(x, y) });
  canvas.addEventListener("webglcontextlost", (event) => {
    event.preventDefault();
    showError(new Error("the graphics card was reset; reload the page to draw again"));
  });
  const frame = () => {
    try {
      if (engine.render()) {
        overlay.update();
        document.body.dataset.drawn = "true";
      }
      if (engine.stats.ready) document.body.dataset.ready = "true";
      if (options.stats) showStats(engine);
    } catch (error) {
      showError(error);
      return;
    }
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
  window.addEventListener("resize", () => {
    engine.dirty = true;
    overlay.place();
  });
}

function readOptions(query) {
  const number = (name) => (query.has(name) && !Number.isNaN(Number(query.get(name))) ? Number(query.get(name)) : undefined);
  const shown = (name) => query.get(name) !== "0";
  const sun = query.get("sun");
  return {
    store: query.get("store"),
    layers: query.getAll("layer").filter(Boolean),
    shading: query.get("shading") || "soft",
    sun: sun ? sun.split(",").map(Number) : undefined,
    light: number("light"),
    exaggeration: number("exaggeration") ?? "auto",
    resolution: number("resolution"),
    pixelsPerCell: number("detail") > 0 ? 1 / number("detail") : 1, // detail 2: cells half a pixel wide
    pool: number("tiles"),
    menu: query.has("menu") ? query.get("menu") === "1" : null,
    legend: shown("legend"),
    info: shown("info"),
    scale: shown("scale"),
    north: shown("north"),
    stats: query.get("stats") === "1",
    checks: query.get("checks") === "1",
  };
}

function showStats(engine) {
  const box = document.getElementById("stats");
  const frames = engine.stats.frames.slice(-60);
  const average = frames.reduce((sum, frame) => sum + frame.ms, 0) / Math.max(frames.length, 1);
  box.hidden = false;
  box.textContent = `${engine.stats.drawn} patches · depth ${engine.stats.deepest} · ${engine.stats.slotsUsed}/${engine.stats.slotsMax} tiles · ${average.toFixed(1)} ms`;
}

function showError(error) {
  console.error(error);
  const box = document.getElementById("error");
  box.hidden = false;
  box.textContent = String(error.message || error);
  document.body.dataset.error = box.textContent;
}

if (!options.store) {
  showError(new Error("no store given: open this page as …/?store=<the store's address>"));
} else {
  start().catch(showError);
}
