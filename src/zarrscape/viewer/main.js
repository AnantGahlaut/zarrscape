// The viewer page: read the options from the address, open the store, draw, and let the camera move.
// Options (all optional except store): store; layer (once per linked map, up to 4); shading (soft, strong, flat,
// sun); sun ("direction,height" in degrees); light (0 to 1); exaggeration (a number); resolution (a forced cell
// size, metres); detail (1: about one data cell per screen point; 2 finer, 0.5 coarser); tiles (how many the GPU holds);
// menu (0 hides each map's layer name and drop-down); legend, info, scale, north (0 hides them); stats (1 shows
// frame times); checks (1 keeps the drawn picture readable, for the headless checks).
// A published folder (zarrscape.publish) has no store in its address: zarrscape-page.json next to this page gives the
// store and options, and the address's own options override them.

import { Engine } from "./engine.js";
import { attachControls } from "./input.js";
import { Overlay } from "./overlay.js";

const PAGE_FILE = "zarrscape-page.json";

const address = new URLSearchParams(location.search);
const page = address.has("store") ? null : await publishedPage();
const options = readOptions(page ? withPageDefaults(page, address) : address);

// tell zarrscape's own server this page is open: it stops once every viewer page is closed (a published page, or
// any host without that server, has nothing to tell)
if (!page && ["127.0.0.1", "localhost"].includes(location.hostname)) {
  new EventSource("/_zarrscape/presence"); // another server answers 404, and the browser then stops asking
}

/** A published folder's page settings ({address: "store=...&layer=..."}), or null when there are none. */
async function publishedPage() {
  try {
    const response = await fetch(PAGE_FILE, { cache: "no-cache" });
    if (!response.ok) return null;
    const settings = await response.json();
    return typeof settings.address === "string" ? settings : null;
  } catch {
    return null;
  }
}

/** The published page's options, each replaced by the address's own when it has that option; the store resolved. */
function withPageDefaults(settings, own) {
  const merged = new URLSearchParams(settings.address);
  for (const name of new Set(own.keys())) {
    merged.delete(name);
    for (const value of own.getAll(name)) merged.append(name, value);
  }
  if (merged.has("store")) merged.set("store", new URL(merged.get("store"), location.href).href);
  return merged;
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
    pixelsPerCell: number("detail") > 0 ? 1 / number("detail") : 1, // detail 2: cells half a screen point wide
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
