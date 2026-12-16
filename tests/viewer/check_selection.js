// Check the viewer's camera, patch choice and tile bookkeeping (camera.js, tiles.js, engine.js): pure maths, no
// browser. Run: node tests/viewer/check_selection.js
import { Camera, project } from "../../src/zarrscape/viewer/camera.js";
import { colourPlan, Engine } from "../../src/zarrscape/viewer/engine.js";
import { chooseLevel, drawablePatches, makePatch, Patches, selectPatches, tilesCovering } from "../../src/zarrscape/viewer/tiles.js";

const problems = [];
function expect(condition, message) {
  if (!condition) problems.push(message);
}

// ---- which level of a layer a patch uses
const doubling = [1, 2, 4, 8].map((cell) => ({ cell }));
const explicit = [3, 6, 15, 30, 60, 99].map((cell) => ({ cell }));
expect(chooseLevel(doubling, 1) === 0, "a 1 m patch uses the 1 m level");
expect(chooseLevel(doubling, 2) === 1, "a 2 m patch uses the 2 m level");
expect(chooseLevel(doubling, 3) === 2, "a 3 m patch uses the next coarser level (4 m)");
expect(chooseLevel(doubling, 0.25) === 0, "a patch finer than the data uses level 0");
expect(chooseLevel(doubling, 64) === 3, "a patch coarser than the data uses the coarsest level");
expect(chooseLevel(explicit, 12) === 2, "explicit levels: a 12 m patch uses 15 m");
expect(chooseLevel(explicit, 100) === 5, "explicit levels: beyond the coarsest uses the coarsest");

// ---- the tiles under an area
const level = { cell: 10, shape: [700, 600] }; // 3 x 3 tiles of 2,560 m
let covered = tilesCovering(level, 0, 0, 2560, 2560);
expect(JSON.stringify(covered) === JSON.stringify({ row0: 0, row1: 0, col0: 0, col1: 0 }), `one aligned tile: ${JSON.stringify(covered)}`);
covered = tilesCovering(level, 2000, 2000, 4000, 4000);
expect(JSON.stringify(covered) === JSON.stringify({ row0: 0, row1: 1, col0: 0, col1: 1 }), `straddling: ${JSON.stringify(covered)}`);
expect(tilesCovering(level, 9000, 0, 12000, 1000) === null, "beyond the level: no tiles");

// ---- the giant scene: 1,000 km at 1 cm, 20 levels
const giant = new Patches({ extentEast: 1e6, extentSouth: 1e6, baseCell: 0.01, finestCell: 0.01 });
expect(giant.maxDepth === 19, `the deepest patch is at depth 19 (got ${giant.maxDepth})`);
expect(Math.abs(giant.cell(19) - 0.01) < 1e-12, "depth-19 patches are drawn at 1 cm");

// ---- a patch lies in exactly one tile of its level (rounding never adds a second)
for (const scene of [
  { name: "giant 1 cm", baseCell: 0.01, extent: 1e6, levels: Array.from({ length: 20 }, (_, k) => 0.01 * 2 ** k) },
  { name: "3 m base", baseCell: 3, extent: 16545, levels: [3, 6, 12, 24, 48, 96] },
  { name: "0.1 m base", baseCell: 0.1, extent: 5000, levels: Array.from({ length: 9 }, (_, k) => 0.1 * 2 ** k) },
]) {
  const patches = new Patches({ extentEast: scene.extent, extentSouth: scene.extent, baseCell: scene.baseCell, finestCell: scene.baseCell });
  let straddling = 0;
  for (let depth = 0; depth <= patches.maxDepth; depth++) {
    const cell = patches.cell(depth);
    const levelIndex = chooseLevel(scene.levels.map((levelCell) => ({ cell: levelCell })), cell);
    if (scene.levels[levelIndex] < cell * (1 - 1e-9)) continue; // coarser than the data: may need 2 x 2
    const level = { cell: scene.levels[levelIndex], shape: [1e12, 1e12] };
    const step = Math.max(1, Math.floor(2 ** depth / 4000));
    for (let col = 0; col < 2 ** depth; col += step) {
      const [east0, south0, east1, south1] = patches.bounds(makePatch(depth, col, col));
      if (east0 >= scene.extent) break;
      const covered = tilesCovering(level, east0, south0, east1, south1);
      if (covered.col1 !== covered.col0 || covered.row1 !== covered.row0) straddling++;
    }
  }
  expect(straddling === 0, `${scene.name}: ${straddling} patches straddle two tiles through rounding`);
}

const camera = new Camera();
camera.frame(1e6, 1e6, 0);
const whole = selectPatches({ patches: giant, camera, aspect: 1.5, heightPixels: 800, heightRange: [-500, 500] });
expect(whole.length > 0 && whole.length <= 300, `the whole scene: ${whole.length} patches`);
expect(Math.max(...whole.map((patch) => patch.depth)) <= 6, "the whole scene is drawn coarse");

// a forced resolution: a 20 km view at 1 m cells is far too many tiles, so the nearest get them, within budget
const siteCamera = new Camera();
siteCamera.target = [500_000, 0, 500_000];
siteCamera.distance = 20_000;
siteCamera.pitch = 0.6;
const forced = selectPatches({ patches: giant, camera: siteCamera, aspect: 1.5, heightPixels: 800, heightRange: [-500, 500], forcedCell: 1.0, budget: 200 });
const forcedDepth = 13; // the first depth whose cells are 1 m or finer (0.64 m)
const nearest = forced.reduce((best, patch) => (patch.distance < best.distance ? patch : best));
expect(forced.length <= 200, `forced: the budget holds (${forced.length} patches)`);
expect(nearest.depth === forcedDepth, `forced: the nearest patch is drawn at the forced cell size (depth ${nearest.depth})`);
expect(Math.min(...forced.map((patch) => patch.depth)) < forcedDepth, "forced: patches further away stay coarser");
expect(Math.max(...forced.map((patch) => patch.depth)) === forcedDepth, "forced: no patch goes finer than asked");

// right above a point at the far corner, 1 m away, looking down
camera.target = [999_999.5, 0, 999_999.5];
camera.distance = 1;
camera.pitch = 1.4;
const close = selectPatches({ patches: giant, camera, aspect: 1.5, heightPixels: 800, heightRange: [-0.5, 0.5] });
const deepest = Math.max(...close.map((patch) => patch.depth));
expect(deepest === 19, `1 m above the ground, the finest patches are drawn (deepest ${deepest})`);
expect(close.length <= 300, `close up: ${close.length} patches, within the budget`);
// none of them is behind the camera or outside the view
expect(close.every((patch) => patch.error > 0), "every chosen patch is in view");

// with a small budget the blurriest patches are split first, and the budget holds
const few = selectPatches({ patches: giant, camera, aspect: 1.5, heightPixels: 800, heightRange: [-0.5, 0.5], budget: 40 });
expect(few.length <= 40, `a budget of 40 patches holds (${few.length})`);

// ---- precision: two neighbouring 1 cm cells at the far corner stay apart on screen
camera.target = [999_990, 0, 999_990];
camera.distance = 0.2;
camera.pitch = 1.2;
const viewProjection = camera.viewProjection(1.5, 1e6);
const eye = camera.eye();
const cellA = project(viewProjection, [999_990.005 - eye[0], 0 - eye[1], 999_990.005 - eye[2]]);
const cellB = project(viewProjection, [999_990.015 - eye[0], 0 - eye[1], 999_990.005 - eye[2]]);
const apartPixels = Math.hypot((cellB[0] - cellA[0]) * 600, (cellB[1] - cellA[1]) * 400);
expect(apartPixels >= 1, `neighbouring 1 cm cells are ${apartPixels.toFixed(2)} pixels apart`);

// ---- moving the camera: the point being worked with stays put on the screen
{
  const where = (camera, point) => {
    const eye = camera.eye();
    return project(camera.viewProjection(1.5, 1e5), [point[0] - eye[0], point[1] - eye[1], point[2] - eye[2]]);
  };
  const near = (a, b, tolerance = 1e-9) => a && b && Math.abs(a[0] - b[0]) < tolerance && Math.abs(a[1] - b[1]) < tolerance;
  const hillside = [1200, 340, 900]; // a point of the ground away from the target
  const moving = new Camera();
  moving.target = [1000, 300, 1000];
  moving.distance = 800;
  moving.pitch = 0.5;
  moving.yaw = 0.7;
  // zooming towards a point keeps it under the cursor
  let before = where(moving, hillside);
  moving.zoom(0.5, hillside);
  expect(near(where(moving, hillside), before), "zooming towards a point keeps it at the same place on the screen");
  // turning around the vertical line through a point (two fingers twisting) keeps it there
  before = where(moving, hillside);
  moving.turnAround(hillside, 0.4);
  expect(near(where(moving, hillside), before), "twisting around a point keeps it at the same place on the screen");
  // pivoting at the ground in the middle of the view changes nothing on the screen
  const eyeBefore = moving.eye();
  const middle = moving.pointOnPlane(moving.ray(0, 0, 1.5), 310);
  const lookBefore = moving.axes().forward;
  moving.pivotAt(middle);
  const eyeAfter = moving.eye();
  expect(Math.hypot(...eyeAfter.map((value, axis) => value - eyeBefore[axis])) < 1e-6, "pivoting keeps the eye where it is");
  expect(Math.hypot(...moving.axes().forward.map((value, axis) => value - lookBefore[axis])) < 1e-9, "pivoting keeps the view's direction");
  expect(near(where(moving, middle), [0, 0, 0]), "the new pivot is in the middle of the view");
}

// the engine lifts the camera above the ground, but never moves its target onto the ground (that made it jump)
{
  const engine = Object.create(Engine.prototype);
  engine.camera = new Camera();
  engine.extent = [2000, 2000];
  engine.camera.target = [1000, 500, 1000];
  engine.camera.distance = 300;
  engine.camera.pitch = 0.6;
  let ground = 420; // the ground's height everywhere
  engine.groundY = () => ground;
  engine.keepAboveGround();
  expect(engine.camera.target[1] === 500, `the target stays where it is above the ground (now ${engine.camera.target[1]})`);
  ground = 700; // higher than the eye: the camera is lifted just above it
  engine.keepAboveGround();
  const eye = engine.camera.eye();
  expect(Math.abs(eye[1] - (700 + 300 * 0.05)) < 1e-9, `the eye is lifted just above the ground (at ${eye[1].toFixed(2)})`);
}

// ---- drawing what's ready: a patch, or its nearest ready ancestor, never both
const chosen = [makePatch(2, 0, 0), makePatch(2, 0, 1), makePatch(2, 1, 0), makePatch(2, 1, 1), makePatch(1, 0, 1)];
let drawn = drawablePatches(chosen, () => true);
expect(drawn.length === 5, `all ready: all 5 drawn (got ${drawn.map((p) => p.key)})`);
drawn = drawablePatches(chosen, (patch) => patch.key !== "2/1/1");
expect(
  JSON.stringify(drawn.map((p) => p.key).sort()) === JSON.stringify(["1/0/0", "1/0/1"]),
  `one not ready: its parent replaces all four (got ${drawn.map((p) => p.key)})`,
);
drawn = drawablePatches(chosen, (patch) => patch.depth === 2);
expect(drawn.length === 4 && drawn.every((p) => p.depth === 2), "the ready ones are drawn when nothing above them is");
drawn = drawablePatches(chosen, () => false);
expect(drawn.length === 0, "nothing ready: nothing drawn");

// ---- the engine's tile bookkeeping, on stores that once broke it (an engine without a browser: no canvas, no GPU)
function levelsOf(shape, cells) {
  return cells.map((cell, number) => ({
    path: `x/${number}`,
    cell,
    shape: [Math.ceil((shape[0] * cells[0]) / cell), Math.ceil((shape[1] * cells[0]) / cell)],
    tiles_per_shard: 4,
  }));
}
function halvings(shape, cell) {
  const levels = [];
  for (let size = shape, levelCell = cell; ; size = size.map((value) => Math.ceil(value / 2)), levelCell *= 2) {
    levels.push({ path: `h/${levels.length}`, cell: levelCell, shape: size, tiles_per_shard: 4 });
    if (Math.max(...size) <= 256) return levels;
  }
}
function engineFor({ baseCell, baseShape, colourLayer, slots = 512 }) {
  const engine = Object.create(Engine.prototype);
  engine.baseCell = baseCell;
  engine.extent = [baseShape[1] * baseCell, baseShape[0] * baseCell];
  engine.renderer = { slots, upload() {} };
  engine.camera = new Camera();
  engine.options = {};
  engine.ground = { key: "base", levels: halvings(baseShape, baseCell) };
  engine.groundSource = { id: "base#", layer: engine.ground, band: null };
  engine.maps = [{ colour: { sources: [{ id: "colour#", layer: colourLayer, band: null }] } }];
  engine.setupPatches();
  engine.pool = new Map();
  engine.empty = new Set();
  engine.freeSlots = Array.from({ length: slots }, (_, slot) => slots - 1 - slot);
  engine.groundTiles = new Map();
  engine.waiting = new Map();
  engine.frame = 1;
  return engine;
}
function choose(engine, camera) {
  const map = engine.maps[0];
  return selectPatches({
    patches: engine.patches,
    camera,
    aspect: 1.6,
    heightPixels: 800,
    heightRange: [-50, 1000],
    drawable: (patch) => engine.drawable(map, patch),
    cost: (patch) => engine.cost(map, patch),
    budget: engine.budget,
  });
}
function tilesWanted(engine, chosen) {
  const keys = new Set();
  for (const patch of chosen.filter((each) => each.drawable)) {
    for (const source of engine.sources(engine.maps[0])) {
      for (const tile of engine.tilePlan(source, patch)?.tiles ?? []) keys.add(tile.key);
    }
  }
  return keys;
}

// a layer with a single level on a 30 km site: the whole view stays within the tile budget (it once needed ~800)
{
  const shape = [10000, 10000];
  const engine = engineFor({ baseCell: 3, baseShape: shape, colourLayer: { key: "snow", levels: levelsOf(shape, [3]) } });
  const camera = new Camera();
  camera.frame(engine.extent[0], engine.extent[1], 0);
  const chosen = choose(engine, camera);
  const wanted = tilesWanted(engine, chosen);
  expect(wanted.size <= engine.budget, `single level, whole view: ${wanted.size} tiles wanted, over the budget of ${engine.budget}`);
  expect(chosen.some((patch) => !patch.drawable), "single level, whole view: the far patches can't be drawn (they stay empty)");
  camera.distance = 400;
  camera.pitch = 1.2;
  const close = choose(engine, camera);
  expect(close.every((patch) => patch.drawable), "single level, close up: every patch is drawn");
}

// a small fine layer inside a 100 km base: choosing the patches stays quick and small (it once took 182 ms)
{
  const baseShape = [10000, 10000]; // 100 km at 10 m
  const fine = { key: "lidar", levels: levelsOf([600, 600], [1, 2, 4]).map((level) => ({ ...level, shape: level.shape })) };
  const engine = engineFor({ baseCell: 10, baseShape, colourLayer: fine });
  const camera = new Camera();
  camera.frame(engine.extent[0], engine.extent[1], 0);
  const started = performance.now();
  const chosen = choose(engine, camera);
  const took = performance.now() - started;
  expect(took < 50, `fine layer in a 100 km base: choosing took ${took.toFixed(0)} ms`);
  expect(chosen.length < 400, `fine layer in a 100 km base: ${chosen.length} patches for the whole view`);
}

// levels 3/6/15/30/60/99 m on a 60 km site: a patch that would need over 2 x 2 tiles of a level is never "ready",
// so it never stands in (smeared) for its children while they load
{
  const shape = [20000, 20000];
  const engine = engineFor({ baseCell: 3, baseShape: shape, colourLayer: { key: "snow", levels: levelsOf(shape, [3, 6, 15, 30, 60, 99]) } });
  const map = engine.maps[0];
  for (const plan of [engine.tilePlan(map.colour.sources[0], makePatch(0, 0, 0))]) {
    for (const tile of plan.tiles) engine.pool.set(tile.key, { slot: 0, used: 0 });
  }
  for (const tile of engine.tilePlan(engine.groundSource, makePatch(0, 0, 0)).tiles) engine.pool.set(tile.key, { slot: 0, used: 0 });
  expect(!engine.drawable(map, makePatch(0, 0, 0)), "60 km site: the whole-site patch needs over 2 x 2 tiles of 99 m");
  expect(!engine.ready(map, makePatch(0, 0, 0)), "60 km site: so it is never ready, even with some of its tiles held");
}

// the same tile arriving twice (a cancelled request that finished anyway) keeps every slot accounted for
{
  const engine = engineFor({ baseCell: 1, baseShape: [512, 512], colourLayer: { key: "snow", levels: levelsOf([512, 512], [1]) }, slots: 4 });
  const request = { source: { id: "colour#" } };
  engine.wanted = new Map([["t", { request, priority: 0 }]]);
  engine.arrived("t", request, new Int16Array(65536));
  engine.uploadWaiting();
  engine.arrived("t", request, new Int16Array(65536));
  engine.uploadWaiting();
  const held = new Set([...engine.pool.values()].map((entry) => entry.slot));
  expect(engine.pool.size === 1, `a tile arriving twice is pooled once (${engine.pool.size})`);
  expect(held.size + engine.freeSlots.length === 4, `a tile arriving twice: ${held.size + engine.freeSlots.length} of 4 slots accounted for`);
}

// a band without a colour range (no valid data) gets one from its statistics, or 0 to 1
{
  const layer = {
    key: "img",
    levels: [],
    bands: [
      { name: "red", scale_factor: 1, add_offset: 0, range: [0, 1] },
      { name: "nir", scale_factor: 1, add_offset: 0, range: null, stats: null },
    ],
    views: { ndvi: { type: "normalized_difference", bands: ["nir", "red"] } },
  };
  let plan = null;
  try {
    plan = colourPlan(layer, null, { key: "base" });
  } catch (error) {
    expect(false, `a band without a range: ${error.message}`);
  }
  expect(plan && JSON.stringify(plan.ranges[0]) === "[0,1]", `a band without a range: ${JSON.stringify(plan?.ranges)}`);
  // and a view name may hold a colon
  const coloned = { ...layer, views: { "ratio: nir/red": { type: "normalized_difference", bands: ["nir", "red"] } } };
  expect(colourPlan(coloned, "ratio: nir/red", null).viewName === "ratio: nir/red", "a view name with a colon");
}

if (problems.length) {
  console.error("check_selection FAILED:\n" + problems.join("\n"));
  process.exit(1);
}
console.log(`check_selection: all good (whole scene ${whole.length} patches; 1 m close-up ${close.length} patches down to depth ${deepest}; 1 cm cells ${apartPixels.toFixed(1)} px apart)`);
