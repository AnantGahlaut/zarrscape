// Check the viewer's camera, patch choice and tile bookkeeping (camera.js, tiles.js, engine.js): pure maths, no
// browser. Run: node tests/viewer/check_selection.js
import { Camera, project } from "../../src/zarrscape/viewer/camera.js";
import { colourPlan } from "../../src/zarrscape/viewer/colours.js";
import { Engine } from "../../src/zarrscape/viewer/engine.js";
import { pythonText } from "../../src/zarrscape/viewer/format.js";
import { StoreReader } from "../../src/zarrscape/viewer/store.js";
import { TilePool } from "../../src/zarrscape/viewer/tilepool.js";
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
const whole = selectPatches({ patches: giant, camera, aspect: 1.5, heightPixels: 800, heightRange: [-500, 500] }).chosen;
expect(whole.length > 0 && whole.length <= 300, `the whole scene: ${whole.length} patches`);
expect(Math.max(...whole.map((patch) => patch.depth)) <= 6, "the whole scene is drawn coarse");

// a forced resolution: a 20 km view at 1 m cells is far too many tiles, so the nearest get them, within budget
const siteCamera = new Camera();
siteCamera.target = [500_000, 0, 500_000];
siteCamera.distance = 20_000;
siteCamera.pitch = 0.6;
const forced = selectPatches({ patches: giant, camera: siteCamera, aspect: 1.5, heightPixels: 800, heightRange: [-500, 500], forcedCell: 1.0, budget: 200 }).chosen;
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
const close = selectPatches({ patches: giant, camera, aspect: 1.5, heightPixels: 800, heightRange: [-0.5, 0.5] }).chosen;
const deepest = Math.max(...close.map((patch) => patch.depth));
expect(deepest === 19, `1 m above the ground, the finest patches are drawn (deepest ${deepest})`);
expect(close.length <= 300, `close up: ${close.length} patches, within the budget`);
// only patches near what the camera sees are chosen (the rest of the 1,000 km scene is left out)
const farthest = Math.max(...close.map((patch) => Math.hypot(...[0, 1].map((axis) => giant.bounds(patch)[axis] - 999_999.5))));
expect(farthest < 50, `close up, a chosen patch starts ${farthest.toFixed(0)} m from the camera's target`);

// with a small budget the blurriest patches are split first, and the budget holds
const few = selectPatches({ patches: giant, camera, aspect: 1.5, heightPixels: 800, heightRange: [-0.5, 0.5], budget: 40 }).chosen;
expect(few.length <= 40, `a budget of 40 patches holds (${few.length})`);

// hysteresis: backing away a little keeps the patches split in the last view; further out they are let go
{
  const view = (distance, heldSplits) => {
    camera.target = [500_000, 0, 500_000];
    camera.distance = distance;
    camera.pitch = 1.2;
    return selectPatches({ patches: giant, camera, aspect: 1.5, heightPixels: 800, heightRange: [-500, 500], budget: 100_000, heldSplits });
  };
  const keys = (selection) => selection.chosen.map((patch) => patch.key).sort().join(" ");
  const near = view(5000);
  expect(keys(view(5000, near.split)) === keys(near), "hysteresis: the same view chooses the same patches again");
  // (a wider view brings in new patches at its edges, so it is the splits that are compared)
  const kept = (selection) => [...near.split].filter((key) => selection.split.has(key)).length;
  const backed = view(6500, near.split);
  const backedFresh = view(6500);
  expect(kept(backed) === near.split.size && kept(backedFresh) < near.split.size,
    `hysteresis: 1.3 x further, ${kept(backed)} of ${near.split.size} splits kept (a fresh view: ${kept(backedFresh)})`);
  const far = view(12_500, near.split);
  expect(kept(far) < kept(backed), `hysteresis: 2.5 x further, held splits are let go (${kept(far)} of ${near.split.size} kept)`);
}

// with too small a budget, a tilted view spends it on the ground near the camera, not on slivers near the horizon:
// the patches covering the most of the picture end up sharper than the far ones
{
  camera.target = [500_000, 0, 500_000];
  camera.distance = 3000;
  camera.pitch = 0.3;
  const { chosen } = selectPatches({ patches: giant, camera, aspect: 1.5, heightPixels: 800, heightRange: [-500, 500], budget: 60 });
  const byDistance = [...chosen].sort((a, b) => a.distance - b.distance);
  const third = Math.max(1, Math.floor(byDistance.length / 3));
  const median = (patches) => patches.map((patch) => patch.error).sort((a, b) => a - b)[Math.floor(patches.length / 2)];
  const nearBlur = median(byDistance.slice(0, third));
  const farBlur = median(byDistance.slice(-third));
  expect(nearBlur * 2 < farBlur, `tilted, short budget: the near third's blur ${nearBlur.toFixed(2)} isn't well under the far third's ${farBlur.toFixed(2)} (points per cell)`);
}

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
  engine.tiles = new TilePool({ reader: null, renderer: { slots, upload() {} } });
  engine.camera = new Camera();
  engine.options = {};
  engine.ground = { key: "base", levels: halvings(baseShape, baseCell) };
  engine.groundSource = { id: "base#", layer: engine.ground, band: null };
  engine.maps = [{ colour: { sources: [{ id: "colour#", layer: colourLayer, band: null }] } }];
  engine.setupPatches();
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
  }).chosen;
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

// detail is chosen per screen point: the same patches whether the canvas is drawn at 2x (still) or 1.25x (moving)
{
  const shape = [20000, 20000];
  const engine = engineFor({ baseCell: 1, baseShape: shape, colourLayer: { key: "snow", levels: halvings(shape, 1) } });
  engine.selectionHeights = [0, 500];
  engine.camera.target = [10_000, 0, 10_000];
  engine.camera.distance = 2000;
  engine.camera.pitch = 0.6;
  const keysAt = (ratio) => {
    engine.maps[0].splits = new Set();
    engine.drawRatio = ratio;
    engine.rectangles = [[0, 0, Math.round(1536 * ratio), Math.round(864 * ratio)]];
    engine.choose();
    return engine.maps[0].chosen.map((patch) => patch.key).sort().join(" ");
  };
  const still = keysAt(2);
  expect(still.length > 0 && still === keysAt(1.25), "a moving camera (1.25 x pixels) chooses other patches than a still one (2 x)");
}

// levels 3/6/15/30/60/99 m on a 60 km site: a patch that would need over 2 x 2 tiles of a level is never "ready",
// so it never stands in (smeared) for its children while they load
{
  const shape = [20000, 20000];
  const engine = engineFor({ baseCell: 3, baseShape: shape, colourLayer: { key: "snow", levels: levelsOf(shape, [3, 6, 15, 30, 60, 99]) } });
  const map = engine.maps[0];
  for (const source of [map.colour.sources[0], engine.groundSource]) {
    for (const tile of engine.tilePlan(source, makePatch(0, 0, 0)).tiles) engine.tiles.onGpu.set(tile.key, { slot: 0, used: 0 });
  }
  expect(!engine.drawable(map, makePatch(0, 0, 0)), "60 km site: the whole-site patch needs over 2 x 2 tiles of 99 m");
  expect(!engine.ready(map, makePatch(0, 0, 0)), "60 km site: so it is never ready, even with some of its tiles held");
}

// the tile pool: a tile arriving twice (a cancelled request that finished anyway) keeps every slot accounted for;
// the tile unused longest makes room; a tile that arrived but is no longer wanted is dropped, and said so
{
  const dropped = [];
  const pool = new TilePool({ reader: null, renderer: { slots: 4, upload() {} }, onDrop: (key) => dropped.push(key) });
  const request = { source: { id: "colour#" } };
  const wanted = (...keys) => new Map(keys.map((key, priority) => [key, { request, priority }]));
  pool.wanted = wanted("t");
  pool.received("t", request, new Int16Array(65536));
  pool.upload();
  pool.received("t", request, new Int16Array(65536));
  pool.upload();
  const slotsHeld = () => new Set([...pool.onGpu.values()].map((entry) => entry.slot)).size;
  expect(pool.onGpu.size === 1, `a tile arriving twice is pooled once (${pool.onGpu.size})`);
  expect(slotsHeld() + pool.freeSlots.length === 4, `a tile arriving twice: ${slotsHeld() + pool.freeSlots.length} of 4 slots accounted for`);
  for (const [frame, key] of [[2, "a"], [3, "b"], [4, "c"]]) {
    pool.frame = frame;
    pool.wanted = wanted(key);
    pool.received(key, request, new Int16Array(65536));
    pool.upload();
  }
  pool.frame = 5;
  pool.wanted = wanted("d");
  pool.received("d", request, new Int16Array(65536));
  pool.received("e", request, new Int16Array(65536)); // came, but nobody wants it now
  pool.upload();
  expect(pool.onGpu.has("d") && !pool.onGpu.has("t"), `the tile unused longest makes room (${[...pool.onGpu.keys()]})`);
  expect(dropped.includes("t") && dropped.includes("e") && !pool.arrivals.has("e"), `dropped tiles are said so (${dropped})`);
  expect(slotsHeld() + pool.freeSlots.length === 4, "after making room, every slot is accounted for");
}

// a tile request that hangs is given up after the timeout and counts as a failure (tried again later)
{
  const hanging = {
    // a server that never answers: the request ends only when it is aborted, with the abort's reason
    tile: (level, row, col, band, signal) => new Promise((_, reject) => signal.addEventListener("abort", () => reject(signal.reason))),
  };
  let redraws = 0;
  const pool = new TilePool({ reader: hanging, renderer: { slots: 4, upload() {} }, requestTimeoutMs: 50, onChange: () => redraws++ });
  pool.update(new Map([["hung", { request: { level: {}, row: 0, col: 0, source: { band: null } }, priority: 0 }]]), 1);
  const startedLoading = pool.loading.has("hung");
  await new Promise((resolve) => setTimeout(resolve, 200));
  expect(startedLoading && !pool.loading.has("hung") && pool.failures.get("hung")?.count === 1,
    `a hung request: loading ${pool.loading.has("hung")}, failures ${JSON.stringify(pool.failures.get("hung"))}`);
  // a failure doesn't ask for a new frame (a page whose server is gone stays idle); closing stops its next tries
  expect(redraws === 0, `a failed tile asked for ${redraws} new frames`);
  pool.close();
  expect(pool.retries.size === 0 && pool.loading.size === 0, "closing the pool left tries or loads running");
}

// a tile tried again after failures counts as fetched once: only fresh fetches count towards "fetched over and over"
{
  let tries = 0;
  const flaky = {
    tile: async () => {
      tries += 1;
      if (tries <= 2) throw new Error("the server is busy");
      return new Int16Array(256 * 256);
    },
  };
  const pool = new TilePool({ reader: flaky, renderer: { slots: 4, upload() {} } });
  pool.update(new Map([["flaky", { request: { level: {}, row: 0, col: 0, source: { band: null } }, priority: 0 }]]), 1);
  for (let waited = 0; tries < 3 && waited < 5000; waited += 50) await new Promise((resolve) => setTimeout(resolve, 50));
  await new Promise((resolve) => setTimeout(resolve, 50));
  expect(tries === 3 && pool.mostFetches === 1, `a tile tried ${tries} times (2 failures) counts as ${pool.mostFetches} fetches, not 1`);
  pool.close();
}

// a tap sees the ground only where the ray comes down onto it: a ray that passes under the data's edge (where nothing
// is drawn) and runs on beneath the surface sees no ground, though the ground is above it there
{
  const block = (east) => (east >= 100 && east <= 200 ? 50 : null); // ground 50 m high from 100 to 200 m east
  const ray = (eye, direction) => {
    const length = Math.hypot(...direction);
    const stub = {
      extent: [300, 300],
      camera: {
        eye: () => eye,
        distance: 100,
        target: [150, 0, 150],
        pointOnPlane: () => [0, 0, 0],
      },
      viewRay: () => ({ direction: direction.map((part) => part / length), map: 0 }),
      groundY: (east) => block(east),
    };
    return Engine.prototype.pick.call(stub, 0, 0);
  };
  const beneath = ray([0, 20, 150], [1, 0, 0]); // level, 20 m up: under the block's edge
  expect(beneath && !beneath.onGround, `a ray under the data's edge counted as ground at ${JSON.stringify(beneath?.point)}`);
  const above = ray([0, 120, 150], [1, -0.4, 0]); // down onto the block from above: meets it at 175 m east
  expect(above?.onGround && Math.abs(above.point[0] - 175) < 0.01 && Math.abs(above.point[1] - 50) < 0.01,
    `a ray onto the ground from above: ${JSON.stringify(above)}`);
}

// a layer named without its date is its latest date, as zarrscape.view chooses it
{
  const reader = new StoreReader("http://example.org/site.zarr");
  reader.description = {
    layers: [
      { key: "base", name: "base", date: null },
      { key: "snow@2021-03-15", name: "snow", date: "2021-03-15" },
      { key: "snow@2021-01-15", name: "snow", date: "2021-01-15" },
      { key: "snow@2021-02-15", name: "snow", date: "2021-02-15" },
    ],
  };
  expect(reader.layer("snow").key === "snow@2021-03-15", `"snow" gave ${reader.layer("snow").key}, not its latest date`);
  expect(reader.layer("snow@2021-01-15").key === "snow@2021-01-15", "a full key gives that date");
  let unknown = null;
  try {
    reader.layer("snowfall");
  } catch (error) {
    unknown = error.message;
  }
  expect(unknown === "the store has no layer snowfall", `an unknown name: ${unknown}`);
}

// stored values are printed as Python (and numpy, for float32) prints them
{
  const vectors = [
  [0.0, "float64", "0.0"],
  [0.0, "float32", "0.0"],
  [-0.0, "float64", "-0.0"],
  [-0.0, "float32", "-0.0"],
  [1.0, "float64", "1.0"],
  [1.0, "float32", "1.0"],
  [2.0, "float64", "2.0"],
  [2.0, "float32", "2.0"],
  [0.1, "float64", "0.1"],
  [0.10000000149011612, "float32", "0.1"],
  [1e-05, "float64", "1e-05"],
  [9.999999747378752e-06, "float32", "1e-05"],
  [1.5e-05, "float64", "1.5e-05"],
  [1.4999999621068127e-05, "float32", "1.5e-05"],
  [0.0001, "float64", "0.0001"],
  [9.999999747378752e-05, "float32", "1e-04"],
  [0.00012345, "float64", "0.00012345"],
  [0.0001234499941347167, "float32", "0.00012345"],
  [1e+16, "float64", "1e+16"],
  [1.0000000272564224e+16, "float32", "1e+16"],
  [1.5e+16, "float64", "1.5e+16"],
  [1.5000000408846336e+16, "float32", "1.5e+16"],
  [123456789.0, "float64", "123456789.0"],
  [123456792.0, "float32", "1.2345679e+08"],
  [1000000000000000.0, "float64", "1000000000000000.0"],
  [999999986991104.0, "float32", "1e+15"],
  [9999000000000000.0, "float64", "9999000000000000.0"],
  [9998999545184256.0, "float32", "9.999e+15"],
  [-3.25, "float64", "-3.25"],
  [-3.25, "float32", "-3.25"],
  [1e-300, "float64", "1e-300"],
  [0.0, "float32", "0.0"],
  [5e-324, "float64", "5e-324"],
  [0.0, "float32", "0.0"],
  [1.7976931348623157e+308, "float64", "1.7976931348623157e+308"],
  [245803389779403.84, "float64", "245803389779403.84"],
  [245803394269184.0, "float32", "2.458034e+14"],
  [-2211253768264620.5, "float64", "-2211253768264620.5"],
  [-6062.4189453125, "float32", "-6062.419"],
  [898.4409533410522, "float64", "898.4409533410522"],
  [1795267472916480.0, "float32", "1.7952675e+15"],
  [670.6148272166868, "float64", "670.6148272166868"],
  [-1.3088962077745236e-05, "float32", "-1.3088962e-05"],
  [-0.8217251674553452, "float64", "-0.8217251674553452"],
  [7036440.0, "float32", "7.03644e+06"],
  [-602.6936048772891, "float64", "-602.6936048772891"],
  [-6385144805982208.0, "float32", "-6.385145e+15"],
  [7.117094458645925e-06, "float64", "7.117094458645925e-06"],
  [-0.0004593738995026797, "float32", "-0.0004593739"],
  [4.820524451282704, "float64", "4.820524451282704"],
  [-9264741.0, "float32", "-9.264741e+06"],
  [6.252759187043413e-05, "float64", "6.252759187043413e-05"],
  [-698306720169984.0, "float32", "-6.983067e+14"],
  [5835010120707.389, "float64", "5835010120707.389"],
  [-67764023296.0, "float32", "-6.7764023e+10"],
  [1372964029214.6694, "float64", "1372964029214.6694"],
  [-9.281076017941814e-06, "float32", "-9.281076e-06"],
  [-2.4826131233128534e+17, "float64", "-2.4826131233128534e+17"],
  [-0.009336688555777073, "float32", "-0.009336689"],
  [-6.769250519518872, "float64", "-6.769250519518872"],
  [1494401548288.0, "float32", "1.4944015e+12"],
  [55852.66304213887, "float64", "55852.66304213887"],
  [2.8098709137225342e-08, "float32", "2.809871e-08"],
  [250198545049676.66, "float64", "250198545049676.66"],
  [0.33259767293930054, "float32", "0.33259767"],
  [45604036818738.305, "float64", "45604036818738.305"],
  [71959633920.0, "float32", "7.195963e+10"],
  [-7800.575202365434, "float64", "-7800.575202365434"],
  [-597687168.0, "float32", "-5.976872e+08"],
  [5929444103991506.0, "float64", "5929444103991506.0"],
  [381220.9375, "float32", "381220.94"],
  [-45080188022254.8, "float64", "-45080188022254.8"],
  [-0.00021966615167912096, "float32", "-0.00021966615"],
  [3117458978.695988, "float64", "3117458978.695988"],
  [-61943373824.0, "float32", "-6.1943374e+10"],
  [-69608707178.09637, "float64", "-69608707178.09637"],
  [9757400118591488.0, "float32", "9.7574e+15"],
  [-2.3581304935187286, "float64", "-2.3581304935187286"],
  [827.1941528320312, "float32", "827.19415"],
  [1.9669073752691978e+17, "float64", "1.9669073752691978e+17"],
  [-9.701874137143706e+17, "float32", "-9.701874e+17"],
  [0.00770654829585222, "float64", "0.00770654829585222"],
  [1.1515812873840332, "float32", "1.1515813"],
  [832609409.396734, "float64", "832609409.396734"],
  [-0.0003964549978263676, "float32", "-0.000396455"],
  [-7.66245658068323e-05, "float64", "-7.66245658068323e-05"],
  [131253806301184.0, "float32", "1.3125381e+14"],
  [4.315851101322896, "float64", "4.315851101322896"],
  [-37074591744.0, "float32", "-3.707459e+10"],
  [1106032466857.5405, "float64", "1106032466857.5405"],
  [6886787072.0, "float32", "6.886787e+09"],
  [-186768.15771790544, "float64", "-186768.15771790544"],
  [-7.7025017738342285, "float32", "-7.702502"],
  [-0.0004884020047763289, "float64", "-0.0004884020047763289"],
  [-67365794480128.0, "float32", "-6.7365794e+13"],
  [0.47843388021896915, "float64", "0.47843388021896915"],
  [3.783765256044544e+16, "float32", "3.7837653e+16"],
  [726845387056.5685, "float64", "726845387056.5685"],
  [-7.050937966823767e-08, "float32", "-7.050938e-08"],
  [-5.973502700279571e-07, "float64", "-5.973502700279571e-07"],
  [-7.053577277815748e-09, "float32", "-7.0535773e-09"],
  [4321158033894099.0, "float64", "4321158033894099.0"],
  [66.80191802978516, "float32", "66.80192"],
  [-78155601.29791248, "float64", "-78155601.29791248"],
  [2.726643621997482e-08, "float32", "2.7266436e-08"],
  [-2.876147079197258e-06, "float64", "-2.876147079197258e-06"],
  [-0.0017405187245458364, "float32", "-0.0017405187"],
  [-4.10166611871354, "float64", "-4.10166611871354"],
  [770.5297241210938, "float32", "770.5297"],
  [3.1825966454947397e-07, "float64", "3.1825966454947397e-07"],
  [5.211532538851316e-09, "float32", "5.2115325e-09"],
  [5.540750513964721, "float64", "5.540750513964721"],
  [-705285370937344.0, "float32", "-7.052854e+14"],
  [-5.438681258253646e-09, "float64", "-5.438681258253646e-09"],
  [-49194692608.0, "float32", "-4.9194693e+10"],
  [-732429.6505156236, "float64", "-732429.6505156236"]
  ];
  const wrong = vectors.filter(([value, dtype, python]) => pythonText(value, dtype) !== python);
  expect(wrong.length === 0, `values printed unlike Python: ${JSON.stringify(wrong.slice(0, 3).map(([value, dtype, python]) => [value, dtype, python, pythonText(value, dtype)]))}`);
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

// slow frames (software rendering) leave the tiles time to load: 8 s frames wait 30 s while tiles load, none once they
// are all in; quick frames hardly wait
{
  const due = (frameCost, since, busy, tilesChanged = true) =>
    Engine.prototype.arrivalsDue.call({ frameCost, tilesChanged, lastFrameAt: 0, tiles: { busy } }, since);
  expect(!due(8000, 10000, true), "slow frames: drawn again 10 s after an 8 s frame, while tiles load");
  expect(due(8000, 30000, true), "slow frames: arrived tiles not drawn after 30 s");
  expect(due(8000, 1, false), "slow frames: not drawn at once though every tile is in");
  expect(due(16, 64, true) && !due(16, 60, true), "quick frames: arrived tiles wait four frames while others load");
  expect(!due(16, 1000, false, false), "drawn though no tile came");
}

if (problems.length) {
  console.error("check_selection FAILED:\n" + problems.join("\n"));
  process.exit(1);
}
console.log(`check_selection: all good (whole scene ${whole.length} patches; 1 m close-up ${close.length} patches down to depth ${deepest}; 1 cm cells ${apartPixels.toFixed(1)} px apart)`);
