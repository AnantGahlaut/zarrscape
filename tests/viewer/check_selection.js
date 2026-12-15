// Check the viewer's camera and patch choice (src/zarrscape/viewer/camera.js and tiles.js): pure maths, no browser.
// Run: node tests/viewer/check_selection.js
import { Camera, project } from "../../src/zarrscape/viewer/camera.js";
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
const giant = new Patches({ extentEast: 1e6, extentSouth: 1e6, baseCell: 0.01, finestCell: 0.01, coarsestCell: 0.01 * 2 ** 19 });
expect(giant.maxDepth === 19, `the deepest patch is at depth 19 (got ${giant.maxDepth})`);
expect(giant.minDepth === 0, `no patch needs splitting just to fit the tiles (min depth ${giant.minDepth})`);
expect(Math.abs(giant.cell(19) - 0.01) < 1e-12, "depth-19 patches are drawn at 1 cm");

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
const forced = selectPatches({ patches: giant, camera: siteCamera, aspect: 1.5, heightPixels: 800, heightRange: [-500, 500], forcedCell: 1.0, maxPatches: 200 });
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
const few = selectPatches({ patches: giant, camera, aspect: 1.5, heightPixels: 800, heightRange: [-0.5, 0.5], maxPatches: 40 });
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

if (problems.length) {
  console.error("check_selection FAILED:\n" + problems.join("\n"));
  process.exit(1);
}
console.log(`check_selection: all good (whole scene ${whole.length} patches; 1 m close-up ${close.length} patches down to depth ${deepest}; 1 cm cells ${apartPixels.toFixed(1)} px apart)`);
