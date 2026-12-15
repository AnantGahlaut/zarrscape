// The viewer engine's headless check (TASKS.md WP7): in Chrome, zoom from the whole 1,000 km giant scene down to
// its 1 cm cells along a scripted camera path, and the same on the synthetic site. Passes when the finest level is
// drawn at the end, no frame takes over 100 ms after the first second, the tile pool never overflows, there are no
// errors, and two neighbouring 1 cm cells at the far corner land at least a pixel apart, the same in every frame.
// Run: node tests/viewer/check_engine.js
import { openPage, startChrome, startServers } from "./helpers.js";

// runs in the page: the scripted camera path and what is measured along it
const CAMERA_PATH = async (spec) => {
  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const nextFrame = () => new Promise((resolve) => requestAnimationFrame(() => resolve()));
  for (let waited = 0; !(window.__zarrscape && window.__zarrscape.patches); waited += 50) {
    if (document.body.dataset.error) throw new Error(document.body.dataset.error);
    if (waited > 60000) throw new Error("the engine didn't open the store");
    await sleep(50);
  }
  const engine = window.__zarrscape;
  const camera = engine.camera;
  // wait for every tile to arrive (without forcing redraws: the engine draws when a tile comes)
  const waitReady = async (limitMs) => {
    const started = performance.now();
    engine.dirty = true;
    while (performance.now() - started < limitMs) {
      await sleep(100);
      if (engine.stats.ready) return true;
    }
    return false;
  };
  // the share of the picture that isn't background (read back from the drawing buffer)
  const covered = () => {
    const gl = engine.gl;
    const width = gl.drawingBufferWidth;
    const height = gl.drawingBufferHeight;
    const pixels = new Uint8Array(width * height * 4);
    gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
    let drawn = 0;
    let looked = 0;
    for (let index = 0; index < pixels.length; index += 4 * 97) {
      looked += 1;
      if (pixels[index] + pixels[index + 1] + pixels[index + 2] > 12) drawn += 1;
    }
    return drawn / looked;
  };
  const wholeReady = await waitReady(60000);
  const wholePatches = engine.stats.drawn;
  engine.dirty = true;
  await nextFrame();
  const wholeCovered = covered();
  const startedAt = performance.now();
  // from the whole view down to the finest cells, towards a point near the far corner
  const target = spec.target;
  camera.target = [target[0], engine.groundY(target[0], target[1]) ?? camera.target[1], target[1]];
  camera.pitch = 1.0;
  const from = camera.distance;
  const to = spec.finalDistance;
  let mostSlots = 0;
  const gaps = [];
  let last = performance.now();
  for (let step = 0; step <= spec.steps; step++) {
    camera.distance = from * (to / from) ** (step / spec.steps);
    camera.yaw += 0.004;
    engine.dirty = true;
    await nextFrame();
    const now = performance.now();
    gaps.push(now - last);
    last = now;
    mostSlots = Math.max(mostSlots, engine.stats.slotsUsed);
  }
  const finalReady = await waitReady(spec.closeWaitMs);
  // what was still pending, if it never finished
  const pending = {
    inFlight: engine.inFlight.size,
    chosen: engine.stats.chosen,
    drawn: engine.stats.drawn,
    waiting: [...engine.wanted.keys()].filter((key) => !engine.pool.has(key) && !engine.empty.has(key)).length,
    target: camera.target,
    distance: camera.distance,
  };
  engine.dirty = true;
  await nextFrame();
  const closeCovered = covered();
  mostSlots = Math.max(mostSlots, engine.stats.slotsUsed);
  // the precision probe: two neighbouring finest cells next to the target, projected in two frames
  const cell = spec.finestCell;
  const groundY = engine.groundY(target[0], target[1]) ?? camera.target[1];
  const probe = () => [
    engine.screenPoint([target[0] + cell / 2, groundY, target[1] + cell / 2]),
    engine.screenPoint([target[0] + (cell * 3) / 2, groundY, target[1] + cell / 2]),
  ];
  engine.dirty = true;
  await nextFrame();
  const first = probe();
  engine.dirty = true;
  await nextFrame();
  const second = probe();
  const renderTimes = engine.stats.frames.filter((frame) => frame.at > startedAt + 1000).map((frame) => frame.ms);
  return {
    wholeReady,
    pending,
    wholePatches,
    wholeCovered,
    closeCovered,
    finalReady,
    deepest: engine.stats.deepest,
    maxDepth: engine.patches.maxDepth,
    cell: engine.stats.cell,
    drawn: engine.stats.drawn,
    mostSlots,
    slotsMax: engine.stats.slotsMax,
    slowestRender: Math.max(...renderTimes),
    slowestFrameGap: Math.max(...gaps.slice(Math.ceil(gaps.length * 0.1))),
    medianFrameGap: gaps.sort((a, b) => a - b)[gaps.length >> 1],
    apart: first[0] && first[1] ? Math.hypot(first[1][0] - first[0][0], first[1][1] - first[0][1]) : 0,
    steady: JSON.stringify(first) === JSON.stringify(second),
    requests: engine.stats.requests,
    megabytes: engine.stats.bytes / 1e6,
    engineErrors: engine.stats.errors,
  };
};

async function checkScene(chrome, name, url, spec, problems) {
  const page = await openPage(chrome.port, url);
  try {
    const result = await page.run(`async () => (${CAMERA_PATH})(${JSON.stringify(spec)})`);
    const report = `${name}: whole view ${result.wholePatches} patches, terrain on ${(result.wholeCovered * 100).toFixed(0)} % of the picture; ` +
      `close up ${(result.closeCovered * 100).toFixed(0)} %; at the end depth ${result.deepest}/${result.maxDepth}, ` +
      `${result.cell} m cells, ${result.drawn} patches; most tiles in the pool ${result.mostSlots}/${result.slotsMax}; ` +
      `slowest frame (drawing) ${result.slowestRender.toFixed(1)} ms; frame gaps: median ${result.medianFrameGap.toFixed(0)} ms, ` +
      `slowest ${result.slowestFrameGap.toFixed(0)} ms; 1-cell probe ${result.apart.toFixed(1)} px apart; ` +
      `${result.requests} requests, ${result.megabytes.toFixed(1)} MB`;
    console.log(report);
    const fail = (message) => problems.push(`${name}: ${message}`);
    if (!result.wholeReady) fail("the whole view never finished loading");
    if (!result.finalReady) fail(`the close-up never finished loading (still pending: ${JSON.stringify(result.pending)})`);
    if (result.wholeCovered < spec.wholeCovered) fail(`the whole view covers ${(result.wholeCovered * 100).toFixed(0)} % of the picture`);
    if (result.closeCovered < 0.97) fail(`the close-up covers only ${(result.closeCovered * 100).toFixed(0)} % of the picture`);
    if (result.deepest !== result.maxDepth) fail(`the deepest patch drawn is ${result.deepest}, not the finest (${result.maxDepth})`);
    if (Math.abs(result.cell - spec.finestCell) > spec.finestCell * 1e-9) fail(`the drawn cells are ${result.cell} m, not ${spec.finestCell} m`);
    if (result.mostSlots > result.slotsMax) fail(`the pool overflowed (${result.mostSlots} > ${result.slotsMax})`);
    if (result.slowestRender > 100) fail(`a frame took ${result.slowestRender.toFixed(0)} ms to draw (over 100 ms)`);
    if (result.apart < 1) fail(`neighbouring finest cells are ${result.apart.toFixed(2)} px apart (under 1)`);
    if (!result.steady) fail("the probe moved between two identical frames");
    if (result.engineErrors.length) fail(`engine errors: ${result.engineErrors.slice(0, 3).join(" | ")}`);
    if (page.errors.length) fail(`console errors: ${page.errors.slice(0, 3).join(" | ")}`);
    // a 404 may only ever be a shard (a missing shard means no data), never the page, its code or a description
    const notShards = page.missing.filter((url) => !/\/c\/(\d+\/)+\d+(\?|$)/.test(url));
    if (notShards.length) fail(`missing files that aren't shards: ${notShards.slice(0, 3).join(" | ")}`);
  } finally {
    page.close();
  }
}

async function main() {
  const servers = await startServers(["--synthetic"]);
  const chrome = await startChrome();
  const problems = [];
  try {
    await checkScene(chrome, "giant scene", servers.views.giant, {
      target: [999_990.0, 999_990.0],
      finalDistance: 0.6,
      finestCell: 0.01,
      steps: 240,
      wholeCovered: 0.2,
      closeWaitMs: 300000,
    }, problems);
    await checkScene(chrome, "synthetic site", servers.views.synthetic, {
      target: [2_000.0, 2_000.0],
      finalDistance: 60,
      finestCell: 2.0,
      steps: 120,
      wholeCovered: 0.2,
      closeWaitMs: 300000,
    }, problems);
  } finally {
    chrome.stop();
    servers.stop();
  }
  if (problems.length) {
    console.error("check_engine FAILED:\n" + problems.join("\n"));
    process.exit(1);
  }
  console.log("check_engine: all good");
}

main().catch((error) => {
  console.error("check_engine FAILED:", error);
  process.exit(1);
});
