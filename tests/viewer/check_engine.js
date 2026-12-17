// The viewer engine's headless check: in Chrome, zoom from the whole 1,000 km giant scene down to
// its 1 cm cells along a scripted camera path, and the same on the synthetic site. Passes when the finest level is
// drawn at the end, the picture is covered, no frame takes over 100 ms after the first second (drawing and the gaps
// between frames, asserted on a real GPU; reported only under software rendering, as on CI machines, where the CPU
// does the GPU's work), no tile is fetched over and over, there are no
// errors, and the precision probe passes: on the GPU, the 2 cm line where two 1 cm tiles meet at the far corner of
// the scene is drawn exactly where it is, with the tile's own colour 5 cm away, the same in two frames (skipped under
// software rendering, which has no graphics card to check; there, tiles that pass the request time limit while a
// slow frame holds the page up are reported, not counted as errors).
// Run: node tests/viewer/check_engine.js
// On a store of one's own: STORE=path/to/store.zarr node tests/viewer/check_engine.js (the camera path from the whole
// store down to its finest layer's cells, near its middle; the same limits, without the giant scene's probe)
import { finish, openPage, PAGE_HELPERS, startChrome, startServers } from "./helpers.js";

// runs in the page: the scripted camera path and what is measured along it
const CAMERA_PATH = `async (spec) => {
  ${PAGE_HELPERS}
  const engine = await waitEngine();
  const camera = engine.camera;
  const wholeReady = await waitReady(engine, 60000);
  const wholePatches = engine.stats.drawn;
  const wholeCovered = coverage((await picture(engine)).data);
  const startedAt = performance.now();
  // from the whole view down to the finest cells, towards a point near the far corner
  const target = spec.target;
  camera.target = [target[0], engine.groundY(target[0], target[1]) ?? camera.target[1], target[1]];
  camera.pitch = 1.0;
  const from = camera.distance;
  const to = spec.finalDistance;
  const gaps = [];
  let last = performance.now();
  for (let step = 0; step <= spec.steps; step++) {
    camera.distance = from * (to / from) ** (step / spec.steps);
    camera.yaw += 0.004;
    camera.target[1] = engine.groundY(target[0], target[1]) ?? camera.target[1]; // the path follows the ground
    engine.moved();
    await nextFrame();
    const now = performance.now();
    gaps.push(now - last);
    last = now;
  }
  // as finer ground arrives, the path settles on it (a few rounds); being ready at the end is what counts. Drawing in
  // software (CI machines) holds the page up for a second or more a frame, so tiles take longer to come in there
  const slower = softwareRendering(engine) ? 3 : 1;
  let finalReady = await waitReady(engine, spec.closeWaitMs * slower);
  for (let round = 0; round < 4; round++) {
    const ground = engine.groundY(target[0], target[1]);
    if (ground === null || Math.abs(ground - camera.target[1]) <= spec.finalDistance * 0.01) break;
    camera.target[1] = ground;
    engine.moved();
    finalReady = await waitReady(engine, 60000 * slower);
  }
  // what was still pending, if it never finished
  const pending = {
    loading: engine.tiles.loading.size,
    queued: engine.tiles.arrivals.size,
    chosen: engine.stats.chosen,
    drawn: engine.stats.drawn,
    undrawable: engine.stats.undrawable,
    ...engine.tiles.pending(),
  };
  const closeCovered = coverage((await picture(engine)).data);
  const renderTimes = engine.stats.frames.filter((frame) => frame.at > startedAt + 1000).map((frame) => frame.ms);
  const laterGaps = gaps.slice(Math.ceil(gaps.length * 0.1));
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
    slotsUsed: engine.stats.slotsUsed,
    slotsMax: engine.stats.slotsMax,
    mostFetches: engine.stats.mostFetches,
    slowestRender: Math.max(...renderTimes),
    slowestFrameGap: Math.max(...laterGaps),
    medianFrameGap: [...gaps].sort((a, b) => a - b)[gaps.length >> 1],
    software: softwareRendering(engine),
    requests: engine.stats.requests,
    megabytes: engine.stats.bytes / 1e6,
    engineErrors: engine.stats.errors,
  };
}`;

// runs in the page: the giant scene's pattern layer (each tile's edge cells are -1, its inside its level, plus 0.5
// on every other tile) drawn flat at the far corner, 0.6 m away, looking straight down
const PRECISION_PROBE = `async () => {
  ${PAGE_HELPERS}
  const engine = await waitEngine();
  const camera = engine.camera;
  const tileMetres = 2.56; // 256 cells of 1 cm
  const line = Math.round(999_990 / tileMetres) * tileMetres; // where two tiles meet (the edge cells either side)
  const south = Math.floor(999_990 / tileMetres) * tileMetres + tileMetres / 2; // the middle of a tile's row
  camera.target = [line, 0, south];
  camera.yaw = 0;
  camera.pitch = 1.5;
  camera.distance = 0.6;
  const slower = softwareRendering(engine) ? 3 : 1; // see the camera path
  await waitReady(engine, 30000 * slower);
  camera.target[1] = engine.groundY(line, south) ?? camera.target[1];
  engine.moved();
  const ready = await waitReady(engine, 120000 * slower);
  const first = await picture(engine);
  const second = await picture(engine);
  let changed = 0;
  for (let index = 0; index < first.data.length; index++) if (first.data[index] !== second.data[index]) changed++;
  const range = engine.maps[0].colour.ranges[0];
  const colourOf = (value) => ramp(VIRIDIS, (value - range[0]) / (range[1] - range[0]));
  const y = engine.groundY(line, south);
  const onLine = engine.screenPoint([line, y, south]);
  const inside = engine.screenPoint([line + 0.05, engine.groundY(line + 0.05, south), south]);
  const cellPixels = Math.abs(engine.screenPoint([line + 0.01, y, south])[0] - onLine[0]);
  const lineColour = first.at(...onLine);
  const insideColour = first.at(...inside);
  return {
    ready,
    cell: engine.stats.cell,
    cellPixels,
    changed,
    lineColour,
    insideColour,
    lineRight: !differs(lineColour, colourOf(-1)),
    insideRight: !differs(insideColour, colourOf(0)) || !differs(insideColour, colourOf(0.5)),
  };
}`;

async function checkScene(chrome, name, url, spec, problems) {
  const page = await openPage(chrome.port, url);
  try {
    const result = await page.run(`async () => (${CAMERA_PATH})(${JSON.stringify(spec)})`);
    const report = `${name}: whole view ${result.wholePatches} patches, terrain on ${(result.wholeCovered * 100).toFixed(0)} % of the picture; ` +
      `close up ${(result.closeCovered * 100).toFixed(0)} %; at the end depth ${result.deepest}/${result.maxDepth}, ` +
      `${result.cell} m cells, ${result.drawn} patches; tiles in the pool ${result.slotsUsed}/${result.slotsMax} (fixed size); ` +
      `most fetches of one tile ${result.mostFetches}; slowest frame (drawing) ${result.slowestRender.toFixed(1)} ms; ` +
      `frame gaps: median ${result.medianFrameGap.toFixed(0)} ms, slowest ${result.slowestFrameGap.toFixed(0)} ms` +
      `${result.software ? " (software rendering: gaps reported, not checked)" : ""}; ` +
      `${result.requests} requests, ${result.megabytes.toFixed(1)} MB`;
    console.log(report);
    const fail = (message) => problems.push(`${name}: ${message}`);
    if (!result.wholeReady) fail("the whole view never finished loading");
    if (!result.finalReady) fail(`the close-up never finished loading (still pending: ${JSON.stringify(result.pending)})`);
    if (result.wholeCovered < spec.wholeCovered) fail(`the whole view covers ${(result.wholeCovered * 100).toFixed(0)} % of the picture`);
    if (result.closeCovered < 0.97) fail(`the close-up covers only ${(result.closeCovered * 100).toFixed(0)} % of the picture`);
    if (result.deepest !== result.maxDepth) fail(`the deepest patch drawn is ${result.deepest}, not the finest (${result.maxDepth})`);
    if (Math.abs(result.cell - spec.finestCell) > spec.finestCell * 1e-9) fail(`the drawn cells are ${result.cell} m, not ${spec.finestCell} m`);
    // a tile fetched over and over (hundreds of times) is a bug; a few repeats are tiles that left the view and came
    // back, more of them under software rendering, where the scripted zoom lasts minutes
    const mostFetchesAllowed = result.software ? 8 : 3;
    if (result.mostFetches > mostFetchesAllowed) fail(`one tile was fetched ${result.mostFetches} times (tiles are fetched over and over)`);
    if (!result.software && result.slowestRender > 100) fail(`a frame took ${result.slowestRender.toFixed(0)} ms to draw (over 100 ms)`);
    if (!result.software && result.slowestFrameGap > 100) fail(`frames came ${result.slowestFrameGap.toFixed(0)} ms apart (over 100 ms)`);
    // under software rendering a frame can hold the page up for seconds, so a tile now and then passes the request
    // time limit and is fetched again (reported; that everything loaded in the end is checked above)
    const timedOut = (message) => message.includes("took too long");
    const engineErrors = result.software ? result.engineErrors.filter((message) => !timedOut(message)) : result.engineErrors;
    if (result.software && engineErrors.length < result.engineErrors.length) {
      console.log(`${name}: ${result.engineErrors.length - engineErrors.length} tiles passed the time limit and were fetched again (software rendering)`);
    }
    if (engineErrors.length) fail(`engine errors: ${engineErrors.slice(0, 3).join(" | ")}`);
    if (page.errors.length) fail(`console errors: ${page.errors.slice(0, 3).join(" | ")}`);
    // a 404 may only ever be a shard (a missing shard means no data), never the page, its code or a description
    const notShards = page.missing.filter((url) => !/\/c\/(\d+\/)+\d+(\?|$)/.test(url));
    if (notShards.length) fail(`missing files that aren't shards: ${notShards.slice(0, 3).join(" | ")}`);
    return result;
  } finally {
    page.close();
  }
}

async function checkPrecision(chrome, url, problems) {
  const page = await openPage(chrome.port, `${url}&layer=pattern&shading=flat`);
  try {
    const result = await page.run(PRECISION_PROBE);
    console.log(
      `precision probe: ${result.cell} m cells, 1 cell = ${result.cellPixels.toFixed(1)} px; the tiles' 2 cm line ` +
        `${JSON.stringify(result.lineColour)}, 5 cm inside ${JSON.stringify(result.insideColour)}; ` +
        `${result.changed} bytes changed between two identical frames`,
    );
    const fail = (message) => problems.push(`precision probe: ${message}`);
    if (!result.ready) fail("the far corner never finished loading");
    if (Math.abs(result.cell - 0.01) > 1e-12) fail(`drawn at ${result.cell} m, not 1 cm`);
    if (result.cellPixels < 1) fail(`a 1 cm cell is ${result.cellPixels.toFixed(2)} px wide (under 1)`);
    if (!result.lineRight) fail(`the line where two tiles meet isn't drawn where it is (${JSON.stringify(result.lineColour)})`);
    if (!result.insideRight) fail(`5 cm inside the tile the colour is wrong (${JSON.stringify(result.insideColour)})`);
    if (result.changed) fail(`two identical frames differ in ${result.changed} bytes (jitter)`);
    if (page.errors.length) fail(`console errors: ${page.errors.slice(0, 3).join(" | ")}`);
  } finally {
    page.close();
  }
}

async function checkGivenStore(path) {
  const servers = await startServers(["--store", path]);
  const chrome = await startChrome();
  const problems = [];
  const given = servers.given;
  try {
    await checkScene(chrome, `${path} (${given.layer})`, `${servers.views.given}&layer=${encodeURIComponent(given.layer)}`, {
      target: given.target,
      finalDistance: given.cell * 30,
      finestCell: given.cell,
      steps: 120,
      wholeCovered: 0.1,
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
  finish(`check_engine: all good on ${path}`);
}

async function main() {
  if (process.env.STORE) return checkGivenStore(process.env.STORE);
  const servers = await startServers(["--synthetic"]);
  const chrome = await startChrome();
  const problems = [];
  try {
    const giant = await checkScene(chrome, "giant scene", servers.views.giant, {
      target: [999_990.0, 999_990.0],
      finalDistance: 0.6,
      finestCell: 0.01,
      steps: 240,
      wholeCovered: 0.2,
      closeWaitMs: 300000,
    }, problems);
    // the probe checks the graphics card's precision at 1 cm cells: without one (software rendering) it means nothing
    if (giant.software) console.log("precision probe: skipped (software rendering; it checks a graphics card)");
    else await checkPrecision(chrome, servers.views.giant, problems);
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
  finish("check_engine: all good");
}

main().catch((error) => {
  console.error("check_engine FAILED:", error);
  process.exit(1);
});
