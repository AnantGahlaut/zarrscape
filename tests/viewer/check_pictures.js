// Check the viewer's pictures against stores whose every pixel is known (tests/viewer/serve_for_checks.py
// --pictures), in Chrome:
// - a tilted plane in one colour is shaded evenly: no lines along the patches' edges;
// - a hole in the terrain stays exactly that big: a hole between the mesh's points isn't drawn over, one on a mesh
//   point doesn't take whole triangles with it, and the ground beside them is shaded as the rest;
// - nothing hangs from the edge of the data (no walls or skirts below it), seen from outside at a low angle;
// - the patches join without seams: on hills (patches at one level, and at several), the colour changes across the
//   patches' edges no more than across lines 8 m inside them;
// - colours land where they belong and decode right, at several distances (so coarser levels too): one band, three
//   bands, a normalised difference (0 + 0 has no colour), classes; beyond a layer's data, the "no colour" grey;
// - a store without terrain (a flat map) is drawn flat, in its own colours;
// - a layer with one level, in a small tile pool: the whole view settles (the far part shows the terrain alone),
//   no tile is fetched over and over, and up close every pixel is drawn;
// - after 3 s of server errors at the start, the picture recovers fully.
// Run: node tests/viewer/check_pictures.js   (ONLY=edge,colours runs some parts: shading, holes, edge, seams,
// colours, flat, level, outage)
import { finish, openPage, PAGE_HELPERS, startChrome, startServers } from "./helpers.js";

// the camera looking straight down at a point from a distance
const LOOK_DOWN = `
  const lookDown = async (engine, east, south, distance) => {
    const camera = engine.camera;
    camera.target = [east, engine.groundY(east, south) ?? camera.target[1], south];
    camera.yaw = 0;
    camera.pitch = 1.5;
    camera.distance = distance;
    engine.moved();
    await waitReady(engine, 20000);
    camera.target[1] = engine.groundY(east, south) ?? camera.target[1];
    engine.moved();
    return waitReady(engine, 60000);
  };
`;

const EVEN_SHADING = `async () => {
  ${PAGE_HELPERS}
  ${LOOK_DOWN}
  const engine = await waitEngine();
  await waitReady(engine, 30000);
  const ready = await lookDown(engine, 1024, 1024, 275);
  const { data } = await picture(engine);
  const counts = new Map();
  for (let index = 0; index < data.length; index += 4) {
    if (data[index] + data[index + 1] + data[index + 2] <= 12) continue;
    const key = data[index] + "," + data[index + 1] + "," + data[index + 2];
    counts.set(key, (counts.get(key) || 0) + 1);
  }
  const usual = [...counts.entries()].sort((a, b) => b[1] - a[1])[0][0].split(",").map(Number);
  let terrain = 0;
  let odd = 0;
  for (let index = 0; index < data.length; index += 4) {
    if (data[index] + data[index + 1] + data[index + 2] <= 12) continue;
    terrain += 1;
    if (differs([data[index], data[index + 1], data[index + 2]], usual, 2)) odd += 1;
  }
  return { ready, patches: engine.stats.drawn, terrain, odd, usual };
}`;

const HOLES = `async () => {
  ${PAGE_HELPERS}
  ${LOOK_DOWN}
  const engine = await waitEngine();
  await waitReady(engine, 30000);
  const ready = await lookDown(engine, 1620, 1620, 275);
  const shot = await picture(engine);
  const usual = shot.at(...engine.screenPoint([1500, engine.groundY(1500, 1500), 1500]));
  const height = engine.groundY(1700, 1700);
  const a = engine.screenPoint([1700, height, 1700]);
  const b = engine.screenPoint([1701, height, 1700]);
  const cellPixels = Math.hypot(b[0] - a[0], b[1] - a[1]);
  // around each hole: black pixels (the hole) and wrongly shaded ones
  const look = (east, south, cells) => {
    const [x0, y0] = engine.screenPoint([east, engine.groundY(east - 4, south - 4), south]).map(Math.round);
    let black = 0;
    let odd = 0;
    const reach = Math.ceil(cellPixels * 6);
    for (let y = y0 - reach; y <= y0 + reach; y++) {
      for (let x = x0 - reach; x <= x0 + reach; x++) {
        const colour = shot.at(x, y);
        if (colour[0] + colour[1] + colour[2] <= 12) black += 1;
        else if (differs(colour, usual, 2)) odd += 1;
      }
    }
    return { black, odd, expected: cells * cellPixels * cellPixels };
  };
  return { ready, cellPixels, between: look(1602, 1602, 4), onPoint: look(1640.5, 1640.5, 1) };
}`;

// an island of data whose edge wobbles (serve_for_checks.py edge_store), seen from the south at a low angle: below
// the island's near edge there must be nothing
const EDGE = `async () => {
  ${PAGE_HELPERS}
  const engine = await waitEngine();
  await waitReady(engine, 30000);
  const camera = engine.camera;
  camera.target = [512, engine.groundY(512, 512) ?? camera.target[1], 512];
  camera.yaw = 0.3;
  camera.pitch = 0.3;
  camera.distance = 1500;
  engine.moved();
  const ready = await waitReady(engine, 60000);
  const shot = await picture(engine);
  const box = engine.canvas.getBoundingClientRect();
  // the lowest point of the island's edge on the screen, column by column (just inside the edge, on the ground)
  const lowest = new Array(Math.ceil(box.width)).fill(-1);
  for (let angle = 0; angle < 2 * Math.PI; angle += 0.0005) {
    const radius = 400 + 40 * Math.sin(5 * angle) - 1.5;
    const east = 512 + radius * Math.cos(angle);
    const south = 512 + radius * Math.sin(angle);
    const y = engine.groundY(east, south);
    if (y === null) continue;
    const point = engine.screenPoint([east, y, south]);
    if (!point) continue;
    const column = Math.round(point[0]);
    if (column >= 0 && column < lowest.length) lowest[column] = Math.max(lowest[column], point[1]);
  }
  let below = 0;
  let columns = 0;
  for (let column = 0; column < lowest.length; column++) {
    if (lowest[column] < 0) continue;
    columns += 1;
    for (let row = Math.ceil(lowest[column] + 3); row < box.height - 1; row++) {
      const colour = shot.at(column, row);
      if (colour[0] + colour[1] + colour[2] > 12) below += 1;
    }
  }
  return { ready, columns, below, covered: coverage(shot.data) };
}`;

// the colour change across the patches' edges (every 256 m) vs across lines 8 m inside them, seen from a camera; only
// where both pixels show the ground they were meant to (not where nearer terrain hides it)
const SEAMS = `async (view) => {
  ${PAGE_HELPERS}
  const engine = await waitEngine();
  await waitReady(engine, 30000);
  const camera = engine.camera;
  camera.target = [view.target[0], engine.groundY(view.target[0], view.target[1]) ?? camera.target[1], view.target[1]];
  camera.yaw = view.yaw;
  camera.pitch = view.pitch;
  camera.distance = view.distance;
  engine.moved();
  const ready = await waitReady(engine, 60000);
  const shot = await picture(engine);
  const box = engine.canvas.getBoundingClientRect();
  const inView = (point) => point && point[0] > 3 && point[1] > 3 && point[0] < box.width - 3 && point[1] < box.height - 3;
  // the colour change across a line at (east, south), going along normal, between points 1.5 px either side
  const across = (east, south, normal) => {
    const y = engine.groundY(east, south);
    if (y === null) return null;
    const centre = engine.screenPoint([east, y, south]);
    const ahead = engine.screenPoint([east + normal[0], y, south + normal[1]]);
    if (!inView(centre) || !ahead) return null;
    const pixelsPerMetre = Math.hypot(ahead[0] - centre[0], ahead[1] - centre[1]);
    if (pixelsPerMetre < 0.3) return null;
    const step = 1.5 / pixelsPerMetre;
    const sides = [-1, 1].map((sign) => {
      const sideEast = east + sign * step * normal[0];
      const sideSouth = south + sign * step * normal[1];
      const height = engine.groundY(sideEast, sideSouth);
      if (height === null) return null;
      const point = engine.screenPoint([sideEast, height, sideSouth]);
      // the pixel must show that ground, not nearer terrain hiding it (across such an edge two surfaces differ)
      const shown = point && engine.pick(...point);
      const apart = shown?.onGround ? Math.hypot(shown.point[0] - sideEast, shown.point[2] - sideSouth) : Infinity;
      return apart <= 2 * step ? point : null;
    });
    if (!sides.every(inView)) return null;
    const [a, b] = sides.map((point) => shot.at(...point));
    if (a[0] + a[1] + a[2] <= 12 || b[0] + b[1] + b[2] <= 12) return null;
    return Math.max(...a.map((value, channel) => Math.abs(value - b[channel])));
  };
  const edges = [];
  const inside = [];
  for (let line = 256; line < view.size; line += 256) {
    for (let along = 2; along < view.size; along += 2) {
      for (const [east, south, normal] of [[line, along, [1, 0]], [along, line, [0, 1]]]) {
        const onEdge = across(east, south, normal);
        const within = across(east + 8 * normal[0], south + 8 * normal[1], normal);
        if (onEdge === null || within === null) continue;
        edges.push(onEdge);
        inside.push(within);
      }
    }
  }
  const mean = (list) => list.reduce((sum, value) => sum + value, 0) / Math.max(list.length, 1);
  const depths = [...new Set(engine.maps[0].drawn.map((patch) => patch.depth))].sort();
  return {
    ready, depths, samples: edges.length, pixels: engine.canvas.clientWidth * engine.canvas.clientHeight,
    edgeMean: mean(edges), insideMean: mean(inside),
    edgeSharp: edges.filter((value) => value > 8).length, insideSharp: inside.filter((value) => value > 8).length,
    edgeWorst: Math.max(...edges), insideWorst: Math.max(...inside),
  };
}`;

const COLOURS = `async (layer, distances) => {
  ${PAGE_HELPERS}
  ${LOOK_DOWN}
  const engine = await waitEngine();
  await waitReady(engine, 30000);
  const classColours = { 10: [255, 0, 0], 11: [0, 255, 0], 12: [0, 0, 255], 13: [255, 255, 255] };
  // beyond the layer's 1,200 m, a coarser level's last cell may still reach (to 1,215 m at 27 m), and within the
  // margin (3 pixels) inside it a pixel may show the other side: not tested there
  const unsure = (east, south, margin) => {
    const near = (place) => place >= 1200 - margin && place < 1227;
    return near(east) || near(south);
  };
  const expected = (east, south) => {
    if (east >= 1200 || south >= 1200) return NO_COLOUR;
    const across = Math.floor(east / 81) % 2;
    const down = Math.floor(south / 81) % 2;
    if (layer === "stripes") return ramp(VIRIDIS, across);
    if (layer === "img") return [255 * across, 255 * down, 127.5];
    if (layer === "img:nd") return across + down === 0 ? NO_COLOUR : ramp(GREYS, ((across - down) / (across + down) + 1) / 2);
    return classColours[10 + across + 2 * down];
  };
  const results = [];
  for (const distance of distances) {
    const ready = await lookDown(engine, 600, 600, distance);
    const shot = await picture(engine);
    const box = engine.canvas.getBoundingClientRect();
    const metresPerPixel = (0.728 * distance) / box.height;
    const margin = Math.max(1.5, 3 * metresPerPixel);
    let tested = 0;
    let wrong = 0;
    const examples = [];
    // places across each 81 m stripe, all at least the margin (3 pixels) from its edges; in a small picture, where a
    // stripe is under 6 pixels wide, its middle alone (the farthest place from both edges)
    const spread = [margin, 13.5, 27, 40.5, 54, 67.5, 81 - margin].filter((offset) => offset >= margin && offset <= 81 - margin);
    const offsets = spread.length ? spread : [40.5];
    for (let k = 0; k < 18; k++) for (const along of offsets) {
      for (let j = 0; j < 18; j++) for (const down of offsets) {
        const east = 81 * k + along;
        const south = 81 * j + down;
        if (unsure(east, south, margin)) continue;
        const y = engine.groundY(east, south);
        if (y === null) continue;
        const point = engine.screenPoint([east, y, south]);
        if (!point || point[0] < 2 || point[1] < 2 || point[0] > box.width - 3 || point[1] > box.height - 3) continue;
        const got = shot.at(...point);
        const want = expected(east, south);
        tested += 1;
        if (differs(got, want)) {
          wrong += 1;
          if (examples.length < 3) examples.push({ east, south, got, want: want.map(Math.round) });
        }
      }
    }
    results.push({ distance, ready, cell: engine.stats.cell, size: [Math.round(box.width), Math.round(box.height)], tested, wrong, examples });
  }
  return results;
}`;

const FLAT_MAP = `async () => {
  ${PAGE_HELPERS}
  ${LOOK_DOWN}
  const engine = await waitEngine();
  await waitReady(engine, 30000);
  const ready = await lookDown(engine, 3000, 3000, 1500);
  const shot = await picture(engine);
  const box = engine.canvas.getBoundingClientRect();
  const range = engine.maps[0].colour.ranges[0];
  let tested = 0;
  let wrong = 0;
  const examples = [];
  for (let row = 200; row < 400; row += 7) {
    for (let col = 200; col < 400; col += 7) {
      const value = 1 + 0.8 * Math.sin(col / 40) * Math.cos(row / 30);
      const point = engine.screenPoint([(col + 0.5) * 10, 0, (row + 0.5) * 10]);
      if (!point || point[0] < 2 || point[1] < 2 || point[0] > box.width - 3 || point[1] > box.height - 3) continue;
      const got = shot.at(...point);
      const want = ramp(VIRIDIS, (value - range[0]) / (range[1] - range[0]));
      tested += 1;
      if (differs(got, want, 5)) {
        wrong += 1;
        if (examples.length < 3) examples.push({ row, col, got, want: want.map(Math.round) });
      }
    }
  }
  return { ready, ground: engine.ground, heights: engine.heightRange, cell: engine.stats.cell, tested, wrong, examples };
}`;

const ONE_LEVEL = `async () => {
  ${PAGE_HELPERS}
  ${LOOK_DOWN}
  const engine = await waitEngine();
  const wholeReady = await waitReady(engine, 30000);
  const requestsThen = engine.stats.requests;
  await sleep(4000);
  engine.dirty = true;
  await nextFrame();
  await sleep(1000);
  const requestsLater = engine.stats.requests;
  const wholeCovered = coverage((await picture(engine)).data);
  const groundOnly = engine.maps[0].chosen.filter((patch) => patch.groundOnly).length;
  const closeReady = await lookDown(engine, 1024, 1024, 200);
  const closeCovered = coverage((await picture(engine)).data);
  return {
    wholeReady, groundOnly, wholeCovered, closeReady, closeCovered, pool: engine.stats.slotsMax,
    requestsThen, requestsLater, mostFetches: engine.stats.mostFetches,
  };
}`;

const OUTAGE_BEFORE = `
  window.__failed = 0;
  const realFetch = window.fetch.bind(window);
  const startedAt = performance.now();
  window.fetch = (url, options = {}) => {
    if (String(url).includes("/c/") && performance.now() - startedAt < 3000) {
      window.__failed += 1;
      return Promise.resolve(new Response("busy", { status: 503 }));
    }
    return realFetch(url, options);
  };
`;

const SETTLED_PICTURE = `async (waitMs) => {
  ${PAGE_HELPERS}
  const engine = await waitEngine();
  await sleep(waitMs);
  const ready = await waitReady(engine, 60000);
  const covered = coverage((await picture(engine)).data);
  return { ready, covered, failed: window.__failed || 0, errors: engine.stats.errors.length };
}`;

async function inPage(chrome, url, source, args = [], options = {}) {
  const page = await openPage(chrome.port, url, options);
  try {
    const result = await page.run(`async () => (${source})(...${JSON.stringify(args)})`);
    return { result, errors: page.errors };
  } finally {
    page.close();
  }
}

async function main() {
  const servers = await startServers(["--pictures"]);
  const chrome = await startChrome();
  const problems = [];
  const fail = (message) => problems.push(message);
  const plane = servers.views.plane;
  const only = process.env.ONLY ? process.env.ONLY.split(",") : null;
  const want = (part) => only === null || only.includes(part);
  let result;
  let errors;
  try {
    // even shading on a plane
    if (want("shading")) {
    ({ result, errors } = await inPage(chrome, `${plane}&layer=flat&shading=soft`, EVEN_SHADING));
    console.log(`even shading: ${result.odd} of ${result.terrain} terrain pixels off the usual colour ${JSON.stringify(result.usual)} (${result.patches} patches)`);
    if (!result.ready) fail("even shading: never finished loading");
    if (result.odd > result.terrain * 0.001) fail(`even shading: ${result.odd} pixels shaded differently (lines along patch edges?)`);
    if (errors.length) fail(`even shading: console errors: ${errors.slice(0, 2).join(" | ")}`);

    }

    // holes in the terrain
    if (want("holes")) {
    ({ result, errors } = await inPage(chrome, `${plane}&layer=flat&shading=soft`, HOLES));
    for (const [name, hole] of [["2 x 2 cells between mesh points", result.between], ["1 cell on a mesh point", result.onPoint]]) {
      console.log(`hole of ${name}: ${hole.black} black pixels (the hole is ${hole.expected.toFixed(0)}), ${hole.odd} wrongly shaded; 1 cell = ${result.cellPixels.toFixed(1)} px`);
      if (hole.black < hole.expected * 0.5 || hole.black > hole.expected * 1.6) fail(`hole of ${name}: ${hole.black} black pixels, not about ${hole.expected.toFixed(0)}`);
      if (hole.odd > hole.expected) fail(`hole of ${name}: ${hole.odd} wrongly shaded pixels around it`);
    }
    if (!result.ready) fail("holes: never finished loading");
    if (errors.length) fail(`holes: console errors: ${errors.slice(0, 2).join(" | ")}`);

    }

    // the edge of the data
    if (want("edge")) {
    ({ result, errors } = await inPage(chrome, `${servers.views.edge}`, EDGE));
    console.log(`edge of the data: ${result.below} pixels drawn below the island's near edge (over ${result.columns} columns; ${(result.covered * 100).toFixed(0)} % covered)`);
    if (!result.ready) fail("edge of the data: never finished loading");
    if (result.columns < 200) fail(`edge of the data: the edge is on only ${result.columns} columns (the check is broken)`);
    if (result.below > result.columns * 0.05) fail(`edge of the data: ${result.below} pixels hang below the edge (walls)`);
    if (errors.length) fail(`edge of the data: console errors: ${errors.slice(0, 2).join(" | ")}`);

    }

    // seams between patches
    if (want("seams")) {
      const views = [
        ["island, one level", servers.views.edge, { target: [512, 600], yaw: 0.3, pitch: 0.9, distance: 600, size: 1024 }],
        ["island, one level", servers.views.edge, { target: [512, 600], yaw: 0.3, pitch: 1.2, distance: 1400, size: 1024 }],
        ["hills, several levels", servers.views.hills, { target: [1024, 1400], yaw: 0.2, pitch: 0.55, distance: 900, size: 2048, layer: "flat" }],
        ["hills, several levels", servers.views.hills, { target: [700, 1200], yaw: -0.6, pitch: 0.8, distance: 1600, size: 2048, layer: "flat" }],
      ];
      for (const [name, url, view] of views) {
        ({ result, errors } = await inPage(chrome, `${url}&shading=soft${view.layer ? `&layer=${view.layer}` : ""}`, SEAMS, [view]));
        console.log(
          `seams, ${name} (depths ${result.depths.join(", ")}; ${result.samples} places): across edges ` +
            `${result.edgeMean.toFixed(2)} on average, ${result.edgeSharp} sharp, worst ${result.edgeWorst}; inside ` +
            `${result.insideMean.toFixed(2)}, ${result.insideSharp} sharp, worst ${result.insideWorst}`,
        );
        if (!result.ready) fail(`seams, ${name}: never finished loading`);
        // at least 500 places in a 1280 x 800 picture, fewer in a smaller one (CI machines use a smaller window)
        const fewest = Math.round((500 * result.pixels) / (1280 * 800));
        if (result.samples < fewest) fail(`seams, ${name}: only ${result.samples} places could be measured (at least ${fewest})`);
        if (result.edgeMean > result.insideMean * 1.06) fail(`seams, ${name}: the colour changes more across patch edges (${result.edgeMean.toFixed(2)}) than inside (${result.insideMean.toFixed(2)})`);
        if (result.edgeWorst > Math.max(2 * result.insideWorst, result.insideWorst + 20)) fail(`seams, ${name}: the worst change across a patch edge is ${result.edgeWorst}, inside ${result.insideWorst}`);
        if (result.edgeSharp > result.insideSharp * 1.5 + 10) fail(`seams, ${name}: ${result.edgeSharp} sharp changes across patch edges, ${result.insideSharp} inside`);
        if (errors.length) fail(`seams, ${name}: console errors: ${errors.slice(0, 2).join(" | ")}`);
      }
    }

    // colours
    if (want("colours")) for (const layer of ["stripes", "img", "img:nd", "classes"]) {
      ({ result, errors } = await inPage(chrome, `${plane}&layer=${encodeURIComponent(layer)}&shading=flat`, COLOURS, [layer, [250, 1600, 6000]]));
      for (const each of result) {
        console.log(`colours of ${layer} at ${each.distance} m (${each.cell} m patches, ${each.size.join(" x ")} px): ${each.wrong} of ${each.tested} points wrong`);
        if (!each.ready) fail(`colours of ${layer} at ${each.distance} m: never finished loading`);
        if (each.tested < 100) fail(`colours of ${layer} at ${each.distance} m: only ${each.tested} points could be tested`);
        if (each.wrong) fail(`colours of ${layer} at ${each.distance} m: ${each.wrong} wrong, e.g. ${JSON.stringify(each.examples)}`);
      }
      if (errors.length) fail(`colours of ${layer}: console errors: ${errors.slice(0, 2).join(" | ")}`);
    }

    // a flat map
    if (want("flat")) {
    ({ result, errors } = await inPage(chrome, `${servers.views.flat_map}&shading=flat`, FLAT_MAP));
    console.log(`flat map: ground ${result.ground}, heights ${JSON.stringify(result.heights)}, ${result.wrong} of ${result.tested} points wrong (${result.cell} m patches)`);
    if (result.ground !== null || result.heights[1] !== 0) fail("flat map: drawn with terrain");
    if (!result.ready) fail("flat map: never finished loading");
    if (result.tested < 100 || result.wrong) fail(`flat map: ${result.wrong} of ${result.tested} points wrong, e.g. ${JSON.stringify(result.examples)}`);
    if (errors.length) fail(`flat map: console errors: ${errors.slice(0, 2).join(" | ")}`);

    }

    // a layer with one level, in a pool of 64 tiles
    if (want("level")) {
    ({ result, errors } = await inPage(chrome, `${plane}&layer=single&tiles=64`, ONE_LEVEL));
    console.log(
      `one level, ${result.pool} tiles: whole view ${result.wholeReady ? "settled" : "never settled"} ` +
        `(${result.groundOnly} patches show the terrain alone; ${(result.wholeCovered * 100).toFixed(0)} % covered), ` +
        `requests ${result.requestsThen} then ${result.requestsLater} 5 s later, most fetches of one tile ${result.mostFetches}; ` +
        `close up ${(result.closeCovered * 100).toFixed(0)} % covered`,
    );
    if (!result.wholeReady) fail("one level: the whole view never settles");
    if (result.requestsLater !== result.requestsThen) fail("one level: still fetching after the view settled");
    if (result.mostFetches > 2) fail(`one level: a tile was fetched ${result.mostFetches} times`);
    if (result.wholeCovered < 0.2) fail(`one level: the whole view covers ${(result.wholeCovered * 100).toFixed(0)} %`);
    if (!result.closeReady || result.closeCovered < 0.97) fail(`one level: the close-up covers ${(result.closeCovered * 100).toFixed(0)} %`);
    if (errors.length) fail(`one level: console errors: ${errors.slice(0, 2).join(" | ")}`);

    }

    // 3 s of server errors at the start
    if (want("outage")) {
    const clean = (await inPage(chrome, `${plane}&layer=flat`, SETTLED_PICTURE, [0])).result;
    const outage = (await inPage(chrome, `${plane}&layer=flat`, SETTLED_PICTURE, [6000], { before: OUTAGE_BEFORE })).result;
    console.log(`server errors at the start: ${outage.failed} failed reads; afterwards ${(outage.covered * 100).toFixed(1)} % covered (without errors ${(clean.covered * 100).toFixed(1)} %)`);
    if (!outage.failed) fail("server errors: none were made (the check is broken)");
    if (!outage.ready || Math.abs(outage.covered - clean.covered) > 0.01) fail("server errors: the picture didn't recover");
    }
  } finally {
    chrome.stop();
    servers.stop();
  }
  if (problems.length) {
    console.error("check_pictures FAILED:\n" + problems.join("\n"));
    process.exit(1);
  }
  finish("check_pictures: all good");
}

main().catch((error) => {
  console.error("check_pictures FAILED:", error);
  process.exit(1);
});
