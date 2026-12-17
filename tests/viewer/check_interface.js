// The viewer interface's headless check, on the synthetic site, in Chrome, driven as a person would (mouse presses,
// drags, keys), and read as a person would see it (no frame is forced before the page is read):
// - every layer, date and band view draws when chosen in the page's address, also by a band layer's bare name or one
//   of its bands, and the picker then names it and marks it in its drop-down;
// - 2 and 4 linked maps share one camera (a drag on one turns all), side by side in landscape, stacked in portrait;
// - each map's colour bar shows its values and units, the land cover's 5 classes by name, the bands of an RGB view;
//   each map's text shows one cell size when colour and terrain match, both when they differ, and the coarser cells
//   drawn when zoomed out;
// - each map's layer name: a click and L open its drop-down, on screen at once (with the colour bars and text) even
//   when nothing else moves; picking shows a layer there; the split icon adds a linked map (up to 4), the x closes
//   one; menu=0 hides the names (the text then names the layer);
// - a tap shows the cell's exact value as Python reads it (the precise copy), its units, latitude and longitude, a
//   band layer's every band and its index, also tapped at a slant; the value stays on its place as the camera moves
//   and the exaggeration changes, and goes when its map shows another layer or closes;
// - the scale bar's length matches the ground in the middle of the view (also tilted, with the camera's pivot off
//   the ground); the north arrow turns with the camera; the sun's direction moves the shaded side;
// - a published folder (zs.publish) on a plain file server without byte ranges shows its store and layer from
//   zarrscape-page.json, the address's own options still win, and it never asks for zarrscape's local-server
//   connection;
// - no console errors.
// Run: node tests/viewer/check_interface.js   (ONLY=pickers,taps runs some parts: layers, bars, linked, pickers,
// taps, pin, scale, published)
import { finish, openPage, PAGE_HELPERS, startChrome, startServers } from "./helpers.js";

const problems = [];
function expect(condition, message) {
  if (!condition) problems.push(message);
}

// in the page: the engine and overlay, and ways to wait, look and read
const IN_PAGE = `
  ${PAGE_HELPERS}
  const engine = await waitEngine();
  const overlay = document.querySelector(".overlay");
  const settle = async () => {
    await waitReady(engine, 60000);
    await picture(engine);
  };
  const look = async (east, south, distance, { pitch = 1.5, yaw = 0 } = {}) => {
    engine.camera.target = [east, engine.groundY(east, south) ?? engine.camera.target[1], south];
    engine.camera.pitch = pitch;
    engine.camera.yaw = yaw;
    engine.camera.distance = distance;
    engine.moved();
    await settle();
    engine.camera.target[1] = engine.groundY(east, south) ?? engine.camera.target[1];
    engine.moved();
    await settle();
  };
  const middle = (index = 0) => {
    const [left, top, width, height] = engine.mapBoxes()[index];
    return [left + width / 2, top + height / 2];
  };
  const texts = (selector) => [...overlay.querySelectorAll(selector)].map((element) => element.textContent);
  // every visible part of the overlay lies on the page, with a size
  const offScreen = () => [...overlay.querySelectorAll(".picker .name, .menu, .legend, .info")]
    .map((element) => [element.className, element.getBoundingClientRect()])
    .filter(([, box]) => box.width < 1 || box.height < 1 || box.left < 0 || box.top < 0 || box.right > innerWidth || box.bottom > innerHeight)
    .map(([name, box]) => name + " at " + [box.left, box.top, box.width, box.height].map(Math.round).join(","));
  const waitShown = async (element) => {
    for (let waited = 0; element.hidden && waited < 5000; waited += 50) await sleep(50);
    return !element.hidden;
  };
`;

/** Open a page, run a body in it (with IN_PAGE's helpers), close it. */
async function inPage(chrome, url, body, { size = null } = {}) {
  const page = await openPage(chrome.port, url);
  try {
    if (size) await page.send("Emulation.setDeviceMetricsOverride", { width: size[0], height: size[1], deviceScaleFactor: 1, mobile: false });
    const result = await page.run(`async () => { ${IN_PAGE} ${body} }`);
    return { result, errors: page.errors, missing: page.missing };
  } finally {
    page.close();
  }
}

/** A page to drive step by step: run() bodies in it, press keys and the mouse. */
async function driven(chrome, url, size = null) {
  const page = await openPage(chrome.port, url);
  if (size) await page.send("Emulation.setDeviceMetricsOverride", { width: size[0], height: size[1], deviceScaleFactor: 1, mobile: false });
  return {
    page,
    run: (body) => page.run(`async () => { ${IN_PAGE} ${body} }`),
    key: async (key) => {
      await page.send("Input.dispatchKeyEvent", { type: "keyDown", key, code: key, text: key.length === 1 ? key : undefined });
      await page.send("Input.dispatchKeyEvent", { type: "keyUp", key, code: key });
    },
    click: async (selector, index = 0) => {
      const at = await page.run(`async () => { const box = document.querySelectorAll(${JSON.stringify(selector)})[${index}].getBoundingClientRect(); return [box.left + box.width / 2, box.top + box.height / 2]; }`);
      await page.mouse([at]);
    },
  };
}

function noErrors(name, errors) {
  expect(errors.length === 0, `${name}: console errors: ${errors.slice(0, 2).join(" | ")}`);
}

async function checkEveryLayerDraws(chrome, site) {
  const { result: choices } = await inPage(chrome, site, `await settle(); return (await import("./panels.js")).layerEntries(engine.description).map((entry) => entry.choice);`);
  expect(choices.length === 9, `the synthetic site offers ${choices.length} layers and views, not 9`);
  // a band layer by its bare name is its first view; one of its bands is that band
  const asked = [...choices, "image", "image:red"];
  const expectedChoice = { image: "image:true colour" };
  for (const choice of asked) {
    const { result, errors } = await inPage(chrome, `${site}&layer=${encodeURIComponent(choice)}`, `
      await settle();
      overlay.querySelector(".picker .name").click();
      return { drawn: engine.stats.drawn, ready: engine.stats.ready, shown: engine.maps[0].choice, name: texts(".picker .name")[0],
               chosenRow: overlay.querySelector(".menu .row.chosen")?.dataset.choice, ownSplit: Boolean(overlay.querySelector(".menu .row.chosen .split")) };`);
    const want = expectedChoice[choice] ?? choice;
    expect(result.ready && result.drawn > 0 && result.shown === want, `${choice}: not drawn as ${want} (${JSON.stringify(result)})`);
    expect(result.chosenRow === want && !result.ownSplit, `${choice}: its drop-down doesn't mark it (${JSON.stringify(result)})`);
    expect(!/^image(:|$)/.test(result.name), `${choice}: the picker shows the raw name ${result.name}`);
    noErrors(choice, errors);
  }
  console.log(`every layer and view draws: ${asked.join(", ")}`);
}

async function checkBarsAndText(chrome, site) {
  let { result, errors } = await inPage(chrome, `${site}&layer=snow@2021-03-15&layer=landcover&layer=image:true%20colour&layer=image:vegetation%20index`, `
    await settle();
    const boxes = [...overlay.querySelectorAll(".map")];
    return {
      legends: boxes.map((box) => box.querySelector(".legend").innerText.split(String.fromCharCode(10)).join(" | ")),
      infos: boxes.map((box) => box.querySelector(".info").textContent),
      maps: engine.maps.length,
      snowRange: engine.maps[0].colour.ranges[0],
    };`);
  console.log(`colour bars: ${result.legends.join(" / ")}; text: ${result.infos.join(" / ")}`);
  const [low, high] = result.snowRange.map((value) => String(Number(value.toPrecision(3))));
  expect(result.legends[0] === `${low} | ${high} m`, `the snow's colour bar reads ${result.legends[0]}, not ${low} | ${high} m`);
  expect(result.legends[1] === "Water | Meadow | Shrub | Forest | Rock", `the land cover's classes read ${result.legends[1]}`);
  expect(result.legends[2] === "red | green | blue", `the true colours' bands read ${result.legends[2]}`);
  expect(result.legends[3] === "vegetation index | -1 | 1", `the index's colour bar reads ${result.legends[3]}`);
  expect(/(^|· )2 m$/.test(result.infos[0]), `the snow's text is ${result.infos[0]} (one cell size: 2 m)`);
  expect(/colour 10 m · terrain 2 m$/.test(result.infos[2]), `the image's text is ${result.infos[2]} (colour 10 m, terrain 2 m)`);
  expect(result.maps === 4, `4 layers in the address gave ${result.maps} maps`);
  noErrors("colour bars", errors);
  ({ result, errors } = await inPage(chrome, `${site}&layer=snow@2021-03-15`, `
    engine.camera.distance = 12000;
    engine.moved();
    await settle();
    const far = texts(".info")[0];
    engine.camera.distance = 400;
    engine.moved();
    await settle();
    return { far, near: texts(".info")[0] };`));
  console.log(`text zoomed out: ${result.far}; up close: ${result.near}`);
  expect(/^showing \d+ m · 2 m$/.test(result.far), `zoomed out, the text is ${result.far}`);
  expect(result.near === "2 m", `up close, the text is ${result.near}`);
  ({ result, errors } = await inPage(chrome, `${site}&layer=snow@2021-03-15&menu=0`, `await settle(); return { pickers: texts(".picker").length, info: texts(".info")[0] };`));
  expect(result.pickers === 0 && result.info.startsWith("Snow depth · 2021-03-15 · "), `menu=0: ${JSON.stringify(result)}`);
}

async function checkLinkedMaps(chrome, site) {
  for (const [size, layout] of [[[1280, 800], "landscape"], [[600, 1000], "portrait"]]) {
    const view = await driven(chrome, `${site}&layer=snow@2021-03-15&layer=landcover`, size);
    try {
      const start = await view.run(`await settle(); return { at: middle(1), yaw: engine.camera.yaw };`);
      await view.page.mouse([start.at, [start.at[0] + 40, start.at[1]], [start.at[0] + 120, start.at[1] + 10]]);
      const after = await view.run(`await settle(); return { yaw: engine.camera.yaw, boxes: engine.mapBoxes() };`);
      const [first, second] = after.boxes;
      const sideBySide = first[1] === second[1] && first[0] !== second[0];
      const stacked = first[0] === second[0] && first[1] !== second[1];
      console.log(`linked maps (${layout}): a drag on the second map turned the camera ${(after.yaw - start.yaw).toFixed(3)} rad; ${sideBySide ? "side by side" : stacked ? "stacked" : "neither"}`);
      expect(Math.abs(after.yaw - start.yaw) > 0.1, `${layout}: dragging the second map didn't turn the shared camera`);
      expect(layout === "landscape" ? sideBySide : stacked, `${layout}: the maps are laid out ${JSON.stringify(after.boxes)}`);
      noErrors(`linked maps (${layout})`, view.page.errors);
    } finally {
      view.page.close();
    }
  }
}

async function checkPickers(chrome, site) {
  const view = await driven(chrome, `${site}&layer=snow@2021-03-15`);
  // read at once, as the page is (no frame forced): the drop-down changes nothing in the 3D view
  const state = () => view.run(`return { maps: engine.maps.map((map) => map.choice), names: texts(".picker .name"), rows: overlay.querySelectorAll(".menu .row").length,
    splits: overlay.querySelectorAll(".menu .split").length, closes: overlay.querySelectorAll(".menu .close").length, offScreen: offScreen() };`);
  try {
    await view.run(`await settle();`);
    let seen = await state();
    expect(seen.names.length === 1 && seen.names[0] === "Snow depth · 2021-03-15" && seen.rows === 0 && !seen.offScreen.length, `at the start: ${JSON.stringify(seen)}`);
    await view.click(".picker .name");
    seen = await state();
    expect(seen.rows === 9 && seen.splits === 8 && seen.closes === 0, `a click on the name: ${JSON.stringify(seen)}`);
    expect(seen.offScreen.length === 0, `with the drop-down open, off the page: ${seen.offScreen.join("; ")}`);
    await view.key("Escape");
    seen = await state();
    expect(seen.rows === 0 && seen.offScreen.length === 0, `Esc: ${JSON.stringify(seen)}`);
    await view.key("l");
    seen = await state();
    expect(seen.rows === 9 && seen.offScreen.length === 0, `L: ${JSON.stringify(seen)}`);
    await view.click('.menu .row[data-choice="landcover"] .split');
    await view.run(`await settle();`);
    seen = await state();
    expect(JSON.stringify(seen.maps) === JSON.stringify(["snow@2021-03-15", "landcover"]) && seen.names.length === 2 && !seen.offScreen.length, `the split icon: ${JSON.stringify(seen)}`);
    await view.click(".picker .name", 1);
    seen = await state();
    expect(seen.splits === 7 && seen.closes === 1 && !seen.offScreen.length, `the second map's drop-down: ${JSON.stringify(seen)}`);
    await view.click(".menu .close");
    seen = await state();
    expect(seen.maps.length === 1 && !seen.offScreen.length, `the x: ${JSON.stringify(seen)}`);
    await view.key("l");
    await view.click('.menu .row[data-choice="model"] .choose');
    seen = await state();
    expect(seen.maps[0] === "model" && seen.rows === 0 && !seen.offScreen.length, `picking an entry: ${JSON.stringify(seen)}`);
    await view.run(`for (const choice of ["landcover", "snow@2021-01-15", "snow@2021-02-15"]) engine.addMap(choice); window.__zarrscapeOverlay.rebuild(); await settle();`);
    await view.click(".picker .name");
    seen = await state();
    expect(seen.maps.length === 4 && seen.splits === 0 && seen.closes === 1 && !seen.offScreen.length, `four maps: ${JSON.stringify(seen)}`);
    console.log("layer names: a click and L open the drop-down on screen at once; Esc closes it; picking, the split icon (up to 4) and the x work");
    noErrors("layer names", view.page.errors);
  } finally {
    view.page.close();
  }
}

async function checkTaps(chrome, site, cells) {
  for (const cell of cells) {
    for (const [name, pitch] of [["looking down", 1.5], ["at a slant", 0.55]]) {
      const view = await driven(chrome, `${site}&layer=snow@2021-03-15&layer=image:vegetation%20index&layer=base&layer=landcover`);
      try {
        const shown = [];
        for (let index = 0; index < 4; index++) {
          // the cell's centre on the screen, on the drawn ground
          const at = await view.run(`await look(${cell.east}, ${cell.south}, 150, { pitch: ${pitch}, yaw: 0.4 });
            return engine.screenPoint([${cell.east}, engine.groundY(${cell.east}, ${cell.south}), ${cell.south}], ${index});`);
          await view.key("Escape"); // clears the last value
          await view.page.mouse([at]);
          shown.push(await view.run(`const label = overlay.querySelector(".readout"); await waitShown(label);
            return { lines: label.innerText.split(String.fromCharCode(10)), raw: JSON.parse(label.dataset.raw || "null") };`));
        }
        const [snow, image, height, landcover] = shown;
        console.log(`tap at (${cell.east}, ${cell.south}) ${name}: ${shown.map((each) => each.lines.slice(1).join(" ")).join(" / ")}`);
        expect(snow.raw === cell.snow && snow.lines[1] === `${cell.snow_text} m`, `${name}: snow ${JSON.stringify(snow)}, Python reads ${cell.snow_text}`);
        expect(JSON.stringify(image.raw) === JSON.stringify(cell.bands), `${name}: image bands ${JSON.stringify(image.raw)}, Python reads ${JSON.stringify(cell.bands)}`);
        expect(image.lines[1].endsWith(`vegetation index ${cell.index.toFixed(3)}`), `${name}: the index ${image.lines[1]}, Python computes ${cell.index}`);
        expect(height.raw === cell.height, `${name}: the height ${height.raw}, Python reads ${cell.height}`);
        expect(landcover.lines[1].endsWith(`(${cell.landcover})`), `${name}: the land cover ${landcover.lines[1]}, Python reads ${cell.landcover}`);
        const place = snow.lines[2].match(/([\d.]+)° ([NS]), ([\d.]+)° ([EW])/);
        const lat = Number(place[1]) * (place[2] === "N" ? 1 : -1);
        const lon = Number(place[3]) * (place[4] === "E" ? 1 : -1);
        expect(Math.abs(lat - cell.lat) < 2e-5 && Math.abs(lon - cell.lon) < 2e-5, `${name}: the place ${snow.lines[2]}, Python: ${cell.lat}, ${cell.lon}`);
        noErrors(`tap ${name}`, view.page.errors);
      } finally {
        view.page.close();
      }
    }
  }
}

async function checkPinnedValue(chrome, site) {
  const view = await driven(chrome, `${site}&layer=snow@2021-03-15&layer=landcover`);
  // the ground under the label, in metres from the tapped place (null when the label isn't shown)
  const drift = () => view.run(`const label = overlay.querySelector(".readout");
    if (label.hidden) return null;
    const under = engine.pick(parseFloat(label.style.left), parseFloat(label.style.top));
    return under ? Math.hypot(under.point[0] - window.__tapped[0], under.point[2] - window.__tapped[2]) : Infinity;`);
  try {
    const at = await view.run(`await look(2001, 2001, 300, { pitch: 0.9 }); window.__tapped = engine.pick(...middle(0)).point; return middle(0);`);
    await view.page.mouse([at]);
    await view.run(`await waitShown(overlay.querySelector(".readout"));`);
    await view.run(`engine.camera.yaw += 0.7; engine.camera.distance *= 0.6; engine.camera.target[0] += 40; engine.moved(); await settle();`);
    const afterMove = await drift();
    for (let press = 0; press < 4; press++) await view.key("+");
    await view.run(`await settle();`);
    const afterExaggeration = await drift();
    await view.run(`engine.setLayer("model", 0); window.__zarrscapeOverlay.rebuild(); await settle();`);
    const afterLayer = await drift();
    await view.page.mouse([await view.run(`return middle(1);`)]);
    await view.run(`await waitShown(overlay.querySelector(".readout"));`);
    await view.click(".picker .name", 1);
    await view.click(".menu .close");
    const afterClose = await view.run(`return overlay.querySelector(".readout").hidden;`);
    console.log(
      `a pinned value: ${afterMove?.toFixed(2)} m from its place after the camera moved, ${afterExaggeration?.toFixed(2)} m after 4 x +; ` +
        `${afterLayer === null ? "gone" : "still shown"} when its map showed another layer; ${afterClose ? "gone" : "still shown"} when its map closed`,
    );
    expect(afterMove !== null && afterMove < 2, `the value left its place when the camera moved (${afterMove} m)`);
    expect(afterExaggeration !== null && afterExaggeration < 2, `the value left its place when the exaggeration changed (${afterExaggeration} m)`);
    expect(afterLayer === null, "the value stayed when its map showed another layer");
    expect(afterClose, "the value stayed when its map closed");
    noErrors("pinned value", view.page.errors);
  } finally {
    view.page.close();
  }
}

async function checkScaleArrowAndSun(chrome, site) {
  const { result, errors } = await inPage(chrome, `${site}&layer=snow@2021-03-15&shading=sun&sun=90,25`, `
    // the scale bar against the ground in the middle of the view: two points that many pixels apart
    const measure = () => {
      const scale = overlay.querySelector(".scale");
      const metres = Number(scale.dataset.metres);
      const pixels = Number(scale.dataset.pixels);
      const [x, y] = middle();
      const a = engine.pick(x - pixels / 2, y);
      const b = engine.pick(x + pixels / 2, y);
      return { metres, ground: Math.hypot(a.point[0] - b.point[0], a.point[1] - b.point[1], a.point[2] - b.point[2]) };
    };
    await look(2000, 2000, 1500, { pitch: 1.5, yaw: 0 });
    const down = measure();
    const angleNorthUp = Number(overlay.querySelector(".arrow").dataset.angle);
    await look(2000, 2000, 1500, { pitch: 1.5, yaw: Math.PI / 2 });
    const angleTurned = Number(overlay.querySelector(".arrow").dataset.angle);
    // tilted, with the camera's pivot well above the ground (as after zooming towards the cursor): the bar spans
    // that many metres of level ground at the ground in the middle of the view (two points across hilly ground
    // would differ in depth, so the bar is held against a level line there instead)
    await look(2000, 2000, 900, { pitch: 0.6, yaw: 0.3 });
    engine.camera.target[1] += 200;
    engine.moved();
    await settle();
    const scale = overlay.querySelector(".scale");
    const ground = engine.pick(...middle()).point;
    const right = engine.camera.axes().right;
    const level = Math.hypot(right[0], right[2]);
    const metres = Number(scale.dataset.metres);
    const ends = [-0.5, 0.5].map((share) => engine.screenPoint([ground[0] + (right[0] / level) * metres * share, ground[1], ground[2] + (right[2] / level) * metres * share]));
    const tilted = { metres, pixels: Number(scale.dataset.pixels), spanned: Math.hypot(ends[1][0] - ends[0][0], ends[1][1] - ends[0][1]) };
    // the sun: slopes facing east are brighter with the sun in the east than in the west
    const facing = async () => {
      const shot = await picture(engine);
      let east = 0, west = 0, eastCount = 0, westCount = 0;
      for (let south = 600; south < 3400; south += 37) for (let along = 600; along < 3400; along += 37) {
        const here = engine.groundY(along, south);
        const ahead = engine.groundY(along + 6, south);
        const behind = engine.groundY(along - 6, south);
        if (here === null || ahead === null || behind === null) continue;
        const point = engine.screenPoint([along, here, south]);
        if (!point) continue;
        const brightness = shot.at(...point).reduce((sum, value) => sum + value, 0);
        if (ahead - behind < -3) { east += brightness; eastCount++; }
        if (ahead - behind > 3) { west += brightness; westCount++; }
      }
      return east / Math.max(eastCount, 1) - west / Math.max(westCount, 1);
    };
    await look(2000, 2000, 5000, { pitch: 1.5, yaw: 0 });
    const sunEast = await facing();
    engine.options.sun = [270, 25];
    engine.dirty = true;
    const sunWest = await facing();
    return { down, tilted, angleNorthUp, angleTurned, sunEast, sunWest };`);
  console.log(
    `scale bar: ${result.down.metres} m over ${result.down.ground.toFixed(1)} m of ground looking down; tilted with the pivot off the ground, ` +
      `${result.tilted.metres} m drawn ${result.tilted.pixels} px long, spanning ${result.tilted.spanned.toFixed(1)} px at the ground in the middle. north arrow: ${result.angleNorthUp} rad looking north, ` +
      `${result.angleTurned} rad after a quarter turn. east- minus west-facing brightness: sun in the east ${result.sunEast.toFixed(0)}, in the west ${result.sunWest.toFixed(0)}`,
  );
  expect(Math.abs(result.down.ground - result.down.metres) < result.down.metres * 0.03, `looking down: the scale bar says ${result.down.metres} m; the ground under it is ${result.down.ground.toFixed(1)} m`);
  expect(Math.abs(result.tilted.spanned - result.tilted.pixels) < result.tilted.pixels * 0.02, `tilted: the scale bar is ${result.tilted.pixels} px; ${result.tilted.metres} m at the ground in the middle span ${result.tilted.spanned.toFixed(1)} px`);
  expect(Math.abs(result.angleNorthUp) < 0.05, `looking north, the arrow points ${result.angleNorthUp} rad from up`);
  expect(Math.abs(Math.abs(result.angleTurned - result.angleNorthUp) - Math.PI / 2) < 0.05, `a quarter turn turned the arrow ${result.angleTurned - result.angleNorthUp} rad`);
  expect(result.sunEast - result.sunWest > 40, `the sun's direction didn't move the shaded side (${result.sunEast}, ${result.sunWest})`);
  noErrors("scale, arrow and sun", errors);
}

async function checkPublished(chrome, published) {
  const shown = `
    await settle();
    return {
      title: document.title,
      store: engine.reader.url,
      choice: engine.maps[0].choice,
      covered: coverage((await picture(engine)).data),
      asked: performance.getEntriesByType("resource").map((entry) => new URL(entry.name).pathname),
    };`;
  let { result, errors, missing } = await inPage(chrome, published, shown);
  console.log(`published folder: "${result.title}", ${result.choice}, ${Math.round(result.covered * 100)} % covered, ${result.asked.length} files asked for`);
  expect(result.store === `${published}small.zarr/`, `the published page opened ${result.store}`);
  expect(result.choice === "snow", `the published page shows ${result.choice}, not the snow its page file names`);
  expect(result.title.startsWith("Viewer check"), `the published page's title is ${result.title}`);
  expect(result.covered > 0.05, `the published page drew ${Math.round(result.covered * 100)} % of the picture`);
  expect(!result.asked.some((path) => path.includes("_zarrscape")), "the published page asked for the local server's connection");
  const notShards = missing.filter((url) => !/\/c\/(\d+\/)+\d+(\?|$)/.test(url));
  expect(notShards.length === 0, `the published page missed files that aren't shards: ${notShards.slice(0, 3).join(" | ")}`);
  noErrors("published folder", errors);
  ({ result, errors } = await inPage(chrome, `${published}?layer=counts`, shown));
  expect(result.choice === "counts", `an address's own layer= shows ${result.choice}, not counts`);
  noErrors("published folder with its own layer", errors);
}

async function main() {
  const servers = await startServers(["--synthetic"]);
  const chrome = await startChrome();
  const site = servers.views.synthetic;
  const only = process.env.ONLY ? process.env.ONLY.split(",") : null;
  const parts = [
    ["layers", () => checkEveryLayerDraws(chrome, site)],
    ["bars", () => checkBarsAndText(chrome, site)],
    ["linked", () => checkLinkedMaps(chrome, site)],
    ["pickers", () => checkPickers(chrome, site)],
    ["taps", () => checkTaps(chrome, site, servers.readouts)],
    ["pin", () => checkPinnedValue(chrome, site)],
    ["scale", () => checkScaleArrowAndSun(chrome, site)],
    ["published", () => checkPublished(chrome, servers.views.published)],
  ];
  try {
    for (const [name, check] of parts) {
      if (only === null || only.includes(name)) await check();
    }
  } finally {
    chrome.stop();
    servers.stop();
  }
  if (problems.length) {
    console.error("check_interface FAILED:\n" + problems.join("\n"));
    process.exit(1);
  }
  finish("check_interface: all good");
}

main().catch((error) => {
  console.error("check_interface FAILED:", error);
  process.exit(1);
});
