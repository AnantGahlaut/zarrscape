// The viewer interface's headless check, on the synthetic site, in Chrome, driven as a person would (mouse presses,
// drags, keys):
// - every layer, date and band view draws when chosen in the page's address;
// - 2 and 4 linked maps share one camera (a drag on one turns all), side by side in landscape, stacked in portrait;
// - each map's colour bar shows its values and units, the land cover's 5 classes by name, the bands of an RGB view;
// - each map's text shows one cell size when colour and terrain match, both when they differ, and the coarser cells
//   drawn when zoomed out;
// - each map shows its layer's name; a click and L open its drop-down; picking an entry shows it there; the split
//   icon adds a linked map (up to 4) and the x closes one; menu=0 hides the names (the text then names the layer);
// - a tap shows the cell's exact value as Python reads it (the precise copy), its units, latitude and longitude; a
//   band layer's every band and its index; the value stays on its place on the ground when the camera moves;
// - the scale bar's length matches the ground (two picked points that far apart) and the north arrow turns with the
//   camera; the sun's direction moves the shaded side;
// - no console errors.
// Run: node tests/viewer/check_interface.js
import { openPage, PAGE_HELPERS, startChrome, startServers } from "./helpers.js";

const problems = [];
function expect(condition, message) {
  if (!condition) problems.push(message);
}

// in the page: the engine and overlay once the view has settled
const SETTLE = `
  ${PAGE_HELPERS}
  const engine = await waitEngine();
  const overlay = document.querySelector(".overlay");
  const settle = async () => {
    await waitReady(engine, 60000);
    await picture(engine);
  };
  const lookDown = async (east, south, distance, yaw = 0) => {
    engine.camera.target = [east, engine.groundY(east, south) ?? engine.camera.target[1], south];
    engine.camera.pitch = 1.5;
    engine.camera.yaw = yaw;
    engine.camera.distance = distance;
    engine.moved();
    await settle();
    engine.camera.target[1] = engine.groundY(east, south) ?? engine.camera.target[1];
    engine.moved();
    await settle();
  };
  const middle = (index = 0) => {
    const [left, bottom, width, height] = engine.rectangles[index];
    const ratio = engine.canvas.getBoundingClientRect().width / engine.canvas.width;
    return [(left + width / 2) * ratio, (engine.canvas.height - bottom - height / 2) * ratio];
  };
  const text = (selector) => [...overlay.querySelectorAll(selector)].map((element) => element.textContent);
`;

async function inPage(chrome, url, body, { size = null } = {}) {
  const page = await openPage(chrome.port, url);
  try {
    if (size) {
      await page.send("Emulation.setDeviceMetricsOverride", { width: size[0], height: size[1], deviceScaleFactor: 1, mobile: false });
    }
    const result = await page.run(`async () => { ${SETTLE} ${body} }`);
    return { result, page };
  } finally {
    page.close();
  }
}

async function main() {
  const servers = await startServers(["--synthetic"]);
  const chrome = await startChrome();
  const site = servers.views.synthetic;
  const errors = (name, page) => expect(page.errors.length === 0, `${name}: console errors: ${page.errors.slice(0, 2).join(" | ")}`);
  try {
    // ---- every layer, date and band view draws when chosen in the address
    let { result, page } = await inPage(chrome, site, `await settle(); return (await import("./overlay.js")).layerEntries(engine).map((entry) => entry.choice);`);
    const choices = result;
    expect(choices.length === 9, `the synthetic site offers ${choices.length} layers and views, not 9`);
    for (const choice of choices) {
      ({ result, page } = await inPage(chrome, `${site}&layer=${encodeURIComponent(choice)}`, `
        await settle();
        return { drawn: engine.stats.drawn, ready: engine.stats.ready, shown: engine.maps[0].choice, name: text(".picker .name")[0] };`));
      expect(result.ready && result.drawn > 0 && result.shown === choice, `${choice}: not drawn (${JSON.stringify(result)})`);
      errors(choice, page);
    }
    console.log(`every layer and view draws: ${choices.join(", ")}`);

    // ---- colour bars and text
    ({ result, page } = await inPage(chrome, `${site}&layer=snow@2021-03-15&layer=landcover&layer=image:true%20colour&layer=image:vegetation%20index`, `
      await settle();
      const boxes = [...overlay.querySelectorAll(".map")];
      return {
        legends: boxes.map((box) => box.querySelector(".legend").innerText.split(String.fromCharCode(10)).join(" | ")),
        infos: boxes.map((box) => box.querySelector(".info").textContent),
        rectangles: engine.rectangles,
        snowRange: engine.maps[0].colour.ranges[0],
      };`));
    console.log(`colour bars: ${result.legends.join(" / ")}; text: ${result.infos.join(" / ")}`);
    const [low, high] = result.snowRange.map((value) => String(Number(value.toPrecision(3))));
    expect(result.legends[0] === `${low} | ${high} m`, `the snow's colour bar reads ${result.legends[0]}, not ${low} | ${high} m`);
    expect(result.legends[1] === "Water | Meadow | Shrub | Forest | Rock", `the land cover's classes read ${result.legends[1]}`);
    expect(result.legends[2] === "red | green | blue", `the true colours' bands read ${result.legends[2]}`);
    expect(result.legends[3] === "vegetation index | -1 | 1", `the index's colour bar reads ${result.legends[3]}`);
    expect(/(^|· )2 m$/.test(result.infos[0]), `the snow's text is ${result.infos[0]} (one cell size: 2 m)`);
    expect(/colour 10 m · terrain 2 m$/.test(result.infos[2]), `the image's text is ${result.infos[2]} (colour 10 m, terrain 2 m)`);
    expect(result.rectangles.length === 4, `4 layers in the address gave ${result.rectangles.length} maps`);
    errors("colour bars", page);

    // ---- zoomed out, the text says the coarser cells drawn
    ({ result, page } = await inPage(chrome, `${site}&layer=snow@2021-03-15`, `
      engine.camera.distance = 12000;
      engine.moved();
      await settle();
      const far = text(".info")[0];
      engine.camera.distance = 400;
      engine.moved();
      await settle();
      return { far, near: text(".info")[0] };`));
    console.log(`text zoomed out: ${result.far}; up close: ${result.near}`);
    expect(/^showing \d+ m · 2 m$/.test(result.far), `zoomed out, the text is ${result.far}`);
    expect(result.near === "2 m", `up close, the text is ${result.near}`);

    // ---- linked maps share one camera, side by side in landscape and stacked in portrait
    for (const [size, layout] of [[[1280, 800], "landscape"], [[600, 1000], "portrait"]]) {
      // a drag on the second map
      const dragPage = await openPage(chrome.port, `${site}&layer=snow@2021-03-15&layer=landcover`);
      try {
        await dragPage.send("Emulation.setDeviceMetricsOverride", { width: size[0], height: size[1], deviceScaleFactor: 1, mobile: false });
        const start = await dragPage.run(`async () => { ${SETTLE} await settle(); return { at: middle(1), yaw: engine.camera.yaw, shot: (await picture(engine)).at(...middle(0)).join(",") }; }`);
        await dragPage.mouse([start.at, [start.at[0] + 40, start.at[1]], [start.at[0] + 120, start.at[1] + 10]]);
        const after = await dragPage.run(`async () => { ${SETTLE} await settle(); return { yaw: engine.camera.yaw, rectangles: engine.rectangles, maps: engine.maps.length }; }`);
        const [first, second] = after.rectangles;
        const sideBySide = first[1] === second[1] && first[0] !== second[0];
        const stacked = first[0] === second[0] && first[1] !== second[1];
        console.log(`linked maps (${layout}): a drag on the second map turned the camera by ${(after.yaw - start.yaw).toFixed(3)} rad; ${sideBySide ? "side by side" : stacked ? "stacked" : "neither"}`);
        expect(Math.abs(after.yaw - start.yaw) > 0.1, `${layout}: dragging the second map didn't turn the shared camera`);
        expect(layout === "landscape" ? sideBySide : stacked, `${layout}: the maps are laid out ${JSON.stringify(after.rectangles)}`);
        errors(`linked maps (${layout})`, dragPage);
      } finally {
        dragPage.close();
      }
    }

    // ---- the layer names and drop-downs, clicked and keyed as a person would
    const pickerPage = await openPage(chrome.port, `${site}&layer=snow@2021-03-15`);
    try {
      const state = `({ maps: engine.maps.map((map) => map.choice), names: text(".picker .name"), rows: overlay.querySelectorAll(".menu .row").length,
        splits: overlay.querySelectorAll(".menu .split").length, closes: overlay.querySelectorAll(".menu .close").length })`;
      const where = async (selector, index = 0) => pickerPage.run(`async () => { const box = document.querySelectorAll(${JSON.stringify(selector)})[${index}].getBoundingClientRect(); return [box.left + box.width / 2, box.top + box.height / 2]; }`);
      const now = () => pickerPage.run(`async () => { ${SETTLE} await settle(); return ${state}; }`);
      let seen = await now();
      expect(seen.names.length === 1 && seen.names[0] === "Snow depth · 2021-03-15" && seen.rows === 0, `at the start: ${JSON.stringify(seen)}`);
      await pickerPage.mouse([await where(".picker .name")]);
      seen = await now();
      expect(seen.rows === 9 && seen.splits === 8 && seen.closes === 0, `a click on the name: ${JSON.stringify(seen)}`);
      const landcoverSplit = await pickerPage.run(`async () => { const row = [...document.querySelectorAll(".menu .row")].find((each) => each.dataset.choice === "landcover"); const box = row.querySelector(".split").getBoundingClientRect(); return [box.left + box.width / 2, box.top + box.height / 2]; }`);
      await pickerPage.mouse([landcoverSplit]);
      seen = await now();
      expect(JSON.stringify(seen.maps) === JSON.stringify(["snow@2021-03-15", "landcover"]) && seen.names.length === 2, `the split icon: ${JSON.stringify(seen)}`);
      await pickerPage.mouse([await where(".picker .name", 1)]);
      seen = await now();
      expect(seen.splits === 7 && seen.closes === 1, `the second map's drop-down: ${JSON.stringify(seen)}`);
      await pickerPage.mouse([await where(".menu .close")]);
      seen = await now();
      expect(seen.maps.length === 1, `the x: ${JSON.stringify(seen)}`);
      await pickerPage.send("Input.dispatchKeyEvent", { type: "keyDown", key: "l", text: "l" });
      await pickerPage.send("Input.dispatchKeyEvent", { type: "keyUp", key: "l" });
      seen = await now();
      expect(seen.rows === 9, `L didn't open the drop-down: ${JSON.stringify(seen)}`);
      const model = await pickerPage.run(`async () => { const row = [...document.querySelectorAll(".menu .row")].find((each) => each.dataset.choice === "model"); const box = row.querySelector(".choose").getBoundingClientRect(); return [box.left + box.width / 2, box.top + box.height / 2]; }`);
      await pickerPage.mouse([model]);
      seen = await now();
      expect(seen.maps[0] === "model" && seen.rows === 0, `picking an entry: ${JSON.stringify(seen)}`);
      // four at most: no split icons once four maps are shown
      await pickerPage.run(`async () => { ${SETTLE} for (const choice of ["landcover", "snow@2021-01-15", "snow@2021-02-15"]) engine.addMap(choice); window.__zarrscapeOverlay.rebuildMaps(); await settle(); }`);
      await pickerPage.mouse([await where(".picker .name")]);
      seen = await now();
      expect(seen.maps.length === 4 && seen.splits === 0 && seen.closes === 1, `four maps: ${JSON.stringify(seen)}`);
      console.log("layer names: a click and L open the drop-down; picking, the split icon (up to 4) and the x work");
      errors("layer names", pickerPage);
    } finally {
      pickerPage.close();
    }
    ({ result, page } = await inPage(chrome, `${site}&layer=snow@2021-03-15&menu=0`, `await settle(); return { names: text(".picker").length, info: text(".info")[0] };`));
    expect(result.names === 0 && result.info.startsWith("Snow depth · 2021-03-15 · "), `menu=0: ${JSON.stringify(result)}`);

    // ---- tapping cells: the exact values, as Python reads them
    for (const cell of servers.readouts) {
      const tapPage = await openPage(chrome.port, `${site}&layer=snow@2021-03-15&layer=image:vegetation%20index&layer=base&layer=landcover`);
      try {
        const shown = [];
        for (let index = 0; index < 4; index++) {
          const at = await tapPage.run(`async () => { ${SETTLE} await lookDown(${cell.east}, ${cell.south}, 150); return middle(${index}); }`);
          await tapPage.send("Input.dispatchKeyEvent", { type: "keyDown", key: "Escape", code: "Escape" }); // clears the last value
          await tapPage.send("Input.dispatchKeyEvent", { type: "keyUp", key: "Escape", code: "Escape" });
          await tapPage.mouse([at]);
          shown.push(
            await tapPage.run(`async () => {
              const label = document.querySelector(".overlay .readout");
              for (let waited = 0; label.hidden && waited < 5000; waited += 50) await new Promise((resolve) => setTimeout(resolve, 50));
              return { lines: label.innerText.split(String.fromCharCode(10)), raw: JSON.parse(label.dataset.raw || "null") };
            }`),
          );
        }
        const [snow, image, height, landcover] = shown;
        console.log(`tap at (${cell.east}, ${cell.south}): ${shown.map((each) => each.lines.slice(1).join(" ")).join(" / ")}`);
        expect(snow.raw === cell.snow && snow.lines[1] === `${cell.snow_text} m`, `snow: ${JSON.stringify(snow)}, Python reads ${cell.snow_text}`);
        expect(JSON.stringify(image.raw) === JSON.stringify(cell.bands), `image bands: ${JSON.stringify(image.raw)}, Python reads ${JSON.stringify(cell.bands)}`);
        expect(image.lines[1].endsWith(`vegetation index ${cell.index.toFixed(3)}`), `the index: ${image.lines[1]}, Python computes ${cell.index}`);
        expect(height.raw === cell.height, `the height: ${height.raw}, Python reads ${cell.height}`);
        expect(landcover.lines[1].endsWith(`(${cell.landcover})`), `the land cover: ${landcover.lines[1]}, Python reads ${cell.landcover}`);
        const place = snow.lines[2].match(/([\d.]+)° ([NS]), ([\d.]+)° ([EW])/);
        const lat = Number(place[1]) * (place[2] === "N" ? 1 : -1);
        const lon = Number(place[3]) * (place[4] === "E" ? 1 : -1);
        expect(Math.abs(lat - cell.lat) < 2e-5 && Math.abs(lon - cell.lon) < 2e-5, `the place: ${snow.lines[2]}, Python: ${cell.lat}, ${cell.lon}`);
        errors("tap", tapPage);
      } finally {
        tapPage.close();
      }
    }

    // ---- a tapped value stays on its place on the ground as the camera moves
    const pinPage = await openPage(chrome.port, `${site}&layer=snow@2021-03-15`);
    try {
      const at = await pinPage.run(`async () => { ${SETTLE} await lookDown(2001, 2001, 300); return middle(); }`);
      await pinPage.mouse([at]);
      const moved = await pinPage.run(`async () => {
        ${SETTLE}
        const label = document.querySelector(".overlay .readout");
        for (let waited = 0; label.hidden && waited < 5000; waited += 50) await new Promise((resolve) => setTimeout(resolve, 50));
        const tapped = engine.pick(...middle());
        engine.camera.yaw += 0.7;
        engine.camera.distance *= 0.6;
        engine.camera.target[0] += 40;
        engine.moved();
        await settle();
        const now = [parseFloat(label.style.left), parseFloat(label.style.top)];
        const under = engine.pick(...now);
        return { now, tapped: tapped.point, under: under && under.point, shown: !label.hidden };
      }`);
      const apart = Math.hypot(moved.tapped[0] - moved.under[0], moved.tapped[2] - moved.under[2]);
      console.log(`a tapped value moved on the screen to (${moved.now.map(Math.round).join(", ")}), still ${apart.toFixed(2)} m from its place`);
      expect(moved.shown && apart < 2, `the tapped value left its place: ${apart.toFixed(2)} m away`);
      errors("pinned value", pinPage);
    } finally {
      pinPage.close();
    }

    // ---- the scale bar against the ground, the north arrow, the sun
    ({ result, page } = await inPage(chrome, `${site}&layer=snow@2021-03-15&shading=sun&sun=90,25`, `
      await lookDown(2000, 2000, 1500, 0);
      const scale = overlay.querySelector(".scale");
      const metres = Number(scale.dataset.metres);
      const pixels = Number(scale.dataset.pixels);
      const [x, y] = middle();
      const a = engine.pick(x - pixels / 2, y);
      const b = engine.pick(x + pixels / 2, y);
      const measured = Math.hypot(a.point[0] - b.point[0], a.point[2] - b.point[2]);
      const angleNorthUp = Number(overlay.querySelector(".arrow").dataset.angle);
      await lookDown(2000, 2000, 1500, Math.PI / 2);
      const angleTurned = Number(overlay.querySelector(".arrow").dataset.angle);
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
          const [r, g, bl] = shot.at(...point);
          const brightness = r + g + bl;
          if (ahead - behind < -3) { east += brightness; eastCount++; }
          if (ahead - behind > 3) { west += brightness; westCount++; }
        }
        return east / Math.max(eastCount, 1) - west / Math.max(westCount, 1);
      };
      await lookDown(2000, 2000, 5000, 0);
      const sunEast = await facing();
      engine.options.sun = [270, 25];
      engine.dirty = true;
      const sunWest = await facing();
      return { metres, pixels, measured, angleNorthUp, angleTurned, sunEast, sunWest };`));
    console.log(
      `scale bar: ${result.metres} m drawn ${result.pixels} px long; two points that far apart on the ground are ${result.measured.toFixed(1)} m apart. ` +
        `north arrow: ${result.angleNorthUp} rad looking north, ${result.angleTurned} rad after turning a quarter. ` +
        `east-facing minus west-facing brightness: sun in the east ${result.sunEast.toFixed(0)}, in the west ${result.sunWest.toFixed(0)}`,
    );
    expect(Math.abs(result.measured - result.metres) < result.metres * 0.03, `the scale bar says ${result.metres} m; the ground under it is ${result.measured.toFixed(1)} m`);
    expect(Math.abs(result.angleNorthUp) < 0.05, `looking north, the arrow points ${result.angleNorthUp} rad from up`);
    expect(Math.abs(Math.abs(result.angleTurned - result.angleNorthUp) - Math.PI / 2) < 0.05, `turning a quarter turned the arrow ${result.angleTurned - result.angleNorthUp} rad`);
    expect(result.sunEast - result.sunWest > 40, `the sun's direction didn't move the shaded side (${result.sunEast}, ${result.sunWest})`);
    errors("scale, arrow and sun", page);
  } finally {
    chrome.stop();
    servers.stop();
  }
  if (problems.length) {
    console.error("check_interface FAILED:\n" + problems.join("\n"));
    process.exit(1);
  }
  console.log("check_interface: all good");
}

main().catch((error) => {
  console.error("check_interface FAILED:", error);
  process.exit(1);
});
