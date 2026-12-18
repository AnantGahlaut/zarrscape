// The documentation's pictures: the viewer in a hidden Chrome at set views of the synthetic site and the giant test
// scene, saved as PNG files next to this script. Run again after the viewer changes:
//   node docs/images/make_images.js            (ONLY=demo,kinds makes some of them)
import { writeFileSync } from "node:fs";

import { finish, openPage, PAGE_HELPERS, startChrome, startServers } from "../../tests/viewer/helpers.js";

const SIZE = [1200, 700]; // the pictures' size in pixels
const FOLDER = new URL(".", import.meta.url);
// the synthetic site is 4 km across; its middle, seen from the south-west at about 45 degrees
const SITE_MIDDLE = [2000, 2000];

/** Open a view, move the camera, optionally tap the middle of the map, and save the picture. */
async function capture(chrome, url, name, { camera = null, tap = false } = {}) {
  const page = await openPage(chrome.port, url);
  try {
    await page.send("Emulation.setDeviceMetricsOverride", { width: SIZE[0], height: SIZE[1], deviceScaleFactor: 1, mobile: false });
    const middle = await page.run(`async () => {
      ${PAGE_HELPERS}
      const engine = await waitEngine();
      const settle = async () => {
        if (!(await waitReady(engine, 180000))) throw new Error("the view never finished loading");
        await picture(engine);
      };
      await settle();
      const camera = ${JSON.stringify(camera)};
      if (camera) {
        const [east, south] = camera.target;
        engine.camera.target = [east, engine.groundY(east, south) ?? engine.camera.target[1], south];
        engine.camera.pitch = camera.pitch;
        engine.camera.yaw = camera.yaw;
        engine.camera.distance = camera.distance;
        engine.moved();
        await settle();
        // finer ground has arrived: put the camera's target on it
        engine.camera.target[1] = engine.groundY(east, south) ?? engine.camera.target[1];
        engine.moved();
        await settle();
      }
      const [left, top, width, height] = engine.mapBoxes()[0];
      return [left + width / 2, top + height / 2];
    }`);
    if (tap) {
      await page.mouse([middle]);
      await page.run(`async () => {
        ${PAGE_HELPERS}
        for (let waited = 0; waited < 10000; waited += 100) {
          const shown = document.querySelector(".readout");
          if (shown && !shown.hidden && shown.textContent) return;
          await sleep(100);
        }
        throw new Error("the tapped value never showed");
      }`);
    }
    const shot = await page.send("Page.captureScreenshot", { format: "png" });
    if (page.errors.length) throw new Error(`console errors: ${page.errors.slice(0, 2).join(" | ")}`);
    writeFileSync(new URL(`${name}.png`, FOLDER), Buffer.from(shot.data, "base64"));
    console.log(`${name}.png`);
  } finally {
    page.close();
  }
}

async function main() {
  const servers = await startServers(["--synthetic"]);
  const chrome = await startChrome();
  const site = servers.views.synthetic;
  const oblique = (distance) => ({ target: SITE_MIDDLE, pitch: 0.75, yaw: 0.65, distance });
  const pictures = [
    ["demo", `${site}&layer=snow`, { camera: oblique(5200) }],
    ["kinds", `${site}&layer=snow&layer=model_error&layer=landcover&layer=image:true%20colour`, { camera: oblique(5600) }],
    ["linked", `${site}&layer=snow&layer=model`, { camera: oblique(5200) }],
    ["tap", `${site}&layer=snow`, { camera: { target: SITE_MIDDLE, pitch: 0.95, yaw: 0.65, distance: 1600 }, tap: true }],
    ["shading-soft", `${site}&layer=landcover`, { camera: oblique(4200) }],
    ["shading-sun", `${site}&layer=landcover&shading=sun&sun=225,25`, { camera: oblique(4200) }],
    // the 1,000 km test scene at its 1 cm cells, near its far corner
    ["giant", `${servers.views.giant}&layer=pattern`, { camera: { target: [999_990.05, 999_990.05], pitch: 0.9, yaw: 0.4, distance: 0.8 } }],
  ];
  const only = process.env.ONLY ? process.env.ONLY.split(",") : null;
  try {
    for (const [name, url, options] of pictures) {
      if (only === null || only.includes(name)) await capture(chrome, url, name, options);
    }
  } finally {
    chrome.stop();
    servers.stop();
  }
  finish("make_images: all saved");
}

main().catch((error) => {
  console.error("make_images FAILED:", error);
  process.exit(1);
});
