// Shared by the headless viewer checks: start the Python servers, start Chrome, and drive a page through the
// DevTools protocol (Node's own WebSocket; no npm packages).
//
// Nothing a check starts may outlive it. Its browsers and servers are ended when it exits, fails or is interrupted;
// the Python server also ends the browsers when the check's end of its pipe closes (so even a check killed outright
// leaves nothing running); and every check stops itself after a time limit.
import { spawn, spawnSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createInterface } from "node:readline";

export const PYTHON = process.env.PYTHON || (existsSync(".venv/Scripts/python.exe") ? ".venv/Scripts/python.exe" : "python");

// how long a check may run before it stops itself (CI draws in software, far slower); CHECK_TIME_LIMIT_MS overrides
const TIME_LIMIT_MS = Number(process.env.CHECK_TIME_LIMIT_MS) || (process.env.CI ? 90 : 30) * 60 * 1000;
const browsers = new Set(); // the Chrome processes started here, still running
const servers = new Set(); // the Python servers started here, still running

/** End every browser and server this check started (also called as the process exits). */
function endEverything() {
  for (const browser of browsers) endBrowser(browser);
  for (const server of servers) {
    server.stdin.end();
    server.kill();
  }
  servers.clear();
}

/** Tell every running server a line ("watch <pid>", "unwatch <pid>"); one that just ended is skipped. */
function tellServers(line) {
  for (const server of servers) {
    if (server.exitCode === null && server.signalCode === null && server.stdin.writable) server.stdin.write(line);
  }
}

/** End a browser with all its own processes (its GPU process, its pages); one that already ended is left alone. */
function endBrowser(browser) {
  browsers.delete(browser);
  tellServers(`unwatch ${browser.pid}\n`);
  // its process number may already belong to another program (Windows reuses them soon)
  if (browser.exitCode !== null || browser.signalCode !== null) return;
  if (process.platform === "win32") {
    spawnSync("taskkill", ["/PID", String(browser.pid), "/T", "/F"], { stdio: "ignore", windowsHide: true });
  } else {
    try {
      process.kill(-browser.pid, "SIGKILL"); // its process group (it was started as one)
    } catch {
      browser.kill("SIGKILL");
    }
  }
}

let finished = false; // set by finish(): a check that ends without it failed (a browser or server stopped under it)

/** Say a check reached its end and passed (else ending is a failure, even with nothing thrown). */
export function finish(message) {
  finished = true;
  console.log(message);
}

process.on("exit", (code) => {
  endEverything();
  if (code === 0 && !finished) {
    console.error("the check ended without finishing (did Chrome or a server stop under it?)");
    process.exitCode = 1;
  }
});
for (const signal of ["SIGINT", "SIGTERM", "SIGHUP"]) {
  process.on(signal, () => {
    endEverything();
    process.exit(130);
  });
}
setTimeout(() => {
  const limit = TIME_LIMIT_MS >= 60000 ? `${Math.round(TIME_LIMIT_MS / 60000)} minutes` : `${Math.round(TIME_LIMIT_MS / 1000)} seconds`;
  console.error(`the check ran for more than ${limit}; stopping it and its browsers`);
  process.exit(1);
}, TIME_LIMIT_MS).unref();

const CHROME_PLACES = [
  process.env.CHROME_PATH,
  "C:/Program Files/Google/Chrome/Application/chrome.exe",
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  "/usr/bin/google-chrome",
  "/usr/bin/google-chrome-stable",
  "/usr/bin/chromium",
];

/** Start tests/viewer/serve_for_checks.py and read the line it prints (addresses and expected values). */
export async function startServers(args = []) {
  const helper = spawn(PYTHON, ["tests/viewer/serve_for_checks.py", ...args], {
    stdio: ["pipe", "pipe", "inherit"],
    windowsHide: true,
  });
  servers.add(helper);
  helper.once("exit", () => servers.delete(helper));
  helper.stdin.on("error", () => {}); // a write as it ends (EPIPE): it is ending anyway
  for (const browser of browsers) helper.stdin.write(`watch ${browser.pid}\n`);
  const line = await new Promise((resolve, reject) => {
    createInterface({ input: helper.stdout }).once("line", resolve);
    helper.once("exit", (code) => reject(new Error(`the Python helper ended (exit ${code})`)));
  });
  return {
    ...JSON.parse(line),
    stop: () => {
      servers.delete(helper);
      helper.stdin.end(); // it ends its servers, and any browser still watched
    },
  };
}

// CI machines have no GPU: Chrome draws in software, many times slower, and a frame blocks the page's own work (tile
// responses wait for it). A smaller window there keeps frames to a few hundred milliseconds; every check's limits
// are relative to the picture, and 1 cm cells still span about 10 pixels in the giant scene's close-up.
const WINDOW = process.env.CI ? [720, 450] : [1280, 800];

/** Start a headless Chrome with its own profile; returns {port, stop}. */
export async function startChrome({ width = WINDOW[0], height = WINDOW[1] } = {}) {
  const chrome = CHROME_PLACES.find((place) => place && existsSync(place));
  if (!chrome) throw new Error("no Chrome found (set CHROME_PATH)");
  const profile = mkdtempSync(join(tmpdir(), "zarrscape-check-"));
  // on a CI machine running Linux, Chrome's sandbox can't start (newer Ubuntu blocks it); a throwaway machine
  // doesn't need it
  const sandbox = process.env.CI && process.platform === "linux" ? ["--no-sandbox"] : [];
  // CHROME_ARGS adds flags, e.g. "--use-angle=swiftshader" to draw in software here as CI machines do
  const extra = process.env.CHROME_ARGS ? process.env.CHROME_ARGS.split(" ").filter(Boolean) : [];
  // on a CI machine without a GPU, Chrome draws in software on every core; at low priority it leaves the test's
  // tile servers (Python) the time they need, so tiles arrive as they would on a real machine
  const lowPriority = process.env.CI && process.platform === "linux";
  const process_ = spawn(
    lowPriority ? "nice" : chrome,
    [
      ...(lowPriority ? ["-n", "15", chrome] : []),
      ...sandbox,
      ...extra,
      "--headless=new",
      "--remote-debugging-port=0",
      `--user-data-dir=${profile}`,
      `--window-size=${width},${height}`,
      "--enable-unsafe-swiftshader", // software WebGL where there is no GPU (CI machines)
      "--ignore-gpu-blocklist",
      "--no-first-run",
      "--no-default-browser-check",
      "about:blank",
    ],
    // its own process group on Linux and macOS, so it can be ended with every process it starts
    { stdio: ["ignore", "ignore", "pipe"], windowsHide: true, detached: process.platform !== "win32" },
  );
  browsers.add(process_);
  tellServers(`watch ${process_.pid}\n`); // the server ends it if we die
  process_.once("exit", () => {
    // ended by itself (a crash): forget it, so its process number is never ended later
    if (browsers.delete(process_)) tellServers(`unwatch ${process_.pid}\n`);
  });
  let chromeSaid = "";
  process_.stderr.on("data", (chunk) => {
    chromeSaid = (chromeSaid + chunk.toString()).slice(-3000);
  });
  // Chrome writes the port it chose into the profile
  let port = null;
  for (let attempt = 0; attempt < 200 && port === null; attempt++) {
    await sleep(100);
    try {
      port = Number(readFileSync(join(profile, "DevToolsActivePort"), "utf8").split("\n")[0]);
    } catch {
      port = null;
    }
  }
  if (!port) throw new Error(`Chrome didn't start its DevTools port; it said:
${chromeSaid}`);
  const stop = () => {
    endBrowser(process_);
    // the throwaway profile; Chrome may still hold a file in it for a moment (Windows), and that is no failure
    setTimeout(() => {
      try {
        rmSync(profile, { recursive: true, force: true, maxRetries: 5 });
      } catch {
        // left for the system's temporary-file cleanup
      }
    }, 500);
  };
  return { port, stop };
}

/**
 * Open a page in Chrome and talk to it: evaluate code, collect console errors and missing files. `before` is code
 * run in the page before its own (e.g. to stand in for the network).
 */
export async function openPage(port, url, { before = null } = {}) {
  const response = await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: "PUT" });
  const target = await response.json();
  const socket = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => {
    socket.addEventListener("open", resolve, { once: true });
    socket.addEventListener("error", reject, { once: true });
  });
  let nextId = 1;
  const waiting = new Map();
  const errors = [];
  const missing = [];
  // if the page or Chrome goes away, everything still waiting fails (else the check would end quietly, as passed)
  socket.addEventListener("close", () => {
    for (const { reject } of waiting.values()) reject(new Error("Chrome closed the page (did it crash?)"));
    waiting.clear();
  });
  socket.addEventListener("message", (event) => {
    const message = JSON.parse(event.data);
    if (message.id && waiting.has(message.id)) {
      const { resolve, reject } = waiting.get(message.id);
      waiting.delete(message.id);
      if (message.error) reject(new Error(message.error.message));
      else resolve(message.result);
    } else if (message.method === "Runtime.exceptionThrown") {
      errors.push(message.params.exceptionDetails.exception?.description || message.params.exceptionDetails.text);
    } else if (message.method === "Runtime.consoleAPICalled" && message.params.type === "error") {
      errors.push(message.params.args.map((arg) => arg.value ?? arg.description).join(" "));
    } else if (message.method === "Log.entryAdded" && message.params.entry.level === "error") {
      const entry = message.params.entry;
      // a missing shard (HTTP 404) means "no data here" in a store: the browser logs it, but it is no error
      if (entry.source === "network" && /status of 404/.test(entry.text)) {
        missing.push(entry.url || entry.text);
      } else {
        errors.push(entry.text);
      }
    }
  });
  const send = (method, params = {}) =>
    new Promise((resolve, reject) => {
      const id = nextId++;
      waiting.set(id, { resolve, reject });
      socket.send(JSON.stringify({ id, method, params }));
    });
  await send("Runtime.enable");
  await send("Log.enable");
  await send("Page.enable");
  if (before) await send("Page.addScriptToEvaluateOnNewDocument", { source: before });
  await send("Page.navigate", { url: url + (url.includes("?") ? "&" : "?") + "checks=1" });
  /** Run an async function's source in the page and return its result. */
  const run = async (source, timeoutMs = 600000) => {
    const result = await send("Runtime.evaluate", {
      expression: `(${source})()`,
      awaitPromise: true,
      returnByValue: true,
      timeout: timeoutMs,
    });
    if (result.exceptionDetails) {
      throw new Error(result.exceptionDetails.exception?.description || result.exceptionDetails.text);
    }
    return result.result.value;
  };
  // closing ends the tab too (open tabs would each keep drawing and holding their tile pool)
  const close = () => {
    socket.close();
    return fetch(`http://127.0.0.1:${port}/json/close/${target.id}`).catch(() => null);
  };
  /** Press and release the mouse at a point, or drag it along points (CSS pixels from the page's top-left). */
  const mouse = async (points, { button = "left" } = {}) => {
    const [first, ...rest] = points;
    await send("Input.dispatchMouseEvent", { type: "mousePressed", x: first[0], y: first[1], button, buttons: 1, clickCount: 1 });
    for (const [x, y] of rest) {
      await send("Input.dispatchMouseEvent", { type: "mouseMoved", x, y, button, buttons: 1 });
    }
    const [x, y] = points.at(-1);
    await send("Input.dispatchMouseEvent", { type: "mouseReleased", x, y, button, buttons: 0, clickCount: 1 });
  };
  return { run, send, mouse, errors, missing, close };
}

/** Code for the pages, as text to put into a page function: waiting for the engine, reading the picture. */
export const PAGE_HELPERS = `
  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const nextFrame = () => new Promise((resolve) => requestAnimationFrame(() => resolve()));
  const waitEngine = async () => {
    for (let waited = 0; !(window.__zarrscape && window.__zarrscape.patches); waited += 50) {
      if (document.body && document.body.dataset.error) throw new Error(document.body.dataset.error);
      if (waited > 60000) throw new Error("the engine didn't open the store");
      await sleep(50);
    }
    return window.__zarrscape;
  };
  // wait for every tile to arrive (without forcing redraws: the engine draws when a tile comes)
  const waitReady = async (engine, limitMs) => {
    const started = performance.now();
    engine.dirty = true;
    while (performance.now() - started < limitMs) {
      await sleep(100);
      if (engine.stats.ready) return true;
    }
    return false;
  };
  // draw a fresh frame and read it back: {width, height, data, at(x, y) -> [r, g, b] from the top-left}
  const picture = async (engine) => {
    engine.dirty = true;
    await nextFrame();
    const gl = engine.gl;
    const width = gl.drawingBufferWidth;
    const height = gl.drawingBufferHeight;
    const data = new Uint8Array(width * height * 4);
    gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, data);
    const ratio = width / engine.canvas.getBoundingClientRect().width;
    const at = (x, y) => {
      const px = Math.round(x * ratio);
      const py = height - 1 - Math.round(y * ratio);
      const index = (py * width + px) * 4;
      return [data[index], data[index + 1], data[index + 2]];
    };
    return { width, height, data, at };
  };
  // the share of the picture that isn't background
  const coverage = (data) => {
    let drawn = 0;
    let looked = 0;
    for (let index = 0; index < data.length; index += 4 * 97) {
      looked += 1;
      if (data[index] + data[index + 1] + data[index + 2] > 12) drawn += 1;
    }
    return drawn / looked;
  };
  const ramp = (stops, along) => {
    const position = Math.min(Math.max(along, 0), 1) * (stops.length - 1);
    const below = Math.floor(position);
    const above = Math.min(below + 1, stops.length - 1);
    const share = position - below;
    return stops[below].map((value, channel) => value * (1 - share) + stops[above][channel] * share);
  };
  const VIRIDIS = [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]];
  const GREYS = [[18, 20, 22], [80, 86, 90], [150, 156, 158], [212, 216, 216], [255, 255, 255]];
  const NO_COLOUR = [0.47 * 255, 0.49 * 255, 0.5 * 255];
  const differs = (got, want, tolerance = 4) => Math.max(...got.map((value, channel) => Math.abs(value - want[channel]))) > tolerance;
  const softwareRendering = (engine) => {
    const info = engine.gl.getExtension("WEBGL_debug_renderer_info");
    return /swiftshader|llvmpipe|software/i.test(info ? engine.gl.getParameter(info.UNMASKED_RENDERER_WEBGL) : "");
  };
`;

export function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}
