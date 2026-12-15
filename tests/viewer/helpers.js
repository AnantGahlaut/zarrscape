// Shared by the headless viewer checks: start the Python servers, start Chrome, and drive a page through the
// DevTools protocol (Node's own WebSocket; no npm packages).
import { spawn } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createInterface } from "node:readline";

export const PYTHON = process.env.PYTHON || (existsSync(".venv/Scripts/python.exe") ? ".venv/Scripts/python.exe" : "python");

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
  const line = await new Promise((resolve, reject) => {
    createInterface({ input: helper.stdout }).once("line", resolve);
    helper.once("exit", (code) => reject(new Error(`the Python helper ended (exit ${code})`)));
  });
  return { ...JSON.parse(line), stop: () => helper.stdin.end() };
}

/** Start a headless Chrome with its own profile; returns {port, stop}. */
export async function startChrome({ width = 1280, height = 800 } = {}) {
  const chrome = CHROME_PLACES.find((place) => place && existsSync(place));
  if (!chrome) throw new Error("no Chrome found (set CHROME_PATH)");
  const profile = mkdtempSync(join(tmpdir(), "zarrscape-check-"));
  // on a CI machine running Linux, Chrome's sandbox can't start (newer Ubuntu blocks it); a throwaway machine
  // doesn't need it
  const sandbox = process.env.CI && process.platform === "linux" ? ["--no-sandbox"] : [];
  const process_ = spawn(
    chrome,
    [
      ...sandbox,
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
    { stdio: ["ignore", "ignore", "pipe"], windowsHide: true },
  );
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
    process_.kill();
    setTimeout(() => rmSync(profile, { recursive: true, force: true, maxRetries: 5 }), 500);
  };
  return { port, stop };
}

/** Open a page in Chrome and talk to it: evaluate code, collect console errors. */
export async function openPage(port, url) {
  const response = await fetch(`http://127.0.0.1:${port}/json/new?${encodeURIComponent(url)}`, { method: "PUT" });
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
  return { run, errors, missing, close: () => socket.close() };
}

export function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}
