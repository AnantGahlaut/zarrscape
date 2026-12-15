// Check the viewer's store reader (src/zarrscape/viewer/store.js) against what Python reads: tiles of the giant
// test scene (made on request) and of a small real store, through shard indexes and byte ranges.
// Run: node tests/viewer/check_store_reader.js   (PYTHON may name the Python to use)
import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import { createInterface } from "node:readline";
import { StoreReader } from "../../src/zarrscape/viewer/store.js";

const PYTHON = process.env.PYTHON || (existsSync(".venv/Scripts/python.exe") ? ".venv/Scripts/python.exe" : "python");

function summary(codes) {
  if (codes === null) {
    return null;
  }
  let sum = 0;
  let noData = 0;
  for (const code of codes) {
    sum += code;
    if (code === -32768) noData += 1;
  }
  return { sum, no_data: noData, cells: [codes[0], codes[17 * 256 + 200], codes[255 * 256 + 255]] };
}

async function main() {
  const helper = spawn(PYTHON, ["tests/viewer/serve_for_checks.py"], { stdio: ["pipe", "pipe", "inherit"], windowsHide: true });
  const firstLine = await new Promise((resolve, reject) => {
    createInterface({ input: helper.stdout }).once("line", resolve);
    helper.once("exit", (code) => reject(new Error(`the Python helper ended (exit ${code})`)));
  });
  const { giant, store, expected } = JSON.parse(firstLine);
  const problems = [];
  try {
    for (const [name, url] of [["giant", giant], ["store", store]]) {
      const reader = new StoreReader(url);
      await reader.open();
      for (const want of expected[name]) {
        const level = reader.layer(want.layer).levels[want.level];
        const got = summary(await reader.tile(level, want.row, want.col, want.band ?? null));
        const wantSummary = { sum: want.sum, no_data: want.no_data, cells: want.cells };
        const allEmpty = want.no_data === 65536;
        const same = allEmpty ? got === null || JSON.stringify(got) === JSON.stringify(wantSummary)
          : JSON.stringify(got) === JSON.stringify(wantSummary);
        if (!same) {
          problems.push(`${name} ${want.layer} band ${want.band ?? "-"} level ${want.level} tile (${want.row}, ${want.col}): got ${JSON.stringify(got)}, want ${JSON.stringify(wantSummary)}`);
        }
      }
      // a tile beyond the data (no shard file there) reads as "no data", without an error
      const coarsest = reader.layer("base").levels.at(-1);
      if ((await reader.tile(coarsest, 5000, 5000)) !== null) {
        problems.push(`${name}: a tile outside the store isn't empty`);
      }
      console.log(`${name}: ${expected[name].length} tiles compared, ${reader.requests} requests, ${(reader.bytes / 1e6).toFixed(2)} MB`);
    }
  } finally {
    helper.stdin.end();
  }
  if (problems.length) {
    console.error("check_store_reader FAILED:\n" + problems.join("\n"));
    process.exit(1);
  }
  console.log("check_store_reader: every tile matches what Python reads");
}

main().catch((error) => {
  console.error("check_store_reader FAILED:", error);
  process.exit(1);
});
