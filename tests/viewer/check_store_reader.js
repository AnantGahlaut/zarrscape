// Check the viewer's store reader (src/zarrscape/viewer/store.js) against what Python reads: tiles of the giant
// test scene (made on request) and of a small real store, through shard indexes and byte ranges; also through a
// server that ignores byte ranges, with few shard indexes kept, an empty tile inside a shard, and a cancelled read
// that is asked for again.
// Run: node tests/viewer/check_store_reader.js   (PYTHON may name the Python to use)
import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import { createInterface } from "node:readline";
import { gzipSync } from "node:zlib";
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

/** The addresses asked for as two tiles of one shard are read from a host that answers byte ranges, or doesn't. */
async function tileAddresses(answersRanges) {
  const tile = gzipSync(new Uint8Array(256 * 256 * 2));
  const index = new DataView(new ArrayBuffer(2 * 2 * 16 + 4)); // 2 x 2 tiles, then the checksum
  for (let number = 0; number < 4; number++) {
    index.setBigUint64(number * 16, BigInt(number * tile.length), true);
    index.setBigUint64(number * 16 + 8, BigInt(tile.length), true);
  }
  const shard = Buffer.concat([tile, tile, tile, tile, new Uint8Array(index.buffer)]);
  const addresses = [];
  const fetchFunction = async (url, { headers }) => {
    addresses.push(url);
    if (!answersRanges) return new Response(shard);
    const [, first, last] = headers.Range.match(/^bytes=(\d*)-(\d+)$/);
    const part = first === "" ? shard.subarray(-Number(last)) : shard.subarray(Number(first), Number(last) + 1);
    return new Response(part, { status: 206 });
  };
  const reader = new StoreReader("http://host/site.zarr", { fetchFunction });
  reader.description = { build: "1" };
  const level = { path: "base/0", tiles_per_shard: 2 };
  await reader.tile(level, 0, 0);
  await reader.tile(level, 0, 1);
  return addresses.slice(1); // after the index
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

    // the same tiles of the small store through a server that ignores byte ranges (it sends whole files), and
    // with only 2 shard indexes kept (so they are dropped and read again)
    const ignoringRanges = (url, options = {}) => fetch(url, { ...options, headers: {} });
    const plain = new StoreReader(store, { fetchFunction: ignoringRanges, maxShardIndexes: 2 });
    await plain.open();
    for (const round of [1, 2]) {
      for (const want of expected.store) {
        const level = plain.layer(want.layer).levels[want.level];
        const got = summary(await plain.tile(level, want.row, want.col, want.band ?? null));
        const wantSummary = { sum: want.sum, no_data: want.no_data, cells: want.cells };
        if (JSON.stringify(got) !== JSON.stringify(wantSummary)) {
          problems.push(`ignoring ranges, round ${round}: ${want.layer} tile (${want.row}, ${want.col}): got ${JSON.stringify(got)}`);
        }
      }
    }
    if (plain.shardIndexes.size > 2) problems.push(`${plain.shardIndexes.size} shard indexes kept, not at most 2`);

    // two tiles of one shard: each has its own address on a host with byte ranges (Chrome reads one range of an address
    // at a time), the same one on a host without (it sends the whole shard, which the browser can then keep)
    const own = await tileAddresses(true);
    if (own.length !== 2 || own[0] === own[1]) problems.push(`with byte ranges, two tiles of a shard share an address: ${own.join(", ")}`);
    const shared = await tileAddresses(false);
    if (shared.length !== 2 || shared[0] !== shared[1]) problems.push(`without byte ranges, two tiles of a shard have their own addresses: ${shared.join(", ")}`);

    // a precise copy of int64 values reads exactly (as BigInt), as Python reads it
    const exact = new StoreReader(store);
    await exact.open();
    const counts = exact.layer(expected.precise.layer);
    if (counts.precise?.dtype !== expected.precise.dtype) problems.push(`the counts' precise copy is ${counts.precise?.dtype}, not ${expected.precise.dtype}`);
    for (const [place, want] of Object.entries(expected.precise.cells)) {
      const [row, col] = place.split(",").map(Number);
      const tile = await exact.tile(counts.precise, Math.floor(row / 256), Math.floor(col / 256));
      const got = String(tile[(row % 256) * 256 + (col % 256)]);
      if (got !== want) problems.push(`int64 cell (${row}, ${col}): got ${got}, Python reads ${want}`);
    }

    // an empty tile inside a shard that exists (its index entry is 2^64 - 1): no data, and no error
    const scene = new StoreReader(giant);
    await scene.open();
    const finest = scene.layer("base").levels.at(-1); // one tile, in a shard with room for 64 x 64
    if ((await scene.tile(finest, 0, 0)) === null) problems.push("the giant scene's coarsest tile is empty");
    if ((await scene.tile(finest, 0, 1)) !== null) problems.push("an empty index entry doesn't read as no data");

    // a cancelled read fails as cancelled, and the same tile reads fine when asked for again
    const want = expected.store[0];
    const again = new StoreReader(store);
    await again.open();
    const level = again.layer(want.layer).levels[want.level];
    const controller = new AbortController();
    controller.abort(); // cancelled before its shard's index arrived
    const outcome = await again.tile(level, want.row, want.col, null, controller.signal).then(() => "read", (error) => error.name);
    if (outcome !== "AbortError") problems.push(`a cancelled read ended with ${outcome}, not AbortError`);
    // cancelling one tile doesn't fail another tile waiting for the same shard's index
    const other = new StoreReader(store);
    await other.open();
    const otherLevel = other.layer(want.layer).levels[want.level];
    const first = new AbortController();
    const cancelledFirst = other.tile(otherLevel, want.row, want.col, null, first.signal);
    const second = other.tile(otherLevel, want.row, want.col, null);
    first.abort();
    const firstOutcome = await cancelledFirst.then(() => "read", (error) => error.name);
    const secondSummary = summary(await second);
    if (firstOutcome !== "AbortError") problems.push(`the first, cancelled read ended with ${firstOutcome}`);
    if (JSON.stringify(secondSummary) !== JSON.stringify({ sum: want.sum, no_data: want.no_data, cells: want.cells })) {
      problems.push(`a tile sharing a shard index with a cancelled one read wrongly: ${JSON.stringify(secondSummary)}`);
    }
    const retried = summary(await again.tile(level, want.row, want.col));
    if (JSON.stringify(retried) !== JSON.stringify({ sum: want.sum, no_data: want.no_data, cells: want.cells })) {
      problems.push(`a cancelled tile read wrongly when asked for again: ${JSON.stringify(retried)}`);
    }
    console.log(`ignoring ranges: ${expected.store.length} tiles x 2 rounds compared, ${plain.requests} requests; empty entry, cancel and retry checked`);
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
