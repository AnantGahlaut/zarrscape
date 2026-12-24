// Reading a zarrscape store over HTTP, the way the viewer does: zarrscape.json first, then each
// shard's index once (a request for its last bytes), then single tiles by byte range, unzipped in the browser.
// Runs in browsers and in Node (both have fetch and DecompressionStream), so the checks can test it directly.

export const TILE_SIZE = 256;
export const NO_DATA = -32768;
const INDEX_ENTRY_BYTES = 16; // per tile: offset and length, two little-endian 64-bit numbers
const CHECKSUM_BYTES = 4; // the index's crc32c, after the entries
const EMPTY_WORD = 0xffffffff; // an empty tile's offset and length are 2^64 - 1: every 32-bit half is all ones
// the element types a tile can hold (display tiles are int16; a precise copy keeps its source's type)
const TYPED_ARRAYS = {
  int8: Int8Array,
  uint8: Uint8Array,
  int16: Int16Array,
  uint16: Uint16Array,
  int32: Int32Array,
  uint32: Uint32Array,
  int64: BigInt64Array,
  uint64: BigUint64Array,
  float32: Float32Array,
  float64: Float64Array,
};

/** A store's description and tiles, read over HTTP. */
export class StoreReader {
  /**
   * @param {string} url the store's address (its folder, ending in "/" or not)
   * @param {object} [options]
   * @param {number} [options.maxShardIndexes] how many shard indexes to keep (the oldest are dropped first)
   * @param {typeof fetch} [options.fetchFunction] the fetch to use (tests pass their own)
   */
  constructor(url, { maxShardIndexes = 1024, fetchFunction = globalThis.fetch.bind(globalThis) } = {}) {
    this.url = url.endsWith("/") ? url : url + "/";
    this.fetchFunction = fetchFunction;
    this.maxShardIndexes = maxShardIndexes;
    this.shardIndexes = new Map(); // shard address -> its index (or a promise of it), most recently used last
    this.description = null;
    this.requests = 0;
    this.bytes = 0;
    this.ranges = false;
  }

  /** Read zarrscape.json (never from a cache: a rebuilt store must be seen at once). */
  async open() {
    const response = await this.fetchFunction(this.url + "zarrscape.json", { cache: "no-store" });
    if (!response.ok) {
      throw new Error(`no zarrscape store at ${this.url} (zarrscape.json: HTTP ${response.status})`);
    }
    this.description = await response.json();
    this.requests += 1;
    return this.description;
  }

  /** The layer with this key ("name" or "name@YYYY-MM-DD"), or by its name alone: its latest date (as zarrscape.view). */
  layer(key) {
    const layers = this.description.layers;
    const found = layers.find((layer) => layer.key === key) ??
      layers.filter((layer) => layer.name === key).sort((a, b) => (a.date ?? "").localeCompare(b.date ?? "")).at(-1);
    if (!found) {
      throw new Error(`the store has no layer ${key}`);
    }
    return found;
  }

  /** The address of a file in the store, tagged with the store's build so an older copy is never reused. */
  address(path) {
    return `${this.url}${path}?v=${encodeURIComponent(this.description.build)}`;
  }

  /**
   * Read one tile: 256 x 256 values (row by row; int16 codes for display tiles), or null when it holds no data.
   * @param {object} level a level entry of the layer (path, shape, tiles_per_shard), or its precise copy (with dtype)
   * @param {number} row the tile's row in the level
   * @param {number} col the tile's column in the level
   * @param {number|null} [band] the band of a band layer (null for one-band layers)
   * @param {AbortSignal} [signal] to cancel a tile no longer wanted
   */
  async tile(level, row, col, band = null, signal = undefined) {
    const Typed = TYPED_ARRAYS[level.dtype || "int16"];
    if (!Typed) throw new Error(`tiles of type ${level.dtype} can't be read`);
    const tilesPerShard = level.tiles_per_shard;
    const shardRow = Math.floor(row / tilesPerShard);
    const shardCol = Math.floor(col / tilesPerShard);
    const bandPart = band === null ? "" : `${band}/`;
    const shardPath = `${level.path}/c/${bandPart}${shardRow}/${shardCol}`;
    const index = await this.shardIndex(shardPath, tilesPerShard, signal);
    if (index === null) {
      return null; // no shard file: no data anywhere in it
    }
    const entry = ((row % tilesPerShard) * tilesPerShard + (col % tilesPerShard)) * 4;
    const offsetLow = index[entry];
    const offsetHigh = index[entry + 1];
    const lengthLow = index[entry + 2];
    const lengthHigh = index[entry + 3];
    if (offsetLow === EMPTY_WORD && offsetHigh === EMPTY_WORD && lengthLow === EMPTY_WORD && lengthHigh === EMPTY_WORD) {
      return null; // an empty tile: no data
    }
    const offset = offsetHigh * 2 ** 32 + offsetLow;
    const length = lengthHigh * 2 ** 32 + lengthLow;
    // Chrome reads one range of an address at a time, so each tile gets its own address (the host ignores the extra part)
    const ownAddress = this.ranges ? `&tile=${offset}` : "";
    const response = await this.fetchFunction(this.address(shardPath) + ownAddress, {
      headers: { Range: `bytes=${offset}-${offset + length - 1}` },
      signal,
    });
    if (response.status !== 206 && response.status !== 200) {
      throw new Error(`tile ${shardPath} (${row}, ${col}): HTTP ${response.status}`);
    }
    let compressed = await response.arrayBuffer();
    this.requests += 1;
    this.bytes += compressed.byteLength;
    if (response.status === 200) {
      // a server that ignores ranges sends the whole shard: the tile is the part asked for
      compressed = compressed.slice(offset, offset + length);
    }
    if (compressed.byteLength !== length) {
      throw new Error(`tile ${shardPath} (${row}, ${col}): ${compressed.byteLength} bytes, not ${length}`);
    }
    const unzipped = await new Response(
      new Blob([compressed]).stream().pipeThrough(new DecompressionStream("gzip")),
    ).arrayBuffer();
    if (unzipped.byteLength !== TILE_SIZE * TILE_SIZE * Typed.BYTES_PER_ELEMENT) {
      throw new Error(`tile ${shardPath} (${row}, ${col}): unzipped to ${unzipped.byteLength} bytes`);
    }
    return new Typed(unzipped); // the tiles are little-endian, as every browser's typed arrays are
  }

  /**
   * A shard's index as 32-bit words (offset low, offset high, length low, length high per tile), or null when the
   * shard doesn't exist. Read once (a request for the shard's last bytes) and kept.
   */
  async shardIndex(shardPath, tilesPerShard, signal = undefined) {
    let entry = this.shardIndexes.get(shardPath);
    if (entry !== undefined) {
      this.shardIndexes.delete(shardPath); // most recently used goes last
      this.shardIndexes.set(shardPath, entry);
    } else {
      // one read per shard, shared by every tile waiting for it, so cancelling one tile never cancels it
      entry = this.readShardIndex(shardPath, tilesPerShard).then(
        (index) => {
          if (this.shardIndexes.get(shardPath) === entry) this.shardIndexes.set(shardPath, index);
          this.forgetOldIndexes();
          return index;
        },
        (error) => {
          this.shardIndexes.delete(shardPath); // a failed read is tried again next time
          throw error;
        },
      );
      this.shardIndexes.set(shardPath, entry);
    }
    return whileWanted(entry, signal);
  }

  async readShardIndex(shardPath, tilesPerShard) {
    const indexBytes = tilesPerShard * tilesPerShard * INDEX_ENTRY_BYTES + CHECKSUM_BYTES;
    const response = await this.fetchFunction(this.address(shardPath), { headers: { Range: `bytes=-${indexBytes}` } });
    this.requests += 1;
    if (response.status === 404) {
      return null;
    }
    if (response.status !== 206 && response.status !== 200) {
      throw new Error(`shard ${shardPath}: HTTP ${response.status}`);
    }
    if (response.status === 206) {
      this.ranges = true;
    }

    const buffer = await response.arrayBuffer();
    this.bytes += buffer.byteLength;
    // a server that ignores the range sends the whole shard: the index is still its last bytes
    const start = buffer.byteLength - indexBytes;
    if (start < 0) {
      throw new Error(`shard ${shardPath}: ${buffer.byteLength} bytes, too short for its index`);
    }
    return new Uint32Array(buffer.slice(start, start + indexBytes - CHECKSUM_BYTES));
  }

  forgetOldIndexes() {
    while (this.shardIndexes.size > this.maxShardIndexes) {
      const oldest = this.shardIndexes.keys().next().value;
      this.shardIndexes.delete(oldest);
    }
  }
}

/** A value, or a promise of one, given up on (with the signal's reason, an AbortError by default) if it aborts first. */
function whileWanted(value, signal) {
  if (!signal) return value;
  const reason = () => signal.reason ?? new DOMException("the tile is no longer wanted", "AbortError");
  if (signal.aborted) return Promise.reject(reason());
  return Promise.race([
    Promise.resolve(value),
    new Promise((_, reject) => {
      signal.addEventListener("abort", () => reject(reason()), { once: true });
    }),
  ]);
}
