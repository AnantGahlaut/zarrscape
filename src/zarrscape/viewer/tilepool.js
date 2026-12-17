// The tiles behind the picture: which are on the GPU (a fixed pool of texture slots; the tile unused longest makes
// room), which are loading (a few at a time, the most wanted first, cancelled once nobody wants them), which hold no
// data, and which failed or hung (asked for again later, waiting longer each time).
//
// Each frame the engine says which tiles it wants, with a priority (lower first). Loading carries on between frames
// (each tile that arrives starts the next), and arrivals go to the GPU at the start of the next frame, for a few
// milliseconds at most, so many tiles arriving together don't stall a frame.

const REQUESTS_AT_ONCE = 8;
const FORGET_AFTER_FRAMES = 30; // a loading tile not wanted for this many frames is cancelled
const UPLOAD_MS_PER_FRAME = 4; // tiles go to the GPU for at most this long per frame...
const UPLOADS_AT_LEAST = 8; // ...but at least this many, so slow frames (software rendering) still load
const REQUEST_TIMEOUT_MS = 20000; // a tile request that takes longer is given up and counts as failed
const RETRY_FIRST_MS = 500; // a failed tile is asked for again after this, doubling each time
const RETRY_MOST_MS = 30000;
const REPORT_AFTER_FAILURES = 3; // a tile failing this often is reported (and still retried)
const MAX_ERRORS_KEPT = 50;
const MAX_KEYS_KEPT = 50000; // the empty, failed and fetched tiles noted, at most (the oldest are forgotten)

export class TilePool {
  /**
   * @param {object} spec
   * @param {import("./store.js").StoreReader} spec.reader reads the tiles
   * @param {{slots: number, upload: (slot: number, codes: Int16Array) => void}} spec.renderer holds them on the GPU
   * @param {(key: string, request: object, codes: Int16Array) => void} [spec.onArrival] called with each tile that
   *   holds data, as it arrives
   * @param {(key: string) => void} [spec.onDrop] called when an arrived tile leaves: the GPU, or the queue to it
   * @param {() => void} [spec.onChange] called when something changed that a new frame should show
   * @param {number} [spec.requestTimeoutMs] how long a tile request may take before it is given up
   */
  constructor({ reader, renderer, onArrival = () => {}, onDrop = () => {}, onChange = () => {}, requestTimeoutMs = REQUEST_TIMEOUT_MS }) {
    this.reader = reader;
    this.requestTimeoutMs = requestTimeoutMs;
    this.renderer = renderer;
    this.onArrival = onArrival;
    this.onDrop = onDrop;
    this.onChange = onChange;
    this.onGpu = new Map(); // key -> {slot, used (the frame it was last drawn in)}
    this.freeSlots = Array.from({ length: renderer.slots }, (_, slot) => renderer.slots - 1 - slot);
    this.empty = new Set(); // tiles that hold no data (a missing shard, an empty index entry)
    this.loading = new Map(); // key -> {controller, wanted (the frame it was last wanted in), started (ms)}
    this.arrivals = new Map(); // key -> codes: arrived, waiting for their turn to go to the GPU
    this.failures = new Map(); // key -> {count, retryAt, message}
    this.fetches = new Map(); // key -> how many times it was fetched, not counting tries again after a failure
    // the most times one tile was fetched, tries again after a failure not counted (those back off by design): a
    // tile fetched over and over is a bug
    this.mostFetches = 0;
    this.errors = []; // messages of tiles that keep failing
    this.wanted = new Map(); // key -> {request, priority}: this frame's
    this.frame = 0;
    this.retries = new Set(); // timers of failed tiles' next tries
    this.closed = false;
  }

  /** Stop: cancel every tile loading and every try still to come (nothing more is fetched). */
  close() {
    this.closed = true;
    for (const timer of this.retries) clearTimeout(timer);
    this.retries.clear();
    for (const loading of this.loading.values()) loading.controller.abort();
    this.loading.clear();
  }

  /** How many tiles the GPU holds at most. */
  get slots() {
    return this.renderer.slots;
  }

  /**
   * Start a frame: the tiles wanted now (key -> {request, priority}). Starts loading the most wanted, cancels the
   * unwanted, and puts arrived tiles on the GPU.
   */
  update(wanted, frame) {
    this.wanted = wanted;
    this.frame = frame;
    this.load();
    this.upload();
  }

  /** Whether a tile can be drawn: it is on the GPU, or it holds no data. */
  ready(key) {
    return this.onGpu.has(key) || this.empty.has(key);
  }

  /** A tile's slot for drawing (marked as used this frame): -1 when it holds no data, null when not held yet. */
  slot(key) {
    const entry = this.onGpu.get(key);
    if (entry) {
      entry.used = this.frame;
      return entry.slot;
    }
    return this.empty.has(key) ? -1 : null;
  }

  /** The wanted tiles that can't be drawn yet: how many, how many keep failing, the longest one has been loading. */
  pending() {
    const keys = [...this.wanted.keys()].filter((key) => !this.ready(key));
    const now = performance.now();
    const loadingFor = Math.max(0, ...[...this.loading.values()].map((loading) => now - loading.started));
    return { count: keys.length, failing: keys.filter((key) => this.failures.has(key)).length, longestLoadingMs: Math.round(loadingFor) };
  }

  /** Whether any tile is still loading. */
  get busy() {
    return this.loading.size > 0;
  }

  /** Start the most wanted tiles that aren't loading yet; cancel the ones nobody wants any more. */
  load() {
    if (this.closed) return;
    for (const [key, loading] of this.loading) {
      if (this.wanted.has(key)) {
        loading.wanted = this.frame;
      } else if (this.frame - loading.wanted > FORGET_AFTER_FRAMES) {
        loading.controller.abort();
        this.loading.delete(key);
      }
    }
    const room = REQUESTS_AT_ONCE - this.loading.size;
    if (room <= 0) return;
    const now = performance.now();
    const next = [...this.wanted.entries()]
      .filter(([key]) => !this.ready(key) && !this.loading.has(key) && !this.arrivals.has(key))
      .filter(([key]) => !(this.failures.get(key)?.retryAt > now))
      .sort((a, b) => a[1].priority - b[1].priority)
      .slice(0, room);
    for (const [key, { request }] of next) this.fetch(key, request);
  }

  fetch(key, request) {
    const controller = new AbortController();
    // a request that hangs (a stalled connection, a busy server) is given up, and tried again like any failure
    const timer = setTimeout(() => controller.abort(new DOMException("the tile took too long", "TimeoutError")), this.requestTimeoutMs);
    this.loading.set(key, { controller, wanted: this.frame, started: performance.now() });
    const retry = this.failures.has(key);
    const fetched = (this.fetches.get(key) || 0) + (retry ? 0 : 1);
    remember(this.fetches, key, fetched);
    this.mostFetches = Math.max(this.mostFetches, fetched);
    this.reader
      .tile(request.level, request.row, request.col, request.source.band, controller.signal)
      .then((codes) => {
        this.failures.delete(key);
        this.received(key, request, codes);
        this.onChange(); // a tile to draw (or one known to be empty)
      })
      .catch((error) => {
        if (error.name !== "AbortError") this.failed(key, error); // cancelled because unwanted: no failure
      })
      .finally(() => {
        clearTimeout(timer);
        if (this.loading.get(key)?.controller === controller) this.loading.delete(key);
        this.load(); // the next wanted tile at once, not at the next frame (frames may be slow)
      });
  }

  /** A tile came: noted as empty, or queued for the GPU. A tile that is already there is ignored. */
  received(key, request, codes) {
    if (codes === null) {
      this.empty.add(key);
      if (this.empty.size > MAX_KEYS_KEPT) this.empty.delete(this.empty.values().next().value);
      return;
    }
    if (this.onGpu.has(key)) return; // it came twice (a cancelled request that finished anyway)
    this.onArrival(key, request, codes);
    this.arrivals.set(key, codes);
  }

  /** A tile failed (the network, a server error): ask again later, waiting longer each time; report it if it keeps on. */
  failed(key, error) {
    const count = (this.failures.get(key)?.count || 0) + 1;
    const delay = Math.min(RETRY_MOST_MS, RETRY_FIRST_MS * 2 ** (count - 1));
    const message = String(error.message || error);
    remember(this.failures, key, { count, retryAt: performance.now() + delay, message });
    if (count === REPORT_AFTER_FAILURES && this.errors.length < MAX_ERRORS_KEPT) this.errors.push(message);
    // tried again by loading alone: a failure changes nothing on screen, so it never makes the picture redraw (a
    // page left open after its server stopped stays idle)
    const timer = setTimeout(() => {
      this.retries.delete(timer);
      this.load();
    }, delay + 10);
    this.retries.add(timer);
  }

  /**
   * Put arrived tiles on the GPU, the most wanted first, for at most UPLOAD_MS_PER_FRAME (but at least
   * UPLOADS_AT_LEAST tiles); the rest wait for the next frame. Tiles no longer wanted are dropped.
   */
  upload() {
    const started = performance.now();
    const queue = [];
    for (const [key, codes] of this.arrivals) {
      if (this.wanted.has(key)) {
        queue.push({ key, codes, priority: this.wanted.get(key).priority });
      } else {
        this.arrivals.delete(key);
        this.onDrop(key);
      }
    }
    queue.sort((a, b) => a.priority - b.priority);
    let uploaded = 0;
    for (const { key, codes } of queue) {
      if (uploaded >= UPLOADS_AT_LEAST && performance.now() - started > UPLOAD_MS_PER_FRAME) {
        this.onChange(); // the rest next frame
        return;
      }
      if (this.place(key, codes)) {
        this.arrivals.delete(key);
        uploaded += 1;
      }
    }
  }

  /** Put a tile into a free slot, or into that of the tile unused longest; false when every slot is in use now. */
  place(key, codes) {
    let slot = this.freeSlots.pop();
    if (slot === undefined) {
      let oldestKey = null;
      let oldestUse = Infinity;
      for (const [heldKey, entry] of this.onGpu) {
        if (entry.used < oldestUse && entry.used < this.frame) {
          oldestUse = entry.used;
          oldestKey = heldKey;
        }
      }
      if (oldestKey === null) return false;
      slot = this.onGpu.get(oldestKey).slot;
      this.onGpu.delete(oldestKey);
      this.onDrop(oldestKey);
    }
    this.renderer.upload(slot, codes);
    this.onGpu.set(key, { slot, used: this.frame });
    return true;
  }
}

/** Note a key's value in a map that keeps at most MAX_KEYS_KEPT keys (the oldest go first). */
function remember(map, key, value) {
  map.delete(key);
  map.set(key, value);
  if (map.size > MAX_KEYS_KEPT) map.delete(map.keys().next().value);
}
