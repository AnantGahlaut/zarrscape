// A tapped cell's value, pinned to its place on the ground: it moves with the camera and stays until the next tap
// (or Esc), or until its map closes or shows another layer.

import { readout } from "./readout.js";

export class PinnedValue {
  constructor() {
    this.element = document.createElement("div");
    this.element.className = "readout panel";
    this.element.hidden = true;
    this.pin = null; // {map, east, south, metres}
    this.taps = 0; // each tap's number: only the latest one's value is shown
  }

  /**
   * Read the value at a tapped point of the ground and pin it there.
   * @param {import("./engine.js").Engine} engine
   * @param {{point: number[], map: number}} hit the tapped point (world coordinates) and its map
   */
  async show(engine, hit) {
    const tap = ++this.taps;
    const map = engine.maps[hit.map];
    const [east, y, south] = hit.point;
    let shown;
    try {
      shown = await readout(engine, map, east, south);
    } catch (error) {
      console.warn("zarrscape: the value there couldn't be read:", error);
      shown = null;
    }
    if (tap !== this.taps) return; // a later tap came first
    if (shown === null || !engine.maps.includes(map)) {
      this.hide();
      return;
    }
    const lines = [shown.title, ...shown.values, shown.place];
    this.element.replaceChildren(
      ...lines.map((text, index) => {
        const line = document.createElement("div");
        line.className = index === 0 ? "title" : index === lines.length - 1 ? "place" : "value";
        line.textContent = text;
        return line;
      }),
    );
    this.element.dataset.raw = JSON.stringify(shown.raw);
    // the height in metres, so the pin keeps its place when the exaggeration changes
    this.pin = { map, east, south, metres: y / engine.exaggeration + engine.heightReference };
    this.place(engine);
  }

  hide() {
    this.taps += 1; // a value still loading is not shown
    this.pin = null;
    this.element.hidden = true;
  }

  /** Keep the label on its place; hidden while that is out of its map's view, gone once its map is. */
  place(engine) {
    if (!this.pin) return;
    const index = engine.maps.indexOf(this.pin.map);
    if (index < 0) {
      this.hide();
      return;
    }
    const at = engine.screenPoint([this.pin.east, engine.worldY(this.pin.metres), this.pin.south], index);
    const [left, top, width, height] = engine.mapBoxes()[index];
    const inside = at !== null && at[0] >= left && at[0] <= left + width && at[1] >= top && at[1] <= top + height;
    this.element.hidden = !inside;
    if (inside) {
      this.element.style.left = `${at[0]}px`;
      this.element.style.top = `${at[1]}px`;
    }
  }
}
