// What is drawn over the picture (minimal, set up in code): for each map its layer picker, colour bar and resolution
// (panels.js); for the whole screen one north arrow and scale bar (compass.js); a tapped value pinned to the ground
// (pin.js). Hidden keys: L (the layer drop-down of the map last touched), R (reset the view), F (full screen), + / -
// (height exaggeration), Esc (close the drop-down, then the pinned value).
//
// The panels are placed whenever they change, not only when a frame is drawn: opening a drop-down changes nothing
// in the 3D view, so no frame follows it.

import { Compass } from "./compass.js";
import { MAX_MAPS } from "./engine.js";
import { layerEntries, MapPanel } from "./panels.js";
import { PinnedValue } from "./pin.js";

const EXAGGERATION_STEP = 1.25;

export class Overlay {
  /**
   * @param {HTMLElement} root where the overlay goes (over the canvas)
   * @param {import("./engine.js").Engine} engine
   * @param {object} options menu (false hides the layer pickers), legend, info, scale, north
   */
  constructor(root, engine, options) {
    this.engine = engine;
    this.options = options;
    this.entries = layerEntries(engine.description);
    this.pickers = options.menu !== false;
    this.openMenu = -1; // the map whose drop-down is open
    this.panels = [];
    this.layout = "";
    this.element = document.createElement("div");
    this.element.className = "overlay";
    this.compass = new Compass({ north: options.north, scale: options.scale });
    this.pin = new PinnedValue();
    this.element.append(this.compass.element, this.pin.element);
    root.appendChild(this.element);
    window.addEventListener("keydown", (event) => this.handleKey(event));
    this.rebuild();
  }

  /** Build each map's panel again (after a layer, a map or the drop-down changed), and place everything. */
  rebuild() {
    for (const panel of this.panels) panel.element.remove();
    const engine = this.engine;
    if (this.openMenu >= engine.maps.length) this.openMenu = -1;
    const shown = new Set(engine.maps.map((map) => map.choice));
    this.panels = engine.maps.map((map, index) => {
      const picker = this.pickers && {
        entries: this.entries,
        shown,
        open: this.openMenu === index,
        canSplit: engine.maps.length < MAX_MAPS,
        canClose: engine.maps.length > 1,
        on: {
          toggle: () => this.toggleMenu(index),
          choose: (choice) => this.act(() => engine.setLayer(choice, index)),
          split: (choice) => this.act(() => engine.addMap(choice)),
          close: () => this.act(() => engine.removeMap(index)),
        },
      };
      return new MapPanel(engine, map, { picker, legend: this.options.legend, info: this.options.info });
    });
    this.element.prepend(...this.panels.map((panel) => panel.element));
    this.place();
  }

  /** Put each panel over its map, and the pinned value on its place. */
  place() {
    const boxes = this.engine.mapBoxes();
    this.panels.forEach((panel, index) => panel.place(boxes[index]));
    this.layout = JSON.stringify(boxes);
    this.pin.place(this.engine);
  }

  /** After a frame is drawn: follow the camera (arrow, scale, pinned value, cells drawn) and any change of layout. */
  update() {
    const engine = this.engine;
    if (JSON.stringify(engine.mapBoxes()) !== this.layout) this.place();
    else this.pin.place(engine);
    this.compass.update(engine);
    const target = engine.camera.target;
    this.panels.forEach((panel, index) => panel.showCells(engine.drawnCell(engine.maps[index], target[0], target[2])));
  }

  /** A tap on the maps (CSS pixels from the canvas's top-left): closes an open drop-down, else shows the value. */
  async tap(x, y) {
    if (this.openMenu >= 0) {
      this.toggleMenu(this.openMenu);
      return;
    }
    const hit = this.engine.pick(x, y);
    if (hit?.onGround) await this.pin.show(this.engine, hit);
    else this.pin.hide();
  }

  toggleMenu(index) {
    this.engine.lastMap = index;
    this.openMenu = this.openMenu === index ? -1 : index;
    this.rebuild();
  }

  /** Change the maps from a drop-down, then close it and rebuild the panels. */
  act(change) {
    this.openMenu = -1;
    change();
    this.rebuild();
  }

  handleKey(event) {
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    const engine = this.engine;
    const key = event.key.toLowerCase();
    if (key === "l" && this.pickers) {
      this.toggleMenu(Math.min(engine.lastMap, engine.maps.length - 1));
    } else if (key === "escape") {
      if (this.openMenu >= 0) this.toggleMenu(this.openMenu);
      else this.pin.hide();
    } else if (key === "r") {
      engine.resetView();
    } else if (key === "f") {
      if (document.fullscreenElement) document.exitFullscreen();
      else document.documentElement.requestFullscreen?.();
    } else if (key === "+" || key === "=") {
      engine.setExaggeration(engine.exaggeration * EXAGGERATION_STEP);
    } else if (key === "-" || key === "_") {
      engine.setExaggeration(engine.exaggeration / EXAGGERATION_STEP);
    }
  }
}
