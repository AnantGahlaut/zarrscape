// The north arrow and the scale bar: one of each for the whole screen (linked maps share the camera), top-left.

import { lengthText, roundLength } from "./format.js";

const SCALE_PIXELS = [60, 130]; // the scale bar's length on the screen stays in this range
const ARROW =
  '<svg viewBox="0 0 24 24" width="22" height="22"><path d="M12 2 L17 20 L12 16 L7 20 Z"/></svg><span>N</span>';

export class Compass {
  /** @param {{north: boolean, scale: boolean}} shown which parts to show */
  constructor(shown) {
    this.element = document.createElement("div");
    this.element.className = "compass panel";
    this.arrow = document.createElement("div");
    this.arrow.className = "arrow";
    this.arrow.innerHTML = ARROW;
    this.scale = document.createElement("div");
    this.scale.className = "scale";
    this.bar = document.createElement("div");
    this.bar.className = "bar";
    this.length = document.createElement("span");
    this.length.className = "length";
    this.scale.append(this.bar, this.length);
    this.element.append(this.arrow, this.scale);
    this.arrow.hidden = !shown.north;
    this.scale.hidden = !shown.scale;
    this.element.hidden = !shown.north && !shown.scale;
  }

  /**
   * Turn the arrow towards north and size the scale bar, both at the ground in the middle of the first map (where the
   * scale is exact; a tilted view shrinks towards the horizon, as on any web map).
   * @param {import("./engine.js").Engine} engine
   */
  update(engine) {
    if (this.element.hidden) return;
    const [left, top, width, height] = engine.mapBoxes()[0];
    const hit = engine.pick(left + width / 2, top + height / 2);
    const middle = hit?.onGround ? hit.point : engine.camera.target;
    const centre = engine.screenPoint(middle, 0);
    if (!centre) return;
    const reach = Math.max(engine.camera.distance * 0.05, 1e-6);
    // north is towards smaller "south" (z): the arrow points where north lies on the screen
    const north = engine.screenPoint([middle[0], middle[1], middle[2] - reach], 0);
    if (north) {
      const angle = Math.atan2(north[0] - centre[0], centre[1] - north[1]);
      this.arrow.firstChild.style.transform = `rotate(${angle}rad)`;
      this.arrow.dataset.angle = angle.toFixed(4);
    }
    // metres per pixel along the screen's horizontal there
    const right = engine.camera.axes().right;
    const level = Math.hypot(right[0], right[2]) || 1;
    const side = engine.screenPoint([middle[0] + (right[0] / level) * reach, middle[1], middle[2] + (right[2] / level) * reach], 0);
    if (!side) return;
    const pixelsPerMetre = Math.hypot(side[0] - centre[0], side[1] - centre[1]) / reach;
    const metres = roundLength(SCALE_PIXELS[0] / pixelsPerMetre, SCALE_PIXELS[1] / pixelsPerMetre);
    this.bar.style.width = `${metres * pixelsPerMetre}px`;
    this.length.textContent = lengthText(metres);
    this.scale.dataset.metres = String(metres);
    this.scale.dataset.pixels = (metres * pixelsPerMetre).toFixed(2);
  }
}
