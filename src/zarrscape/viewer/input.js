// Moving the camera with a mouse or touch: one finger (or the left button) turns; two fingers (or the right
// button, or shift + drag) move; pinching (or the wheel) zooms towards the point under the cursor; two fingers
// twisting turn too.

const TURN_PER_PIXEL = 0.005; // radians
const ZOOM_PER_WHEEL_STEP = 1.0015; // per wheel unit (a notch is about 100)

/**
 * Connect a canvas's pointer events to the engine's camera.
 * @param {HTMLCanvasElement} canvas
 * @param {import("./engine.js").Engine} engine
 */
export function attachControls(canvas, engine) {
  const camera = engine.camera;
  const pointers = new Map(); // pointer id -> last [x, y]
  let moving = false;

  const aspect = () => canvas.clientWidth / Math.max(canvas.clientHeight, 1);
  // the view position (-1 to 1, y up) of a point in CSS pixels
  const viewPosition = (x, y) => {
    const box = canvas.getBoundingClientRect();
    return [((x - box.left) / box.width) * 2 - 1, 1 - ((y - box.top) / box.height) * 2];
  };
  // where the ray under a screen point meets the level of the camera's target
  const groundUnder = (x, y) => {
    const [vx, vy] = viewPosition(x, y);
    return camera.pointOnPlane(camera.ray(vx, vy, aspect()), camera.target[1]);
  };
  const changed = () => {
    engine.dirty = true;
  };

  canvas.addEventListener("contextmenu", (event) => event.preventDefault());
  canvas.addEventListener("pointerdown", (event) => {
    canvas.setPointerCapture(event.pointerId);
    pointers.set(event.pointerId, [event.clientX, event.clientY, event.button, event.shiftKey]);
  });
  canvas.addEventListener("pointerup", (event) => pointers.delete(event.pointerId));
  canvas.addEventListener("pointercancel", (event) => pointers.delete(event.pointerId));

  canvas.addEventListener("pointermove", (event) => {
    const last = pointers.get(event.pointerId);
    if (!last) return;
    if (pointers.size === 1) {
      const panning = last[2] === 2 || last[3] || event.shiftKey;
      if (panning) {
        moveGround(last[0], last[1], event.clientX, event.clientY);
      } else {
        camera.turn(-(event.clientX - last[0]) * TURN_PER_PIXEL, (event.clientY - last[1]) * TURN_PER_PIXEL);
      }
      pointers.set(event.pointerId, [event.clientX, event.clientY, last[2], last[3]]);
      changed();
      return;
    }
    if (pointers.size === 2 && !moving) {
      moving = true; // handle both fingers once per move
      const [otherId, other] = [...pointers.entries()].find(([id]) => id !== event.pointerId);
      const before = [last[0], last[1], other[0], other[1]];
      const after = [event.clientX, event.clientY, other[0], other[1]];
      const middleBefore = [(before[0] + before[2]) / 2, (before[1] + before[3]) / 2];
      const middleAfter = [(after[0] + after[2]) / 2, (after[1] + after[3]) / 2];
      moveGround(middleBefore[0], middleBefore[1], middleAfter[0], middleAfter[1]);
      const spanBefore = Math.hypot(before[0] - before[2], before[1] - before[3]);
      const spanAfter = Math.hypot(after[0] - after[2], after[1] - after[3]);
      if (spanBefore > 0 && spanAfter > 0) {
        camera.zoom(spanBefore / spanAfter, groundUnder(middleAfter[0], middleAfter[1]));
      }
      const angleBefore = Math.atan2(before[1] - before[3], before[0] - before[2]);
      const angleAfter = Math.atan2(after[1] - after[3], after[0] - after[2]);
      camera.turn(angleAfter - angleBefore, 0);
      pointers.set(event.pointerId, [event.clientX, event.clientY, last[2], last[3]]);
      pointers.set(otherId, other);
      moving = false;
      changed();
    }
  });

  canvas.addEventListener(
    "wheel",
    (event) => {
      event.preventDefault();
      const steps = event.deltaMode === 1 ? event.deltaY * 33 : event.deltaY; // lines -> pixels
      camera.zoom(ZOOM_PER_WHEEL_STEP ** steps, groundUnder(event.clientX, event.clientY));
      changed();
    },
    { passive: false },
  );

  /** Drag the ground: the point under the first screen position ends up under the second. */
  function moveGround(x0, y0, x1, y1) {
    const from = groundUnder(x0, y0);
    const to = groundUnder(x1, y1);
    if (from && to) {
      camera.move(from[0] - to[0], from[2] - to[2]);
    }
  }
}
