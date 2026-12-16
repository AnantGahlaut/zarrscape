// Moving the camera with a mouse or touch: one finger (or the left button) turns around the ground in the middle of
// the map; two fingers (or the right button, or shift + drag) move the ground with them; pinching (or the wheel)
// zooms towards the point under the cursor; two fingers twisting turn around the point between them. A short press
// that hardly moves is a tap. With linked maps, the map under the cursor is used.

const TURN_PER_PIXEL = 0.005; // radians
const ZOOM_PER_WHEEL_STEP = 1.0015; // per wheel unit (a notch is about 100)
const PIXELS_PER_LINE = 33; // wheels that scroll by lines or pages
const PIXELS_PER_PAGE = 800;
const TAP_PIXELS = 6; // a tap moves less than this
const TAP_MS = 500; // and is shorter than this
const MOST_MOVE_SHARE = 0.25; // one drag step moves the ground at most this share of its distance from the eye

/**
 * Connect a canvas's pointer events to the engine's camera.
 * @param {HTMLCanvasElement} canvas
 * @param {import("./engine.js").Engine} engine
 * @param {object} [handlers]
 * @param {(x: number, y: number) => void} [handlers.tap] called with a tap's CSS pixels from the canvas's top-left
 */
export function attachControls(canvas, engine, handlers = {}) {
  const camera = engine.camera;
  const pointers = new Map(); // pointer id -> {x, y, button, shift} (CSS pixels from the canvas's top-left)
  let grabbed = null; // the ground point being dragged: the drag moves along a level plane at its height
  let press = null; // the press that may be a tap: {id, x, y, at}
  let turning = false; // a one-finger turn has started (and found its pivot)

  const local = (event) => {
    const box = canvas.getBoundingClientRect();
    return [event.clientX - box.left, event.clientY - box.top];
  };
  // where the ray under a canvas point meets a level plane
  const onPlane = (x, y, height) => {
    const ray = engine.viewRay(x, y);
    return ray ? camera.pointOnPlane(ray.direction, height) : null;
  };
  const groundAt = (x, y) => engine.pick(x, y)?.point ?? null;
  const middle = () => {
    const [first, second] = [...pointers.values()];
    return [(first.x + second.x) / 2, (first.y + second.y) / 2];
  };

  canvas.addEventListener("contextmenu", (event) => event.preventDefault());
  canvas.addEventListener("pointerdown", (event) => {
    canvas.setPointerCapture(event.pointerId);
    const [x, y] = local(event);
    pointers.set(event.pointerId, { x, y, button: event.button, shift: event.shiftKey });
    const ray = engine.viewRay(x, y);
    if (ray) engine.lastMap = ray.map; // the layer list drapes its choice on the map last touched
    press = pointers.size === 1 ? { id: event.pointerId, x, y, at: performance.now() } : null;
    turning = false;
    const panning = pointers.size === 1 && (event.button === 2 || event.shiftKey);
    if (panning) grabbed = groundAt(x, y);
    if (pointers.size === 2) grabbed = groundAt(...middle());
  });
  const release = (event) => {
    const [x, y] = local(event);
    const wasTap =
      press !== null &&
      press.id === event.pointerId &&
      Math.hypot(x - press.x, y - press.y) < TAP_PIXELS &&
      performance.now() - press.at < TAP_MS;
    pointers.delete(event.pointerId);
    press = null;
    turning = false;
    grabbed = pointers.size === 2 ? grabbed : null;
    if (wasTap && event.type === "pointerup" && handlers.tap) handlers.tap(x, y);
  };
  canvas.addEventListener("pointerup", release);
  canvas.addEventListener("pointercancel", release);

  canvas.addEventListener("pointermove", (event) => {
    const last = pointers.get(event.pointerId);
    if (!last) return;
    const [x, y] = local(event);
    if (press && Math.hypot(x - press.x, y - press.y) >= TAP_PIXELS) press = null; // moved too far for a tap
    if (pointers.size === 1) {
      const panning = last.button === 2 || last.shift || event.shiftKey;
      if (panning) {
        moveGround(last.x, last.y, x, y);
      } else {
        if (!turning) engine.pivotAtMiddle(x, y); // turn around the ground in the middle of the map
        turning = true;
        camera.turn(-(x - last.x) * TURN_PER_PIXEL, (y - last.y) * TURN_PER_PIXEL);
      }
      pointers.set(event.pointerId, { ...last, x, y });
      engine.moved();
      return;
    }
    if (pointers.size === 2) {
      const other = [...pointers.entries()].find(([id]) => id !== event.pointerId)[1];
      const middleBefore = [(last.x + other.x) / 2, (last.y + other.y) / 2];
      const middleAfter = [(x + other.x) / 2, (y + other.y) / 2];
      moveGround(middleBefore[0], middleBefore[1], middleAfter[0], middleAfter[1]);
      const spanBefore = Math.hypot(last.x - other.x, last.y - other.y);
      const spanAfter = Math.hypot(x - other.x, y - other.y);
      if (spanBefore > 0 && spanAfter > 0) {
        camera.zoom(spanBefore / spanAfter, grabbed ?? groundAt(...middleAfter));
      }
      const angleBefore = Math.atan2(last.y - other.y, last.x - other.x);
      const angleAfter = Math.atan2(y - other.y, x - other.x);
      if (grabbed) camera.turnAround(grabbed, angleAfter - angleBefore);
      else camera.turn(angleAfter - angleBefore, 0);
      pointers.set(event.pointerId, { ...last, x, y });
      engine.moved();
    }
  });

  canvas.addEventListener(
    "wheel",
    (event) => {
      event.preventDefault();
      const perUnit = [1, PIXELS_PER_LINE, PIXELS_PER_PAGE][event.deltaMode] ?? 1;
      const [x, y] = local(event);
      camera.zoom(ZOOM_PER_WHEEL_STEP ** (event.deltaY * perUnit), groundAt(x, y));
      engine.moved();
    },
    { passive: false },
  );

  /**
   * Drag the ground: the point under the first screen position ends up under the second. Near the horizon a pixel
   * covers a great distance, so one step moves at most a share of the ground's distance from the eye.
   */
  function moveGround(x0, y0, x1, y1) {
    const height = grabbed ? grabbed[1] : camera.target[1];
    const from = onPlane(x0, y0, height);
    const to = onPlane(x1, y1, height);
    if (!from || !to) return;
    const eye = camera.eye();
    let east = from[0] - to[0];
    let south = from[2] - to[2];
    const most = MOST_MOVE_SHARE * Math.hypot(from[0] - eye[0], from[1] - eye[1], from[2] - eye[2]);
    const length = Math.hypot(east, south);
    if (length > most) {
      east *= most / length;
      south *= most / length;
    }
    camera.move(east, south);
  }
}
