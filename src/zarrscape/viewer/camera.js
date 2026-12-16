// The camera: it orbits a target point, in double precision (JavaScript numbers), and gives everything relative
// to its own position, so a 1 cm cell next to the camera and a 1,000 km horizon are both drawn precisely.
//
// World frame: metres from the base grid's top-left corner. x = east, y = up (height above a reference, times the
// exaggeration), z = south (the row direction).

export const FIELD_OF_VIEW = (40 * Math.PI) / 180; // vertical, radians
const MIN_PITCH = (4 * Math.PI) / 180; // never quite level with the ground
const MAX_PITCH = (89.5 * Math.PI) / 180; // never quite straight down (the "up" direction would be undefined)

export class Camera {
  constructor() {
    this.target = [0, 0, 0]; // what it looks at and turns around (x, y, z)
    this.yaw = 0.65; // the direction it looks from, around the vertical (radians; 0 = from the south)
    this.pitch = 0.85; // how far above the horizon it looks from (radians)
    this.distance = 1000; // from the target, metres
    this.minDistance = 0.05;
    this.maxDistance = 1e8;
  }

  /** Look at the whole of an area (east and south extents, metres) from its centre at height y. */
  frame(extentEast, extentSouth, y) {
    this.target = [extentEast / 2, y, extentSouth / 2];
    this.distance = (Math.max(extentEast, extentSouth) / (2 * Math.tan(FIELD_OF_VIEW / 2))) * 1.1;
    this.yaw = 0.65;
    this.pitch = 0.85;
  }

  /** The eye's position in the world. */
  eye() {
    const flat = Math.cos(this.pitch) * this.distance;
    return [
      this.target[0] + flat * Math.sin(this.yaw),
      this.target[1] + this.distance * Math.sin(this.pitch),
      this.target[2] + flat * Math.cos(this.yaw),
    ];
  }

  /** The camera's right, up and forward directions (unit vectors). */
  axes() {
    const eye = this.eye();
    const forward = normalize(subtract(this.target, eye));
    const right = normalize(cross(forward, [0, 1, 0]));
    const up = cross(right, forward);
    return { right, up, forward };
  }

  /** How near and far the camera can see (metres); the engine draws that range in slices, each precise. */
  depthRange(sceneSize) {
    const near = Math.max(1e-3, this.distance * 1e-4);
    const far = Math.max(this.distance * 100, sceneSize * 4);
    return { near, far };
  }

  /**
   * The view-projection matrix with the camera at the origin (column-major, as WebGL wants): vertices are given
   * relative to the eye. In double precision (the renderer turns it into 32-bit floats). `range` ({near, far},
   * metres) is the slice of distances drawn; by default all the camera can see.
   */
  viewProjection(aspect, sceneSize, range = null) {
    const { right, up, forward } = this.axes();
    const { near, far } = range ?? this.depthRange(sceneSize);
    const focal = 1 / Math.tan(FIELD_OF_VIEW / 2);
    // the view rotation (rows: right, up, -forward) and the perspective projection
    const view = [right[0], up[0], -forward[0], 0, right[1], up[1], -forward[1], 0, right[2], up[2], -forward[2], 0, 0, 0, 0, 1];
    const projection = [
      focal / aspect, 0, 0, 0,
      0, focal, 0, 0,
      0, 0, (far + near) / (near - far), -1,
      0, 0, (2 * far * near) / (near - far), 0,
    ];
    return multiply(projection, view);
  }

  /** Planes bounding what the camera sees, relative to the eye: [a, b, c, d] with a*x + b*y + c*z + d >= 0 inside. */
  frustumPlanes(aspect) {
    const { right, up, forward } = this.axes();
    const halfHeight = Math.tan(FIELD_OF_VIEW / 2);
    const halfWidth = halfHeight * aspect;
    const planes = [];
    // the four side planes pass through the eye; each normal points inwards
    for (const [axis, half] of [[right, halfWidth], [up, halfHeight]]) {
      for (const sign of [1, -1]) {
        const edge = add(forward, scale(axis, sign * half)); // a direction along the edge of the view
        const other = axis === right ? up : right;
        const normal = normalize(cross(other, edge));
        const inward = dot(normal, forward) >= 0 ? normal : scale(normal, -1);
        planes.push([inward[0], inward[1], inward[2], 0]);
      }
    }
    return planes;
  }

  /** The direction of the ray through a point of the view (x, y from -1 to 1, y up), as a unit vector. */
  ray(x, y, aspect) {
    const { right, up, forward } = this.axes();
    const halfHeight = Math.tan(FIELD_OF_VIEW / 2);
    return normalize(add(add(forward, scale(right, x * halfHeight * aspect)), scale(up, y * halfHeight)));
  }

  /** Where a ray from the eye meets the level plane at height y (null if it never does, e.g. above the horizon). */
  pointOnPlane(direction, y) {
    const eye = this.eye();
    if (Math.abs(direction[1]) < 1e-12) {
      return null;
    }
    const along = (y - eye[1]) / direction[1];
    if (along <= 0) {
      return null;
    }
    return add(eye, scale(direction, along));
  }

  /** Turn around the target (radians). */
  turn(deltaYaw, deltaPitch) {
    this.yaw += deltaYaw;
    this.pitch = Math.min(MAX_PITCH, Math.max(MIN_PITCH, this.pitch + deltaPitch));
  }

  /** Turn around a point on the line of sight from now on: it becomes the target; the eye and the view stay. */
  pivotAt(point) {
    const eye = this.eye();
    const distance = Math.hypot(point[0] - eye[0], point[1] - eye[1], point[2] - eye[2]);
    if (!(distance >= this.minDistance && distance <= this.maxDistance)) return;
    this.target = [point[0], point[1], point[2]];
    this.distance = distance;
  }

  /** Turn around the vertical line through a point (radians): the target and the eye swing round it together. */
  turnAround(point, deltaYaw) {
    const east = this.target[0] - point[0];
    const south = this.target[2] - point[2];
    const cos = Math.cos(deltaYaw);
    const sin = Math.sin(deltaYaw);
    this.target = [point[0] + east * cos + south * sin, this.target[1], point[2] - east * sin + south * cos];
    this.yaw += deltaYaw;
  }

  /** Move the target (and the eye with it) by a horizontal step (metres east, metres south). */
  move(east, south) {
    this.target = [this.target[0] + east, this.target[1], this.target[2] + south];
  }

  /** Zoom by a factor (below 1 = closer) towards a point of the world, which stays under the same screen point. */
  zoom(factor, towards = null) {
    const distance = Math.min(this.maxDistance, Math.max(this.minDistance, this.distance * factor));
    const applied = distance / this.distance;
    if (towards !== null) {
      // the target moves along with the zoom, so the point under the cursor stays under it
      this.target = add(towards, scale(subtract(this.target, towards), applied));
    }
    this.distance = distance;
  }
}

export function add(a, b) {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

export function subtract(a, b) {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

export function scale(a, factor) {
  return [a[0] * factor, a[1] * factor, a[2] * factor];
}

export function dot(a, b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

export function cross(a, b) {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

export function normalize(a) {
  const length = Math.hypot(a[0], a[1], a[2]) || 1;
  return [a[0] / length, a[1] / length, a[2] / length];
}

/** Multiply two 4 x 4 column-major matrices (a times b). */
export function multiply(a, b) {
  const out = new Array(16).fill(0);
  for (let column = 0; column < 4; column++) {
    for (let row = 0; row < 4; row++) {
      let sum = 0;
      for (let k = 0; k < 4; k++) {
        sum += a[k * 4 + row] * b[column * 4 + k];
      }
      out[column * 4 + row] = sum;
    }
  }
  return out;
}

/** Where a point (relative to the eye) lands on the view: [x, y] from -1 to 1, or null behind the camera. */
export function project(viewProjection, point) {
  const clip = [0, 0, 0, 0];
  for (let row = 0; row < 4; row++) {
    clip[row] =
      viewProjection[row] * point[0] +
      viewProjection[4 + row] * point[1] +
      viewProjection[8 + row] * point[2] +
      viewProjection[12 + row];
  }
  if (clip[3] <= 0) {
    return null;
  }
  return [clip[0] / clip[3], clip[1] / clip[3]];
}
