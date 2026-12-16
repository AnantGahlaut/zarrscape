// Drawing with WebGL2. Every patch is the same small grid mesh, lifted to the terrain by the vertex shader, which
// reads the heights straight from the tiles on the GPU (no mesh is ever built on the CPU, so nothing stutters while
// tiles arrive). Tiles live in one fixed pool of texture slots, so GPU memory stays flat however big the store is.

import { rampBytes } from "./ramps.js";

export const GRID = 64; // a patch's mesh: 64 x 64 squares
export const MAX_CLASSES = 64; // categorical classes the shader can colour

// how a patch's colours are made (uView)
export const VIEW_BAND = 0; // one band through a colour ramp
export const VIEW_RGB = 1; // three bands as red, green and blue
export const VIEW_DIFFERENCE = 2; // (a - b) / (a + b) through a colour ramp
export const VIEW_CLASSES = 3; // categorical: each class its own colour
export const VIEW_HEIGHT = 4; // the terrain's own height through a colour ramp

// shading styles (uShading); their light comes from uSun
export const SHADING = { soft: 0, strong: 1, flat: 2, sun: 3 };

const TILE_FUNCTIONS = `
uniform highp isampler2DArray uTiles;
// the ground under the patch: up to 2 x 2 tiles of one level, and the ring of tiles around them (so a patch reads
// the real cells across its edges, and two neighbours work out their shared edge from the same cells)
uniform int uGroundSlots[16]; // texture slot of each, row by row from the ring's north-west tile (4 x 4, the patch's
                              // own from the second row and column); -1 = no data there, -2 = not held
uniform ivec2 uGroundTiles;   // how many of the patch's own tiles across and down (1 or 2)
uniform vec2 uGroundCorner;   // its first own tile's north-west corner, metres east and south of the patch's
uniform float uGroundCell;
uniform vec2 uGroundCode;     // scale, offset: metres = code * scale + offset
uniform int uFlat;            // 1: no terrain (a flat map)

// the code at a cell of a 2 x 2 group of tiles: -32768 where there is no data, or outside the group
int codeAt(ivec4 slots, ivec2 tiles, ivec2 cell) {
  if (any(lessThan(cell, ivec2(0))) || any(greaterThanEqual(cell, tiles * 256))) return -32768;
  ivec2 tile = cell / 256;
  int slot = slots[tile.y * 2 + tile.x];
  if (slot < 0) return -32768;
  return texelFetch(uTiles, ivec3(cell - tile * 256, slot), 0).r;
}

// a ground cell's code (cells counted from the patch's first own tile): -32768 where there is no data; held = false
// where its tile isn't held (or lies beyond the ring)
int groundCode(ivec2 cell, out bool held) {
  held = false;
  if (any(lessThan(cell, ivec2(-256))) || any(greaterThanEqual(cell, (uGroundTiles + 1) * 256))) return -32768;
  ivec2 tile = (cell + 256) / 256;  // 0 = the ring's first row or column
  int slot = uGroundSlots[tile.y * 4 + tile.x];
  if (slot == -2) return -32768;
  held = true;
  if (slot < 0) return -32768;
  return texelFetch(uTiles, ivec3(cell - (tile - 1) * 256, slot), 0).r;
}

// a ground cell's height in metres; known = false where it has no data or isn't held
float cellHeight(ivec2 cell, out bool known) {
  bool held;
  int code = groundCode(cell, held);
  known = held && code > -32767;
  return float(code) * uGroundCode.x + uGroundCode.y;
}

// the slot of the one held tile holding every cell from low to high (both corners included), or -1 when they span
// tiles, reach past the ring, or the tile has no data or isn't held
int oneTileSlot(ivec2 low, ivec2 high) {
  if (any(lessThan(low, ivec2(-256))) || any(greaterThanEqual(high, (uGroundTiles + 1) * 256))) return -1;
  ivec2 tile = (low + 256) / 256;
  if (any(notEqual(tile, (high + 256) / 256))) return -1;
  int slot = uGroundSlots[tile.y * 4 + tile.x];
  return slot >= 0 ? slot : -1;
}

// whether a ground cell's tile is held (without reading the cell)
bool groundHeld(ivec2 cell) {
  if (any(lessThan(cell, ivec2(-256))) || any(greaterThanEqual(cell, (uGroundTiles + 1) * 256))) return false;
  ivec2 tile = (cell + 256) / 256;
  return uGroundSlots[tile.y * 4 + tile.x] != -2;
}

// the first of the four cells whose centres are nearest a point (position: in cells from the first own cell's
// centre): the true nearest four when held (across the patch's edge too), else the patch's own nearest four (whose
// slope then carries on past its edge)
ivec2 nearestFour(vec2 position) {
  ivec2 first = ivec2(floor(position));
  bool held = groundHeld(first) && groundHeld(first + ivec2(1, 0)) && groundHeld(first + ivec2(0, 1)) &&
    groundHeld(first + ivec2(1, 1));
  return held ? first : clamp(first, ivec2(0), max(uGroundTiles * 256 - 2, ivec2(0)));
}

// a height between four cell centres (row by row; has = which have data) at share (0 to 1 between them, or past
// them when all four have data); known = false when none has data, complete = true when all four do
float between(float heights[4], bool has[4], vec2 share, out bool known, out bool complete) {
  complete = has[0] && has[1] && has[2] && has[3];
  known = true;
  if (complete) return mix(mix(heights[0], heights[1], share.x), mix(heights[2], heights[3], share.x), share.y);
  share = clamp(share, 0.0, 1.0);  // never reaching past cells that have no data
  for (int corner = 0; corner < 4; corner++) {
    // one missing: from the plane through the other three (so the ground beside a hole keeps its slope)
    int adjacentA = corner ^ 1;
    int adjacentB = corner ^ 2;
    int opposite = 3 - corner;
    if (!has[corner] && has[adjacentA] && has[adjacentB] && has[opposite]) {
      heights[corner] = heights[adjacentA] + heights[adjacentB] - heights[opposite];
      return mix(mix(heights[0], heights[1], share.x), mix(heights[2], heights[3], share.x), share.y);
    }
  }
  // more missing: the known ones, weighted by nearness
  float total = 0.0;
  float weight = 0.0;
  for (int corner = 0; corner < 4; corner++) {
    float part = (corner % 2 == 1 ? share.x : 1.0 - share.x) * (corner / 2 == 1 ? share.y : 1.0 - share.y);
    if (has[corner]) {
      total += heights[corner] * part;
      weight += part;
    }
  }
  known = weight > 1e-6;
  return known ? total / weight : 0.0;
}

// the ground's height at a point (metres east and south of the patch's corner), between the four nearest cell
// centres; known = false when none of them has data, complete = true when all do
float groundHeight(vec2 local, out bool known, out bool complete) {
  if (uFlat == 1) {
    known = true;
    complete = true;
    return 0.0;
  }
  vec2 position = (local - uGroundCorner) / uGroundCell - 0.5;
  ivec2 first = ivec2(floor(position));
  float heights[4];
  bool has[4];
  int slot = oneTileSlot(first, first + 1);
  if (slot >= 0) {
    // the usual case: the four cells lie in one held tile
    ivec2 start = first - ((first + 256) / 256 - 1) * 256;
    for (int corner = 0; corner < 4; corner++) {
      int code = texelFetch(uTiles, ivec3(start + ivec2(corner % 2, corner / 2), slot), 0).r;
      has[corner] = code > -32767;
      heights[corner] = float(code) * uGroundCode.x + uGroundCode.y;
    }
  } else {
    first = nearestFour(position);
    for (int corner = 0; corner < 4; corner++) {
      heights[corner] = cellHeight(first + ivec2(corner % 2, corner / 2), has[corner]);
    }
  }
  return between(heights, has, position - vec2(first), known, complete);
}


// the height change per cell at cell "at" of a 4 x 4 block (row by row), along "step" (1 = east, 4 = south): across
// both neighbours when they have data, else towards the one that has
float change(float centre, bool hasCentre, float ahead, bool hasAhead, float behind, bool hasBehind) {
  if (!hasCentre) return 0.0;
  if (hasAhead && hasBehind) return (ahead - behind) * 0.5;
  if (hasAhead) return ahead - centre;
  if (hasBehind) return centre - behind;
  return 0.0;
}

// the ground at a point, from one look at the 4 x 4 cells around it: its height (between the four nearest cell
// centres) and its slope (metres per metre east and south: each of those four cells' own, from its neighbours,
// blended by nearness, so the shading is smooth); known = false where none of the four has data
float groundAt(vec2 local, out bool known, out vec2 slope) {
  slope = vec2(0.0);
  if (uFlat == 1) {
    known = true;
    return 0.0;
  }
  vec2 position = (local - uGroundCorner) / uGroundCell - 0.5;
  ivec2 first = ivec2(floor(position));
  float heights[16];
  bool has[16];
  // usually all 16 cells lie in one held tile: read them straight from it
  int slot = oneTileSlot(first - 1, first + 2);
  if (slot >= 0) {
    ivec2 start = (first - 1) - ((first - 1 + 256) / 256 - 1) * 256;
    for (int row = 0; row < 4; row++) {
      for (int col = 0; col < 4; col++) {
        int code = texelFetch(uTiles, ivec3(start + ivec2(col, row), slot), 0).r;
        has[row * 4 + col] = code > -32767;
        heights[row * 4 + col] = float(code) * uGroundCode.x + uGroundCode.y;
      }
    }
  } else {
    first = nearestFour(position);
    for (int row = 0; row < 4; row++) {
      for (int col = 0; col < 4; col++) {
        heights[row * 4 + col] = cellHeight(first + ivec2(col - 1, row - 1), has[row * 4 + col]);
      }
    }
  }
  float nearest[4];
  bool nearestHas[4];
  vec2 changes[4];
  for (int corner = 0; corner < 4; corner++) {
    int at = (1 + corner / 2) * 4 + 1 + corner % 2;
    nearest[corner] = heights[at];
    nearestHas[corner] = has[at];
    changes[corner] = vec2(
      change(heights[at], has[at], heights[at + 1], has[at + 1], heights[at - 1], has[at - 1]),
      change(heights[at], has[at], heights[at + 4], has[at + 4], heights[at - 4], has[at - 4]));
  }
  vec2 share = position - vec2(first);
  bool complete;
  float height = between(nearest, nearestHas, share, known, complete);
  vec2 near = clamp(share, 0.0, 1.0);
  float weight = 0.0;
  for (int corner = 0; corner < 4; corner++) {
    float part = (corner % 2 == 1 ? near.x : 1.0 - near.x) * (corner / 2 == 1 ? near.y : 1.0 - near.y);
    if (nearestHas[corner]) {
      slope += changes[corner] * part;
      weight += part;
    }
  }
  slope = weight > 1e-6 ? slope / (weight * uGroundCell) : vec2(0.0);
  return height;
}
`;

const VERTEX_SHADER = `#version 300 es
precision highp float;
precision highp int;
layout(location = 0) in vec3 aGrid;   // across and down the patch (0 to 1); on a skirt its edge (1 north, 2 east,
                                       // 3 south, 4 west), else 0
uniform mat4 uViewProjection;          // the camera at the origin
uniform vec3 uOrigin;                  // the patch's north-west corner relative to the eye (east, -, south)
uniform float uSize;                   // the patch's edge, metres
uniform float uHeightReference;        // world y = (height - reference) * exaggeration
uniform float uExaggeration;
uniform float uEyeY;
uniform vec4 uSkirts;                  // how far the skirts hang below the north, east, south and west edges (world y;
                                       // 0 = none: only where a patch meets one at another level)
${TILE_FUNCTIONS}
out vec2 vLocal;                       // metres east and south of the patch's corner
out float vMissing;                    // 1 where the ground has no data near (those triangles are dropped)
out float vSkirt;                      // above 0 on a skirt
void main() {
  vec2 local = aGrid.xy * uSize;
  bool known;
  bool complete;
  float height = groundHeight(local, known, complete);
  // no data at this mesh point: the height of a mesh point near it that has some (the nearest ring first), so no
  // triangle reaches down. Two rings: any point sharing a triangle with one that has data finds data within them.
  // The pixels without data are cut away exactly, cell by cell, in the fragment shader.
  float spacing = uSize / ${GRID}.0;
  for (int ring = 1; ring <= 2 && !known; ring++) {
    for (int down = -ring; down <= ring && !known; down++) {
      for (int across = -ring; across <= ring && !known; across++) {
        if (max(abs(across), abs(down)) != ring) continue;
        height = groundHeight(local + vec2(float(across), float(down)) * spacing, known, complete);
      }
    }
  }
  vMissing = known ? 0.0 : 1.0;
  float y = known ? (height - uHeightReference) * uExaggeration - uEyeY : -uEyeY;
  int edge = int(aGrid.z + 0.5);
  if (edge > 0) y -= uSkirts[edge - 1];
  vSkirt = edge > 0 ? 1.0 : 0.0;
  vLocal = local;
  gl_Position = uViewProjection * vec4(uOrigin.x + local.x, y, uOrigin.z + local.y, 1.0);
  // a skirt (seen only through a crack between patches) sits a hair behind the surface, so it never shows along the
  // edge itself
  if (edge > 0) gl_Position.z += 2e-5 * gl_Position.w;
}`;

const FRAGMENT_SHADER = `#version 300 es
precision highp float;
precision highp int;
in vec2 vLocal;
uniform float uSize;
vec2 here;  // the pixel's place in the patch (metres east and south of its corner), kept inside the patch
in float vMissing;
in float vSkirt;
uniform float uExaggeration;
${TILE_FUNCTIONS}
// the colours: up to 3 bands of one layer, each up to 2 x 2 tiles of one level
uniform int uView;
uniform ivec4 uColourSlots[3];
uniform ivec2 uColourTiles;
uniform vec2 uColourCorner;
uniform float uColourCell;
uniform vec2 uColourCode[3];   // scale, offset of each band
uniform vec2 uColourRange[3];  // low, high of each band (the ramp's span, or an RGB band's stretch)
uniform sampler2D uRamp;
uniform int uClassCount;
uniform float uClassValues[${MAX_CLASSES}];
uniform vec3 uClassColours[${MAX_CLASSES}];
uniform int uShading;
uniform vec3 uSun;             // towards the light (unit vector)
uniform float uLight;          // the sun's strength (shading "sun")
out vec4 outColour;

const vec3 NO_COLOUR = vec3(0.47, 0.49, 0.50);  // terrain where the layer has no data

bool bandValue(int band, out float value) {
  ivec2 cell = ivec2(floor((here - uColourCorner) / uColourCell));
  int code = codeAt(uColourSlots[band], uColourTiles, cell);
  value = float(code) * uColourCode[band].x + uColourCode[band].y;
  return code > -32767;
}

vec3 ramp(float value, vec2 range) {
  float along = clamp((value - range.x) / max(range.y - range.x, 1e-12), 0.0, 1.0);
  return texture(uRamp, vec2(along, 0.5)).rgb;
}

float groundHere;       // the ground's height at the pixel (set first thing in main)
bool groundHereKnown;

vec3 layerColour() {
  float a, b, c;
  if (uView == ${VIEW_HEIGHT}) {
    return groundHereKnown ? ramp(groundHere, uColourRange[0]) : NO_COLOUR;
  }
  if (uView == ${VIEW_RGB}) {
    bool ok = bandValue(0, a) && bandValue(1, b) && bandValue(2, c);
    if (!ok) return NO_COLOUR;
    vec3 low = vec3(uColourRange[0].x, uColourRange[1].x, uColourRange[2].x);
    vec3 high = vec3(uColourRange[0].y, uColourRange[1].y, uColourRange[2].y);
    return clamp((vec3(a, b, c) - low) / max(high - low, vec3(1e-12)), 0.0, 1.0);
  }
  if (uView == ${VIEW_DIFFERENCE}) {
    bool ok = bandValue(0, a) && bandValue(1, b);
    // a + b of zero (within half a storage step: 32-bit decoding isn't exact) has no index
    if (!ok || a + b <= 0.5 * (uColourCode[0].x + uColourCode[1].x)) return NO_COLOUR;
    return ramp(clamp((a - b) / (a + b), -1.0, 1.0), vec2(-1.0, 1.0));
  }
  if (!bandValue(0, a)) return NO_COLOUR;
  if (uView == ${VIEW_CLASSES}) {
    for (int i = 0; i < ${MAX_CLASSES}; i++) {
      if (i >= uClassCount) break;
      if (abs(uClassValues[i] - a) < 0.5) return uClassColours[i];
    }
    return NO_COLOUR;
  }
  return ramp(a, uColourRange[0]);
}

void main() {
  // a pixel whose centre lies just past the patch's edge (its triangle covers part of the pixel) is coloured from the
  // patch's own edge cells, never from cells outside its tiles (which read as no data and left a hairline gap)
  here = clamp(vLocal, vec2(0.0), vec2(uSize - 0.001 * uGroundCell));
  if (vMissing > 0.01) discard;
  if (uFlat == 0) {
    // a cell without data stays empty, exactly that cell
    ivec2 cell = ivec2(floor((here - uGroundCorner) / uGroundCell));
    bool cellKnown;
    cellHeight(cell, cellKnown);
    if (!cellKnown) discard;
    if (vSkirt > 1e-4) {
      // a skirt stops a cell short of where the data ends along its edge (beyond it, the neighbour may have none);
      // the skirt's edge runs east-west on the north and south edges, else north-south
      float margin = 0.01 * uGroundCell;
      ivec2 along = here.y < margin || here.y > uSize - margin ? ivec2(1, 0) : ivec2(0, 1);
      bool before;
      bool after;
      cellHeight(cell - along, before);
      cellHeight(cell + along, after);
      if (!before || !after) discard;
    }
  }
  // the height and slope at this pixel, from the cells around it (so hillshade is smooth at any cell size)
  vec2 slope;
  groundHere = groundAt(here, groundHereKnown, slope);
  vec3 normal = normalize(vec3(-slope.x * uExaggeration, 1.0, -slope.y * uExaggeration));
  float facing = max(dot(normal, uSun), 0.0);
  float shade = 1.0;
  if (uShading == ${SHADING.soft}) shade = 0.55 + 0.62 * facing;        // bright, slight shadows
  else if (uShading == ${SHADING.strong}) shade = 0.22 + 1.0 * facing;  // deeper shadows
  else if (uShading == ${SHADING.sun}) shade = mix(1.0, 0.2, uLight) + 1.05 * uLight * facing;
  outColour = vec4(layerColour() * shade, 1.0);
}`;

/** The GPU side: programs, the patch mesh, the tile pool and the colour ramp. */
export class Renderer {
  /**
   * @param {WebGL2RenderingContext} gl
   * @param {number} slots how many tiles the pool holds (at most what the GPU allows)
   */
  constructor(gl, slots = 512) {
    this.gl = gl;
    this.slots = Math.min(slots, gl.getParameter(gl.MAX_ARRAY_TEXTURE_LAYERS));
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    this.terrain = program(gl, VERTEX_SHADER, FRAGMENT_SHADER);
    this.uniforms = uniformLocations(gl, this.terrain);
    this.mesh = gridMesh(gl, GRID);
    // the tile pool: one array texture of 256 x 256 16-bit integer tiles
    this.tiles = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, this.tiles);
    gl.texStorage3D(gl.TEXTURE_2D_ARRAY, 1, gl.R16I, 256, 256, this.slots);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    this.ramps = new Map(); // ramp name -> texture
    this.setRamp("viridis");
  }

  /** Put a tile's codes (256 x 256 int16) into a pool slot. */
  upload(slot, codes) {
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, this.tiles);
    gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, slot, 256, 256, 1, gl.RED_INTEGER, gl.SHORT, codes);
  }

  /** Use a colour ramp by name (each made once). */
  setRamp(name) {
    const gl = this.gl;
    if (this.ramps.has(name)) {
      this.ramp = this.ramps.get(name);
      return;
    }
    this.ramp = gl.createTexture();
    this.ramps.set(name, this.ramp);
    gl.bindTexture(gl.TEXTURE_2D, this.ramp);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 256, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, rampBytes(name));
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  }

  /** Clear the depth of a view (before drawing a nearer slice of it). */
  clearDepth(rectangle) {
    const gl = this.gl;
    gl.scissor(...rectangle);
    gl.enable(gl.SCISSOR_TEST);
    gl.clearDepth(1);
    gl.clear(gl.DEPTH_BUFFER_BIT);
    gl.disable(gl.SCISSOR_TEST);
  }

  /** Clear a view to black. */
  clear(rectangle) {
    const gl = this.gl;
    gl.viewport(...rectangle);
    gl.scissor(...rectangle);
    gl.enable(gl.SCISSOR_TEST);
    gl.clearColor(0, 0, 0, 1);
    gl.clearDepth(1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.disable(gl.SCISSOR_TEST);
  }

  /**
   * Set what is the same for every patch of one view.
   * @param {object} frame viewProjection (32-bit), heightReference, exaggeration, eyeY, shading, sun, light,
   *   view (a VIEW_ constant), colour ranges, codes and classes
   */
  beginView(frame) {
    const gl = this.gl;
    const u = this.uniforms;
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.useProgram(this.terrain);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, this.tiles);
    gl.uniform1i(u.uTiles, 0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.ramp);
    gl.uniform1i(u.uRamp, 1);
    gl.uniformMatrix4fv(u.uViewProjection, false, frame.viewProjection);
    gl.uniform1f(u.uHeightReference, frame.heightReference);
    gl.uniform1f(u.uExaggeration, frame.exaggeration);
    gl.uniform1f(u.uEyeY, frame.eyeY);
    gl.uniform2f(u.uGroundCode, frame.groundCode[0], frame.groundCode[1]);
    gl.uniform1i(u.uFlat, frame.flat ? 1 : 0);
    gl.uniform1i(u.uView, frame.view);
    gl.uniform2fv(u.uColourCode, frame.colourCodes.flat());
    gl.uniform2fv(u.uColourRange, frame.colourRanges.flat());
    gl.uniform1i(u.uShading, frame.shading);
    gl.uniform3fv(u.uSun, frame.sun);
    gl.uniform1f(u.uLight, frame.light);
    const classes = frame.classes || [];
    gl.uniform1i(u.uClassCount, Math.min(classes.length, MAX_CLASSES));
    if (classes.length) {
      const values = new Float32Array(MAX_CLASSES);
      const colours = new Float32Array(MAX_CLASSES * 3);
      classes.slice(0, MAX_CLASSES).forEach((entry, index) => {
        values[index] = entry.value;
        colours.set(entry.colour, index * 3);
      });
      gl.uniform1fv(u.uClassValues, values);
      gl.uniform3fv(u.uClassColours, colours);
    }
    gl.bindVertexArray(this.mesh.vertexArray);
  }

  /**
   * Draw one patch.
   * @param {object} patch origin (relative to the eye, [east, south]), size, skirts (north, east, south, west),
   *   ground {slots, tiles, corner,
   *   cell}, colour {slots (3 x 4), tiles, corner, cell}
   */
  drawPatch(patch) {
    const gl = this.gl;
    const u = this.uniforms;
    gl.uniform3f(u.uOrigin, patch.origin[0], 0, patch.origin[1]);
    gl.uniform1f(u.uSize, patch.size);
    gl.uniform4fv(u.uSkirts, patch.skirts);
    gl.uniform1iv(u.uGroundSlots, patch.ground.slots);
    gl.uniform2i(u.uGroundTiles, patch.ground.tiles[0], patch.ground.tiles[1]);
    gl.uniform2f(u.uGroundCorner, patch.ground.corner[0], patch.ground.corner[1]);
    gl.uniform1f(u.uGroundCell, patch.ground.cell);
    gl.uniform4iv(u.uColourSlots, patch.colour.slots);
    gl.uniform2i(u.uColourTiles, patch.colour.tiles[0], patch.colour.tiles[1]);
    gl.uniform2f(u.uColourCorner, patch.colour.corner[0], patch.colour.corner[1]);
    gl.uniform1f(u.uColourCell, patch.colour.cell);
    gl.drawElements(gl.TRIANGLES, this.mesh.count, gl.UNSIGNED_INT, 0);
  }
}

function program(gl, vertexSource, fragmentSource) {
  const compiled = gl.createProgram();
  for (const [type, source] of [[gl.VERTEX_SHADER, vertexSource], [gl.FRAGMENT_SHADER, fragmentSource]]) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      throw new Error("a shader didn't compile: " + gl.getShaderInfoLog(shader));
    }
    gl.attachShader(compiled, shader);
  }
  gl.linkProgram(compiled);
  if (!gl.getProgramParameter(compiled, gl.LINK_STATUS)) {
    throw new Error("the shaders didn't link: " + gl.getProgramInfoLog(compiled));
  }
  return compiled;
}

function uniformLocations(gl, compiled) {
  const locations = {};
  const count = gl.getProgramParameter(compiled, gl.ACTIVE_UNIFORMS);
  for (let index = 0; index < count; index++) {
    const name = gl.getActiveUniform(compiled, index).name.replace(/\[0\]$/, "");
    locations[name] = gl.getUniformLocation(compiled, name);
  }
  return new Proxy(locations, { get: (all, name) => all[name] ?? null }); // a uniform the compiler dropped is simply skipped
}

/** The patch mesh: (n + 1) x (n + 1) points over the unit square, and a skirt hanging from its four edges. */
function gridMesh(gl, n) {
  const side = n + 1;
  const points = [];
  for (let down = 0; down <= n; down++) {
    for (let across = 0; across <= n; across++) {
      points.push(across / n, down / n, 0);
    }
  }
  const triangles = [];
  const at = (across, down) => down * side + across;
  for (let down = 0; down < n; down++) {
    for (let across = 0; across < n; across++) {
      triangles.push(at(across, down), at(across, down + 1), at(across + 1, down));
      triangles.push(at(across + 1, down), at(across, down + 1), at(across + 1, down + 1));
    }
  }
  // the skirt: a copy of each edge, lowered by the shader, joined to the edge
  const edges = [
    Array.from({ length: side }, (_, k) => at(k, 0)),
    Array.from({ length: side }, (_, k) => at(n, k)),
    Array.from({ length: side }, (_, k) => at(n - k, n)),
    Array.from({ length: side }, (_, k) => at(0, n - k)),
  ];
  edges.forEach((edge, number) => {
    const first = points.length / 3;
    for (const index of edge) {
      points.push(points[index * 3], points[index * 3 + 1], number + 1);
    }
    for (let k = 0; k < edge.length - 1; k++) {
      const top = edge[k];
      const nextTop = edge[k + 1];
      const bottom = first + k;
      triangles.push(top, bottom, nextTop, nextTop, bottom, bottom + 1);
    }
  });
  const vertexArray = gl.createVertexArray();
  gl.bindVertexArray(vertexArray);
  const vertexBuffer = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, vertexBuffer);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(points), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 12, 0);
  const indexBuffer = gl.createBuffer();
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, indexBuffer);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array(triangles), gl.STATIC_DRAW);
  gl.bindVertexArray(null);
  return { vertexArray, count: triangles.length };
}
