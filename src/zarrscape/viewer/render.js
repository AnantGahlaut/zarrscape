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
// the ground under the patch: up to 2 x 2 tiles of one level
uniform ivec4 uGroundSlots;   // texture slot of each (row-major); -1 = no data there
uniform ivec2 uGroundTiles;   // how many tiles across and down (1 or 2)
uniform vec2 uGroundCorner;   // the first tile's north-west corner, metres east and south of the patch's
uniform float uGroundCell;
uniform vec2 uGroundCode;     // scale, offset: metres = code * scale + offset

// the code at a cell of a 2 x 2 group of tiles (-32768 = no data); the cell is clamped to the group
int codeAt(ivec4 slots, ivec2 tiles, ivec2 cell) {
  cell = clamp(cell, ivec2(0), tiles * 256 - 1);
  ivec2 tile = cell / 256;
  int slot = slots[tile.y * 2 + tile.x];
  if (slot < 0) return -32768;
  return texelFetch(uTiles, ivec3(cell - tile * 256, slot), 0).r;
}

ivec2 groundCell(vec2 local) {
  return ivec2(floor((local - uGroundCorner) / uGroundCell));
}

// the ground's height in metres at a cell (NaN-free: no data gives the lowest code)
float groundHeight(ivec2 cell, out bool known) {
  int code = codeAt(uGroundSlots, uGroundTiles, cell);
  known = code > -32767;
  return float(code) * uGroundCode.x + uGroundCode.y;
}
`;

const VERTEX_SHADER = `#version 300 es
precision highp float;
precision highp int;
layout(location = 0) in vec3 aGrid;   // across and down the patch (0 to 1), and 1 on the skirt
uniform mat4 uViewProjection;          // the camera at the origin
uniform vec3 uOrigin;                  // the patch's north-west corner relative to the eye (east, -, south)
uniform float uSize;                   // the patch's edge, metres
uniform float uHeightReference;        // world y = (height - reference) * exaggeration
uniform float uExaggeration;
uniform float uEyeY;
uniform float uSkirt;                  // how far skirts hang below the edges (world y)
uniform float uLogDepth;               // 2 / log2(far + 1)
${TILE_FUNCTIONS}
out vec2 vLocal;                       // metres east and south of the patch's corner
out float vMissing;                    // 1 where the ground has no data (those triangles are dropped)
out float vDepth;                      // distance along the view, for the logarithmic depth
void main() {
  vec2 local = aGrid.xy * uSize;
  bool known;
  float height = groundHeight(groundCell(local), known);
  vMissing = known ? 0.0 : 1.0;
  float y = known ? (height - uHeightReference) * uExaggeration - uEyeY : -uEyeY;
  y -= aGrid.z * uSkirt;
  vLocal = local;
  gl_Position = uViewProjection * vec4(uOrigin.x + local.x, y, uOrigin.z + local.y, 1.0);
  // the depth test uses a logarithmic depth, written per pixel (centimetres up close and a 1,000 km horizon in one
  // depth buffer); the position keeps the ordinary depth, so triangles reaching behind the camera are clipped right
  vDepth = gl_Position.w;
}`;

const FRAGMENT_SHADER = `#version 300 es
precision highp float;
precision highp int;
in vec2 vLocal;
in float vMissing;
in float vDepth;
uniform float uExaggeration;
uniform float uLogDepth;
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
  ivec2 cell = ivec2(floor((vLocal - uColourCorner) / uColourCell));
  int code = codeAt(uColourSlots[band], uColourTiles, cell);
  value = float(code) * uColourCode[band].x + uColourCode[band].y;
  return code > -32767;
}

vec3 ramp(float value, vec2 range) {
  float along = clamp((value - range.x) / max(range.y - range.x, 1e-12), 0.0, 1.0);
  return texture(uRamp, vec2(along, 0.5)).rgb;
}

vec3 layerColour() {
  float a, b, c;
  if (uView == ${VIEW_HEIGHT}) {
    bool known;
    float height = groundHeight(groundCell(vLocal), known);
    return known ? ramp(height, uColourRange[0]) : NO_COLOUR;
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
    if (!ok || a + b <= 0.0) return NO_COLOUR;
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
  if (vMissing > 0.01) discard;
  // the slope at this pixel, from the ground cells around it (so hillshade is sharp at any cell size)
  ivec2 cell = groundCell(vLocal);
  bool here, east, west, north, south;
  float centre = groundHeight(cell, here);
  float heightEast = groundHeight(cell + ivec2(1, 0), east);
  float heightWest = groundHeight(cell - ivec2(1, 0), west);
  float heightSouth = groundHeight(cell + ivec2(0, 1), south);
  float heightNorth = groundHeight(cell - ivec2(0, 1), north);
  if (!east) heightEast = centre;
  if (!west) heightWest = centre;
  if (!south) heightSouth = centre;
  if (!north) heightNorth = centre;
  float slopeEast = (heightEast - heightWest) * uExaggeration / (2.0 * uGroundCell);
  float slopeSouth = (heightSouth - heightNorth) * uExaggeration / (2.0 * uGroundCell);
  vec3 normal = normalize(vec3(-slopeEast, 1.0, -slopeSouth));
  float facing = max(dot(normal, uSun), 0.0);
  float shade = 1.0;
  if (uShading == ${SHADING.soft}) shade = 0.55 + 0.62 * facing;        // bright, slight shadows
  else if (uShading == ${SHADING.strong}) shade = 0.22 + 1.0 * facing;  // deeper shadows
  else if (uShading == ${SHADING.sun}) shade = mix(1.0, 0.2, uLight) + 1.05 * uLight * facing;
  outColour = vec4(layerColour() * shade, 1.0);
  gl_FragDepth = log2(1.0 + vDepth) * uLogDepth * 0.5;
}`;

/** The GPU side: programs, the patch mesh, the tile pool and the colour ramp. */
export class Renderer {
  /**
   * @param {WebGL2RenderingContext} gl
   * @param {number} slots how many tiles the pool holds
   */
  constructor(gl, slots = 512) {
    this.gl = gl;
    this.slots = slots;
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    this.terrain = program(gl, VERTEX_SHADER, FRAGMENT_SHADER);
    this.uniforms = uniformLocations(gl, this.terrain);
    this.mesh = gridMesh(gl, GRID);
    // the tile pool: one array texture of 256 x 256 16-bit integer tiles
    this.tiles = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, this.tiles);
    gl.texStorage3D(gl.TEXTURE_2D_ARRAY, 1, gl.R16I, 256, 256, slots);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    this.ramp = gl.createTexture();
    this.setRamp("viridis");
  }

  /** Put a tile's codes (256 x 256 int16) into a pool slot. */
  upload(slot, codes) {
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, this.tiles);
    gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, slot, 256, 256, 1, gl.RED_INTEGER, gl.SHORT, codes);
  }

  /** Use a colour ramp by name. */
  setRamp(name) {
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, this.ramp);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 256, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, rampBytes(name));
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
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
   * @param {object} frame viewProjection (32-bit), heightReference, exaggeration, eyeY, logDepth, shading, sun, light,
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
    gl.uniform1f(u.uLogDepth, frame.logDepth);
    gl.uniform2f(u.uGroundCode, frame.groundCode[0], frame.groundCode[1]);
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
   * @param {object} patch origin (relative to the eye, [east, south]), size, skirt, ground {slots, tiles, corner,
   *   cell}, colour {slots (3 x 4), tiles, corner, cell}
   */
  drawPatch(patch) {
    const gl = this.gl;
    const u = this.uniforms;
    gl.uniform3f(u.uOrigin, patch.origin[0], 0, patch.origin[1]);
    gl.uniform1f(u.uSize, patch.size);
    gl.uniform1f(u.uSkirt, patch.skirt);
    gl.uniform4iv(u.uGroundSlots, patch.ground.slots);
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
  for (const edge of edges) {
    const first = points.length / 3;
    for (const index of edge) {
      points.push(points[index * 3], points[index * 3 + 1], 1);
    }
    for (let k = 0; k < edge.length - 1; k++) {
      const top = edge[k];
      const nextTop = edge[k + 1];
      const bottom = first + k;
      triangles.push(top, bottom, nextTop, nextTop, bottom, bottom + 1);
    }
  }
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
