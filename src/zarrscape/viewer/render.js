// Drawing with WebGL2: the terrain program, the patch mesh, the pool of tile slots (one array texture, so GPU memory
// stays flat however big the store is) and the colour ramps. The GLSL itself is in shaders.js.

import { rampBytes } from "./ramps.js";
import { FRAGMENT_SHADER, GRID, MAX_CLASSES, VERTEX_SHADER } from "./shaders.js";

// the tiles the pool holds unless told otherwise: 256 MiB of 256 x 256 int16 tiles (fewer if the GPU allows fewer)
export const POOL_TILES = 2048;
const LEAST_POOL_TILES = 64; // a GPU short of memory gets a pool halved down to this

/** The GPU side: programs, the patch mesh, the tile pool and the colour ramp. */
export class Renderer {
  /**
   * @param {WebGL2RenderingContext} gl
   * @param {number} slots how many tiles the pool holds (at most what the GPU allows, in layers and in memory)
   */
  constructor(gl, slots = POOL_TILES) {
    this.gl = gl;
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    this.terrain = program(gl, VERTEX_SHADER, FRAGMENT_SHADER);
    this.uniforms = uniformLocations(gl, this.terrain);
    this.mesh = gridMesh(gl, GRID);
    [this.tiles, this.slots] = tilePool(gl, Math.min(slots, gl.getParameter(gl.MAX_ARRAY_TEXTURE_LAYERS)));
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
   *   ground {slots (4 x 4, with the ring), tiles, corner, cell}, colour {slots (3 bands x 4), tiles, corner, cell}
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

/**
 * The tile pool: one array texture of 256 x 256 16-bit integer tiles, as many as asked for, halved while the GPU
 * runs out of memory for it; the texture and its size in tiles.
 */
function tilePool(gl, slots) {
  for (let size = slots; ; size = Math.max(LEAST_POOL_TILES, Math.floor(size / 2))) {
    const texture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, texture);
    gl.texStorage3D(gl.TEXTURE_2D_ARRAY, 1, gl.R16I, 256, 256, size);
    if (gl.getError() !== gl.OUT_OF_MEMORY || size <= LEAST_POOL_TILES) {
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      return [texture, size];
    }
    gl.deleteTexture(texture);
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
