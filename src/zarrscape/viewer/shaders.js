// The GLSL programs that draw the terrain, and the constants they share with the JavaScript.
//
// Every patch is the same small grid mesh; the vertex shader lifts it to the terrain, reading heights straight from
// the tiles on the GPU (so no mesh is built on the CPU and nothing stutters while tiles arrive). The fragment shader
// colours each pixel from the layer's tiles and shades it from the slope of the cells around it.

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

export const VERTEX_SHADER = `#version 300 es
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
                                       // 0 = no skirt)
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

export const FRAGMENT_SHADER = `#version 300 es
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
