// Colour ramps for each kind's colormap (zarrscape.json `colormap`), as 256 RGB steps for a lookup texture.

const STOPS = {
  terrain: [[58, 84, 64], [122, 140, 94], [190, 178, 134], [226, 214, 190], [250, 250, 250]],
  viridis: [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]],
  diverging: [[178, 24, 43], [239, 138, 98], [247, 247, 247], [103, 169, 207], [33, 102, 172]],
  greys: [[18, 20, 22], [80, 86, 90], [150, 156, 158], [212, 216, 216], [255, 255, 255]],
  greens: [[247, 252, 245], [199, 233, 192], [116, 196, 118], [35, 139, 69], [0, 68, 27]],
  // phase wraps around: the ends meet in one colour
  cyclic: [[120, 28, 129], [64, 120, 196], [96, 178, 128], [228, 200, 60], [210, 80, 60], [120, 28, 129]],
  blues: [[247, 251, 255], [198, 219, 239], [107, 174, 214], [33, 113, 181], [8, 48, 107]],
};

/** The colormap names the viewer knows. */
export const RAMP_NAMES = Object.keys(STOPS);

/** A ramp as 256 x RGBA bytes (unknown names fall back to viridis). */
export function rampBytes(name) {
  const stops = STOPS[name] || STOPS.viridis;
  const bytes = new Uint8Array(256 * 4);
  for (let step = 0; step < 256; step++) {
    const along = (step / 255) * (stops.length - 1);
    const below = Math.floor(along);
    const above = Math.min(below + 1, stops.length - 1);
    const share = along - below;
    for (let channel = 0; channel < 3; channel++) {
      bytes[step * 4 + channel] = Math.round(stops[below][channel] * (1 - share) + stops[above][channel] * share);
    }
    bytes[step * 4 + 3] = 255;
  }
  return bytes;
}

/** A CSS gradient of a ramp (for the colour bar). */
export function rampGradient(name) {
  const stops = STOPS[name] || STOPS.viridis;
  return `linear-gradient(90deg, ${stops.map((stop) => `rgb(${stop.join(",")})`).join(", ")})`;
}

/** "#68ab5f" (or "#6a5") as [r, g, b] from 0 to 1. */
export function hexColour(hex) {
  let digits = hex.replace("#", "");
  if (digits.length === 3) digits = [...digits].map((digit) => digit + digit).join("");
  const value = parseInt(digits, 16);
  return [((value >> 16) & 255) / 255, ((value >> 8) & 255) / 255, (value & 255) / 255];
}
