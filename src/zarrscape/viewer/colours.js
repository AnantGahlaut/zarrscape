// How a layer is coloured: which view the shader uses, which tiles (bands) it reads, how their codes become values,
// the values each colour ramp spans, and the ramp itself.

import { hexColour, RAMP_NAMES } from "./ramps.js";
import { VIEW_BAND, VIEW_CLASSES, VIEW_DIFFERENCE, VIEW_HEIGHT, VIEW_RGB } from "./shaders.js";

/**
 * A layer's colour plan: {view, sources, codes, ranges, ramp, classes, viewName, viewType, unknownRamp}.
 * @param {object} layer the layer's entry in zarrscape.json
 * @param {string|null} viewName a band layer's view or band (null: its first view, else its first band)
 * @param {object|null} ground the ground layer (draping the ground itself shows its heights)
 */
export function colourPlan(layer, viewName, ground) {
  const bandSource = (index) => ({ id: `${layer.key}#${index ?? ""}`, layer, band: index });
  if (ground && layer.key === ground.key && !layer.bands) {
    return { view: VIEW_HEIGHT, sources: [], codes: pad([[1, 0]]), ranges: pad([rangeOf(layer)]), ramp: "terrain", classes: null };
  }
  if (layer.bands) return bandPlan(layer, viewName, bandSource);
  const known = !layer.colormap || RAMP_NAMES.includes(layer.colormap);
  const plan = {
    sources: [bandSource(null)],
    codes: pad([[layer.scale_factor, layer.add_offset]]),
    ranges: pad([rangeOf(layer)]),
    ramp: known ? layer.colormap || "viridis" : "viridis",
    unknownRamp: known ? null : layer.colormap,
    classes: null,
  };
  if (layer.kind === "categorical" && layer.classes) {
    const classes = layer.classes.map((entry) => ({ value: entry.value, colour: hexColour(entry.color || "#888888") }));
    return { ...plan, view: VIEW_CLASSES, classes };
  }
  return { ...plan, view: VIEW_BAND };
}

function bandPlan(layer, viewName, bandSource) {
  const names = layer.bands.map((band) => band.name);
  const views = layer.views || {};
  const name = viewName ?? Object.keys(views)[0] ?? null;
  let chosen;
  if (name === null) chosen = { type: "band", bands: [names[0]] };
  else if (views[name]) chosen = views[name];
  else if (names.includes(name)) chosen = { type: "band", bands: [name] };
  else throw new Error(`layer ${layer.key} has no view or band ${name}; its views are ${Object.keys(views).join(", ")}`);
  const indexes = chosen.bands.map((band) => names.indexOf(band));
  const bands = indexes.map((index) => layer.bands[index]);
  const plan = {
    sources: indexes.map(bandSource),
    codes: pad(bands.map((band) => [band.scale_factor, band.add_offset])),
    ranges: pad(bands.map(rangeOf)),
    classes: null,
    viewName: name,
    viewType: chosen.type,
  };
  if (chosen.type === "rgb") return { ...plan, view: VIEW_RGB, ramp: "greys" };
  if (chosen.type === "normalized_difference") return { ...plan, view: VIEW_DIFFERENCE, ramp: "greys" };
  return { ...plan, view: VIEW_BAND, ramp: layer.colormap || "greys" };
}

/** A band's or layer's colour range: its own, else its statistics' low and high, else 0 to 1. */
function rangeOf(entry) {
  if (entry.range) return entry.range;
  const stats = entry.stats || {};
  const low = stats.p2 ?? stats.min ?? 0;
  const high = stats.p98 ?? stats.max ?? low + 1;
  return [low, high > low ? high : low + 1];
}

/** Pairs as numbers, padded to the shader's three bands. */
function pad(pairs) {
  const padded = pairs.map((pair) => [Number(pair[0]), Number(pair[1])]);
  while (padded.length < 3) padded.push([0, 1]);
  return padded;
}
