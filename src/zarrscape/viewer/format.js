// Numbers as the viewer writes them: lengths, colour-bar ends, and stored values as Python would print them.

/** A length as text: "1 cm", "50 cm", "3 m", "1.5 km". */
export function lengthText(metres) {
  const tidy = (value) => String(Number(value.toPrecision(3)));
  if (metres >= 1000) return `${tidy(metres / 1000)} km`;
  if (metres >= 1) return `${tidy(metres)} m`;
  if (metres >= 0.01) return `${tidy(metres * 100)} cm`;
  return `${tidy(metres * 1000)} mm`;
}

/** The longest round length (1, 2 or 5 times a power of ten metres) between two lengths. */
export function roundLength(shortest, longest) {
  let best = null;
  for (let power = Math.floor(Math.log10(shortest)) - 1; power <= Math.ceil(Math.log10(longest)); power++) {
    for (const lead of [1, 2, 5]) {
      const length = lead * 10 ** power;
      if (length >= shortest * (1 - 1e-9) && length <= longest * (1 + 1e-9)) best = length;
    }
  }
  return best ?? shortest;
}

/** A colour bar's end: three significant digits, no trailing zeros. */
export function rangeText(value) {
  return value === 0 ? "0" : String(Number(value.toPrecision(3)));
}

/**
 * A stored value as Python prints it: a float with the fewest digits that give it back exactly (for float32, those
 * of the float32, as numpy prints it), in Python's style ("2.0", "1e-05"); positional from 0.0001 up to 1e16 for
 * float64 and up to 1e6 for float32 (numpy's rule), scientific beyond; an integer as it is.
 * @param {number} value
 * @param {string} dtype the stored type: "float32", "float64", or an integer type
 */
export function pythonText(value, dtype) {
  if (!dtype.startsWith("float")) return String(value);
  if (!Number.isFinite(value)) return Number.isNaN(value) ? "nan" : value > 0 ? "inf" : "-inf";
  const sign = value < 0 || Object.is(value, -0) ? "-" : "";
  if (value === 0) return `${sign}0.0`;
  // the shortest number that gives the value back: as a float64 (JavaScript's own shortest form), or as a float32
  let shortest = value;
  if (dtype === "float32") {
    for (let digits = 1; digits <= 9; digits++) {
      shortest = Number(value.toPrecision(digits));
      if (Math.fround(shortest) === value) break;
    }
  }
  // its digits and exponent: "1.2345e+3" -> mantissa 1.2345, exponent 3
  const [mantissa, exponentText] = shortest.toExponential().split("e");
  const exponent = Number(exponentText);
  const significant = mantissa.replace("-", "").replace(".", "").replace(/0+$/, "") || "0";
  const magnitude = Math.abs(value);
  if (magnitude < 1e-4 || magnitude >= (dtype === "float32" ? 1e6 : 1e16)) {
    // scientific, as Python writes it: 1e-05, 1.5e+16
    const lead = significant.length > 1 ? `${significant[0]}.${significant.slice(1)}` : significant;
    return `${sign}${lead}e${exponent < 0 ? "-" : "+"}${String(Math.abs(exponent)).padStart(2, "0")}`;
  }
  // positional, with at least one digit after the point: 2.0, 0.0001, 1234.5
  const point = exponent + 1; // digits before the decimal point
  let whole;
  let fraction;
  if (point <= 0) {
    whole = "0";
    fraction = "0".repeat(-point) + significant;
  } else {
    const padded = significant.padEnd(point, "0");
    whole = padded.slice(0, point);
    fraction = padded.slice(point);
  }
  return `${sign}${whole}.${fraction || "0"}`;
}
