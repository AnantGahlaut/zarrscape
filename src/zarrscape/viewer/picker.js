// A map's layer picker: the layer's name (top-right of the map); a click opens a drop-down of every layer. Picking one
// shows it on this map; the split icon (on layers not on screen) adds one as a linked map; the x (on this map's own
// layer, when 2 or more maps are shown) closes this map.

const SPLIT_ICON =
  '<svg viewBox="0 0 16 16" width="13" height="13"><rect x="1.5" y="2.5" width="13" height="11" rx="1.5"/><line x1="8" y1="2.5" x2="8" y2="13.5"/></svg>';
const CLOSE_ICON = '<svg viewBox="0 0 16 16" width="11" height="11"><line x1="3" y1="3" x2="13" y2="13"/><line x1="13" y1="3" x2="3" y2="13"/></svg>';

/**
 * Build a map's picker.
 * @param {object} spec
 * @param {{choice: string, text: string}} spec.current this map's layer
 * @param {{choice: string, text: string}[]} spec.entries every layer that can be shown
 * @param {Set<string>} spec.shown the layers on screen (in any map)
 * @param {boolean} spec.open whether the drop-down is open
 * @param {boolean} spec.canSplit whether another map can be added
 * @param {boolean} spec.canClose whether this map can be closed
 * @param {object} spec.on what clicks do: toggle(), choose(choice), split(choice), close()
 * @returns {HTMLElement}
 */
export function layerPicker({ current, entries, shown, open, canSplit, canClose, on }) {
  const picker = element("div", "picker");
  const name = element("button", "name panel");
  name.type = "button";
  name.textContent = current.text;
  name.dataset.choice = current.choice;
  const listed = entries.some((entry) => entry.choice === current.choice) ? entries : [current, ...entries];
  if (listed.length > 1 || canClose) {
    name.appendChild(element("span", "caret"));
    name.addEventListener("click", (event) => {
      event.stopPropagation();
      on.toggle();
    });
  }
  picker.appendChild(name);
  if (open) picker.appendChild(menu({ current, listed, shown, canSplit, canClose, on }));
  return picker;
}

function menu({ current, listed, shown, canSplit, canClose, on }) {
  const list = element("div", "menu panel");
  for (const entry of listed) {
    const own = entry.choice === current.choice;
    const row = element("div", own ? "row chosen" : "row");
    row.dataset.choice = entry.choice;
    const choose = element("button", "choose");
    choose.type = "button";
    choose.textContent = entry.text;
    choose.addEventListener("click", (event) => {
      event.stopPropagation();
      on.choose(entry.choice);
    });
    row.appendChild(choose);
    if (own && canClose) row.appendChild(iconButton("close", CLOSE_ICON, "close this map", on.close));
    else if (!own && !shown.has(entry.choice) && canSplit) {
      row.appendChild(iconButton("split", SPLIT_ICON, "add as a linked map", () => on.split(entry.choice)));
    }
    list.appendChild(row);
  }
  // scrolling and pressing in the list stay in the list (the map under it doesn't move)
  list.addEventListener("pointerdown", (event) => event.stopPropagation());
  list.addEventListener("wheel", (event) => event.stopPropagation(), { passive: true });
  return list;
}

function iconButton(className, svg, title, action) {
  const button = element("button", `icon ${className}`);
  button.type = "button";
  button.title = title;
  button.innerHTML = svg;
  button.addEventListener("click", (event) => {
    event.stopPropagation();
    action();
  });
  return button;
}

function element(tag, className) {
  const made = document.createElement(tag);
  made.className = className;
  return made;
}
