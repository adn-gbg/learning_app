// Small helpers shared by the widgets. No framework, just DOM calls.

const SVG_NAMESPACE = "http://www.w3.org/2000/svg";
let idCounter = 0;

function nextId(prefix) {
  idCounter += 1;
  return `${prefix}-${idCounter}`;
}

function setAttributes(element, attributes) {
  for (const [name, value] of Object.entries(attributes)) {
    if (value === false || value === null || value === undefined) continue;
    element.setAttribute(name, value === true ? "" : value);
  }
}

export function h(tag, attributes = {}, ...children) {
  const element = document.createElement(tag);
  setAttributes(element, attributes);
  element.append(...children);
  return element;
}

export function svg(tag, attributes = {}, ...children) {
  const element = document.createElementNS(SVG_NAMESPACE, tag);
  setAttributes(element, attributes);
  element.append(...children);
  return element;
}

export function formatNumber(value, maximumFractionDigits = 2) {
  return value.toLocaleString("en-US", { maximumFractionDigits });
}

// The frame every widget shares: instruction, controls, a stage for the picture,
// a spoken readout, Reset, and the "What should I notice?" reveal.
export function createFrame(root, { instruction, notice, simulated = false, onReset }) {
  root.replaceChildren();
  root.classList.add("widget");

  const controls = h("div", { class: "widget-controls" });
  const stage = h("div", { class: "widget-stage" });
  const readout = h("p", { class: "widget-readout", role: "status", "aria-live": "polite" });
  const extras = h("div", { class: "widget-extras" });

  const noticeId = nextId("widget-notice");
  const noticeText = h("p", { class: "widget-notice", id: noticeId, hidden: true }, notice);
  const noticeButton = h(
    "button",
    { type: "button", class: "button", "aria-expanded": "false", "aria-controls": noticeId },
    "What should I notice?",
  );
  noticeButton.addEventListener("click", () => {
    noticeText.hidden = !noticeText.hidden;
    noticeButton.setAttribute("aria-expanded", String(!noticeText.hidden));
  });

  const resetButton = h("button", { type: "button", class: "button" }, "Reset");
  resetButton.addEventListener("click", () => onReset());

  root.append(
    h("p", { class: "widget-instruction" }, instruction),
    controls,
    stage,
    readout,
    extras,
    h("div", { class: "widget-actions" }, resetButton, noticeButton),
    noticeText,
  );
  if (simulated) {
    root.append(h("p", { class: "widget-footnote" }, "Illustration, not a measurement."));
  }
  return { controls, stage, readout, extras };
}

// A labelled number box. Empty or invalid typing is ignored until it is a number.
export function numberField(parent, { label, value, min, max, step = "any", onInput }) {
  const input = h("input", { type: "number", min, max, step, inputmode: "decimal", value });
  input.addEventListener("input", () => {
    if (input.value !== "" && Number.isFinite(Number(input.value))) onInput(Number(input.value));
  });
  parent.append(h("label", { class: "widget-field" }, h("span", {}, label), input));
  return input;
}

// A labelled slider with its current value written next to the label.
// The value is set last: the browser snaps a value to the nearest step from min.
export function rangeField(parent, { label, value, min, max, step, format = String, onInput }) {
  const id = nextId("widget-range");
  const input = h("input", { type: "range", min, max, step, id, value });
  const output = h("output", { for: id }, format(value));
  input.addEventListener("input", () => {
    output.textContent = format(Number(input.value));
    onInput(Number(input.value));
  });
  parent.append(h("label", { class: "widget-field", for: id }, h("span", {}, label, " ", output), input));
  return {
    input,
    set(newValue) {
      input.value = newValue;
      output.textContent = format(newValue);
    },
  };
}

export function button(parent, label, onClick) {
  const element = h("button", { type: "button", class: "button" }, label);
  element.addEventListener("click", onClick);
  parent.append(element);
  return element;
}

// One row with a label, a bar and the number. The bar is a <progress> so it needs no inline style.
export function barRow(parent, label) {
  const bar = h("progress", { max: "1", value: "0", "aria-label": label });
  const number = h("span", { class: "bar-number" });
  parent.append(h("div", { class: "bar-row" }, h("span", { class: "bar-label" }, label), bar, number));
  return {
    set(fraction, text, dimmed = false) {
      bar.value = fraction;
      number.textContent = text;
      bar.classList.toggle("is-dimmed", dimmed);
    },
  };
}

export function moreSettings(parent, label = "More settings") {
  const body = h("div", { class: "widget-controls" });
  parent.append(h("details", { class: "widget-more" }, h("summary", {}, label), body));
  return body;
}
