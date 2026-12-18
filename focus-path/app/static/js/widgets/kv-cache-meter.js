// E-12 Cache meter. The KV cache grows with every token, every layer and every user.

import { createFrame, formatNumber, moreSettings, numberField, svg } from "./kit.js";

const GPU_GB = 8;

// 2 (keys and values) x layers x KV heads x head size x bytes per value x tokens x users.
export function cacheBytes({ layers, kvHeads, headSize, bytesPerValue, tokens, users }) {
  return 2 * layers * kvHeads * headSize * bytesPerValue * tokens * users;
}

export const START = {
  layers: 32,
  kvHeads: 8,
  headSize: 128,
  bytesPerValue: 2,
  tokens: 8000,
  users: 1,
  weightsGb: 4,
};

export function mount(root, options = {}) {
  const values = { ...START };

  const frame = createFrame(root, {
    instruction: `Change the numbers. The bar shows weights and cache filling a ${GPU_GB} GB graphics card.`,
    notice:
      "Weights are a fixed cost. The cache grows with the number of tokens and users, so a long chat or many users can fill the card even when the model itself fits.",
    simulated: true,
    onReset: reset,
  });

  const inputs = {};
  const visible = [
    ["tokens", "Tokens per user", 1],
    ["users", "Users at once", 1],
    ["layers", "Layers", 1],
    ["kvHeads", "KV heads", 1],
  ];
  const hidden = [
    ["headSize", "Head size", 1],
    ["bytesPerValue", "Bytes per value (2 = 16-bit)", 0.5],
    ["weightsGb", "Weights (GB)", 0.5],
  ];
  const addField = (parent, [name, label, step]) => {
    inputs[name] = numberField(parent, {
      label,
      value: values[name],
      min: 0,
      step,
      onInput: (value) => {
        values[name] = value;
        draw();
      },
    });
  };
  visible.forEach((field) => addField(frame.controls, field));
  const extraBox = moreSettings(frame.controls);
  hidden.forEach((field) => addField(extraBox, field));

  const picture = svg("svg", { viewBox: "0 0 300 50", role: "img" });
  frame.stage.append(picture);

  function draw() {
    const cacheGb = cacheBytes(values) / 1e9;
    const total = values.weightsGb + cacheGb;
    const over = total > GPU_GB;
    const scale = 280 / Math.max(GPU_GB, total);
    picture.replaceChildren(
      svg("rect", { class: "svg-grey", x: 10, y: 10, width: GPU_GB * scale, height: 26 }),
      svg("rect", { class: "svg-accent", x: 10, y: 10, width: Math.min(values.weightsGb, total) * scale, height: 26 }),
      svg("rect", { class: over ? "svg-bad" : "svg-good", x: 10 + values.weightsGb * scale, y: 10, width: cacheGb * scale, height: 26 }),
      svg("line", { class: "svg-line", "stroke-width": 2, x1: 10 + GPU_GB * scale, y1: 4, x2: 10 + GPU_GB * scale, y2: 42 }),
      svg("text", { class: "svg-muted", x: 10, y: 48 }, `0`),
      svg("text", { class: "svg-muted", x: 10 + GPU_GB * scale - 28, y: 48 }, `${GPU_GB} GB`),
    );
    const summary = `Weights ${formatNumber(values.weightsGb, 1)} GB + cache ${formatNumber(cacheGb, 2)} GB = ${formatNumber(total, 2)} GB of ${GPU_GB} GB.`;
    picture.setAttribute("aria-label", summary + (over ? " Over the limit." : ""));
    frame.readout.textContent = `KV cache: ${formatNumber(cacheGb, 2)} GB. ` + summary + (over ? " It does not fit." : " It fits.");
  }

  function reset() {
    Object.assign(values, START);
    for (const name of Object.keys(inputs)) inputs[name].value = START[name];
    draw();
  }

  draw();
  return { reset, destroy: () => root.replaceChildren() };
}
