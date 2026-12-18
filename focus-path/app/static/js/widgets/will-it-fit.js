// I-02 Will it fit, how fast. Memory needed against the card, and the speed ceiling.

import { createFrame, formatNumber, h, moreSettings, numberField, svg } from "./kit.js";

// Approximate published figures: memory in GB, memory bandwidth in GB per second.
export const GPUS = [
  { name: "Desktop 3070 Ti (8 GB)", memoryGb: 8, bandwidthGbs: 608 },
  { name: "Desktop 3060 (12 GB)", memoryGb: 12, bandwidthGbs: 360 },
  { name: "Desktop 4090 (24 GB)", memoryGb: 24, bandwidthGbs: 1008 },
  { name: "Data centre A100 (80 GB)", memoryGb: 80, bandwidthGbs: 2039 },
];

export function weightsGb(billionParameters, bitsPerWeight) {
  return (billionParameters * bitsPerWeight) / 8;
}

export function cacheGb(contextTokens, kilobytesPerToken) {
  return (contextTokens * kilobytesPerToken * 1024) / 1e9;
}

// Each new token reads every weight once, so speed cannot beat bandwidth / weight size.
export function tokensPerSecondCeiling(bandwidthGbs, weightGigabytes) {
  return bandwidthGbs / weightGigabytes;
}

export function mount(root, options = {}) {
  const start = { gpu: 0, billions: 5, bits: 4, context: 8000, kilobytesPerToken: 128 };
  const values = { ...start };

  const frame = createFrame(root, {
    instruction: "Pick a graphics card and a model. The bar shows memory used. The number shows the fastest it could possibly generate.",
    notice:
      "Memory use is weights plus cache. Speed is limited by how fast the card can read the weights for every new token, so fewer bits per weight means faster, not just smaller.",
    simulated: true,
    onReset: reset,
  });

  const gpuSelect = h("select", {}, ...GPUS.map((gpu, index) => h("option", { value: index }, gpu.name)));
  gpuSelect.addEventListener("change", () => {
    values.gpu = Number(gpuSelect.value);
    draw();
  });
  frame.controls.append(h("label", { class: "widget-field" }, h("span", {}, "Graphics card"), gpuSelect));

  const inputs = {};
  const addField = (parent, name, label, step) => {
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
  addField(frame.controls, "billions", "Parameters (billions)", 0.5);
  addField(frame.controls, "bits", "Bits per weight", 1);
  addField(frame.controls, "context", "Context (tokens)", 500);
  addField(moreSettings(frame.controls), "kilobytesPerToken", "Cache per token (KB)", 8);

  const picture = svg("svg", { viewBox: "0 0 300 50", role: "img" });
  frame.stage.append(picture);

  function draw() {
    const gpu = GPUS[values.gpu];
    const weights = weightsGb(values.billions, values.bits);
    const cache = cacheGb(values.context, values.kilobytesPerToken);
    const total = weights + cache;
    const over = total > gpu.memoryGb;
    const scale = 280 / Math.max(gpu.memoryGb, total);
    picture.replaceChildren(
      svg("rect", { class: "svg-grey", x: 10, y: 10, width: gpu.memoryGb * scale, height: 26 }),
      svg("rect", { class: "svg-accent", x: 10, y: 10, width: weights * scale, height: 26 }),
      svg("rect", { class: over ? "svg-bad" : "svg-good", x: 10 + weights * scale, y: 10, width: cache * scale, height: 26 }),
      svg("line", { class: "svg-line", "stroke-width": 2, x1: 10 + gpu.memoryGb * scale, y1: 4, x2: 10 + gpu.memoryGb * scale, y2: 42 }),
      svg("text", { class: "svg-muted", x: 10, y: 48 }, "0"),
      svg("text", { class: "svg-muted", x: 10 + gpu.memoryGb * scale - 34, y: 48 }, `${gpu.memoryGb} GB`),
    );
    const memoryText = `Weights ${formatNumber(weights, 2)} GB + cache ${formatNumber(cache, 2)} GB = ${formatNumber(total, 2)} GB of ${gpu.memoryGb} GB.`;
    picture.setAttribute("aria-label", memoryText);
    const ceiling = tokensPerSecondCeiling(gpu.bandwidthGbs, weights);
    frame.readout.textContent =
      `${memoryText} ${over ? "It does not fit." : "It fits."} ` +
      `Speed ceiling: ${gpu.bandwidthGbs} GB/s \u00f7 ${formatNumber(weights, 2)} GB = about ${formatNumber(ceiling, 0)} tokens per second. Real speed is lower.`;
  }

  function reset() {
    Object.assign(values, start);
    gpuSelect.value = String(start.gpu);
    for (const name of Object.keys(inputs)) inputs[name].value = start[name];
    draw();
  }

  draw();
  return { reset, destroy: () => root.replaceChildren() };
}
