// M-15 Eval confidence. Two models, each scored on a test set: can we tell them apart?

import { createFrame, formatNumber, h, numberField, svg } from "./kit.js";

// The 95% interval is p plus or minus 1.96 * sqrt(p * (1 - p) / n).
export function interval(correct, total) {
  const rate = correct / total;
  const margin = 1.96 * Math.sqrt((rate * (1 - rate)) / total);
  return { rate, margin, low: Math.max(0, rate - margin), high: Math.min(1, rate + margin) };
}

export function compare(first, second) {
  const overlap = first.low <= second.high && second.low <= first.high;
  return overlap ? "cannot tell yet" : "clear difference";
}

function isUsable(correct, total) {
  return total >= 1 && correct >= 0 && correct <= total;
}

export function mount(root, options = {}) {
  const start = { aCorrect: 40, aTotal: 50, bCorrect: 35, bTotal: 50 };
  const values = { ...start };

  const frame = createFrame(root, {
    instruction: "Type how many answers each model got right, and how many questions it was tested on.",
    notice:
      "A small test set gives wide bars. If the bars overlap you cannot tell which model is better yet. More questions make the bars shorter.",
    onReset: reset,
  });

  const inputs = {};
  const labels = {
    aCorrect: "Model A correct",
    aTotal: "Model A total",
    bCorrect: "Model B correct",
    bTotal: "Model B total",
  };
  for (const name of Object.keys(labels)) {
    inputs[name] = numberField(frame.controls, {
      label: labels[name],
      value: values[name],
      min: 0,
      step: 1,
      onInput: (value) => {
        values[name] = value;
        draw();
      },
    });
  }

  const picture = svg("svg", { viewBox: "0 0 300 100", role: "img" });
  const verdict = h("p", { class: "widget-verdict" });
  frame.stage.append(picture, verdict);

  const scaleX = (rate) => 20 + rate * 260;

  function drawRow(name, y, result) {
    return [
      svg("text", { class: "svg-text", x: 4, y: y + 4 }, name),
      svg("line", { class: "svg-accent", "stroke-width": 6, x1: scaleX(result.low), y1: y, x2: scaleX(result.high), y2: y }),
      svg("circle", { class: "svg-backward", cx: scaleX(result.rate), cy: y, r: 6 }),
    ];
  }

  function draw() {
    if (!isUsable(values.aCorrect, values.aTotal) || !isUsable(values.bCorrect, values.bTotal)) {
      picture.replaceChildren();
      picture.setAttribute("aria-label", "No bars: the numbers do not make sense yet.");
      verdict.textContent = "";
      frame.readout.textContent = "Correct must be between 0 and the total, and the total must be at least 1.";
      return;
    }
    const first = interval(values.aCorrect, values.aTotal);
    const second = interval(values.bCorrect, values.bTotal);
    const axis = [0, 0.25, 0.5, 0.75, 1].flatMap((tick) => [
      svg("line", { class: "svg-axis", x1: scaleX(tick), y1: 20, x2: scaleX(tick), y2: 80 }),
      svg("text", { class: "svg-muted", x: scaleX(tick) - 8, y: 96 }, formatNumber(tick, 2)),
    ]);
    picture.replaceChildren(...axis, ...drawRow("A", 35, first), ...drawRow("B", 65, second));

    const describe = (name, result) =>
      `${name} ${result.rate.toFixed(2)} \u00b1 ${result.margin.toFixed(2)}`;
    const answer = compare(first, second);
    picture.setAttribute("aria-label", `${describe("Model A", first)} and ${describe("Model B", second)}.`);
    frame.readout.textContent = `${describe("A", first)}, ${describe("B", second)}.`;
    verdict.textContent = answer === "clear difference" ? "Clear difference." : "Cannot tell yet.";
  }

  function reset() {
    Object.assign(values, start);
    for (const name of Object.keys(labels)) inputs[name].value = start[name];
    draw();
  }

  draw();
  return { reset, destroy: () => root.replaceChildren() };
}
