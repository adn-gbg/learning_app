// M-09 Ball on a hill. The hill is f(x) = (x - 3)^2, so the slope is 2(x - 3).

import { button, createFrame, formatNumber, h, numberField, rangeField, svg } from "./kit.js";

const MINIMUM_X = 3;
const RUN_STEPS = 15;

export function loss(x) {
  return (x - MINIMUM_X) ** 2;
}

export function slope(x) {
  return 2 * (x - MINIMUM_X);
}

export function gradientStep(x, learningRate) {
  return x - learningRate * slope(x);
}

// The path of x values: the start, then one entry per step.
export function walk(startX, learningRate, steps) {
  const path = [startX];
  for (let step = 0; step < steps; step += 1) {
    path.push(gradientStep(path[path.length - 1], learningRate));
  }
  return path;
}

const HILL_LEFT = -4;
const HILL_RIGHT = 10;
const HILL_TOP = 49;

export function mount(root, options = {}) {
  let learningRate = 0.1;
  let startX = 0;
  let path = [startX];

  const frame = createFrame(root, {
    instruction: "Pick a learning rate and a start point, then press Step. The ball rolls toward the lowest point.",
    notice:
      "A small learning rate creeps. A rate near 1 bounces from side to side. Above 1 each step lands farther from the bottom than the last, so the loss grows.",
    onReset: reset,
  });

  const rateField = rangeField(frame.controls, {
    label: "Learning rate",
    value: learningRate,
    min: 0.01,
    max: 1.2,
    step: 0.01,
    format: (value) => value.toFixed(2),
    onInput: (value) => {
      learningRate = value;
      path = [startX];
      draw();
    },
  });
  const startField = numberField(frame.controls, {
    label: "Start x",
    value: startX,
    min: HILL_LEFT,
    max: HILL_RIGHT,
    step: 0.5,
    onInput: (value) => {
      startX = value;
      path = [startX];
      draw();
    },
  });
  const buttons = h("div", { class: "widget-actions" });
  button(buttons, "Step", () => {
    path.push(gradientStep(path[path.length - 1], learningRate));
    draw();
  });
  button(buttons, `Run ${RUN_STEPS} steps`, () => {
    path = walk(startX, learningRate, RUN_STEPS);
    draw();
  });
  frame.controls.append(buttons);

  const hill = svg("svg", { viewBox: "0 0 300 150", role: "img" });
  const lossChart = svg("svg", { viewBox: "0 0 300 110", role: "img" });
  frame.stage.append(hill, lossChart);

  function hillX(x) {
    return ((x - HILL_LEFT) / (HILL_RIGHT - HILL_LEFT)) * 300;
  }
  function hillY(value) {
    return 140 - (Math.min(value, HILL_TOP) / HILL_TOP) * 130;
  }

  function drawHill() {
    const points = [];
    for (let x = HILL_LEFT; x <= HILL_RIGHT; x += 0.25) points.push(`${hillX(x)},${hillY(loss(x))}`);
    const children = [svg("polyline", { class: "svg-line", "stroke-width": 2, points: points.join(" ") })];
    path.forEach((x, index) => {
      if (x < HILL_LEFT || x > HILL_RIGHT) return;
      const isBall = index === path.length - 1;
      children.push(
        svg("circle", {
          class: isBall ? "svg-backward" : "svg-accent",
          cx: hillX(x),
          cy: hillY(loss(x)),
          r: isBall ? 7 : 3.5,
        }),
      );
    });
    hill.replaceChildren(...children);
  }

  function drawLossChart() {
    const losses = path.map(loss);
    const top = Math.max(...losses, 1);
    const stepWidth = 280 / Math.max(path.length - 1, 1);
    const points = losses.map((value, index) => `${10 + index * stepWidth},${100 - (value / top) * 90}`);
    lossChart.replaceChildren(
      svg("line", { class: "svg-axis", x1: 10, y1: 100, x2: 290, y2: 100 }),
      svg("polyline", { class: "svg-bad svg-nofill", "stroke-width": 2, points: points.join(" ") }),
      svg("text", { class: "svg-muted", x: 10, y: 12 }, `loss, highest ${formatNumber(top, 1)}`),
    );
  }

  function draw() {
    const currentX = path[path.length - 1];
    const steps = path.length - 1;
    const outOfView = currentX < HILL_LEFT || currentX > HILL_RIGHT;
    drawHill();
    drawLossChart();
    const diverging = steps >= 2 && loss(currentX) > loss(path[steps - 1]);
    hill.setAttribute("aria-label", `The curve (x minus 3) squared with the ball at x = ${formatNumber(currentX, 2)}.`);
    lossChart.setAttribute("aria-label", `Loss after each step, now ${formatNumber(loss(currentX), 2)}.`);
    frame.readout.textContent =
      `Step ${steps}: x = ${formatNumber(currentX, 3)}, loss = ${formatNumber(loss(currentX), 3)}.` +
      (outOfView ? " The ball is off the edge of the picture." : "") +
      (diverging ? " Diverging: the loss is getting bigger." : "");
  }

  function reset() {
    learningRate = 0.1;
    startX = 0;
    rateField.set(learningRate);
    startField.value = startX;
    path = [startX];
    draw();
  }

  draw();
  return { reset, destroy: () => root.replaceChildren() };
}
