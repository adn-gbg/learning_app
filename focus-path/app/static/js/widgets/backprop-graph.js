// R-02 Graph rewind. L = (w * x - y)^2 as a short chain of nodes.
// Values flow forward (blue), then gradients flow backward (red), one node per press.

import { button, createFrame, formatNumber, h, numberField } from "./kit.js";

export function forward(w, x, y) {
  const product = w * x;
  const error = product - y;
  return { product, error, loss: error ** 2 };
}

// How much the loss changes per small change in each node (the chain rule, from the end back).
export function backward(w, x, y) {
  const { error } = forward(w, x, y);
  const dLoss_dError = 2 * error;
  const dLoss_dProduct = dLoss_dError * 1;
  return {
    dLoss_dLoss: 1,
    dLoss_dError,
    dLoss_dProduct,
    dLoss_dW: dLoss_dProduct * x,
    dLoss_dX: dLoss_dProduct * w,
    dLoss_dY: dLoss_dError * -1,
  };
}

const STEP_TITLES = [
  "Start: the inputs",
  "Forward: product = w * x",
  "Forward: error = product - y",
  "Forward: loss = error squared",
  "Backward: start at the loss, d loss / d loss = 1",
  "Backward: d loss / d error = 2 * error",
  "Backward: d loss / d product = d loss / d error * 1",
  "Backward: d loss / d w = d loss / d product * x, and d loss / d x = d loss / d product * w",
];
const LAST_STEP = STEP_TITLES.length - 1;

export function mount(root, options = {}) {
  const start = { w: 2, x: 3, y: 5 };
  const values = { ...start };
  let step = 0;

  const frame = createFrame(root, {
    instruction: "Set w, x and y, then press Next step. Blue numbers go forward. Red numbers (gradients) come back.",
    notice:
      "Every gradient is the one after it times a simple local slope. dL/dw tells you which way, and how hard, to nudge w to lower the loss.",
    onReset: reset,
  });

  const inputs = {};
  for (const name of ["w", "x", "y"]) {
    inputs[name] = numberField(frame.controls, {
      label: name,
      value: values[name],
      step: 1,
      onInput: (value) => {
        values[name] = value;
        step = 0;
        draw();
      },
    });
  }
  const nextButton = button(frame.controls, "Next step", () => {
    step = Math.min(step + 1, LAST_STEP);
    draw();
  });

  const nodes = h("ol", { class: "graph-nodes" });
  frame.stage.append(nodes);

  function nodeItem(name, formula, forwardValue, gradientValue) {
    const items = [h("strong", {}, name), h("span", { class: "muted" }, ` ${formula}`)];
    const list = h("li", { class: "graph-node" }, ...items);
    if (forwardValue !== null) list.append(h("div", { class: "graph-forward" }, `value ${formatNumber(forwardValue, 3)}`));
    if (gradientValue !== null) list.append(h("div", { class: "graph-backward" }, `gradient ${formatNumber(gradientValue, 3)}`));
    return list;
  }

  function draw() {
    const forwardValues = forward(values.w, values.x, values.y);
    const gradients = backward(values.w, values.x, values.y);
    const shown = (after) => step >= after;
    nodes.replaceChildren(
      nodeItem("w", "weight", values.w, shown(7) ? gradients.dLoss_dW : null),
      nodeItem("x", "input", values.x, shown(7) ? gradients.dLoss_dX : null),
      nodeItem("y", "target", values.y, shown(7) ? gradients.dLoss_dY : null),
      nodeItem("product", "w * x", shown(1) ? forwardValues.product : null, shown(6) ? gradients.dLoss_dProduct : null),
      nodeItem("error", "product - y", shown(2) ? forwardValues.error : null, shown(5) ? gradients.dLoss_dError : null),
      nodeItem("loss", "error squared", shown(3) ? forwardValues.loss : null, shown(4) ? gradients.dLoss_dLoss : null),
    );
    nextButton.disabled = step === LAST_STEP;
    frame.readout.textContent =
      `Step ${step} of ${LAST_STEP}. ${STEP_TITLES[step]}.` +
      (step === LAST_STEP ? ` Result: dL/dw = ${formatNumber(gradients.dLoss_dW, 3)}.` : "");
  }

  function reset() {
    Object.assign(values, start);
    for (const name of Object.keys(inputs)) inputs[name].value = start[name];
    step = 0;
    draw();
  }

  draw();
  return { reset, destroy: () => root.replaceChildren() };
}
