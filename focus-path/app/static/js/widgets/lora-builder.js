// R-20 Adapter builder. Instead of training a big n x n matrix, train two thin ones.

import { createFrame, formatNumber, numberField, rangeField, svg } from "./kit.js";

export function fullParameters(size) {
  return size * size;
}

// An n x r matrix and an r x n matrix: 2 * n * r numbers.
export function adapterParameters(size, rank) {
  return 2 * size * rank;
}

export function mount(root, options = {}) {
  const start = { size: 4096, rank: 16 };
  const values = { ...start };

  const frame = createFrame(root, {
    instruction: "Set the size of one weight matrix and the rank. The thin coloured matrices replace training the big grey one.",
    notice:
      "Rank is the width of the thin matrices. Doubling it doubles the trainable numbers, but they stay a tiny share of the full matrix.",
    onReset: reset,
  });

  const sizeInput = numberField(frame.controls, {
    label: "Matrix size n (n x n)",
    value: values.size,
    min: 2,
    step: 1,
    onInput: (value) => {
      values.size = value;
      draw();
    },
  });
  const rankField = rangeField(frame.controls, {
    label: "Rank r",
    value: values.rank,
    min: 1,
    max: 128,
    step: 1,
    onInput: (value) => {
      values.rank = value;
      draw();
    },
  });

  const picture = svg("svg", { viewBox: "0 0 300 130", role: "img" });
  frame.stage.append(picture);

  function draw() {
    const full = fullParameters(values.size);
    const adapter = adapterParameters(values.size, values.rank);
    // Drawn to scale for the picture: the big square is 100 wide, so a thin side is 100 * r / n.
    const thin = Math.max(2, (100 * values.rank) / values.size);
    picture.replaceChildren(
      svg("rect", { class: "svg-grey", x: 10, y: 15, width: 100, height: 100 }),
      svg("text", { class: "svg-muted", x: 10, y: 128 }, "full matrix"),
      svg("rect", { class: "svg-forward", x: 150, y: 15, width: Math.min(thin, 100), height: 100 }),
      svg("rect", { class: "svg-backward", x: 150 + Math.min(thin, 100) + 10, y: 15, width: 100, height: Math.min(thin, 100) }),
      svg("text", { class: "svg-muted", x: 150, y: 128 }, "two thin matrices"),
    );
    const share = (adapter / full) * 100;
    picture.setAttribute("aria-label", `One ${formatNumber(values.size, 0)} by ${formatNumber(values.size, 0)} matrix, and two thin matrices of rank ${values.rank}.`);
    frame.readout.textContent =
      `Full matrix: ${formatNumber(full, 0)} numbers. Adapter: ${formatNumber(adapter, 0)} numbers ` +
      `(${formatNumber(share, 2)}% of the full matrix).`;
  }

  function reset() {
    Object.assign(values, start);
    sizeInput.value = start.size;
    rankField.set(start.rank);
    draw();
  }

  draw();
  return { reset, destroy: () => root.replaceChildren() };
}
