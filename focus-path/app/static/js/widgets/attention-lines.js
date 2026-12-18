// E-09 Who looks at whom. Hand-written attention scores for one sentence, two heads.
// These are an illustration of the idea, not weights taken from a real model.

import { createFrame, h, svg } from "./kit.js";

export const WORDS = ["The", "cat", "sat", "on", "the", "mat"];

// Row i is how much word i looks at each word, written as plain positive scores.
// Head 1 mostly looks at the word just before. Head 2 mostly looks for the nouns.
const SCORES = {
  1: [
    [10, 0, 0, 0, 0, 0],
    [8, 2, 0, 0, 0, 0],
    [1, 8, 1, 0, 0, 0],
    [0, 1, 8, 1, 0, 0],
    [0, 0, 1, 8, 1, 0],
    [0, 0, 0, 1, 8, 1],
  ],
  2: [
    [10, 0, 0, 0, 0, 0],
    [2, 8, 0, 0, 0, 0],
    [1, 7, 2, 0, 0, 0],
    [1, 4, 2, 3, 0, 0],
    [1, 3, 1, 3, 2, 0],
    [1, 4, 1, 1, 2, 1],
  ],
};

export const HEAD_NAMES = { 1: "Head 1: looks at the previous word", 2: "Head 2: looks for the noun" };

function normaliseRow(row) {
  const total = row.reduce((sum, value) => sum + value, 0);
  return row.map((value) => value / total);
}

// The attention weights for one head. Rows add up to 1. With the causal mask on, a word
// cannot look at later words: those become 0 and the rest is shared out again.
export function attentionWeights(head, causalMask) {
  return SCORES[head].map((row, rowIndex) => {
    const allowed = row.map((value, columnIndex) => (causalMask && columnIndex > rowIndex ? 0 : value));
    return normaliseRow(allowed);
  });
}

export function mount(root, options = {}) {
  const start = { word: 1, head: 1, causalMask: false };
  const state = { ...start };

  const frame = createFrame(root, {
    instruction: "Press a word to see which words it looks at. Thicker lines mean more attention.",
    notice:
      "Each word's weights add up to 1. Head 1 and head 2 look at different things. With the causal mask on, a word cannot see the words after it, which is how a model that writes text is trained.",
    simulated: true,
    onReset: reset,
  });

  const headButtons = [1, 2].map((head) => {
    const input = h("input", { type: "radio", name: "attention-head", value: head });
    input.addEventListener("change", () => {
      state.head = head;
      draw();
    });
    frame.controls.append(h("label", { class: "widget-field widget-choice" }, input, h("span", {}, HEAD_NAMES[head])));
    return input;
  });
  const maskBox = h("input", { type: "checkbox" });
  maskBox.addEventListener("change", () => {
    state.causalMask = maskBox.checked;
    draw();
  });
  frame.controls.append(
    h("label", { class: "widget-field widget-choice" }, maskBox, h("span", {}, "Causal mask: hide later words")),
  );

  const weightRow = h("div", { class: "attention-row", "aria-hidden": "true" });
  const lines = svg("svg", { viewBox: "0 0 600 150", preserveAspectRatio: "none", role: "img" });
  const wordRow = h("div", { class: "attention-row", role: "group", "aria-label": "Words. Press one." });
  const wordButtons = WORDS.map((word, index) => {
    const wordButton = h("button", { type: "button", class: "button", "aria-pressed": "false" }, word);
    wordButton.addEventListener("click", () => {
      state.word = index;
      draw();
    });
    wordRow.append(wordButton);
    return wordButton;
  });
  frame.stage.append(h("div", { class: "attention" }, weightRow, lines, wordRow));

  function draw() {
    const weights = attentionWeights(state.head, state.causalMask)[state.word];
    headButtons.forEach((input, index) => (input.checked = index + 1 === state.head));
    maskBox.checked = state.causalMask;
    wordButtons.forEach((wordButton, index) => wordButton.setAttribute("aria-pressed", String(index === state.word)));

    weightRow.replaceChildren(
      ...WORDS.map((word, index) =>
        h("span", { class: weights[index] === 0 ? "is-masked" : "" }, weights[index] === 0 ? "-" : weights[index].toFixed(2)),
      ),
    );
    lines.replaceChildren(
      ...weights.map((weight, index) =>
        svg("line", {
          class: "svg-accent attention-line",
          x1: state.word * 100 + 50,
          y1: 150,
          x2: index * 100 + 50,
          y2: 0,
          "stroke-width": weight === 0 ? 0 : 1 + weight * 9,
        }),
      ),
    );
    const list = WORDS.map((word, index) => `${word} ${weights[index].toFixed(2)}`).join(", ");
    lines.setAttribute("aria-label", `Lines from "${WORDS[state.word]}" to the words it looks at.`);
    frame.readout.textContent = `"${WORDS[state.word]}" looks at: ${list}. These add up to 1.`;
  }

  function reset() {
    Object.assign(state, start);
    draw();
  }

  draw();
  return { reset, destroy: () => root.replaceChildren() };
}
