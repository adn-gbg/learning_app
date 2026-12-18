// E-07 Sampling playground. Scores become probabilities; top-k and top-p cut the tail.

import { barRow, button, createFrame, formatNumber, h, moreSettings, numberField, rangeField } from "./kit.js";

export function softmax(scores, temperature) {
  const scaled = scores.map((score) => score / temperature);
  const largest = Math.max(...scaled);
  const exponentials = scaled.map((value) => Math.exp(value - largest));
  const total = exponentials.reduce((sum, value) => sum + value, 0);
  return exponentials.map((value) => value / total);
}

// Keep the k most likely tokens, set the rest to zero, and make the rest add up to 1 again.
export function applyTopK(probabilities, k) {
  const ranked = probabilities.map((p, index) => [p, index]).sort((a, b) => b[0] - a[0]);
  const kept = new Set(ranked.slice(0, k).map(([, index]) => index));
  return renormalise(probabilities.map((p, index) => (kept.has(index) ? p : 0)));
}

// Keep the smallest group of most likely tokens whose probabilities add up to at least p.
export function applyTopP(probabilities, p) {
  const ranked = probabilities.map((value, index) => [value, index]).sort((a, b) => b[0] - a[0]);
  const kept = new Set();
  let running = 0;
  for (const [value, index] of ranked) {
    kept.add(index);
    running += value;
    if (running >= p - 1e-9) break;
  }
  return renormalise(probabilities.map((value, index) => (kept.has(index) ? value : 0)));
}

function renormalise(values) {
  const total = values.reduce((sum, value) => sum + value, 0);
  return values.map((value) => value / total);
}

export function finalProbabilities(scores, temperature, k, p) {
  return applyTopP(applyTopK(softmax(scores, temperature), k), p);
}

export function sampleOnce(probabilities, randomNumber = Math.random()) {
  let running = 0;
  for (let index = 0; index < probabilities.length; index += 1) {
    running += probabilities[index];
    if (randomNumber < running) return index;
  }
  return probabilities.length - 1;
}

const WORDS = ["cat", "dog", "fish"];
const START_SCORES = [2, 1, 0];

export function mount(root, options = {}) {
  const scores = [...START_SCORES];
  const settings = { temperature: 1, topK: 3, topP: 1 };
  let counts = null;

  const frame = createFrame(root, {
    instruction: "The model scored three words for \"The pet is a ...\". Change the sliders to reshape the chances.",
    notice:
      "Low temperature makes the top word almost certain. High temperature flattens the bars. Top-k and top-p remove unlikely words before the pick. Sampling 100 times shows the spread you would see over many runs.",
    simulated: true,
    onReset: reset,
  });

  const fields = {
    temperature: rangeField(frame.controls, {
      label: "Temperature",
      value: settings.temperature,
      min: 0.1,
      max: 2,
      step: 0.1,
      format: (value) => value.toFixed(1),
      onInput: (value) => change("temperature", value),
    }),
    topK: rangeField(frame.controls, {
      label: "Top-k (words kept)",
      value: settings.topK,
      min: 1,
      max: WORDS.length,
      step: 1,
      onInput: (value) => change("topK", value),
    }),
    topP: rangeField(frame.controls, {
      label: "Top-p (chance kept)",
      value: settings.topP,
      min: 0.1,
      max: 1,
      step: 0.05,
      format: (value) => value.toFixed(2),
      onInput: (value) => change("topP", value),
    }),
  };
  button(frame.controls, "Sample 100 times", () => {
    const probabilities = current();
    counts = WORDS.map(() => 0);
    for (let run = 0; run < 100; run += 1) counts[sampleOnce(probabilities)] += 1;
    draw();
  });

  const scoreInputs = [];
  const editBox = moreSettings(frame.controls, "Edit the scores");
  WORDS.forEach((word, index) => {
    scoreInputs.push(
      numberField(editBox, {
        label: `Score for "${word}"`,
        value: scores[index],
        step: 0.5,
        onInput: (value) => {
          scores[index] = value;
          change();
        },
      }),
    );
  });

  const bars = h("div", { class: "bars" });
  const spread = h("div", { class: "bars", role: "group", "aria-label": "Results of 100 samples" }, h("p", { class: "muted" }, "100 samples:"));
  frame.stage.append(bars, spread);
  const barRows = WORDS.map((word) => barRow(bars, word));
  const spreadRows = WORDS.map((word) => barRow(spread, word));

  function current() {
    return finalProbabilities(scores, settings.temperature, settings.topK, settings.topP);
  }

  function change(name, value) {
    if (name) settings[name] = value;
    counts = null;
    draw();
  }

  function draw() {
    const probabilities = current();
    barRows.forEach((row, index) =>
      row.set(probabilities[index], probabilities[index].toFixed(2), probabilities[index] === 0),
    );
    spread.hidden = counts === null;
    if (counts) spreadRows.forEach((row, index) => row.set(counts[index] / 100, String(counts[index])));
    frame.readout.textContent =
      WORDS.map((word, index) => `${word} ${probabilities[index].toFixed(2)}`).join(", ") +
      (counts ? `. In 100 samples: ${WORDS.map((word, index) => `${word} ${counts[index]}`).join(", ")}.` : ".");
  }

  function reset() {
    scores.splice(0, scores.length, ...START_SCORES);
    Object.assign(settings, { temperature: 1, topK: WORDS.length, topP: 1 });
    fields.temperature.set(1);
    fields.topK.set(WORDS.length);
    fields.topP.set(1);
    scoreInputs.forEach((input, index) => (input.value = START_SCORES[index]));
    counts = null;
    draw();
  }

  draw();
  return { reset, destroy: () => root.replaceChildren() };
}
