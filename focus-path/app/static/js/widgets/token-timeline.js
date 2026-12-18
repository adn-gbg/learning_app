// I-09 Token timeline. One request drawn as a ruler: wait for the first token, then a steady stream.

import { createFrame, formatNumber, numberField, svg } from "./kit.js";

// End-to-end time in seconds. The first token arrives at TTFT, the other n - 1 follow every TPOT.
export function endToEndSeconds(ttftSeconds, tpotMilliseconds, outputTokens) {
  return ttftSeconds + (tpotMilliseconds / 1000) * (outputTokens - 1);
}

export function mount(root, options = {}) {
  const start = { ttft: 0.5, tpot: 20, tokens: 200 };
  const values = { ...start };

  const frame = createFrame(root, {
    instruction: "Set the wait for the first token, the gap between tokens, and how many tokens come back.",
    notice:
      "For long answers the steady gap between tokens adds up to most of the time. For short answers the wait for the first token dominates. Streaming hides the second part, not the first.",
    simulated: true,
    onReset: reset,
  });

  const inputs = {};
  const fields = [
    ["ttft", "Time to first token, TTFT (s)", 0.1],
    ["tpot", "Time per output token, TPOT (ms)", 1],
    ["tokens", "Output tokens", 1],
  ];
  for (const [name, label, step] of fields) {
    inputs[name] = numberField(frame.controls, {
      label,
      value: values[name],
      min: name === "tokens" ? 1 : 0,
      step,
      onInput: (value) => {
        values[name] = value;
        draw();
      },
    });
  }

  const picture = svg("svg", { viewBox: "0 0 300 80", role: "img" });
  frame.stage.append(picture);

  function draw() {
    const total = endToEndSeconds(values.ttft, values.tpot, values.tokens);
    const scale = total > 0 ? 280 / total : 0;
    const firstTokenX = 10 + values.ttft * scale;
    const gapWidth = (values.tpot / 1000) * scale;
    const ticks = [];
    if (gapWidth >= 4) {
      for (let token = 1; token < values.tokens; token += 1) {
        ticks.push(svg("line", { class: "svg-axis", x1: firstTokenX + token * gapWidth, y1: 24, x2: firstTokenX + token * gapWidth, y2: 44 }));
      }
    }
    picture.replaceChildren(
      svg("rect", { class: "svg-backward", x: 10, y: 24, width: values.ttft * scale, height: 20 }),
      svg("rect", { class: "svg-forward", x: firstTokenX, y: 24, width: 280 - values.ttft * scale, height: 20 }),
      ...ticks,
      svg("text", { class: "svg-muted", x: 10, y: 18 }, "TTFT"),
      svg("text", { class: "svg-muted", x: 10, y: 62 }, "0 s"),
      svg("text", { class: "svg-muted", x: 230, y: 62 }, `E2E ${formatNumber(total, 2)} s`),
      svg("text", { class: "svg-muted", x: 10, y: 76 }, "red: waiting for the first token. blue: tokens streaming."),
    );
    const summary = `E2E = ${formatNumber(values.ttft, 2)} s + ${values.tpot} ms \u00d7 (${values.tokens} \u2212 1) = ${formatNumber(total, 2)} s.`;
    picture.setAttribute("aria-label", `A ruler of ${formatNumber(total, 2)} seconds. ${formatNumber(values.ttft, 2)} seconds waiting for the first token, then tokens every ${values.tpot} milliseconds.`);
    frame.readout.textContent = `${summary} After the first token, that is ${formatNumber(1000 / values.tpot, 0)} tokens per second for this user.`;
  }

  function reset() {
    Object.assign(values, start);
    for (const name of Object.keys(inputs)) inputs[name].value = start[name];
    draw();
  }

  draw();
  return { reset, destroy: () => root.replaceChildren() };
}
