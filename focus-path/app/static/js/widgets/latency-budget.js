// F-30 Latency budget. A payment decision has a time budget. Each stage uses some of it,
// and when a service fails the bank must already have chosen: let the payment through, or stop it.

import { barRow, createFrame, formatNumber, h, moreSettings, rangeField } from "./kit.js";

export const STAGES = [
  { key: "features", name: "Features", milliseconds: 60 },
  { key: "rules", name: "Rules", milliseconds: 10 },
  { key: "model", name: "Model", milliseconds: 30 },
  { key: "network", name: "Network and logging", milliseconds: 50 },
];
export const BUDGET_MILLISECONDS = 200;

export function totalTime(stageMilliseconds) {
  return stageMilliseconds.reduce((sum, milliseconds) => sum + milliseconds, 0);
}

// Time left in the budget. Negative means the decision is too late.
export function timeLeft(stageMilliseconds, budget) {
  return budget - totalTime(stageMilliseconds);
}

// What happens to the payment. policy is "open" (let it pass) or "closed" (stop it).
export function outcome({ left, modelDown, policy }) {
  const lines = [];
  if (left < 0) {
    lines.push(
      "Too slow: the decision comes after the time budget, so the money may already have left. A detection that arrives late is a report, not a control.",
    );
  }
  if (modelDown) {
    lines.push(
      policy === "open"
        ? "The model is down and the choice is fail open: the payment goes through on rules alone. Customers are not blocked, but fraud that only the model would catch gets through."
        : "The model is down and the choice is fail closed: the payment is stopped. Fraud is blocked, and so are genuine customers until the model is back.",
    );
  }
  if (lines.length === 0) lines.push("The decision is made in time and the payment is judged by rules and model.");
  return lines;
}

export function mount(root, options = {}) {
  const start = { features: 60, rules: 10, model: 30, network: 50, modelDown: false, policy: "closed" };
  const values = { ...start };

  const frame = createFrame(root, {
    instruction:
      "Slow a stage down and watch the budget. Then switch the model off and choose what the bank does: fail open or fail closed.",
    notice:
      "Every stage spends part of the budget. When one fails there is no time to decide what to do, so the choice has to be made in advance, per channel and amount.",
    simulated: true,
    onReset: reset,
  });

  const sliders = {};
  const addSlider = (parent, stage) => {
    sliders[stage.key] = rangeField(parent, {
      label: `${stage.name} time`,
      value: values[stage.key],
      min: 0,
      max: 300,
      step: 5,
      format: (value) => `${value} ms`,
      onInput: (value) => {
        values[stage.key] = value;
        draw();
      },
    });
  };
  addSlider(frame.controls, STAGES[0]);
  addSlider(frame.controls, STAGES[2]);

  const downInput = h("input", { type: "checkbox" });
  downInput.addEventListener("change", () => {
    values.modelDown = downInput.checked;
    draw();
  });
  frame.controls.append(h("label", { class: "switch-row" }, downInput, " Model service is down"));

  const policySelect = h(
    "select",
    {},
    h("option", { value: "closed" }, "Fail closed"),
    h("option", { value: "open" }, "Fail open"),
  );
  policySelect.addEventListener("change", () => {
    values.policy = policySelect.value;
    draw();
  });
  frame.controls.append(h("label", { class: "widget-field" }, h("span", {}, "If the model fails"), policySelect));

  const more = moreSettings(frame.controls);
  addSlider(more, STAGES[1]);
  addSlider(more, STAGES[3]);

  const bars = Object.fromEntries(STAGES.map((stage) => [stage.key, barRow(frame.stage, stage.name)]));
  const totalBar = barRow(frame.stage, "Total");
  const outcomeText = h("p", { class: "widget-verdict" });
  frame.stage.append(outcomeText);

  function draw() {
    const times = STAGES.map((stage) => values[stage.key]);
    const total = totalTime(times);
    const left = timeLeft(times, BUDGET_MILLISECONDS);
    const scale = Math.max(BUDGET_MILLISECONDS, total);
    STAGES.forEach((stage) => {
      const note = stage.key === "model" && values.modelDown ? " (down)" : "";
      bars[stage.key].set(values[stage.key] / scale, `${values[stage.key]} ms${note}`);
    });
    totalBar.set(total / scale, `${total} of ${BUDGET_MILLISECONDS} ms`, left < 0);
    const lines = outcome({ left, modelDown: values.modelDown, policy: values.policy });
    outcomeText.textContent = lines.join(" ");
    frame.readout.textContent =
      `${STAGES.map((stage) => `${stage.name} ${values[stage.key]} ms`).join(", ")}. ` +
      `Total ${formatNumber(total, 0)} of ${BUDGET_MILLISECONDS} ms, ` +
      (left >= 0 ? `leaving ${formatNumber(left, 0)} ms. ` : `${formatNumber(-left, 0)} ms over budget. `) +
      lines.join(" ");
  }

  function reset() {
    Object.assign(values, start);
    for (const stage of STAGES) sliders[stage.key].set(start[stage.key]);
    downInput.checked = false;
    policySelect.value = start.policy;
    draw();
  }

  draw();
  return { reset, destroy: () => root.replaceChildren() };
}
