// F-25 Policy tuner. Check a payment only when the fraud loss avoided is worth more than the check costs.

import { barRow, createFrame, formatNumber, h, numberField } from "./kit.js";

// Expected loss avoided by checking: probability of fraud x amount x share of fraud the check stops.
export function expectedBenefit(amount, probability, effectiveness) {
  return probability * amount * effectiveness;
}

// Check when the benefit is bigger than the cost of the check.
export function decide(amount, probability, checkCost, effectiveness) {
  const benefit = expectedBenefit(amount, probability, effectiveness);
  return { benefit, cost: checkCost, action: benefit > checkCost ? "check" : "approve" };
}

// The amount above which this probability is worth checking.
export function breakEvenAmount(checkCost, probability, effectiveness) {
  return checkCost / (probability * effectiveness);
}

const rupiah = (amount) => `Rp${formatNumber(amount, 0)}`;

export function mount(root, options = {}) {
  // Probability and effectiveness are typed as percentages.
  const start = { amount: 10_000_000, probabilityPercent: 0.1, checkCost: 5000, effectivenessPercent: 80 };
  const values = { ...start };

  const frame = createFrame(root, {
    instruction:
      "Type a payment amount, the chance it is fraud, what a check costs and how much fraud the check stops. The decision follows.",
    notice:
      "The same fraud probability gives different actions for different amounts. A large transfer deserves a check at a probability where a small one does not.",
    onReset: reset,
  });

  const fields = {};
  const addField = (name, label, step) => {
    fields[name] = numberField(frame.controls, {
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
  addField("amount", "Payment amount (Rp)", 100_000);
  addField("probabilityPercent", "Chance of fraud (%)", 0.01);
  addField("checkCost", "Cost of a check (Rp)", 500);
  addField("effectivenessPercent", "Fraud the check stops (%)", 5);

  const benefitBar = barRow(frame.stage, "Benefit of checking");
  const costBar = barRow(frame.stage, "Cost of checking");
  const verdict = h("p", { class: "widget-verdict" });
  frame.stage.append(verdict);

  function inputsMakeSense() {
    return (
      values.probabilityPercent > 0 &&
      values.probabilityPercent <= 100 &&
      values.effectivenessPercent > 0 &&
      values.effectivenessPercent <= 100
    );
  }

  function draw() {
    if (!inputsMakeSense()) {
      benefitBar.set(0, "");
      costBar.set(0, "");
      verdict.textContent = "";
      frame.readout.textContent = "The chance of fraud and the share stopped must be between 0 and 100, and above 0.";
      return;
    }
    const probability = values.probabilityPercent / 100;
    const effectiveness = values.effectivenessPercent / 100;
    const result = decide(values.amount, probability, values.checkCost, effectiveness);
    const largest = Math.max(result.benefit, result.cost, 1);
    benefitBar.set(result.benefit / largest, rupiah(result.benefit));
    costBar.set(result.cost / largest, rupiah(result.cost));
    verdict.textContent = result.action === "check" ? "Check it." : "Approve it.";
    const breakEven = breakEvenAmount(values.checkCost, probability, effectiveness);
    frame.readout.textContent =
      `Benefit = ${formatNumber(probability, 4)} \u00d7 ${rupiah(values.amount)} \u00d7 ${formatNumber(effectiveness, 2)} = ${rupiah(result.benefit)}. ` +
      `A check costs ${rupiah(result.cost)}. ${result.action === "check" ? "Check it." : "Approve it."} ` +
      `At this probability, payments above about ${rupiah(breakEven)} are worth checking.`;
  }

  function reset() {
    Object.assign(values, start);
    for (const name of Object.keys(fields)) fields[name].value = start[name];
    draw();
  }

  draw();
  return { reset, destroy: () => root.replaceChildren() };
}
