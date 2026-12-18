// F-23 Class imbalance. When fraud is rare, "never fraud" is almost always right,
// and a decent model still raises mostly false alarms. Also: undoing the shift from resampling.

import { barRow, createFrame, formatNumber, rangeField } from "./kit.js";

// The fraud rate is shown on a log scale from 10% down to 0.01%. The slider holds log10 of the rate.
export function rateFromSlider(exponent) {
  return 10 ** exponent;
}

// Share of payments a model that always says "not fraud" gets right.
export function neverFraudAccuracy(fraudRate) {
  return 1 - fraudRate;
}

// If you kept only a fraction beta of the genuine cases when training, the model's score p is too
// high. This turns it back into the probability on the full data.
export function correctedProbability(beta, score) {
  return (beta * score) / (beta * score - score + 1);
}

// Share of alerts that are fraud for a model with the given recall and false-alarm rate.
export function precision(fraudRate, recall, falseAlarmRate) {
  const caught = fraudRate * recall;
  const falseAlarms = (1 - fraudRate) * falseAlarmRate;
  return caught / (caught + falseAlarms);
}

// A fixed example model, only to show the effect: it catches 80% of fraud and flags 1% of genuine payments.
const EXAMPLE_RECALL = 0.8;
const EXAMPLE_FALSE_ALARM_RATE = 0.01;

export function mount(root, options = {}) {
  const start = { exponent: -3, beta: 0.1, score: 0.5 };
  const values = { ...start };

  const frame = createFrame(root, {
    instruction:
      "Drag the fraud rate down from 10% to 0.01%. Accuracy stays high while precision collapses. The other two sliders undo the effect of resampling.",
    notice:
      "At 0.1% fraud, a model that never flags anything is 99.9% accurate and catches nothing. Accuracy cannot see the problem, so use precision and recall. After undersampling genuine cases, scores run high: correct them before reading them as probabilities.",
    simulated: true,
    onReset: reset,
  });

  const percentText = (fraction) => `${formatNumber(fraction * 100, 2)}%`;
  const fields = {
    exponent: rangeField(frame.controls, {
      label: "Fraud rate",
      value: values.exponent,
      min: -4,
      max: -1,
      step: 0.05,
      format: (value) => percentText(rateFromSlider(value)),
      onInput: (value) => update("exponent", value),
    }),
    beta: rangeField(frame.controls, {
      label: "Share of genuine cases kept (beta)",
      value: values.beta,
      min: 0.01,
      max: 1,
      step: 0.01,
      format: (value) => formatNumber(value, 2),
      onInput: (value) => update("beta", value),
    }),
    score: rangeField(frame.controls, {
      label: "Model score (p)",
      value: values.score,
      min: 0.01,
      max: 0.99,
      step: 0.01,
      format: (value) => formatNumber(value, 2),
      onInput: (value) => update("score", value),
    }),
  };

  const accuracyBar = barRow(frame.stage, "Accuracy of never-fraud");
  const precisionBar = barRow(frame.stage, "Precision of an example model");
  const correctedBar = barRow(frame.stage, "Corrected probability");

  function update(name, value) {
    values[name] = value;
    draw();
  }

  function draw() {
    const rate = rateFromSlider(values.exponent);
    const accuracy = neverFraudAccuracy(rate);
    const exampleShare = precision(rate, EXAMPLE_RECALL, EXAMPLE_FALSE_ALARM_RATE);
    const corrected = correctedProbability(values.beta, values.score);
    accuracyBar.set(accuracy, percentText(accuracy));
    precisionBar.set(exampleShare, percentText(exampleShare));
    correctedBar.set(corrected, formatNumber(corrected, 2));
    frame.readout.textContent =
      `Fraud rate ${percentText(rate)}. A model that never flags fraud is ${percentText(accuracy)} accurate and catches none. ` +
      `An example model (catches 80%, flags 1% of genuine payments) has precision ${percentText(exampleShare)}. ` +
      `With ${formatNumber(values.beta, 2)} of genuine cases kept, a score of ${formatNumber(values.score, 2)} means a real probability of about ${formatNumber(corrected, 2)}.`;
  }

  function reset() {
    Object.assign(values, start);
    for (const name of Object.keys(fields)) fields[name].set(start[name]);
    draw();
  }

  draw();
  return { reset, destroy: () => root.replaceChildren() };
}
