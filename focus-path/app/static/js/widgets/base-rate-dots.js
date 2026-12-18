// M-12 1000 dots. A test for a rare condition: how many flagged people are really sick?

import { createFrame, formatNumber, rangeField, svg } from "./kit.js";

const PEOPLE = 1000;
const COLUMNS = 40;

// All three rates are fractions (0.001 means 0.1%).
export function precision(baseRate, recall, falsePositiveRate) {
  const truePositives = baseRate * recall;
  const falsePositives = (1 - baseRate) * falsePositiveRate;
  return truePositives / (truePositives + falsePositives);
}

// How many of PEOPLE fall in each group, rounded to whole dots.
export function dotCounts(baseRate, recall, falsePositiveRate, people = PEOPLE) {
  const sick = Math.round(people * baseRate);
  const caught = Math.round(sick * recall);
  const healthy = people - sick;
  const falseAlarms = Math.round(healthy * falsePositiveRate);
  return { sick, caught, missed: sick - caught, falseAlarms, healthyCleared: healthy - falseAlarms };
}

export function mount(root, options = {}) {
  const start = { baseRate: 0.1, recall: 99, falsePositiveRate: 1 };
  const values = { ...start };

  const frame = createFrame(root, {
    instruction: "Move the three sliders. Each dot is one person out of 1,000. Watch how many flagged people are really sick.",
    notice:
      "Even with a test that catches 99% of sick people, when the condition is rare most of the flags are false alarms. The base rate matters as much as the test.",
    simulated: true,
    onReset: reset,
  });

  const fields = {
    baseRate: rangeField(frame.controls, {
      label: "Base rate: sick people",
      value: values.baseRate,
      min: 0.1,
      max: 50,
      step: 0.1,
      format: (value) => `${formatNumber(value, 1)}%`,
      onInput: (value) => update("baseRate", value),
    }),
    recall: rangeField(frame.controls, {
      label: "Recall: sick people caught",
      value: values.recall,
      min: 50,
      max: 100,
      step: 1,
      format: (value) => `${value}%`,
      onInput: (value) => update("recall", value),
    }),
    falsePositiveRate: rangeField(frame.controls, {
      label: "False alarms: healthy people flagged",
      value: values.falsePositiveRate,
      min: 0.1,
      max: 20,
      step: 0.1,
      format: (value) => `${formatNumber(value, 1)}%`,
      onInput: (value) => update("falsePositiveRate", value),
    }),
  };

  const picture = svg("svg", { viewBox: "0 0 400 262", role: "img" });
  frame.stage.append(picture);

  function update(name, value) {
    values[name] = value;
    draw();
  }

  function draw() {
    const baseRate = values.baseRate / 100;
    const recall = values.recall / 100;
    const falsePositiveRate = values.falsePositiveRate / 100;
    const counts = dotCounts(baseRate, recall, falsePositiveRate);
    // Order of dots, left to right and top to bottom: caught, missed, false alarms, cleared.
    const groups = [
      ["caught", counts.caught],
      ["missed", counts.missed],
      ["alarm", counts.falseAlarms],
      ["cleared", counts.healthyCleared],
    ];
    const dots = [];
    let position = 0;
    for (const [kind, count] of groups) {
      for (let index = 0; index < count; index += 1, position += 1) {
        const x = 5 + (position % COLUMNS) * 10;
        const y = 6 + Math.floor(position / COLUMNS) * 10;
        if (kind === "caught") dots.push(svg("circle", { class: "svg-good", cx: x, cy: y, r: 4 }));
        else if (kind === "missed") dots.push(svg("circle", { class: "svg-ring", cx: x, cy: y, r: 3.6 }));
        else if (kind === "alarm") dots.push(svg("rect", { class: "svg-bad", x: x - 3.6, y: y - 3.6, width: 7.2, height: 7.2 }));
        else dots.push(svg("circle", { class: "svg-faint", cx: x, cy: y, r: 2 }));
      }
    }
    picture.replaceChildren(...dots);

    const share = precision(baseRate, recall, falsePositiveRate);
    picture.setAttribute(
      "aria-label",
      `1,000 dots: ${counts.caught} sick people caught, ${counts.missed} missed, ${counts.falseAlarms} healthy people flagged by mistake.`,
    );
    frame.readout.textContent =
      `Of 1,000 people about ${counts.sick} sick: ${counts.caught} caught (green dots), ${counts.missed} missed (red rings). ` +
      `${counts.falseAlarms} healthy people flagged by mistake (red squares). ` +
      `If you are flagged, the chance you are really sick (precision) is ${formatNumber(share * 100, 1)}%.`;
  }

  function reset() {
    Object.assign(values, start);
    fields.baseRate.set(start.baseRate);
    fields.recall.set(start.recall);
    fields.falsePositiveRate.set(start.falsePositiveRate);
    draw();
  }

  draw();
  return { reset, destroy: () => root.replaceChildren() };
}
