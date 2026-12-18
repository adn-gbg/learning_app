// F-20 Rule lab. Two rules run over a bundled table of made-up payments: alerts, precision,
// unique catch and overlap. Nothing here is real customer data.

import { createFrame, formatNumber, h } from "./kit.js";

// One group of payments per line: [how many, how many are fraud, new payee, new device, at night, size].
const GROUPS = [
  [18, 18, true, true, true, "big"],
  [2, 2, true, false, false, "big"],
  [100, 0, true, false, false, "big"],
  [40, 0, true, true, false, "big"],
  [40, 0, true, false, true, "big"],
  [6, 6, false, true, true, "small"],
  [30, 0, false, true, true, "small"],
  [300, 0, false, false, false, "small"],
  [300, 0, true, false, false, "small"],
  [100, 0, false, false, false, "big"],
  [8, 8, false, false, false, "small"],
];

// Amounts in rupiah. "big" is Rp5.0m to Rp9.9m, "small" is Rp50k to Rp2.0m.
function buildRows() {
  const rows = [];
  for (const [count, fraudCount, newPayee, newDevice, night, size] of GROUPS) {
    for (let index = 0; index < count; index += 1) {
      const amount =
        size === "big" ? 5_000_000 + ((index * 37) % 50) * 100_000 : 50_000 + ((index * 53) % 40) * 50_000;
      rows.push({ newPayee, newDevice, night, amount, fraud: index < fraudCount });
    }
  }
  return rows;
}

export const ROWS = buildRows();

// A rule flags a payment when every condition it uses is true and the amount is high enough.
export function matches(row, rule) {
  if (rule.newPayee && !row.newPayee) return false;
  if (rule.newDevice && !row.newDevice) return false;
  if (rule.night && !row.night) return false;
  return row.amount >= rule.minAmount;
}

// For each rule: alerts, frauds caught, precision, and unique catch (frauds only this rule found).
export function ruleStats(rows, firstRule, secondRule) {
  const result = {
    totalFraud: 0,
    overlap: 0,
    a: { alerts: 0, frauds: 0, precision: null, uniqueCatch: 0 },
    b: { alerts: 0, frauds: 0, precision: null, uniqueCatch: 0 },
  };
  for (const row of rows) {
    const byFirst = matches(row, firstRule);
    const bySecond = matches(row, secondRule);
    if (row.fraud) result.totalFraud += 1;
    if (byFirst) {
      result.a.alerts += 1;
      if (row.fraud) result.a.frauds += 1;
    }
    if (bySecond) {
      result.b.alerts += 1;
      if (row.fraud) result.b.frauds += 1;
    }
    if (row.fraud && byFirst && !bySecond) result.a.uniqueCatch += 1;
    if (row.fraud && bySecond && !byFirst) result.b.uniqueCatch += 1;
    if (row.fraud && byFirst && bySecond) result.overlap += 1;
  }
  for (const side of [result.a, result.b]) {
    side.precision = side.alerts === 0 ? null : side.frauds / side.alerts;
  }
  return result;
}

const START_RULES = {
  A: { newPayee: true, newDevice: false, night: false, minAmount: 5_000_000 },
  B: { newPayee: false, newDevice: true, night: true, minAmount: 0 },
};

const money = (amount) => (amount === 0 ? "any amount" : `at least Rp${formatNumber(amount / 1_000_000, 2)}m`);

export function mount(root, options = {}) {
  const rules = { A: { ...START_RULES.A }, B: { ...START_RULES.B } };
  let editing = "A";

  const frame = createFrame(root, {
    instruction: `Pick a rule, then tick the conditions and set the amount limit. The table shows what each rule flags in the same ${ROWS.length} made-up payments.`,
    notice:
      "A rule can have a decent precision and still add nothing: if the other rule already catches the same fraud, its unique catch is near zero and it only adds noise.",
    simulated: true,
    onReset: reset,
  });

  const ruleSelect = h("select", {}, h("option", { value: "A" }, "Rule A"), h("option", { value: "B" }, "Rule B"));
  ruleSelect.addEventListener("change", () => {
    editing = ruleSelect.value;
    syncControls();
    draw();
  });
  frame.controls.append(h("label", { class: "widget-field" }, h("span", {}, "Rule to edit"), ruleSelect));

  const checkboxes = {};
  function addCheckbox(parent, name, label) {
    const input = h("input", { type: "checkbox" });
    input.addEventListener("change", () => {
      rules[editing][name] = input.checked;
      draw();
    });
    checkboxes[name] = input;
    parent.append(h("label", { class: "switch-row" }, input, ` ${label}`));
  }
  addCheckbox(frame.controls, "newPayee", "Payee is new");
  addCheckbox(frame.controls, "newDevice", "Device is new");

  const limitId = "rule-lab-limit";
  const limitInput = h("input", {
    type: "range", min: 0, max: 10_000_000, step: 250_000, id: limitId, value: rules.A.minAmount,
  });
  const limitOutput = h("output", { for: limitId }, money(rules.A.minAmount));
  limitInput.addEventListener("input", () => {
    rules[editing].minAmount = Number(limitInput.value);
    limitOutput.textContent = money(rules[editing].minAmount);
    draw();
  });
  frame.controls.append(
    h("label", { class: "widget-field", for: limitId }, h("span", {}, "Amount: ", limitOutput), limitInput),
  );

  const more = h("div", { class: "widget-controls" });
  frame.controls.append(h("details", { class: "widget-more" }, h("summary", {}, "More settings"), more));
  addCheckbox(more, "night", "Payment is at night (00:00 to 05:00)");

  const table = h("table", { class: "widget-table" });
  const overlapNote = h("p", { class: "widget-verdict" });
  frame.stage.append(table, overlapNote);

  function syncControls() {
    const rule = rules[editing];
    for (const name of Object.keys(checkboxes)) checkboxes[name].checked = rule[name];
    limitInput.value = rule.minAmount;
    limitOutput.textContent = money(rule.minAmount);
  }

  const percent = (share) => (share === null ? "no alerts" : `${formatNumber(share * 100, 0)}%`);

  function draw() {
    const result = ruleStats(ROWS, rules.A, rules.B);
    const row = (name, side) =>
      h(
        "tr",
        {},
        h("th", { scope: "row" }, name),
        h("td", {}, formatNumber(side.alerts, 0)),
        h("td", {}, String(side.frauds)),
        h("td", {}, percent(side.precision)),
        h("td", {}, String(side.uniqueCatch)),
      );
    table.replaceChildren(
      h(
        "thead",
        {},
        h(
          "tr",
          {},
          h("th", { scope: "col" }, "Rule"),
          h("th", { scope: "col" }, "Alerts"),
          h("th", { scope: "col" }, "Fraud"),
          h("th", { scope: "col" }, "Precision"),
          h("th", { scope: "col" }, "Unique"),
        ),
      ),
      h("tbody", {}, row("A", result.a), row("B", result.b)),
    );
    overlapNote.textContent = `Caught by both rules: ${result.overlap} of ${result.totalFraud} frauds.`;
    const describe = (name, side) =>
      `Rule ${name}: ${side.alerts} alerts, ${side.frauds} fraud, precision ${percent(side.precision)}, unique catch ${side.uniqueCatch}.`;
    frame.readout.textContent =
      `${describe("A", result.a)} ${describe("B", result.b)} Overlap: ${result.overlap} frauds caught by both, out of ${result.totalFraud}.`;
  }

  function reset() {
    rules.A = { ...START_RULES.A };
    rules.B = { ...START_RULES.B };
    editing = "A";
    ruleSelect.value = "A";
    syncControls();
    draw();
  }

  syncControls();
  draw();
  return { reset, destroy: () => root.replaceChildren() };
}
