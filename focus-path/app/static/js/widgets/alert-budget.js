// F-24 Alert budget. A team can review only so many alerts a day. How much fraud does that catch,
// by count and by money? The scored cases are made up and bundled here.

import { barRow, createFrame, formatNumber, rangeField } from "./kit.js";

const CASE_COUNT = 2000;
const SMALL_FRAUD_COUNT = 60; // ranked high, small amounts: 60 of them are worth Rp300m
const LARGE_FRAUD_COUNT = 40; // ranked low, large amounts: 40 of them are worth Rp700m
const SMALL_FRAUD_TOTAL = 300_000_000;
const LARGE_FRAUD_TOTAL = 700_000_000;
export const START_BUDGET = 300;

// Amounts around a middle value, adjusted so the group adds up to exactly its total.
function amountsAddingUpTo(count, middle, wiggle, total) {
  const amounts = Array.from({ length: count }, (_, index) => middle + (((index * 7) % 11) - 5) * wiggle);
  const allButLast = amounts.slice(0, -1).reduce((sum, amount) => sum + amount, 0);
  amounts[count - 1] = total - allButLast;
  return amounts;
}

// Cases sorted from the highest model score to the lowest.
function buildRankedCases() {
  const cases = Array.from({ length: CASE_COUNT }, () => ({ fraud: false, amount: 0 }));
  const small = amountsAddingUpTo(SMALL_FRAUD_COUNT, 5_000_000, 200_000, SMALL_FRAUD_TOTAL);
  small.forEach((amount, index) => {
    cases[index * 5] = { fraud: true, amount };
  });
  const large = amountsAddingUpTo(LARGE_FRAUD_COUNT, 17_500_000, 500_000, LARGE_FRAUD_TOTAL);
  large.forEach((amount, index) => {
    cases[START_BUDGET + Math.floor((index * (CASE_COUNT - START_BUDGET)) / LARGE_FRAUD_COUNT)] = {
      fraud: true,
      amount,
    };
  });
  return cases;
}

export const RANKED_CASES = buildRankedCases();

// What reviewing the top `budget` alerts catches.
export function alertBudgetStats(rankedCases, budget) {
  let totalFraud = 0;
  let totalAmount = 0;
  let caught = 0;
  let caughtAmount = 0;
  rankedCases.forEach((item, index) => {
    if (!item.fraud) return;
    totalFraud += 1;
    totalAmount += item.amount;
    if (index < budget) {
      caught += 1;
      caughtAmount += item.amount;
    }
  });
  return {
    caught,
    totalFraud,
    caughtAmount,
    totalAmount,
    precision: caught / budget,
    recall: caught / totalFraud,
    valueDetection: caughtAmount / totalAmount,
  };
}

const rupiahMillions = (amount) => `Rp${formatNumber(amount / 1_000_000, 0)}m`;
const percent = (share) => `${formatNumber(share * 100, 0)}%`;

export function mount(root, options = {}) {
  const frame = createFrame(root, {
    instruction:
      "Set how many alerts your team can review in a day. The bars show what that catches in 2,000 made-up scored cases.",
    notice:
      "The model ranks small frauds high and the big ones lower, so recall by count looks better than the money actually stopped. Value detection shows the gap.",
    simulated: true,
    onReset: reset,
  });

  const budgetField = rangeField(frame.controls, {
    label: "Reviews per day",
    value: START_BUDGET,
    min: 50,
    max: CASE_COUNT,
    step: 50,
    format: (value) => formatNumber(value, 0),
    onInput: draw,
  });

  const precisionBar = barRow(frame.stage, "Precision");
  const recallBar = barRow(frame.stage, "Recall");
  const valueBar = barRow(frame.stage, "Value detection");

  function draw(budget = Number(budgetField.input.value)) {
    const stats = alertBudgetStats(RANKED_CASES, budget);
    precisionBar.set(stats.precision, percent(stats.precision));
    recallBar.set(stats.recall, percent(stats.recall));
    valueBar.set(stats.valueDetection, percent(stats.valueDetection));
    frame.readout.textContent =
      `Reviewing ${formatNumber(budget, 0)} alerts a day catches ${stats.caught} of ${stats.totalFraud} frauds: ` +
      `recall ${percent(stats.recall)}, precision ${percent(stats.precision)}. ` +
      `Money stopped: ${rupiahMillions(stats.caughtAmount)} of ${rupiahMillions(stats.totalAmount)}, ` +
      `a value detection rate of ${percent(stats.valueDetection)}.`;
  }

  function reset() {
    budgetField.set(START_BUDGET);
    draw(START_BUDGET);
  }

  draw();
  return { reset, destroy: () => root.replaceChildren() };
}
