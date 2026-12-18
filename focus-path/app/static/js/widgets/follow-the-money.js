// F-10 Follow the money. Stolen money hops across mule accounts; freezing an account stops it there.
// All accounts and amounts are made up. This shows how a bank can stop a chain, nothing more.

import { button, createFrame, formatNumber, h, svg } from "./kit.js";

// Amounts are in millions of rupiah. Mule 1 has just received 20 from eight strangers.
export const START_AMOUNT = 20;
const KEPT_SHARE = 0.01; // each mule keeps 1% and passes on the rest

export const ACCOUNTS = [
  { id: "m1", name: "Mule 1", x: 60, y: 2, sends: [["m2", 0.55], ["m3", 0.45]] },
  { id: "m2", name: "Mule 2", x: 4, y: 56, sends: [["m4", 1]] },
  { id: "m3", name: "Mule 3", x: 116, y: 56, sends: [["m4", 1]] },
  { id: "m4", name: "Mule 4", x: 60, y: 110, sends: [["cash", 1]] },
  { id: "cash", name: "Cash-out", x: 60, y: 158, sends: [] },
];
// The picture draws each account as a box of this size, money flowing downwards.
const BOX_WIDTH = 100;
const BOX_HEIGHT = 30;
export const LAST_STEP = 3;

// Share of the money that came in which went straight out again.
export function passThroughRatio(received, sent) {
  return sent / received;
}

// freezes: {accountId: step at which it was frozen}. A frozen account keeps what reaches it.
// Returns where the money is after stepCount hops.
export function simulate(stepCount, freezes = {}) {
  const holding = Object.fromEntries(ACCOUNTS.map((account) => [account.id, 0]));
  const sentOut = { ...holding };
  const received = { ...holding, m1: START_AMOUNT };
  let arriving = { m1: START_AMOUNT };

  for (let step = 1; step <= stepCount; step += 1) {
    const next = {};
    for (const account of ACCOUNTS) {
      const amount = arriving[account.id] ?? 0;
      const isFrozen = freezes[account.id] !== undefined && freezes[account.id] < step;
      if (account.sends.length === 0 || isFrozen) {
        holding[account.id] += amount;
        continue;
      }
      const kept = amount * KEPT_SHARE;
      holding[account.id] += kept;
      sentOut[account.id] += amount - kept;
      for (const [target, share] of account.sends) {
        const part = (amount - kept) * share;
        next[target] = (next[target] ?? 0) + part;
        received[target] += part;
      }
    }
    arriving = next;
  }
  // Money that has arrived but not yet moved on is still sitting in its account.
  const where = { ...holding };
  for (const [id, amount] of Object.entries(arriving)) where[id] += amount;
  const gone = where.cash;
  return { where, gone, stillInAccounts: START_AMOUNT - gone, sentOut, received };
}

export function mount(root, options = {}) {
  let step = 0;
  let freezes = {};
  let timer = null;

  const frame = createFrame(root, {
    instruction:
      "Press Step to move the money one hop. Pick an account and freeze it to see how much can still be saved.",
    notice:
      "Mule 1 passed on 99% of what it received within minutes. Each hop that passes without a freeze puts the money further from recovery, so speed matters more than certainty.",
    simulated: true,
    onReset: reset,
  });

  const stepButton = button(frame.controls, "Step", () => {
    stop();
    advance();
  });
  const playButton = button(frame.controls, "Play", () => (timer ? stop() : play()));
  const accountSelect = h(
    "select",
    {},
    ...ACCOUNTS.filter((account) => account.sends.length > 0).map((account) =>
      h("option", { value: account.id }, account.name),
    ),
  );
  frame.controls.append(h("label", { class: "widget-field" }, h("span", {}, "Account to freeze"), accountSelect));
  const freezeButton = button(frame.controls, "Freeze", () => {
    const id = accountSelect.value;
    if (freezes[id] === undefined) freezes[id] = step;
    else delete freezes[id];
    draw();
  });
  accountSelect.addEventListener("change", draw);

  const picture = svg("svg", { viewBox: "0 0 220 190", role: "img" });
  frame.stage.append(picture);

  function advance() {
    if (step < LAST_STEP) step += 1;
    if (step >= LAST_STEP) stop();
    draw();
  }

  function play() {
    if (step >= LAST_STEP) step = 0;
    timer = setInterval(advance, 1400);
    playButton.textContent = "Pause";
    advance();
  }

  function stop() {
    clearInterval(timer);
    timer = null;
    playButton.textContent = "Play";
  }

  const money = (amount) => `Rp${formatNumber(amount, 1)}m`;

  function draw() {
    const result = simulate(step, freezes);
    const pieces = [];
    for (const account of ACCOUNTS) {
      for (const [targetId] of account.sends) {
        const target = ACCOUNTS.find((other) => other.id === targetId);
        pieces.push(
          svg("line", {
            class: "svg-axis",
            "stroke-width": 1.5,
            x1: account.x + BOX_WIDTH / 2,
            y1: account.y + BOX_HEIGHT,
            x2: target.x + BOX_WIDTH / 2,
            y2: target.y,
          }),
        );
      }
    }
    for (const account of ACCOUNTS) {
      const isFrozen = freezes[account.id] !== undefined;
      pieces.push(
        svg("rect", {
          class: isFrozen ? "svg-ring" : account.id === "cash" ? "svg-grey" : "svg-axis",
          x: account.x,
          y: account.y,
          width: BOX_WIDTH,
          height: BOX_HEIGHT,
          rx: 4,
        }),
        svg("text", { class: "svg-text", x: account.x + 6, y: account.y + 13 }, account.name),
        svg(
          "text",
          { class: "svg-muted", x: account.x + 6, y: account.y + 25 },
          isFrozen ? "frozen" : money(result.where[account.id]),
        ),
      );
    }
    picture.replaceChildren(...pieces);

    const ratio = passThroughRatio(START_AMOUNT, result.sentOut.m1);
    const frozenNames = ACCOUNTS.filter((account) => freezes[account.id] !== undefined).map(
      (account) => account.name,
    );
    const summary =
      `Step ${step} of ${LAST_STEP}. Still in accounts: ${money(result.stillInAccounts)}. ` +
      `Cashed out and gone: ${money(result.gone)}. ` +
      `Mule 1 received ${money(START_AMOUNT)} and passed on ${money(result.sentOut.m1)}: ` +
      `pass-through ${formatNumber(ratio * 100, 0)}%.` +
      (frozenNames.length ? ` Frozen: ${frozenNames.join(", ")}.` : "");
    picture.setAttribute(
      "aria-label",
      `Five accounts. ${ACCOUNTS.map((account) => `${account.name} holds ${money(result.where[account.id])}`).join(", ")}.`,
    );
    frame.readout.textContent = summary;
    freezeButton.textContent = freezes[accountSelect.value] === undefined ? "Freeze" : "Unfreeze";
    stepButton.disabled = step >= LAST_STEP;
  }

  function reset() {
    stop();
    step = 0;
    freezes = {};
    draw();
  }

  draw();
  return {
    reset,
    destroy() {
      stop();
      root.replaceChildren();
    },
  };
}
