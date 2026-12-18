// E-01 Life of a request. One short prompt goes through every stage, then the loop repeats.

import { button, createFrame, h } from "./kit.js";

export const STAGES = [
  { name: "Text", text: "Your text arrives as plain characters." },
  { name: "Template", text: "The app wraps it in the chat format the model was trained on." },
  { name: "Tokens", text: "The text is cut into tokens, each with a number." },
  { name: "Model", text: "The model reads every token and scores every possible next token." },
  { name: "Probabilities", text: "The scores become probabilities that add up to 1." },
  { name: "Pick", text: "One token is picked from those probabilities." },
  { name: "Loop", text: "The picked token is added to the text, and the model runs again." },
];

const PROMPT = "The capital of France is";
const TEMPLATE = "<user>The capital of France is</user><assistant>";
const TOKENS = [
  ["The", 464], ["capital", 5031], ["of", 286], ["France", 4881], ["is", 318],
];
// Made-up probabilities for each round of the loop. The model stops when it picks <end>.
const ROUNDS = [
  { picked: " Paris", options: [[" Paris", 0.82], [" Lyon", 0.07], [" the", 0.05], [" a", 0.03], [" Nice", 0.03]] },
  { picked: ".", options: [[".", 0.64], [",", 0.21], [" and", 0.08], ["!", 0.04], ["<end>", 0.03]] },
  { picked: "<end>", options: [["<end>", 0.9], [" The", 0.05], ["\n", 0.03], [" It", 0.02]] },
];

const MODEL_INDEX = 3;
const LOOP_INDEX = STAGES.length - 1;

// Stage and round after one press of Step. After Loop, go back to Model with a longer text.
export function nextPosition({ stage, round }) {
  if (stage < LOOP_INDEX) return { stage: stage + 1, round };
  return { stage: MODEL_INDEX, round: (round + 1) % ROUNDS.length };
}

export function mount(root, options = {}) {
  let position = { stage: 0, round: 0 };
  let timer = null;

  const frame = createFrame(root, {
    instruction: "Press Step to move the request one stage along, or Play to watch it go round.",
    notice:
      "The model never writes a whole answer at once. It picks one token, adds it to the text, and runs again. The probabilities here are made up to show the idea.",
    simulated: true,
    onReset: reset,
  });

  const stepButton = button(frame.controls, "Step", () => {
    stop();
    advance();
  });
  const playButton = button(frame.controls, "Play", () => (timer ? stop() : play()));

  const stageList = h("ol", { class: "conveyor" });
  const panel = h("div", { class: "conveyor-panel" });
  frame.stage.append(stageList, panel);

  function advance() {
    position = nextPosition(position);
    draw();
  }

  function play() {
    timer = setInterval(advance, 1400);
    playButton.textContent = "Pause";
    advance();
  }

  function stop() {
    clearInterval(timer);
    timer = null;
    playButton.textContent = "Play";
  }

  function textSoFar() {
    return PROMPT + ROUNDS.slice(0, position.round).map((round) => round.picked).filter((t) => t !== "<end>").join("");
  }

  function detail() {
    const round = ROUNDS[position.round];
    const name = STAGES[position.stage].name;
    if (name === "Text") return h("p", {}, `"${PROMPT}"`);
    if (name === "Template") return h("p", {}, h("code", {}, TEMPLATE));
    if (name === "Tokens") {
      const tokens = TOKENS.map(([token, id]) => `${token} (${id})`);
      return h("p", {}, tokens.join(" | "), h("br"), h("span", { class: "muted" }, "Token numbers are examples."));
    }
    if (name === "Model") return h("p", {}, `Reading: "${textSoFar()}"`);
    const list = h("ul", { class: "conveyor-options" });
    round.options.forEach(([token, probability], index) => {
      const picked = name !== "Probabilities" && token === round.picked && index === 0;
      list.append(h("li", picked ? { class: "is-picked" } : {}, `${JSON.stringify(token)}: ${probability.toFixed(2)}${picked ? " (picked)" : ""}`));
    });
    if (name === "Loop") return h("p", {}, `Text is now: "${textSoFar()}${round.picked === "<end>" ? "" : round.picked}"`);
    return list;
  }

  function draw() {
    stageList.replaceChildren(
      ...STAGES.map((stage, index) =>
        h("li", index === position.stage ? { "aria-current": "step", class: "is-current" } : {}, stage.name),
      ),
    );
    panel.replaceChildren(h("p", { class: "conveyor-text" }, STAGES[position.stage].text), detail());
    frame.readout.textContent = `Stage ${position.stage + 1} of ${STAGES.length}: ${STAGES[position.stage].name}. Round ${position.round + 1}.`;
  }

  function reset() {
    stop();
    position = { stage: 0, round: 0 };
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
