// E-08 RAG X-ray. Split a small document into chunks, score each chunk by shared keywords,
// keep the best k, and show the prompt the model would receive.

import { barRow, createFrame, h, rangeField } from "./kit.js";

export const CORPUS =
  "Returns: You can return any unused bike within 30 days of delivery for a full refund. " +
  "The bike must be in its original box. Refunds are paid to the original payment method within 5 working days. " +
  "Warranty: The frame has a lifetime warranty for the original owner. " +
  "Batteries on electric bikes are covered for 2 years or 500 charge cycles, whichever comes first. " +
  "Tyres, brake pads and chains are wear parts and are not covered. " +
  "Delivery: Orders over 200 dollars ship free. Standard delivery takes 3 to 5 working days. " +
  "Express delivery takes 1 working day and costs 15 dollars.";

export const QUESTIONS = [
  "How many days do I have to return a bike?",
  "How long are batteries under warranty?",
  "How much does express delivery cost?",
];

const IGNORED_WORDS = new Set(
  "a an and are be by do does for have how i in is it long many much of on or the to what when which who you your".split(" "),
);

export function chunkWords(text, wordsPerChunk) {
  const words = text.split(/\s+/).filter(Boolean);
  const chunks = [];
  for (let start = 0; start < words.length; start += wordsPerChunk) {
    chunks.push(words.slice(start, start + wordsPerChunk).join(" "));
  }
  return chunks;
}

function wordsOf(text) {
  return text.toLowerCase().match(/[a-z0-9]+/g) ?? [];
}

export function keywords(question) {
  return [...new Set(wordsOf(question).filter((word) => !IGNORED_WORDS.has(word)))];
}

// The share of the question's keywords that appear in the chunk.
export function scoreChunk(questionKeywords, chunk) {
  if (questionKeywords.length === 0) return 0;
  const present = new Set(wordsOf(chunk));
  const matched = questionKeywords.filter((word) => present.has(word));
  return matched.length / questionKeywords.length;
}

// Scores for every chunk, plus the positions of the k best (ties keep document order).
export function retrieve(question, chunks, k) {
  const questionKeywords = keywords(question);
  const scores = chunks.map((chunk) => scoreChunk(questionKeywords, chunk));
  const ranked = scores.map((score, index) => [score, index]).sort((a, b) => b[0] - a[0] || a[1] - b[1]);
  const chosen = ranked.slice(0, k).filter(([score]) => score > 0).map(([, index]) => index);
  return { scores, chosen: chosen.sort((a, b) => a - b) };
}

export function buildPrompt(question, chunks, chosen) {
  const context = chosen.length ? chosen.map((index) => `[${index + 1}] ${chunks[index]}`).join("\n") : "(nothing found)";
  return `Answer using only the context below. If the answer is not there, say so.\n\nContext:\n${context}\n\nQuestion: ${question}`;
}

export function mount(root, options = {}) {
  const settings = { question: 0, size: 20, k: 2 };

  const frame = createFrame(root, {
    instruction: "Choose a question, then change the chunk size and how many chunks to keep. The prompt below is what the model would read.",
    notice:
      "Chunks that share words with the question score high. A chunk size that cuts a fact in half hides it, and a large size brings in unrelated text. Real systems score with embeddings, not shared words.",
    simulated: true,
    onReset: reset,
  });

  const questionSelect = h("select", {}, ...QUESTIONS.map((text, index) => h("option", { value: index }, text)));
  questionSelect.addEventListener("change", () => {
    settings.question = Number(questionSelect.value);
    draw();
  });
  frame.controls.append(h("label", { class: "widget-field" }, h("span", {}, "Question"), questionSelect));
  const sizeField = rangeField(frame.controls, {
    label: "Chunk size (words)",
    value: settings.size,
    min: 10,
    max: 60,
    step: 5,
    onInput: (value) => {
      settings.size = value;
      draw();
    },
  });
  const countField = rangeField(frame.controls, {
    label: "Chunks to keep (k)",
    value: settings.k,
    min: 1,
    max: 4,
    step: 1,
    onInput: (value) => {
      settings.k = value;
      draw();
    },
  });

  const chunkList = h("div", { class: "rag-chunks" });
  const promptBox = h("pre", { class: "rag-prompt", tabindex: "0", "aria-label": "Prompt sent to the model" });
  frame.stage.append(chunkList, h("p", { class: "muted" }, "Prompt:"), promptBox);

  function draw() {
    const question = QUESTIONS[settings.question];
    const chunks = chunkWords(CORPUS, settings.size);
    const { scores, chosen } = retrieve(question, chunks, settings.k);
    chunkList.replaceChildren();
    chunks.forEach((chunk, index) => {
      const kept = chosen.includes(index);
      const row = h("div", { class: kept ? "rag-chunk is-kept" : "rag-chunk" });
      const bar = barRow(row, `Chunk ${index + 1}`);
      bar.set(scores[index], scores[index].toFixed(2), !kept);
      row.append(h("p", {}, chunk, kept ? h("strong", {}, " (kept)") : ""));
      chunkList.append(row);
    });
    promptBox.textContent = buildPrompt(question, chunks, chosen);
    frame.readout.textContent =
      `${chunks.length} chunks. Keywords: ${keywords(question).join(", ")}. ` +
      (chosen.length
        ? `Kept ${chosen.map((index) => `chunk ${index + 1} (score ${scores[index].toFixed(2)})`).join(", ")}.`
        : "No chunk shares a word with the question.");
  }

  function reset() {
    Object.assign(settings, { question: 0, size: 20, k: 2 });
    questionSelect.value = "0";
    sizeField.set(20);
    countField.set(2);
    draw();
  }

  draw();
  return { reset, destroy: () => root.replaceChildren() };
}
