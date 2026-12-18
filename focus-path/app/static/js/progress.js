// Self-check on a card: Show answer, then "Got it" or "Review again".
// The Done button in the bottom bar is the same as "Got it".

import { postJson } from "./app.js";

const card = document.querySelector(".card");
const answer = card.querySelector(".answer");
const note = card.querySelector(".rating-note");
const ratingButtons = [...card.querySelectorAll("[data-rating]")];
const doneButton = document.querySelector("[data-done]");

async function saveStatus(status) {
  const response = await postJson("/api/progress", { card_id: card.dataset.cardId, status });
  return response.ok ? response.json() : null;
}

function showStatus(status) {
  card.dataset.status = status;
  for (const button of ratingButtons) {
    button.setAttribute("aria-pressed", String(button.dataset.rating === status));
  }
  doneButton.setAttribute("aria-pressed", String(status === "known"));
}

// Opening the answer means the card was read.
answer.addEventListener("toggle", async () => {
  if (answer.open && card.dataset.status === "new") {
    const saved = await saveStatus("read");
    if (saved) card.dataset.status = saved.status;
  }
});

async function rate(status) {
  const saved = await saveStatus(status);
  if (!saved) {
    note.textContent = "Could not save. Is the app still running?";
    return;
  }
  showStatus(saved.status);
  note.textContent =
    saved.status === "known" ? "Saved: got it." : `Saved. Coming back on ${saved.due_at}.`;
}

for (const button of ratingButtons) {
  button.addEventListener("click", () => rate(button.dataset.rating));
}
doneButton.addEventListener("click", () => rate("known"));

// Keyboard: space shows the answer, g = got it, r = review again.
document.addEventListener("keydown", (event) => {
  if (event.ctrlKey || event.metaKey || event.altKey) return;
  if (event.target.closest("input, textarea, select, [contenteditable], .widget")) return;
  if (event.key === " " && !event.target.closest("button, a, summary")) {
    if (!answer.open) {
      event.preventDefault();
      answer.open = true;
    }
  } else if (answer.open && (event.key === "g" || event.key === "r")) {
    card.querySelector(`[data-rating="${event.key === "g" ? "known" : "review"}"]`).click();
  }
});
