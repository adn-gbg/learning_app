// A private note per card. Saves a moment after you stop typing.

import { postJson } from "./app.js";

const SAVE_AFTER_MS = 700;
const card = document.querySelector(".card");
const textarea = card.querySelector("#note-text");
const status = card.querySelector(".note-status");
let timer = null;

async function saveNote() {
  const response = await postJson("/api/note", { card_id: card.dataset.cardId, body: textarea.value });
  status.textContent = response.ok ? "Saved." : "Could not save this note.";
}

textarea.addEventListener("input", () => {
  status.textContent = "";
  clearTimeout(timer);
  timer = setTimeout(saveNote, SAVE_AFTER_MS);
});

textarea.addEventListener("blur", () => {
  if (timer) {
    clearTimeout(timer);
    timer = null;
    saveNote();
  }
});
