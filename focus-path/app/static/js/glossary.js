// Hover glossary: one shared popover, shown on hover, focus or tap of a term.

import { postJson } from "./app.js";

const HOVER_DELAY_MS = 150;
const CLOSE_DELAY_MS = 200;
const EDGE_GAP_PX = 8;

const termData = JSON.parse(document.querySelector("#term-data").textContent);
const popover = document.querySelector("#popover");
const parts = {
  term: popover.querySelector(".popover-term"),
  tag: popover.querySelector(".popover-tag"),
  definition: popover.querySelector(".popover-definition"),
  example: popover.querySelector(".popover-example"),
  link: popover.querySelector(".popover-link"),
  hideButton: popover.querySelector(".popover-hide"),
};

let openTermButton = null;
let openTimer = null;
let closeTimer = null;
let focusIsBeingReturned = false; // focusing the term again must not reopen it

function fillPopover(termId) {
  const term = termData[termId];
  parts.term.textContent = term.term;
  parts.tag.textContent = term.type;
  popover.dataset.type = term.type;
  parts.definition.textContent = term.definition;
  parts.example.textContent = "e.g. " + term.example;
  parts.link.href = term.url;
}

function placePopover(termButton) {
  const termBox = termButton.getBoundingClientRect();
  const width = popover.offsetWidth;
  const height = popover.offsetHeight;
  const roomBelow = window.innerHeight - termBox.bottom - EDGE_GAP_PX;
  const top =
    roomBelow >= height || termBox.top < height + EDGE_GAP_PX
      ? termBox.bottom + 6
      : termBox.top - height - 6;
  const left = Math.min(
    Math.max(EDGE_GAP_PX, termBox.left),
    window.innerWidth - width - EDGE_GAP_PX,
  );
  popover.style.top = `${Math.max(EDGE_GAP_PX, top)}px`;
  popover.style.left = `${Math.max(EDGE_GAP_PX, left)}px`;
}

function openPopover(termButton) {
  clearTimeout(openTimer);
  clearTimeout(closeTimer);
  if (openTermButton === termButton) return;
  fillPopover(termButton.dataset.term);
  // Sit right after the term so Tab reaches the popover's link and button next,
  // and a screen reader reads it in place.
  termButton.after(popover);
  popover.hidden = false;
  openTermButton = termButton;
  placePopover(termButton);
}

function closePopover({ returnFocus = false } = {}) {
  clearTimeout(openTimer);
  clearTimeout(closeTimer);
  if (!openTermButton) return;
  const termButton = openTermButton;
  openTermButton = null;
  popover.hidden = true;
  document.body.append(popover); // park it out of the text
  if (returnFocus) {
    focusIsBeingReturned = true;
    termButton.focus();
    focusIsBeingReturned = false;
  }
}

function termButtonOf(node) {
  return node.closest?.(".term") ?? null;
}

function scheduleOpen(termButton) {
  clearTimeout(closeTimer);
  clearTimeout(openTimer);
  openTimer = setTimeout(() => openPopover(termButton), HOVER_DELAY_MS);
}

function scheduleClose() {
  clearTimeout(openTimer);
  clearTimeout(closeTimer);
  closeTimer = setTimeout(() => {
    const keyboardIsHere =
      openTermButton?.matches(":focus-visible") || popover.contains(document.activeElement);
    if (!keyboardIsHere) closePopover();
  }, CLOSE_DELAY_MS);
}

// mouse: open after a short delay, stay open while the pointer is on the term or the popover
document.addEventListener("mouseover", (event) => {
  const termButton = termButtonOf(event.target);
  if (termButton) scheduleOpen(termButton);
  else if (popover.contains(event.target)) clearTimeout(closeTimer);
});

document.addEventListener("mouseout", (event) => {
  if (termButtonOf(event.target) || popover.contains(event.target)) scheduleClose();
});

// keyboard: focus opens at once
document.addEventListener("focusin", (event) => {
  const termButton = termButtonOf(event.target);
  if (termButton && !focusIsBeingReturned) openPopover(termButton);
});

// leaving both the term and the popover with focus closes it
document.addEventListener("focusout", (event) => {
  const stillInside = event.relatedTarget && (
    popover.contains(event.relatedTarget) || termButtonOf(event.relatedTarget) === openTermButton
  );
  if (openTermButton && !stillInside) scheduleClose();
});

// tap or click: open (a second tap on the same term keeps it open)
document.addEventListener("click", (event) => {
  const termButton = termButtonOf(event.target);
  if (termButton) openPopover(termButton);
});

// outside press closes
document.addEventListener("pointerdown", (event) => {
  if (!openTermButton) return;
  if (termButtonOf(event.target) || popover.contains(event.target)) return;
  closePopover();
});

document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && openTermButton) {
    event.stopPropagation();
    closePopover({ returnFocus: popover.contains(document.activeElement) });
  }
});

window.addEventListener("scroll", () => openTermButton && placePopover(openTermButton), {
  passive: true,
});
window.addEventListener("resize", () => openTermButton && placePopover(openTermButton));

// "Stop underlining this": turn every use of the term on this page back into plain text
parts.hideButton.addEventListener("click", async () => {
  const termId = openTermButton.dataset.term;
  closePopover();
  for (const termButton of document.querySelectorAll(`.term[data-term="${termId}"]`)) {
    termButton.replaceWith(document.createTextNode(termButton.textContent));
  }
  await postJson("/api/hidden-term", { term_id: termId, hidden: true });
});
