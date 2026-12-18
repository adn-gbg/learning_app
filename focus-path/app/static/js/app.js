// Loaded on every page: settings and keyboard shortcuts.

const SAVE_SETTING_URL = "/api/setting";

export async function postJson(url, body) {
  return fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

async function saveSetting(key, value) {
  return postJson(SAVE_SETTING_URL, { key, value });
}

function setUpThemeChoice() {
  for (const radio of document.querySelectorAll('input[name="theme"]')) {
    radio.addEventListener("change", () => {
      document.documentElement.dataset.theme = radio.value;
      saveSetting("theme", radio.value);
    });
  }
}

function setUpDeepDiveSetting() {
  document.querySelector("#deep-switch")?.addEventListener("change", (event) => {
    saveSetting("deep_open", event.target.checked ? "on" : "off");
  });
}

function setUpTermSettings() {
  document.querySelector("#terms-switch")?.addEventListener("change", async (event) => {
    await saveSetting("terms", event.target.checked ? "on" : "off");
    location.reload();
  });
  document.querySelector("#show-hidden-terms")?.addEventListener("click", async () => {
    await postJson("/api/hidden-term", { term_id: null, hidden: false });
    location.reload();
  });
}

function isTypingInAField(element) {
  return element.closest("input, textarea, select, [contenteditable]") !== null;
}

function isVisible(element) {
  return element !== null && element.getClientRects().length > 0;
}

function toggleDeepDive() {
  const deepDive = document.querySelector("#deep-dive");
  if (!deepDive) return;
  deepDive.open = !deepDive.open;
  if (deepDive.open) deepDive.querySelector("summary").scrollIntoView({ block: "start" });
}

function setUpCardShortcuts() {
  document.addEventListener("keydown", (event) => {
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    if (isTypingInAField(event.target)) return;
    if (event.target.closest(".table-wrap, .widget")) return; // arrows scroll a table or move a slider

    if (event.key === "/") {
      event.preventDefault();
      const searchBox = [document.querySelector("#q"), document.querySelector("#top-search")].find(
        isVisible,
      );
      if (searchBox) searchBox.focus();
      else location.href = "/search";
      return;
    }

    if (event.key === "f") {
      setFocusMode(document.documentElement.dataset.focus !== "on");
      return;
    }

    if (event.key === "b") {
      document.querySelector("#menu-button").click();
      return;
    }

    if (event.key === "d") {
      toggleDeepDive();
      return;
    }

    // arrows scroll a focused code block; they only change card from elsewhere
    if (event.target.closest(".code-block")) return;
    const link = { ArrowLeft: 'a[rel="prev"]', ArrowRight: 'a[rel="next"]' }[event.key];
    if (link) document.querySelector(link)?.click();
  });
}

function setUpFontChoice() {
  for (const radio of document.querySelectorAll('input[name="font"]')) {
    radio.addEventListener("change", () => {
      document.documentElement.dataset.font = radio.value;
      saveSetting("font", radio.value);
    });
  }
}

// Focus mode hides the menu. The optional 25 minute timer only counts down: no sound, no alert.
const TIMER_MINUTES = 25;
let timerEndsAt = null;
let timerInterval = null;

function setFocusMode(isOn) {
  document.documentElement.dataset.focus = isOn ? "on" : "off";
  const box = document.querySelector("#focus-switch");
  if (box) box.checked = isOn;
  saveSetting("focus", isOn ? "on" : "off");
  if (!isOn) stopTimer();
}

function stopTimer() {
  clearInterval(timerInterval);
  timerInterval = null;
  timerEndsAt = null;
  document.querySelector("#focus-timer").textContent = "";
  document.querySelector("#focus-timer-button").textContent = `Start ${TIMER_MINUTES} minute timer`;
}

function showTimer() {
  const secondsLeft = Math.max(0, Math.round((timerEndsAt - Date.now()) / 1000));
  const clock = `${Math.floor(secondsLeft / 60)}:${String(secondsLeft % 60).padStart(2, "0")}`;
  document.querySelector("#focus-timer").textContent =
    secondsLeft === 0 ? `${TIMER_MINUTES} minutes are up. A break could help.` : `${clock} left`;
  if (secondsLeft === 0) {
    clearInterval(timerInterval);
    timerInterval = null;
  }
}

function setUpFocusMode() {
  document.querySelector("#focus-switch").addEventListener("change", (event) => setFocusMode(event.target.checked));
  document.querySelector("#focus-leave").addEventListener("click", () => setFocusMode(false));
  document.querySelector("#focus-timer-button").addEventListener("click", (event) => {
    if (timerInterval) {
      stopTimer();
      return;
    }
    timerEndsAt = Date.now() + TIMER_MINUTES * 60 * 1000;
    timerInterval = setInterval(showTimer, 1000);
    event.target.textContent = "Stop timer";
    showTimer();
  });
}

setUpThemeChoice();
setUpFontChoice();
setUpFocusMode();
setUpTermSettings();
setUpDeepDiveSetting();
setUpCardShortcuts();
