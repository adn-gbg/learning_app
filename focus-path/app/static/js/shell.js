// The page shell: menu and sidebar, text size, theme button.

import { postJson } from "./app.js";

const html = document.documentElement;
const menuButton = document.querySelector("#menu-button");
const sidebar = document.querySelector("#sidebar");
const narrowScreen = window.matchMedia("(max-width: 899.98px)");
const wantsDark = window.matchMedia("(prefers-color-scheme: dark)");

const saveSetting = (key, value) => postJson("/api/setting", { key, value });

// ---------------------------------------------------------------- menu, sidebar, drawer

const drawerIsOpen = () => html.dataset.drawer === "open";

function showMenuState() {
  const isOpen = narrowScreen.matches ? drawerIsOpen() : html.dataset.sidebar === "open";
  menuButton.setAttribute("aria-expanded", String(isOpen));
}

function scrollCurrentCardIntoView() {
  const current = sidebar.querySelector('.side-card[aria-current="page"]');
  const sidebarBox = sidebar.getBoundingClientRect();
  if (!current || sidebarBox.height === 0) return;
  const cardBox = current.getBoundingClientRect();
  sidebar.scrollTop += cardBox.top - sidebarBox.top - sidebarBox.height / 2 + cardBox.height / 2;
}

function setDrawer(isOpen) {
  html.dataset.drawer = isOpen ? "open" : "closed";
  showMenuState();
  if (isOpen) {
    scrollCurrentCardIntoView();
    sidebar.querySelector("a")?.focus();
  }
}

menuButton.addEventListener("click", () => {
  if (narrowScreen.matches) {
    setDrawer(!drawerIsOpen());
    return;
  }
  const willOpen = html.dataset.sidebar !== "open";
  html.dataset.sidebar = willOpen ? "open" : "closed";
  showMenuState();
  if (willOpen) scrollCurrentCardIntoView();
  saveSetting("sidebar", willOpen ? "open" : "closed");
});

document.querySelector("#scrim").addEventListener("click", () => setDrawer(false));

document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && drawerIsOpen()) {
    setDrawer(false);
    menuButton.focus();
  }
});

narrowScreen.addEventListener("change", () => {
  html.dataset.drawer = "closed";
  showMenuState();
});

// A group the learner opens or closes is remembered. The group with the current card
// always opens by itself, so closing it is not remembered.
for (const group of sidebar.querySelectorAll(".side-group")) {
  group.addEventListener("toggle", () => {
    if (group.dataset.holdsCurrent === "true") return;
    postJson("/api/sidebar-group", { group: group.dataset.group, open: group.open });
  });
}

showMenuState();
scrollCurrentCardIntoView();

// ---------------------------------------------------------------- text size

const sizeSteps = document.querySelector(".text-size").dataset.sizes.split(",");

function showTextSize() {
  const index = sizeSteps.indexOf(html.dataset.size);
  for (const button of document.querySelectorAll(".font-step")) {
    const nextIndex = index + Number(button.dataset.step);
    button.disabled = nextIndex < 0 || nextIndex >= sizeSteps.length;
  }
}

for (const button of document.querySelectorAll(".font-step")) {
  button.addEventListener("click", () => {
    const nextIndex = sizeSteps.indexOf(html.dataset.size) + Number(button.dataset.step);
    if (nextIndex < 0 || nextIndex >= sizeSteps.length) return;
    html.dataset.size = sizeSteps[nextIndex];
    showTextSize();
    saveSetting("font_size", sizeSteps[nextIndex]);
  });
}

showTextSize();

// ---------------------------------------------------------------- theme button

const themeButton = document.querySelector("#theme-toggle");
const themeLabel = document.querySelector("#theme-toggle-label");

function effectiveTheme() {
  const chosen = html.dataset.theme;
  return chosen === "auto" ? (wantsDark.matches ? "dark" : "light") : chosen;
}

function showThemeButton() {
  themeLabel.textContent = effectiveTheme() === "dark" ? "Light mode" : "Dark mode";
}

themeButton.addEventListener("click", () => {
  const next = effectiveTheme() === "dark" ? "light" : "dark";
  html.dataset.theme = next;
  for (const radio of document.querySelectorAll('input[name="theme"]')) {
    radio.checked = radio.value === next;
  }
  showThemeButton();
  saveSetting("theme", next);
});

for (const radio of document.querySelectorAll('input[name="theme"]')) {
  radio.addEventListener("change", showThemeButton);
}
wantsDark.addEventListener("change", showThemeButton);
showThemeButton();
