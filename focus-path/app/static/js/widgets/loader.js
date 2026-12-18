// Loads a card's widget only when the learner presses "Try it".

const tryButton = document.querySelector("[data-widget]");
const root = document.querySelector("#widget-root");
let mounted = null;

async function show() {
  const module = await import(`./${tryButton.dataset.widget}.js`);
  mounted = module.mount(root, {});
  root.hidden = false;
  tryButton.textContent = "Hide";
  tryButton.setAttribute("aria-expanded", "true");
  root.focus();
}

function hide() {
  mounted?.destroy();
  mounted = null;
  root.hidden = true;
  tryButton.textContent = "Try it";
  tryButton.setAttribute("aria-expanded", "false");
}

tryButton.addEventListener("click", () => (mounted ? hide() : show()));
