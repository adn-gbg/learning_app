// Code blocks: colour the Python and bash, and a Copy button. The app never runs this code.

const COPIED_MESSAGE_MS = 2000;

async function colourCodeBlocks() {
  const blocks = [...document.querySelectorAll(".code-block code")];
  if (blocks.length === 0) return; // pages without code do not load the library
  const load = (file) => import(new URL(`../vendor/highlightjs/${file}`, import.meta.url));
  const [{ default: hljs }, { default: python }, { default: bash }] = await Promise.all([
    load("core.min.js"),
    load("python.min.js"),
    load("bash.min.js"),
  ]);
  hljs.registerLanguage("python", python);
  hljs.registerLanguage("bash", bash);
  for (const block of blocks) {
    const language = [...block.classList].find((name) => name.startsWith("language-"));
    if (language && hljs.getLanguage(language.slice("language-".length))) {
      hljs.highlightElement(block);
    }
  }
}

document.addEventListener("click", async (event) => {
  const button = event.target.closest(".copy-button");
  if (!button) return;
  const code = button.closest(".code-block").querySelector("code");
  const originalLabel = button.dataset.label ?? button.textContent;
  button.dataset.label = originalLabel;
  try {
    await navigator.clipboard.writeText(code.textContent);
    button.textContent = "Copied";
  } catch {
    // The browser refused the clipboard: select the code so Ctrl+C works.
    getSelection().selectAllChildren(code);
    button.textContent = "Press Ctrl+C";
  }
  setTimeout(() => (button.textContent = originalLabel), COPIED_MESSAGE_MS);
});

colourCodeBlocks();
