// The deep dive: closed until asked. A link to a place inside it (from search, or a section
// chip) opens it first.

const deepDive = document.querySelector("#deep-dive");

function openDeepDiveForHash() {
  if (!location.hash) return;
  const target = document.getElementById(decodeURIComponent(location.hash.slice(1)));
  if (!target || !deepDive.contains(target)) return;
  deepDive.open = true;
  target.scrollIntoView();
}

openDeepDiveForHash();
window.addEventListener("hashchange", openDeepDiveForHash);
