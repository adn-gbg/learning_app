// Project checklists: tick a box and it is saved.

import { postJson } from "./app.js";

function updateCount(project) {
  const boxes = project.querySelectorAll("[data-task-id]");
  const done = [...boxes].filter((box) => box.checked).length;
  project.querySelector(".done-count").textContent = done;
}

for (const box of document.querySelectorAll("[data-task-id]")) {
  box.addEventListener("change", async () => {
    const response = await postJson("/api/task", { task_id: box.dataset.taskId, done: box.checked });
    if (!response.ok) box.checked = !box.checked; // not saved, so do not pretend it was
    updateCount(box.closest(".project"));
  });
}
