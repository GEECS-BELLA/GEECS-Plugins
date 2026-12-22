// The columns page's filter: the rows holding every word typed, or only the undescribed.
"use strict";
(() => {
  const box = document.getElementById("colfilter");
  const only = document.getElementById("colundescribed");
  const count = document.getElementById("colcount");
  const rows = [...document.querySelectorAll(".coltable tbody tr")];
  const apply = () => {
    const words = box.value.toLowerCase().split(/\s+/).filter(Boolean);
    let shown = 0;
    for (const row of rows) {
      const text = row.textContent.toLowerCase();
      const ok = words.every((w) => text.includes(w)) && (!only.checked || row.hasAttribute("data-undescribed"));
      row.hidden = !ok;
      if (ok) shown += 1;
    }
    count.textContent = `${shown} of ${rows.length} columns shown`;
  };
  box.addEventListener("input", apply);
  only.addEventListener("change", apply);
})();
