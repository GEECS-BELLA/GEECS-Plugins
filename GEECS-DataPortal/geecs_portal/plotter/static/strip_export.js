// The Images page's camera rows as one picture: Copy puts it on the
// clipboard, Save downloads it as a PNG. It is drawn from the tiles' own
// pictures (their ROI, levels and colour map as shown) at their full
// resolution, each camera laid out as its strip is (the tiles shown, as
// many across), each tile with its caption (and its colour bar, drawn into
// it), a camera's one colour bar (a shared or fixed scale) in a narrow
// column at the right beside its last row, and with several cameras each row under its camera's name;
// all under the panel's title line and the scan's conditions (the page's
// list above the strip) and the picked scan scalars, each wrapped between
// its items onto as many lines as it needs. White background and dark text whatever
// the page's theme, so it pastes cleanly into slides and the logbook.
// Each tile is drawn at the size it has on screen (times the screen's pixel
// density: sharp where it is pasted, a fraction of the file); the "full res"
// switch beside the buttons draws the pictures at their own resolution
// instead, remembered per browser. GeecsExport.stacked draws the big
// view's rows the same way, one under another (images.js's send).
"use strict";

(function () {
  const FONT = 'px system-ui, -apple-system, "Segoe UI", sans-serif';
  // The big view's rows as one picture (images.js's send): each part
  // ({name, image}: a decoded picture) drawn at one width, under its name
  // when there are several, all under *title*, white with dark text like
  // the grid; a null image is a "no image" band. Resolves to a PNG data URL.
  const STACK_MAX_WIDTH = 2400;  // px; a wider part is scaled down to this
  window.GeecsExport = {
    stacked(parts, title) {
      if (!parts.some((p) => p.image)) return Promise.reject(new Error("no row has a picture here"));
      const width = Math.min(STACK_MAX_WIDTH, Math.max(...parts.map((p) => (p.image ? p.image.naturalWidth : 0))));
      const font = Math.max(14, Math.round(width * 0.016));
      const gap = Math.round(font * 0.8);
      const titleH = Math.round(font * 2.2);
      const nameH = parts.length > 1 ? Math.round(font * 1.8) : 0;
      // every part at the one width, so a narrow image is not left small
      const heights = parts.map((p) => (p.image ? Math.round(p.image.naturalHeight * (width / p.image.naturalWidth)) : 3 * font));
      const canvas = document.createElement("canvas");
      canvas.width = width + 2 * gap;
      canvas.height = titleH + heights.reduce((h, ph) => h + nameH + ph + gap, 0) + gap;
      const ctx = canvas.getContext("2d");
      ctx.fillStyle = "#fff";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.fillStyle = "#111";
      ctx.textBaseline = "middle";
      ctx.font = `600 ${font}${FONT}`;
      ctx.fillText(title || "", gap, titleH / 2, width);
      let top = titleH;
      parts.forEach((part, k) => {
        if (nameH) {
          ctx.fillText(part.name, gap, top + nameH / 2, width);
          top += nameH;
        }
        if (part.image) ctx.drawImage(part.image, gap, top, width, heights[k]);
        else ctx.fillText("no image", gap, top + heights[k] / 2, width);
        top += heights[k] + gap;
      });
      return Promise.resolve(canvas.toDataURL("image/png"));
    },
  };
  const holder = document.getElementById("strips");
  const copyButton = document.querySelector("[data-strip-copy]");
  const saveButton = document.querySelector("[data-strip-save]");
  if (!holder || !copyButton || !saveButton) return;
  const toast = (text) => { if (window.GeecsKit) window.GeecsKit.toast(text); };
  const CLIPBOARD_OK = !!(navigator.clipboard && window.ClipboardItem);
  const refused = () => {
    if (window.ClipboardHelp) window.ClipboardHelp.show();
    else toast("Clipboard needs an https or localhost page: downloaded the PNG instead");
  };
  const MAX_WIDTH = 6000;  // px; a wider grid is scaled down to this
  const FULL_KEY = "geecs.strip.fullres";
  const fullButton = document.querySelector("[data-strip-full]");
  let full = false;
  try { full = localStorage.getItem(FULL_KEY) === "1"; } catch (_) { full = false; }
  const showFull = () => { if (fullButton) fullButton.setAttribute("aria-pressed", String(full)); };
  if (fullButton) {
    showFull();
    fullButton.addEventListener("click", () => {
      full = !full;
      showFull();
      try { localStorage.setItem(FULL_KEY, full ? "1" : "0"); } catch (_) { /* this tab only */ }
      toast(full ? "Grid exports at the pictures' full resolution" : "Grid exports at screen size");
    });
  }

  // Tiles across as a strip lays them out now: in one row, every tile shown;
  // in a grid, the tiles sharing the first one's row.
  function across(strip, tiles) {
    if (strip.classList.contains("row")) return tiles.length;
    const top = tiles[0].offsetTop;
    return Math.max(1, tiles.filter((t) => t.offsetTop === top).length);
  }

  // A header line as lines that fit *width*: broken between its "  ·  "
  // items (an item wider than the width alone on its line, squeezed only
  // then), so a long list of conditions or scalars wraps instead of being
  // squashed to fit.
  const SEP = "  ·  ";
  function wrapped(ctx, text, width) {
    if (!text) return [];
    const lines = [];
    let line = "";
    for (const item of text.split(SEP)) {
      const next = line ? line + SEP + item : item;
      if (line && ctx.measureText(next).width > width) { lines.push(line); line = item; }
      else line = next;
    }
    lines.push(line);
    return lines;
  }

  async function loaded(src) {
    if (!src) return null;
    const image = new Image();
    image.src = src;
    try { await image.decode(); return image; } catch (_) { return null; }
  }

  // One camera's part: its shown tiles and their pictures (loaded now: the
  // strip loads them as they scroll into view), its bar, its name.
  async function section(strip) {
    const tiles = Array.from(strip.querySelectorAll(".tile")).filter((t) => !t.hidden);
    if (!tiles.length) return null;
    if (tiles.some((t) => !t.querySelector("img").getAttribute("src")))
      throw new Error("a strip's levels are still being read");
    const images = await Promise.all(tiles.map((tile) =>
      tile.classList.contains("missing") ? null : loaded(tile.querySelector("img").getAttribute("src"))));
    const cell = strip.querySelector(".strip-bar-cell");
    const bar = cell && !cell.hidden ? await loaded(cell.querySelector("img").getAttribute("src")) : null;
    const cols = across(strip, tiles);
    return { tiles, images, bar, cols, rows: Math.ceil(tiles.length / cols), name: strip.dataset.device || "" };
  }

  // Every camera's part drawn on one canvas.
  async function render() {
    const strips = Array.from(holder.querySelectorAll(".strip[data-cam]"));
    const parts = (await Promise.all(strips.map(section))).filter(Boolean);
    const pictures = parts.flatMap((p) => p.images).filter(Boolean);
    if (!pictures.length) throw new Error("no tile has a picture");
    const named = parts.length > 1;
    const cols = Math.max(...parts.map((p) => p.cols));
    let cellW = Math.max(...pictures.map((i) => i.naturalWidth));
    let cellH = Math.max(...pictures.map((i) => i.naturalHeight));
    const gap0 = Math.max(4, Math.round(cellW * 0.03));
    let scale = Math.min(1, (MAX_WIDTH - gap0 * (cols + 1)) / (cellW * cols));
    if (!full) {
      // the widest tile as shown, in device pixels; never above the picture's own size
      const shown = Math.max(...parts.map((p) => p.tiles[0].getBoundingClientRect().width));
      if (shown > 0) scale = Math.min(scale, (shown * (window.devicePixelRatio || 1)) / cellW);
    }
    cellW = Math.round(cellW * scale);
    cellH = Math.round(cellH * scale);
    const gap = Math.max(4, Math.round(cellW * 0.03));
    const font = Math.max(11, Math.round(cellW * 0.07));
    const captionH = Math.round(font * 1.5);
    const titleH = Math.round(font * 2.2);
    // the scan's conditions (the Images page's list) under the title, then the
    // picked scan scalars; each wrapped below (never squeezed) once the width is known
    let conditions = [];
    try { conditions = JSON.parse(holder.dataset.conditions || "[]"); } catch (e) { conditions = []; }
    const lineH = Math.round(font * 1.4);
    let scalars = "";
    try { scalars = JSON.parse(holder.dataset.scalars || '""'); } catch (e) { scalars = ""; }
    const nameH = named ? Math.round(font * 1.8) : 0;
    // Each camera's cells are as tall as its own pictures need at the shared
    // width, never taller than the tallest picture's: a row of wide pictures
    // (a spectrum, a magspec) under a tall camera keeps no blank band.
    for (const p of parts) {
      const own = p.images.filter(Boolean).map((i) => i.naturalHeight * (cellW / i.naturalWidth));
      p.cellH = own.length ? Math.min(cellH, Math.round(Math.max(...own))) : cellH;
      p.rowH = p.cellH + captionH + gap;
    }
    // A camera's one colour bar (a shared or fixed scale) stands in a
    // narrow column at the right, beside its last row, as tall as its pictures.
    const barW = Math.max(0, ...parts.filter((p) => p.bar)
      .map((p) => Math.round(p.bar.naturalWidth * (p.cellH / p.bar.naturalHeight))));
    const canvas = document.createElement("canvas");
    canvas.width = gap + cols * (cellW + gap) + (barW ? barW + gap : 0);
    const ctx = canvas.getContext("2d");
    ctx.font = `${font}${FONT}`;
    const textW = canvas.width - 2 * gap;
    const textLines = [
      ...wrapped(ctx, conditions.join(SEP), textW),
      ...wrapped(ctx, scalars, textW),
    ];
    const condH = textLines.length ? textLines.length * lineH + Math.round(font * 0.4) : 0;
    canvas.height = titleH + condH + parts.reduce((h, p) => h + nameH + p.rows * p.rowH, 0) + gap;
    ctx.fillStyle = "#fff";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#111";
    ctx.textBaseline = "middle";
    ctx.font = `600 ${font}${FONT}`;
    ctx.fillText(holder.dataset.title || "", gap, titleH / 2, canvas.width - 2 * gap);
    ctx.font = `${font}${FONT}`;
    textLines.forEach((text, k) => ctx.fillText(text, gap, titleH + k * lineH + lineH / 2, textW));
    const fit = (image, x, y, h0) => {
      // Fit the cell (cellW by h0), keeping the picture's shape.
      const f = Math.min(cellW / image.naturalWidth, h0 / image.naturalHeight);
      const w = image.naturalWidth * f;
      const h = image.naturalHeight * f;
      ctx.drawImage(image, x + (cellW - w) / 2, y + (h0 - h) / 2, w, h);
    };
    let top = titleH + condH;
    for (const part of parts) {
      if (named) {
        ctx.font = `600 ${font}${FONT}`;
        ctx.textAlign = "left";
        ctx.fillText(part.name, gap, top + nameH / 2, canvas.width - 2 * gap);
        top += nameH;
      }
      ctx.font = `${font}${FONT}`;
      ctx.textAlign = "center";
      const { cellH: h0, rowH } = part;
      const at = (k) => [gap + (k % part.cols) * (cellW + gap), top + Math.floor(k / part.cols) * rowH];
      part.tiles.forEach((tile, k) => {
        const [x, y] = at(k);
        if (part.images[k]) fit(part.images[k], x, y, h0);
        else {
          ctx.fillStyle = "#eee";
          ctx.fillRect(x, y, cellW, h0);
          ctx.fillStyle = "#111";
        }
        ctx.fillText(tile.dataset.caption || "", x + cellW / 2, y + h0 + captionH / 2, cellW);
      });
      if (part.bar) {
        const f = h0 / part.bar.naturalHeight;
        const y = top + (part.rows - 1) * rowH;
        ctx.drawImage(part.bar, gap + cols * (cellW + gap), y, part.bar.naturalWidth * f, h0);
      }
      top += part.rows * rowH;
    }
    return new Promise((resolve, reject) =>
      canvas.toBlob((blob) => (blob ? resolve(blob) : reject(new Error("no PNG"))), "image/png"));
  }

  function filename() {
    const name = (holder.dataset.filename || "geecs-images").replace(/[^\w.-]+/g, "_");
    return `${name}.png`;
  }
  function download(blob) {
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = filename();
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(link.href), 10000);
  }
  const reason = (error) => (error && error.message) || String(error);

  saveButton.addEventListener("click", async () => {
    try {
      const blob = await render();
      download(blob);
      toast(`Saved ${filename()} (${(blob.size / 1e6).toFixed(1)} MB${full ? ", full resolution" : ""})`);
    }
    catch (error) { toast(`Could not save the grid: ${reason(error)}`); }
  });
  // Send to the scan's log entry: the same picture Save makes, posted by
  // the Plot tab's send drawer (PlotTools) with the settings set frozen.
  const sendButton = document.querySelector("[data-strip-send]");
  const dataUrl = (blob) => new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(reader.error || new Error("could not read the PNG"));
    reader.readAsDataURL(blob);
  });
  // The same picture for a headless render (plot_tools.js' GeecsRender):
  // rejects with "still being read" until every shown tile has its picture.
  window.GeecsExport.grid = () => render().then(dataUrl);
  window.GeecsExport.title = () => holder.dataset.title || "images";
  sendButton?.addEventListener("click", () => {
    if (!window.PlotTools || !window.PlotTools.sendable) { toast("Sending to the logbook is not set up on this portal"); return; }
    window.PlotTools.openSendImage(() => render().then(dataUrl), holder.dataset.title);
  });

  copyButton.addEventListener("click", async () => {
    // A bitmap reaches the clipboard only on a secure (https or localhost)
    // page; elsewhere the grid downloads, and a dialog says why and how to
    // copy from this address (it stays until read; a toast was missed).
    const png = render();
    if (!CLIPBOARD_OK) {
      try { download(await png); refused(); }
      catch (error) { toast(`Could not copy the grid: ${reason(error)}`); }
      return;
    }
    try {
      // The promise goes in as is: Safari wants the clipboard call made
      // while the click is still the user's.
      await navigator.clipboard.write([new ClipboardItem({ "image/png": png })]);
      toast("Grid copied to the clipboard");
    } catch (error) {
      try { download(await png); toast(`Copy failed (${(error && error.name) || "error"}): downloaded the PNG instead`); }
      catch (inner) { toast(`Could not copy the grid: ${reason(inner)}`); }
    }
  });
})();
