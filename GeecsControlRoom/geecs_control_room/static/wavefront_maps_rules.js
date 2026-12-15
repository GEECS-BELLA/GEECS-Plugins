// A wavefront sensor's map views, pure: no DOM, no fetch, no clock. wavefront_maps.js hands what these say to
// Plotly through the theme's template (plot.js); tests/test_wavefront_maps_rules_js.py runs each rule under node.
// The two maps are the sensor's per-lenslet arrays as /api/devices/<name>/arrays serves them (a NaN as null):
// row-major, row 0 first, `lenslets_y` rows of `lenslets_x` values. The reshape and its refusals, what a view
// leaves blank, the colour range and Hold, the axes, and the heatmap Plotly is given. Nothing here judges the
// device. window.GeecsWavefrontMapRules in the page, module.exports under node.
(function (rules) {
  "use strict";

  // The empty state's words: an array that does not fill the sensor's grid is never drawn.
  const NO_MAP = "No map: the sensor has no analysed frame";
  const finite = (v) => typeof v === "number" && Number.isFinite(v);
  const whole = (v) => Number.isInteger(v) && v > 0;

  // The view shown: the viewer's pick while the page offers it, else the spot field.
  const viewOf = (pick, offered) => (offered.includes(pick) ? pick : "spots");

  // One array as rows: row 0 first, element k at row floor(k / nx), column k % nx. Refused, with why, where the
  // array is missing or empty (a frame with no analysis), the grid is unread or none, or the two disagree (a
  // region change read between the two).
  function reshape(values, nx, ny) {
    if (!Array.isArray(values)) return { ok: false, why: "the arrays hold no such map" };
    if (!values.length) return { ok: false, why: "the map is empty" };
    if (nx === undefined || nx === null || ny === undefined || ny === null) return { ok: false, why: "the lenslet counts are not read yet" };
    if (!whole(nx) || !whole(ny)) return { ok: false, why: `the sensor reports ${nx} × ${ny} lenslets` };
    if (values.length !== nx * ny) return { ok: false, why: `${values.length} values for ${nx} × ${ny} lenslets` };
    const rows = [];
    for (let r = 0; r < ny; r++) rows.push(values.slice(r * nx, (r + 1) * nx));
    return { ok: true, nx, ny, rows };
  }

  // What a view leaves blank (null: no cell is drawn): a wavefront value that is no number (no spot, outside
  // the pupil, no fit), a lenslet whose light is 0 (no spot accepted) or no number.
  function blanked(view, rows) {
    const keep = view === "intensity" ? (v) => finite(v) && v > 0 : finite;
    return rows.map((row) => row.map((v) => (keep(v) ? v : null)));
  }

  // The data's own colour range: the wavefront symmetric about zero out to its largest magnitude, the light
  // from 0 to its largest value. Nothing to draw, or all zero: one unit, so the scale is never empty.
  function dataRange(view, rows) {
    const light = view === "intensity";
    let top = 0;
    for (const row of rows) for (const v of row) if (finite(v) && (light ? v : Math.abs(v)) > top) top = light ? v : Math.abs(v);
    if (!(top > 0)) top = 1;
    return light ? [0, top] : [-top, top];
  }

  // The range drawn: the data's own on every update; with Hold, the one last drawn for this view (`held`), and
  // where none was drawn yet the data's own, which the page then holds.
  const range = (view, rows, hold, held) => (hold && Array.isArray(held) ? held : dataRange(view, rows));

  // A number for the header, four significant digits.
  const num = (v) => String(Number(v.toPrecision(4)));
  // The range as the header says it: "±0.4123 um", "0 to 3120 counts"; "held" while Hold keeps it.
  function rangeText(view, [lo, hi], units, hold) {
    const text = view === "intensity" ? `${num(lo)} to ${num(hi)}` : lo === -hi ? `±${num(hi)}` : `${num(lo)} to ${num(hi)}`;
    return [text, units].filter(Boolean).join(" ") + (hold ? " · held" : "");
  }

  // The cell centres: millimetres from the grid's centre where the lenslet pitch (µm) is read, else the lenslet's
  // column and row. y grows downwards with the rows (row 0 is drawn at the top, as the spot field is).
  function axes(nx, ny, pitchUm) {
    const mm = finite(pitchUm) && pitchUm > 0 ? pitchUm / 1000 : null;
    const along = (n) => Array.from({ length: n }, (_, i) => (mm === null ? i : Number(((i - (n - 1) / 2) * mm).toFixed(6))));
    return { x: along(nx), y: along(ny), units: mm === null ? "" : "mm", xTitle: mm === null ? "lenslet column" : "x (mm)", yTitle: mm === null ? "lenslet row" : "y (mm)" };
  }

  // A view's colour scale from the theme's colours (the page reads the tokens): the wavefront diverging, two
  // hues about a neutral middle at zero; the light sequential, the neutral up to one hue.
  function colourscale(view, c) {
    return view === "intensity" ? [[0, c.neutral], [1, c.light]] : [[0, c.below], [0.5, c.neutral], [1, c.above]];
  }

  const titled = (label, units) => (units ? `${label} (${units})` : label);

  // What Plotly is given: one heatmap, a cell per lenslet with a hairline between cells, blank where the view
  // has no value, its colour bar in the array's units; equal aspect, row 0 at the top. `theme` is the template's
  // layout (GeecsPlot.layout()): the colour bar wears the axes' faces and inks. `format` is GeecsPlot.axisFormat
  // of the array's units. The viewer's zoom survives updates and a change of view; a new grid starts whole.
  function figure({ view, rows, range: [lo, hi], axes: ax, label, units, colours, theme, format }) {
    const face = (theme && theme.xaxis) || {}, f = format || {};
    const where = ax.units ? `x %{x} ${ax.units} · y %{y} ${ax.units}` : "column %{x} · row %{y}";
    const data = [{
      type: "heatmap", x: ax.x, y: ax.y, z: blanked(view, rows), zmin: lo, zmax: hi, zauto: false,
      colorscale: colourscale(view, colours), hoverongaps: false, xgap: 1, ygap: 1,
      hovertemplate: `${where}<br>%{z:${f.hoverformat || ".5~g"}}${units ? " " + units : ""}<extra></extra>`,
      colorbar: {
        title: { text: titled(label, units), side: "right", font: (face.title || {}).font }, tickfont: face.tickfont,
        thickness: 14, outlinewidth: 0, ticks: "outside", ticklen: 4, tickcolor: face.tickcolor, exponentformat: f.exponentformat || "none",
      },
    }];
    const plain = { showgrid: false, zeroline: false, constrain: "domain" };
    const layout = {
      uirevision: `${rows[0].length}×${rows.length} ${ax.units}`, hovermode: "closest",
      xaxis: { ...plain, title: { text: ax.xTitle } },
      yaxis: { ...plain, title: { text: ax.yTitle }, autorange: "reversed", scaleanchor: "x", scaleratio: 1 },
    };
    return { data, layout };
  }

  Object.assign(rules, { NO_MAP, viewOf, reshape, blanked, dataRange, range, rangeText, axes, colourscale, figure });
})(typeof module === "object" ? module.exports : (window.GeecsWavefrontMapRules = {}));
