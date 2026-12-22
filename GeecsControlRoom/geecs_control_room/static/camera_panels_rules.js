/* The camera panels page's rules, apart from the page: a panel's draft and the document saved from it,
 * what keeps it from saving, choosing and ordering its cameras, and its tiles' arrangement.
 *
 * A draft is {name, title, cameras: [{camera, label, display?}]}; the document is GEECS-Schemas' CameraPanel
 * (schema_version 1, the title, each camera with its label only when it has one, and the display the viewer
 * saved for its tile carried through untouched: this page never sets it, and never drops it). The page
 * (camera_panels.js) draws and saves; nothing here touches the DOM.
 *
 * window.GeecsCameraPanelRules in a page, module.exports under node (tests/test_camera_panels_js.py).
 */
(function (out) {
  "use strict";
  //: A panel's name: its file's stem (the configurator's rule for a new document, blank.NAME).
  const NAME = /^[A-Za-z0-9][A-Za-z0-9_.-]*$/;

  const blankDraft = () => ({ name: "", title: "", cameras: [] });

  // A stored document as a draft named `name` (a label it lacks is "").
  function draftOf(name, doc) {
    return { name, title: doc.title || "", cameras: (doc.cameras || []).map((t) => ({ camera: t.camera, label: t.label || "", ...(t.display ? { display: t.display } : {}) })) };
  }

  // The document a draft saves: a blank label is left out (the tile then reads the camera's name).
  function documentOf(draft) {
    return {
      schema_version: 1,
      title: draft.title.trim(),
      cameras: draft.cameras.map((t) => ({ camera: t.camera, ...(t.label.trim() ? { label: t.label.trim() } : {}), ...(t.display ? { display: t.display } : {}) })),
    };
  }

  // What keeps a draft from saving, in words (empty: it may be saved). `isNew`: its name is still to be given.
  function problems(draft, { max, isNew, taken = [] }) {
    const out = [];
    if (isNew) {
      if (!draft.name) out.push("give the panel a name");
      else if (!NAME.test(draft.name)) out.push("a name is letters, digits, _ . and -, starting with a letter or digit");
      else if (taken.includes(draft.name)) out.push(`${draft.name} already exists: choose it from the list, or another name`);
    }
    if (!draft.title.trim()) out.push("give the panel a title");
    if (!draft.cameras.length) out.push("choose at least one camera");
    if (draft.cameras.length > max) out.push(`at most ${max} cameras`);
    return out;
  }

  // The draft's cameras with `name` added at the end (when there is room) or taken out.
  function toggle(cameras, name, max) {
    if (cameras.some((t) => t.camera === name)) return cameras.filter((t) => t.camera !== name);
    return cameras.length < max ? [...cameras, { camera: name, label: "" }] : cameras;
  }

  // The cameras with the one at `i` moved by `delta` places (held at the ends).
  function move(cameras, i, delta) {
    const j = Math.max(0, Math.min(cameras.length - 1, i + delta));
    if (j === i || i < 0 || i >= cameras.length) return cameras;
    const next = cameras.slice();
    const [t] = next.splice(i, 1);
    next.splice(j, 0, t);
    return next;
  }

  // The tiles' arrangement for `n` cameras: `columns` to a row, a short last row as wide as the rest.
  function grid(n, columns) {
    if (n <= 0) return { rows: 0, columns: 0 };
    return { rows: Math.ceil(n / columns), columns: Math.min(n, columns) };
  }

  Object.assign(out, { NAME, blankDraft, draftOf, documentOf, problems, toggle, move, grid });
})(typeof module === "object" && module.exports ? module.exports : (window.GeecsCameraPanelRules = {}));
