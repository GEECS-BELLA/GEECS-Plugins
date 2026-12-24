/* The conversation with Claude on one case. Every word from the server is set as text; ``words`` makes the few elements an answer may have. */
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const root = document.body.dataset.root, url = `${root}/api/cases/${encodeURIComponent($("claude").dataset.id)}/chat`;
  /** Milliseconds between reads: while it writes, and while another person might start. */
  const LIVE_MS = 1000, IDLE_MS = 15000;
  let chat = { turns: [] }, drawn = [], sending = false, silent = false, timer = 0;

  function make(tag, text, name) {
    const e = document.createElement(tag);
    if (text) e.textContent = text;
    if (name) e.className = name;
    return e;
  }

  /** ``code`` and **bold** inside a line; all else as it stands. */
  function inline(line) {
    return line.split(/(`[^`]+`|\*\*[^*]+\*\*)/).filter(Boolean).map((part) =>
      /^`[^`]+`$/.test(part) ? make("code", part.slice(1, -1)) : /^\*\*[^*]+\*\*$/.test(part) ? make("strong", part.slice(2, -2)) : document.createTextNode(part));
  }

  /** An answer's paragraphs, headings, lists, and what must keep its columns: code and tables. */
  function words(text) {
    const out = [];
    let list = null, para = null, pre = null, fence = false;
    for (const line of text.split("\n")) {
      if (/^\s*```/.test(line)) {
        fence = !fence;
        para = null;
        pre = fence ? make("pre") : null;
        if (pre) (list ? list.lastElementChild : { append: (e) => out.push(e) }).append(pre);
        continue;
      }
      if (fence || /^\s*\|/.test(line)) {
        if (!pre) { pre = make("pre"); out.push(pre); list = null; }
        pre.append(`${line}\n`);
        para = null;
        continue;
      }
      pre = null;
      const head = line.match(/^#{1,6}\s+(.*)/), item = line.match(/^(\s*)(?:[-*]|(\d+)[.)])\s+(.*)/);
      if (!line.trim()) para = null;
      else if (head) {
        const h = make("h3");
        h.append(...inline(head[1]));
        out.push(h);
        list = para = null;
      } else if (item) {
        const tag = item[2] ? "ol" : "ul";
        para = make("li");
        para.append(...inline(item[3]));
        if (item[1].length > 1 && list) {
          const last = list.lastElementChild;
          let sub = last.lastElementChild;
          if (!sub || !["UL", "OL"].includes(sub.tagName)) { sub = make(tag); last.append(sub); }
          sub.append(para);
        } else {
          if (!list || list.localName !== tag) {
            list = make(tag);
            if (item[2]) list.start = Number(item[2]);
            out.push(list);
          }
          list.append(para);
        }
      } else if (para) para.append("\n", ...inline(line.trim()));
      else {
        para = make("p");
        para.append(...inline(line.trim()));
        // an indented paragraph belongs to the list's last point
        if (list && /^\s{2,}/.test(line)) list.lastElementChild.append(para);
        else { out.push(para); list = null; }
      }
    }
    return out;
  }

  function draw(turn, open) {
    const box = make("div", "", "turn");
    const at = new Date(turn.at).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    box.append(make("div", `${turn.who}, ${at}`, "dim"), make("p", turn.text || "Investigate this case.", "said"));
    if (turn.steps.length) {
      const did = make("details"), all = make("ul"), n = turn.steps.length;
      did.open = open;
      all.append(...turn.steps.map((s) => make("li", s)));
      did.append(make("summary", turn.state === "running" ? `Looking: ${turn.steps[n - 1]}` : `Looked at ${n} ${n === 1 ? "thing" : "things"}`), all);
      box.append(did);
    } else if (turn.state === "running" && !turn.answer) box.append(make("p", "Reading the case", "dim"));
    box.append(...words(turn.answer));
    if (turn.why) box.append(make("p", turn.why, turn.state === "failed" ? "failed" : "dim"));
    return box;
  }

  function show() {
    const turns = chat.turns, last = turns[turns.length - 1], busy = Boolean(last) && last.state === "running";
    turns.forEach((t, i) => {
      const now = JSON.stringify(t), old = $("turns").children[i];
      if (drawn[i] === now) return;
      // what a person opened stays open while more is written
      const fresh = draw(t, Boolean(old && old.querySelector("details[open]")));
      if (old) old.replaceWith(fresh); else $("turns").append(fresh);
      drawn[i] = now;
    });
    const go = Boolean(chat.session);
    $("chat-state").hidden = !busy;
    $("chat-about").hidden = turns.length > 0;
    $("words").hidden = !go;
    $("send").textContent = go ? "Send" : turns.length ? "Try again" : "Investigate";
    $("stop").hidden = !busy;
    const need = busy ? "Claude is working. It often takes a minute or two." : !$("chat-who").value.trim() ? "Add your name" : go && !$("text").value.trim() ? "Write something first" : "";
    $("chat-need").textContent = need;
    $("send").disabled = Boolean(need) || sending;
    return busy;
  }

  function refuse(why) {
    $("chat-refused").textContent = why;
    $("chat-refused").hidden = !why;
  }

  /** Why it was not done; empty when it was, and ``chat`` is then the new state. */
  async function call(path, options) {
    try {
      const got = await fetch(url + path, options), body = await got.json();
      if (!got.ok) return typeof body.detail === "string" ? body.detail : "It was refused";
      chat = body;
      return "";
    } catch (e) {
      return "Troubleshoot is not answering; trying again.";
    }
  }

  function again() {
    clearTimeout(timer);
    timer = setTimeout(follow, show() ? LIVE_MS : IDLE_MS);
  }

  async function follow() {
    const why = await call("");
    // a refused message's reason stays; a read's own goes with the next that works
    if (why || silent) refuse(why);
    silent = Boolean(why);
    again();
  }

  $("say").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    if ($("send").disabled) return;
    const who = $("chat-who").value.trim();
    if (window.GeecsOperator) window.GeecsOperator.set(who);
    sending = true;
    show();
    const why = await call("", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ who, text: $("text").value }) });
    sending = false;
    refuse(why);
    if (!why) $("text").value = "";
    again();
  });
  $("stop").addEventListener("click", async () => { refuse(await call("/stop", { method: "POST" })); again(); });
  $("text").addEventListener("input", show);
  $("chat-who").addEventListener("input", show);
  // Enter in the name must not start it
  $("chat-who").addEventListener("keydown", (ev) => { if (ev.key === "Enter") ev.preventDefault(); });
  $("chat-who").value = window.GeecsOperator ? window.GeecsOperator.get() : "";
  follow();
})();
