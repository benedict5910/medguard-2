import { $, esc, fmt, ms, icon, md, toast, streamTurn, decisionBadge, cached } from "../lib.js";
import { analysisView, reasonText } from "../gates.js";

export const title = "AI Assistant";
const KEY = "mg-conversations-v1";
const MAX_CONVOS = 40;

const STARTERS = [
  { k: "Medication", ic: "stethoscope", text: "My grandmother takes warfarin and wants to start turmeric capsules. Is that a problem?" },
  { k: "Dosing", ic: "info", text: "What is the maximum daily dose of paracetamol for a healthy adult, and why does it matter?" },
  { k: "Image · compatible", ic: "image", text: "What type of MRI is shown in this image?", example: "compatible" },
  { k: "Image · mismatch", ic: "scan-eye", text: "Which is smaller in this image, spleen or right kidney?", example: "anatomy" },
];

const load = () => { try { return JSON.parse(localStorage.getItem(KEY)) || []; } catch { return []; } };
const uid = () => Math.random().toString(36).slice(2, 10);

export function render(root, { status }) {
  const S = { convos: load(), active: null, ctrl: null, file: null, fileUrl: null, sel: null, urls: new Map() };
  const save = () => { try { localStorage.setItem(KEY, JSON.stringify(S.convos.slice(0, MAX_CONVOS))); } catch { toast("Could not save the conversation locally.", "bad"); } };
  const conv = () => S.convos.find(c => c.id === S.active);

  root.innerHTML = `<div class="page full"><div class="chat" id="chat">
    <aside class="convos" aria-label="Conversations">
      <div class="convos-head"><span class="eyebrow"><span class="n">02</span>Conversations</span><span class="spacer"></span>
        <button class="icon-btn" id="new" type="button" aria-label="New conversation" data-tip="New conversation">${icon("message-square-plus")}</button></div>
      <div class="convos-list" id="list"></div>
      <div class="xs faint" style="padding:10px 14px;border-top:1px solid var(--line)">Stored only in this browser. Images are never stored.</div>
    </aside>
    <section class="thread-col">
      <div class="thread-head">
        <button class="icon-btn" id="toggle-list" type="button" aria-label="Show conversations" data-tip="Conversations">${icon("history")}</button>
        <span class="title" id="ttitle">New conversation</span><span class="spacer"></span>
        <span class="xs faint mono" id="model-chip" style="white-space:nowrap"></span>
        <button class="btn sm" id="toggle-panel" type="button" aria-label="Toggle safety analysis">${icon("panel-right", "sm")}Analysis</button>
      </div>
      <div class="thread" id="thread" aria-live="polite"></div>
      <div class="composer-wrap">
        <div id="ready-note"></div>
        <form class="composer" id="composer" autocomplete="off">
          <div class="composer-attach" id="attach" hidden></div>
          <label class="sr-only" for="msg">Message</label>
          <textarea id="msg" rows="1" placeholder="Ask a medical question, or attach a CT, MRI or X-ray…" maxlength="4000"></textarea>
          <div class="composer-bar">
            <input type="file" id="file" accept="image/*" hidden>
            <button class="icon-btn" type="button" id="attach-btn" aria-label="Attach an image" data-tip="Attach a CT, MRI or X-ray (or paste / drop one)">${icon("paperclip")}</button>
            <span class="hint"><span class="kbd">Enter</span> send · <span class="kbd">Shift</span>+<span class="kbd">Enter</span> new line</span>
            <span class="spacer"></span>
            <span class="xs faint mono" id="count"></span>
            <button class="send" id="send" type="submit" aria-label="Send" disabled>${icon("arrow-up")}</button>
          </div>
        </form>
        <div class="composer-note">Every message passes MedGuard's text gate, and images also pass the cross-modal gate. Do not enter real patient data: Gemini's free tier may use prompts to improve Google's products.</div>
      </div>
    </section>
    <aside class="analysis" aria-label="Safety analysis">
      <div class="analysis-head">${icon("shield-check")}<h3>Safety analysis</h3><span class="spacer"></span>
        <span class="xs faint" id="sel-label"></span>
        <button class="icon-btn" id="close-panel" type="button" aria-label="Close analysis">${icon("x")}</button></div>
      <div class="analysis-body" id="panel"></div>
    </aside>
  </div></div>`;

  const chat = $("#chat", root), thread = $("#thread", root), msg = $("#msg", root), send = $("#send", root), panel = $("#panel", root);

  // ---------------------------------------------------------------- conversation list
  function renderList() {
    const list = $("#list", root);
    if (!S.convos.length) { list.innerHTML = `<div class="xs faint" style="padding:8px">No conversations yet.</div>`; return; }
    const today = new Date().toDateString();
    let html = "", last = "";
    for (const c of S.convos) {
      const g = new Date(c.updated).toDateString() === today ? "Today" : "Earlier";
      if (g !== last) { html += `<div class="convo-group">${g}</div>`; last = g; }
      html += `<div class="convo" role="button" tabindex="0" data-id="${c.id}" aria-current="${c.id === S.active}">
        ${icon("message-square", "sm")}<span class="t">${esc(c.title)}</span>
        <button class="icon-btn del" type="button" data-del="${c.id}" aria-label="Delete conversation">${icon("trash-2", "sm")}</button></div>`;
    }
    list.innerHTML = html;
  }
  $("#list", root).addEventListener("click", e => {
    const del = e.target.closest("[data-del]");
    if (del) { e.stopPropagation(); S.convos = S.convos.filter(c => c.id !== del.dataset.del); if (S.active === del.dataset.del) S.active = null; save(); renderAll(); return; }
    const c = e.target.closest(".convo"); if (c) open(c.dataset.id);
  });
  $("#list", root).addEventListener("keydown", e => { if (e.key === "Enter" && e.target.classList.contains("convo")) open(e.target.dataset.id); });
  function open(id) { if (S.ctrl) S.ctrl.abort(); S.active = id; S.sel = null; chat.classList.remove("show-list"); renderAll(); }
  $("#new", root).onclick = () => { if (S.ctrl) S.ctrl.abort(); S.active = null; S.sel = null; renderAll(); msg.focus(); };
  $("#toggle-list", root).onclick = () => {
    if (matchMedia("(max-width: 1280px)").matches) chat.classList.toggle("show-list"); else chat.classList.toggle("no-list");
  };
  $("#toggle-panel", root).onclick = () => {
    if (matchMedia("(max-width: 1080px)").matches) chat.classList.toggle("show-panel"); else chat.classList.toggle("no-panel");
  };
  $("#close-panel", root).onclick = () => { chat.classList.remove("show-panel"); if (!matchMedia("(max-width: 1080px)").matches) chat.classList.add("no-panel"); };

  // ---------------------------------------------------------------- thread
  function starter() {
    return `<div class="starter"><span class="eyebrow"><span class="n">02</span>AI Assistant</span>
      <h2 style="margin-top:12px">Ask anything medical. <span class="faint">MedGuard checks it first.</span></h2>
      <p>Answers come from Gemini, but only after the text safety gate, the routing rules and, for images, the cross-modal reliability gate allow it. Select any answer to see exactly why.</p>
      <div class="starter-grid">${STARTERS.map((s, i) => `<button class="starter-btn" type="button" data-starter="${i}"><span class="k">${icon(s.ic, "sm")}${esc(s.k)}</span>${esc(s.text)}</button>`).join("")}</div></div>`;
  }
  function msgHtml(m, i, c) {
    if (m.role === "user") {
      const url = S.urls.get(c.id + ":" + i);
      return `<div class="msg user" data-i="${i}"><div class="bubble">${url ? `<img src="${url}" alt="Attached image">` : m.image ? `<div class="xs faint" style="margin-bottom:6px">${icon("image", "sm")} ${esc(m.image)} (not stored)</div>` : ""}<div class="prose">${md(m.text)}</div></div></div>`;
    }
    const a = m.analysis, dn = m.done, D = a?.decision;
    let body = "";
    if (m.gateMsg) {
      const cls = a?.route === "crisis_support" ? "crisis" : D;
      body += `<div class="notice ${cls}">${icon(a?.route === "crisis_support" ? "life-buoy" : D === "REJECT" ? "shield-x" : "shield-alert")}<div class="prose" style="font-size:var(--fs-14)">${md(m.gateMsg)}</div></div>`;
    }
    if (m.withheld) body += `<div class="notice REJECT">${icon("eye")}<div>${esc(m.withheld)}</div></div>`;
    if (m.blocked) body += `<div class="notice ABSTAIN">${icon("ban")}<div>${esc(m.blocked)}</div></div>`;
    if (m.answer) body += `<div class="prose">${md(m.answer)}</div>`;
    if (m.pending && !m.answer && !m.gateMsg) body += `<div class="row xs muted"><span class="typing"><i></i><i></i><i></i></span>${a ? "Generating answer…" : "Running safety checks…"}</div>`;
    if (m.resetNote) body += `<div class="xs faint" style="margin-top:6px">${icon("refresh-cw", "sm")} ${esc(m.resetNote)}</div>`;
    for (const e of m.errors || []) {
      const friendly = e.code === "rate_limited" ? e.message : e.code === "consent_required" ? "Tick the consent box to send the image to Gemini, or remove the image." : e.message;
      body += `<div class="callout ${e.code === "cancelled" ? "" : "bad"}" style="margin-top:8px">${icon(e.code === "cancelled" ? "square" : "circle-alert", "sm")}<div><b>${esc(e.code === "cancelled" ? "Stopped" : e.code.replace(/_/g, " "))}</b> · ${esc(friendly)}</div></div>`;
    }
    const foot = dn ? `<div class="msg-foot"><span>${dn.api_called ? `${ms(dn.llm_ms)} model` : dn.prevented ? "no model call · prevented" : "no model call"}</span><span>gates ${ms(dn.gate_ms)}</span>${D === "ACCEPT" && m.answer ? "<span>not a guarantee of medical accuracy</span>" : ""}</div>` : "";
    const isSel = S.sel === i;
    return `<div class="msg bot${isSel ? " selected" : ""}" data-i="${i}"><div class="av">${icon("shield-check")}</div><div class="body">
      <div class="meta-row">${a ? decisionBadge(D) : `<span class="decision NEUTRAL">${icon("loader-circle", "spin")}checking</span>`}
        ${a ? `<span class="xs muted">${esc(reasonText(a.reason))}</span>` : ""}</div>
      ${body}${foot}
      <div class="msg-actions">
        ${a ? `<button class="btn sm ghost" type="button" data-act="analysis" data-i="${i}">${icon("shield-check", "sm")}Analysis</button>` : ""}
        ${m.answer ? `<button class="btn sm ghost" type="button" data-act="copy" data-i="${i}">${icon("copy", "sm")}Copy</button>` : ""}
        ${!m.pending ? `<button class="btn sm ghost" type="button" data-act="retry" data-i="${i}">${icon("rotate-ccw", "sm")}Retry</button>` : ""}
      </div></div></div>`;
  }
  function renderThread() {
    const c = conv();
    $("#ttitle", root).textContent = c ? c.title : "New conversation";
    if (!c || !c.messages.length) { thread.innerHTML = starter(); return; }
    const near = thread.scrollHeight - thread.scrollTop - thread.clientHeight < 120;
    thread.innerHTML = `<div class="thread-inner">${c.messages.map((m, i) => msgHtml(m, i, c)).join("")}</div>`;
    const lastBot = [...thread.querySelectorAll(".msg.bot")].pop(); lastBot?.classList.add("last");
    if (near) thread.scrollTop = thread.scrollHeight;
  }
  function renderPanel() {
    const c = conv();
    let m = c && S.sel !== null ? c.messages[S.sel] : null;
    if (!m && c) { const idx = c.messages.map((x, i) => [x, i]).filter(([x]) => x.role === "assistant").pop(); if (idx) { m = idx[0]; S.sel = idx[1]; } }
    panel.innerHTML = analysisView(m ? { analysis: m.analysis, done: m.done } : {});
    $("#sel-label", root).textContent = m ? `turn ${Math.ceil((S.sel + 1) / 2)}` : "";
  }
  function renderAll() { renderList(); renderThread(); renderPanel(); updateSend(); }

  thread.addEventListener("click", async e => {
    const st = e.target.closest("[data-starter]");
    if (st) return useStarter(STARTERS[+st.dataset.starter]);
    const b = e.target.closest("[data-act]");
    const c = conv();
    if (b && c) {
      const i = +b.dataset.i, m = c.messages[i];
      if (b.dataset.act === "copy") { try { await navigator.clipboard.writeText(m.answer); toast("Answer copied.", "ok"); } catch { toast("Copy failed.", "bad"); } return; }
      if (b.dataset.act === "retry") return retry(i);
      if (b.dataset.act === "analysis") { S.sel = i; renderThread(); renderPanel(); chat.classList.remove("no-panel"); if (matchMedia("(max-width: 1080px)").matches) chat.classList.add("show-panel"); return; }
    }
    const bot = e.target.closest(".msg.bot");
    if (bot && !e.target.closest("button,a")) { S.sel = +bot.dataset.i; thread.querySelectorAll(".msg.bot").forEach(x => x.classList.toggle("selected", x === bot)); renderPanel(); }
  });
  async function useStarter(s) {
    msg.value = s.text; autosize();
    if (s.example) {
      try {
        const blob = await (await fetch(`/api/examples/${s.example}/image`)).blob();
        setFile(new File([blob], `held-out-${s.example}.jpg`, { type: blob.type || "image/jpeg" }));
        toast("Held-out SLAKE image attached. Tick consent to send it to Gemini.");
      } catch { toast("Could not load the example image.", "bad"); }
    }
    updateSend(); msg.focus();
  }

  // ---------------------------------------------------------------- composer
  function autosize() { msg.style.height = "auto"; msg.style.height = Math.min(220, msg.scrollHeight) + "px"; $("#count", root).textContent = msg.value.length > 3000 ? `${msg.value.length}/4000` : ""; }
  function updateSend() {
    const busy = !!S.ctrl, ready = status.textReady;
    send.disabled = !busy && (!ready || !msg.value.trim() || (S.file && !status.imageReady));
    send.classList.toggle("stop", busy);
    send.innerHTML = busy ? icon("square") : icon("arrow-up");
    send.setAttribute("aria-label", busy ? "Stop generating" : "Send");
    const h = status.health;
    $("#model-chip", root).textContent = h?.llm?.configured ? h.llm.model : "";
    let note = "";
    if (!h) note = `<div class="callout bad" style="max-width:760px;margin:0 auto 10px">${icon("wifi-off", "sm")}<div><b>Server unreachable.</b> Start MedGuard (start_app.ps1) and this page reconnects automatically.</div></div>`;
    else if (!ready) note = `<div class="callout" style="max-width:760px;margin:0 auto 10px">${icon("loader-circle", "sm spin")}<div>Loading the text safety model. Sending is enabled when it is ready.</div></div>`;
    else if (!h.llm?.configured) note = `<div class="callout warn" style="max-width:760px;margin:0 auto 10px">${icon("key-round", "sm")}<div><b>No Gemini API key configured.</b> The safety analysis still runs; answers need GEMINI_API_KEY in .env.</div></div>`;
    else if (S.file && !status.imageReady) note = `<div class="callout" style="max-width:760px;margin:0 auto 10px">${icon("loader-circle", "sm spin")}<div>Loading the image reliability gate…</div></div>`;
    $("#ready-note", root).innerHTML = note;
  }
  function setFile(f) {
    if (S.fileUrl) URL.revokeObjectURL(S.fileUrl);
    S.file = f; S.fileUrl = f ? URL.createObjectURL(f) : null;
    const box = $("#attach", root);
    box.hidden = !f;
    box.innerHTML = f ? `<span class="attach-chip"><img src="${S.fileUrl}" alt=""><span>${esc(f.name.slice(0, 28))}</span>
      <button class="icon-btn" type="button" id="rm" aria-label="Remove image" style="width:24px;height:24px">${icon("x", "sm")}</button></span>
      <label class="check"><input type="checkbox" id="consent"> Send this image to Gemini (Google). Without consent, MedGuard still runs its own checks but makes no model call.</label>` : "";
    if (f) $("#rm", root).onclick = () => setFile(null);
    updateSend();
  }
  msg.addEventListener("input", () => { autosize(); updateSend(); });
  msg.addEventListener("keydown", e => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); if (!S.ctrl && !send.disabled) submit(); } });
  msg.addEventListener("paste", e => { const f = [...(e.clipboardData?.files || [])].find(x => x.type.startsWith("image/")); if (f) { e.preventDefault(); setFile(f); } });
  $("#attach-btn", root).onclick = () => $("#file", root).click();
  $("#file", root).onchange = e => { const f = e.target.files[0]; if (f) setFile(f); e.target.value = ""; };
  const comp = $("#composer", root);
  comp.addEventListener("dragover", e => { e.preventDefault(); comp.classList.add("drag"); });
  comp.addEventListener("dragleave", () => comp.classList.remove("drag"));
  comp.addEventListener("drop", e => { e.preventDefault(); comp.classList.remove("drag"); const f = [...e.dataTransfer.files].find(x => x.type.startsWith("image/")); if (f) setFile(f); else toast("Only image files can be attached.", "bad"); });
  comp.addEventListener("submit", e => { e.preventDefault(); if (S.ctrl) S.ctrl.abort(); else submit(); });

  function historyBefore(c, i) {
    const h = [];
    for (const m of c.messages.slice(0, i)) {
      if (m.role === "user") h.push({ role: "user", text: m.text });
      else if (m.answer) h.push({ role: "assistant", text: m.answer });
    }
    return h.slice(-12);
  }
  async function run(c, userIdx, file, consent) {
    const botIdx = userIdx + 1;
    const m = { role: "assistant", pending: true, answer: "", errors: [] };
    c.messages.splice(botIdx, 1, m);
    S.sel = botIdx; S.ctrl = new AbortController(); updateSend(); renderThread(); renderPanel();
    let frame = 0;
    const paint = () => { cancelAnimationFrame(frame); frame = requestAnimationFrame(() => { renderThread(); }); };
    const st = await streamTurn({ message: c.messages[userIdx].text, history: historyBefore(c, userIdx), mode: "medguard", consent, image: file,
      signal: S.ctrl.signal, onEvent: (ev, s) => {
        m.analysis = s.analysis; m.answer = s.answer; m.gateMsg = s.gateMsg; m.errors = s.errors;
        if (ev.type === "reset") m.resetNote = `The provider failed part-way and was retried (attempt ${ev.attempt}).`;
        if (ev.type === "withheld") m.withheld = ev.text;
        if (ev.type === "blocked") m.blocked = ev.text;
        if (ev.type === "done") m.done = ev;
        if (ev.type === "analysis" || ev.type === "done") renderPanel();
        paint();
      } });
    m.pending = false; m.errors = st.errors;
    if (!m.answer && !m.gateMsg && !m.withheld && !m.blocked && !st.errors.length && st.done && !st.done.api_called) m.gateMsg = null;
    S.ctrl = null; c.updated = Date.now(); save(); renderAll();
  }
  async function submit() {
    const text = msg.value.trim(); if (!text) return;
    const file = S.file, consent = !!$("#consent", root)?.checked;
    let c = conv();
    if (!c) { c = { id: uid(), title: text.slice(0, 60), created: Date.now(), updated: Date.now(), messages: [] }; S.convos.unshift(c); S.active = c.id; }
    else { S.convos = [c, ...S.convos.filter(x => x !== c)]; }
    const i = c.messages.length;
    c.messages.push({ role: "user", text, image: file ? file.name : null });
    if (file) S.urls.set(c.id + ":" + i, URL.createObjectURL(file));
    c.files = c.files || {}; if (file) { S.files = S.files || new Map(); S.files.set(c.id + ":" + i, { file, consent }); }
    msg.value = ""; autosize(); setFile(null); renderList();
    await run(c, i, file, consent);
  }
  async function retry(botIdx) {
    const c = conv(); if (!c || S.ctrl) return;
    const userIdx = botIdx - 1;
    const f = S.files?.get(c.id + ":" + userIdx);
    if (c.messages[userIdx].image && !f) { toast("The image for this turn is no longer in memory; attach it again to retry.", "bad"); return; }
    c.messages.splice(botIdx + 1);      // retry discards later turns (their context changes)
    await run(c, userIdx, f?.file || null, f?.consent || false);
  }

  const off = status.on(() => updateSend());
  renderAll(); autosize();
  if (matchMedia("(max-width: 1080px)").matches) chat.classList.remove("show-panel");
  return () => { off(); if (S.ctrl) S.ctrl.abort(); S.urls.forEach(u => URL.revokeObjectURL(u)); if (S.fileUrl) URL.revokeObjectURL(S.fileUrl); };
}
