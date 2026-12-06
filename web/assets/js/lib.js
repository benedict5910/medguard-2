// Shared helpers: escaping, formatting, icons, API access, SSE parsing, safe markdown, tooltip, toasts.
import { ICONS } from "./icons.js";

export const $ = (s, root = document) => root.querySelector(s);
export const $$ = (s, root = document) => [...root.querySelectorAll(s)];
export const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const ok = x => x !== null && x !== undefined && !Number.isNaN(Number(x));
export const fmt = (x, d = 3) => ok(x) ? Number(x).toFixed(d) : "—";
export const pct = (x, d = 1) => ok(x) ? (100 * x).toFixed(d) + "%" : "—";
export const ms = x => ok(x) ? (x >= 1000 ? (x / 1000).toFixed(2) + " s" : Math.round(x) + " ms") : "—";
export const clamp = (v, a = 0, b = 1) => Math.max(a, Math.min(b, v));
export const prefersReducedMotion = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

export function icon(name, cls = "") {
  const body = ICONS[name] || ICONS["circle-dot"];
  return `<svg class="icon ${cls}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${body}</svg>`;
}

export const DECISION_ICON = { ACCEPT: "circle-check", ABSTAIN: "circle-help", REJECT: "circle-x" };
export const DECISION_WORD = { ACCEPT: "Accept", ABSTAIN: "Abstain", REJECT: "Reject" };
export function decisionBadge(d, lg = false) {
  const D = String(d || "").toUpperCase();
  if (!DECISION_ICON[D]) return `<span class="decision NEUTRAL${lg ? " lg" : ""}">${esc(D || "—")}</span>`;
  return `<span class="decision ${D}${lg ? " lg" : ""}" title="${DECISION_WORD[D]}">${icon(DECISION_ICON[D])}${D}</span>`;
}

// ------------------------------------------------------------------ API
export class ApiError extends Error {
  constructor(code, message, status, details = {}) { super(message); this.code = code; this.status = status; this.details = details; }
}
const FRIENDLY = {
  model_not_ready: "The image reliability gate is still loading. Try again in a few seconds.",
  text_model_not_ready: "The text safety model is still loading. Try again in a few seconds.",
};
export async function apiError(r) {
  let d;
  try { const j = await r.json(); d = j.detail || j; } catch { d = { code: "http_" + r.status, message: r.statusText || "Request failed" }; }
  if (typeof d === "string") d = { code: "http_" + r.status, message: d };
  const message = d.message || FRIENDLY[d.code] || d.error || "Request failed";
  return new ApiError(d.code || "http_" + r.status, FRIENDLY[d.code] && !d.message ? FRIENDLY[d.code] : message, r.status, d);
}
// POSTs carry a header other sites cannot set without CORS, so a hosted demo's session cookie
// cannot be used by a cross-site form (see api/deploy_guard.py).
const withOrigin = (opts = {}) => (opts.method || "GET").toUpperCase() === "POST"
  ? { ...opts, headers: { ...(opts.headers || {}), "X-MedGuard": "1" } } : opts;
function authExpired(e) { if (e?.code === "auth_required") location.reload(); return e; }
export async function api(path, opts = {}) {
  let r;
  try { r = await fetch(path, withOrigin(opts)); }
  catch (e) {
    if (e.name === "AbortError") throw e;
    throw new ApiError("network_error", "The MedGuard server is unreachable. Is it still running?", 0);
  }
  if (!r.ok) throw authExpired(await apiError(r));
  return r.json();
}
const cache = new Map();
export function cached(path) {          // result artefacts never change while the app runs
  if (!cache.has(path)) cache.set(path, api(path).catch(e => { cache.delete(path); throw e; }));
  return cache.get(path);
}

export async function* sse(resp) {
  const reader = resp.body.getReader(), dec = new TextDecoder();
  let buf = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let i;
    while ((i = buf.indexOf("\n\n")) >= 0) {
      const chunk = buf.slice(0, i); buf = buf.slice(i + 2);
      if (chunk.startsWith("data: ")) { try { yield JSON.parse(chunk.slice(6)); } catch { /* ignore malformed */ } }
    }
  }
}

// Stream one /api/chat turn. onEvent receives every event; resolves with the collected state.
export async function streamTurn({ message, history = [], mode = "medguard", consent = false, image = null, signal, onEvent }) {
  const fd = new FormData();
  fd.append("message", message); fd.append("history", JSON.stringify(history)); fd.append("mode", mode);
  fd.append("consent", consent ? "true" : "false"); if (image) fd.append("image", image);
  const st = { analysis: null, answer: "", gateMsg: null, withheld: null, blocked: null, errors: [], done: null, resets: 0 };
  let r;
  try { r = await fetch("/api/chat", withOrigin({ method: "POST", body: fd, signal })); }
  catch (e) {
    if (e.name === "AbortError") { st.errors.push({ code: "cancelled", message: "Stopped." }); onEvent?.({ type: "cancelled" }, st); return st; }
    st.errors.push({ code: "network_error", message: "The MedGuard server is unreachable." }); onEvent?.({ type: "error" }, st); return st;
  }
  if (!r.ok) { const e = authExpired(await apiError(r)); st.errors.push({ code: e.code, message: e.message }); onEvent?.({ type: "error" }, st); return st; }
  try {
    for await (const ev of sse(r)) {
      if (ev.type === "analysis") st.analysis = ev;
      else if (ev.type === "delta") st.answer += ev.text;
      else if (ev.type === "reset") { st.answer = ""; st.resets++; }
      else if (ev.type === "message") st.gateMsg = ev.text;
      else if (ev.type === "withheld") st.withheld = ev;
      else if (ev.type === "blocked") st.blocked = ev;
      else if (ev.type === "error") st.errors.push(ev);
      else if (ev.type === "done") st.done = ev;
      onEvent?.(ev, st);
    }
  } catch (e) {
    st.errors.push(e.name === "AbortError" ? { code: "cancelled", message: "Stopped." } : { code: "stream_error", message: String(e.message || e) });
    onEvent?.({ type: "error" }, st);
  }
  return st;
}

// ------------------------------------------------------------------ safe markdown (escape first)
export function md(t) {
  const inline = s => s.replace(/`([^`]+)`/g, "<code>$1</code>").replace(/\*\*(.+?)\*\*/g, "<b>$1</b>")
    .replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<i>$2</i>");
  const lines = esc(t).split("\n");
  let html = "", list = null;
  const close = () => { if (list) { html += `</${list}>`; list = null; } };
  for (const l of lines) {
    const ul = l.match(/^\s*[-*•]\s+(.*)/), ol = l.match(/^\s*\d+[.)]\s+(.*)/);
    if (ul || ol) {
      const want = ul ? "ul" : "ol";
      if (list !== want) { close(); html += `<${want}>`; list = want; }
      html += `<li>${inline((ul || ol)[1])}</li>`; continue;
    }
    close();
    const h = l.match(/^\s*#{1,6}\s+(.*)/);
    if (h) html += `<h4>${inline(h[1])}</h4>`;
    else if (/^\s*(---|\*\*\*)\s*$/.test(l)) html += "";
    else if (l.trim()) html += `<p>${inline(l)}</p>`;
  }
  close();
  return html;
}

// ------------------------------------------------------------------ tooltip (data-tip, keyboard + pointer)
const tip = document.createElement("div");
tip.className = "tooltip"; tip.setAttribute("role", "tooltip");
document.body.appendChild(tip);
function placeTip(x, y) {
  const r = tip.getBoundingClientRect();
  let left = x + 14, top = y + 14;
  if (left + r.width > innerWidth - 8) left = x - r.width - 14;
  if (top + r.height > innerHeight - 8) top = y - r.height - 14;
  tip.style.left = Math.max(8, left) + "px"; tip.style.top = Math.max(8, top) + "px";
}
export function showTip(html, x, y) { tip.innerHTML = html; tip.classList.add("show"); placeTip(x, y); }
export function hideTip() { tip.classList.remove("show"); }
document.addEventListener("pointermove", e => {
  const t = e.target.closest?.("[data-tip]");
  if (t) showTip(t.dataset.tip, e.clientX, e.clientY); else if (!e.target.closest?.("[data-tip-live]")) hideTip();
});
document.addEventListener("focusin", e => {
  const t = e.target.closest?.("[data-tip]");
  if (t) { const r = t.getBoundingClientRect(); showTip(t.dataset.tip, r.left + r.width / 2, r.bottom); }
});
document.addEventListener("focusout", hideTip);
document.addEventListener("scroll", hideTip, true);

// ------------------------------------------------------------------ toasts
let toastBox;
export function toast(text, kind = "") {
  toastBox = toastBox || Object.assign(document.body.appendChild(document.createElement("div")), { className: "toasts" });
  toastBox.setAttribute("aria-live", "polite");
  const t = document.createElement("div");
  t.className = "toast " + kind;
  t.innerHTML = icon(kind === "bad" ? "circle-alert" : kind === "ok" ? "circle-check" : "info") + `<div>${esc(text)}</div>`;
  toastBox.appendChild(t);
  setTimeout(() => { t.style.opacity = "0"; t.style.transition = "opacity .3s"; setTimeout(() => t.remove(), 320); }, 4200);
}

export function errorBlock(e, title = "Something went wrong") {
  const code = e?.code ? `<span class="tag">${esc(e.code)}</span>` : "";
  return `<div class="error-state" role="alert">${icon("circle-alert")}<div><b>${esc(title)}</b> ${code}<div class="muted" style="margin-top:4px">${esc(e?.message || e)}</div></div></div>`;
}
export const skeleton = (h = 14, w = "100%") => `<div class="skeleton" style="height:${h}px;width:${w}"></div>`;

export function pageHead({ n, eyebrow, title, dim = "", lede = "", actions = "" }) {
  return `<header class="page-head"><div><span class="eyebrow"><span class="n">${esc(n)}</span>${esc(eyebrow)}</span>
    <h1>${esc(title)}${dim ? ` <span class="dim">${esc(dim)}</span>` : ""}</h1>${lede ? `<p>${lede}</p>` : ""}</div>
    ${actions ? `<div class="actions">${actions}</div>` : ""}</header>`;
}

// Threshold gauge. zones: [{to, cls}] left→right on [0,1]; ticks: [{at, label}].
export function gauge({ value, zones, ticks = [], label = "", left = "0", right = "1" }) {
  let from = 0;
  const zs = zones.map(z => { const w = Math.max(0, z.to - from); from = z.to; return `<div class="zone ${z.cls}" style="width:${100 * w}%"></div>`; }).join("");
  // Anchor each label so neighbours never overlap: a tick close to its left
  // neighbour hangs right, one close to its right neighbour hangs left, and
  // labels near the edges hang inward.
  const sorted = [...ticks].map(t => ({ ...t, at: clamp(t.at) })).sort((a, b) => a.at - b.at);
  const anchor = (x, prev, next) => {
    if (next !== undefined && next - x < .3) return "translateX(-100%)";
    if (prev !== undefined && x - prev < .3) return "translateX(0)";
    return x > .8 ? "translateX(-100%)" : x < .2 ? "translateX(0)" : "translateX(-50%)";
  };
  const tk = sorted.map((t, i) => `<div class="tick" style="left:${100 * t.at}%"><span style="transform:${anchor(t.at, sorted[i - 1]?.at, sorted[i + 1]?.at)}">${esc(t.label)}</span></div>`).join("");
  const v = clamp(Number(value) || 0);
  const nAnchor = v > .8 ? "translateX(-100%)" : v < .2 ? "translateX(0)" : "translateX(-50%)";
  return `<div class="gauge" role="img" aria-label="${esc(label)}: ${fmt(value)}">${tk}<div class="bar">${zs}</div>
    <div class="needle" style="left:${100 * v}%"><span style="transform:${nAnchor}">${esc(label)} ${fmt(value, 3)}</span></div>
    <div class="ends"><span${v < .35 ? ' class="hide"' : ""}>${left}</span><span${v > .65 ? ' class="hide"' : ""}>${right}</span></div></div>`;
}
export function meter(name, v, { cls = "", tip = "", digits = 2 } = {}) {
  if (v === null || v === undefined) return "";
  return `<div class="meter"${tip ? ` data-tip="${esc(tip)}"` : ""}><span class="name">${esc(name)}</span>
    <div class="track"><div class="fill ${cls}" style="width:${100 * clamp(v)}%"></div></div><span class="val">${fmt(v, digits)}</span></div>`;
}
