// App shell: hash router, live system status, theme, navigation drawer, keyboard shortcuts.
import { $, $$, icon, esc } from "./lib.js";

const ROUTES = {
  overview: () => import("./pages/overview.js"),
  assistant: () => import("./pages/assistant.js"),
  lab: () => import("./pages/lab.js"),
  compare: () => import("./pages/compare.js"),
  results: () => import("./pages/results.js"),
  methodology: () => import("./pages/methodology.js"),
};
const ORDER = Object.keys(ROUTES);

// ------------------------------------------------------------------ status store
export const status = { health: null, listeners: new Set(),
  get textReady() { return this.health?.text_model_status === "ready"; },
  get imageReady() { return this.health?.model_status === "ready"; },
  get llmReady() { return !!this.health?.llm?.configured; },
  on(fn) { this.listeners.add(fn); fn(this); return () => this.listeners.delete(fn); } };

function setRow(k, cls, label, title) {
  const row = $(`#status [data-k="${k}"]`);
  row.querySelector(".dot").className = "dot " + cls;
  row.querySelector("b").textContent = label;
  row.title = title || "";
}
// The hosted demo stops its server when no requests arrive, so a forgotten tab must go quiet:
// polling pauses when the tab is hidden or nobody has touched the page for 3 minutes.
const IDLE_MS = 180000;
let lastUse = Date.now(), paused = false, at = "";
function seen(e) {
  if (document.hidden) return;
  if (e.type === "pointermove") {   // browsers also send this when the layout shifts under a still cursor
    const p = e.screenX + "," + e.screenY;
    if (p === at) return;
    at = p;
  }
  lastUse = Date.now();
  if (paused) { paused = false; poll(); }
}
for (const e of ["pointerdown", "pointermove", "keydown", "wheel", "focus"]) addEventListener(e, seen, { passive: true, capture: true });
document.addEventListener("visibilitychange", seen);
function nextPoll(ms) {
  setTimeout(() => { if (document.hidden || Date.now() - lastUse > IDLE_MS) paused = true; else poll(); }, ms);
}
async function poll() {
  let h = null;
  try { h = await (await fetch("/api/health", { cache: "no-store" })).json(); } catch { h = null; }
  status.health = h;
  if (!h) {
    for (const k of ["text", "image", "llm"]) setRow(k, "bad", "offline", "The MedGuard server is unreachable.");
  } else {
    const st = (s, err) => s === "ready" ? ["ok", "ready"] : s === "error" ? ["bad", "failed"] : ["loading", "loading"];
    const [tc, tl] = st(h.text_model_status); setRow("text", tc, tl, h.text_error || "DeBERTa-v3-small harmful-intent classifier");
    const [ic, il] = st(h.model_status); setRow("image", ic, il, h.error || "BiomedCLIP + reliability detectors");
    setRow("llm", h.llm?.configured ? "ok" : "warn", h.llm?.configured ? "configured" : "no key",
      h.llm?.configured ? `${h.llm.model} (key held server-side)` : "Set GEMINI_API_KEY in .env; the gates still work without it.");
  }
  $("#topdots").innerHTML = $$("#status .dot").map(d => d.outerHTML).join("");
  status.listeners.forEach(fn => fn(status));
  const settled = h && h.model_status !== "loading" && h.model_status !== "not_started" && h.text_model_status !== "loading" && h.text_model_status !== "not_started";
  nextPoll(settled ? 15000 : 1500);
}

// ------------------------------------------------------------------ router
let current = null, token = 0;
async function route() {
  const name = (location.hash.replace(/^#\/?/, "").split("?")[0] || "overview");
  const key = ROUTES[name] ? name : "overview";
  const my = ++token;
  $$("#nav a").forEach(a => a.setAttribute("aria-current", a.dataset.route === key ? "page" : "false"));
  closeNav();
  try { current?.cleanup?.(); } catch {}
  current = null;
  const view = $("#view");
  let mod;
  try { mod = await ROUTES[key](); }
  catch (e) { view.innerHTML = `<div class="page"><div class="error-state">${icon("circle-alert")}<div><b>Could not load this page.</b><div class="muted" style="margin-top:4px">The MedGuard server may be offline. Start it again, then reload.</div><div class="xs faint mono" style="margin-top:6px">${esc(e.message)}</div><button class="btn sm" style="margin-top:12px" onclick="location.reload()">Reload</button></div></div></div>`; return; }
  if (my !== token) return;
  view.innerHTML = "";
  const root = document.createElement("div");
  root.className = "view-enter";
  view.appendChild(root);
  document.title = `${mod.title} · MedGuard 2.0`;
  current = { cleanup: mod.render(root, { status, navigate }) };
  view.scrollTop = 0; window.scrollTo(0, 0);
  if (document.activeElement && document.activeElement !== document.body && !view.contains(document.activeElement)) view.focus({ preventScroll: true });
}
export function navigate(name) { location.hash = "#/" + name; }

// ------------------------------------------------------------------ chrome
function hydrateIcons(root = document) { $$("[data-icon]", root).forEach(el => { el.outerHTML = icon(el.dataset.icon); }); }
function applyTheme(t) {
  document.documentElement.dataset.theme = t;
  $("#theme-label").textContent = t === "dark" ? "Light" : "Dark";
  try { localStorage.setItem("mg-theme", t); } catch {}
  window.dispatchEvent(new Event("themechange"));
}
function closeNav() { $("#app").classList.remove("nav-open"); $("#menu").setAttribute("aria-expanded", "false"); }

hydrateIcons();
applyTheme(document.documentElement.dataset.theme || "dark");
$("#theme").onclick = () => applyTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
$("#menu").onclick = () => { const open = !$("#app").classList.contains("nav-open"); $("#app").classList.toggle("nav-open", open); $("#menu").setAttribute("aria-expanded", String(open)); };
$("#scrim").onclick = closeNav;
document.addEventListener("keydown", e => {
  if (e.key === "Escape") closeNav();
  const typing = /INPUT|TEXTAREA|SELECT/.test(document.activeElement?.tagName) || document.activeElement?.isContentEditable;
  if (!typing && !e.ctrlKey && !e.metaKey && !e.altKey && /^[1-6]$/.test(e.key)) navigate(ORDER[+e.key - 1]);
});
// A hosted deployment may require a shared demo access code (api/deploy_guard.py). Locally it does not.
let gated = false;
async function accessGate() {
  let st;
  try { st = await (await fetch("/api/auth/status", { cache: "no-store" })).json(); } catch { return true; }
  if (!st.required || st.ok) return true;
  gated = true;
  $("#view").innerHTML = `<div class="page"><div class="panel pad stack" style="max-width:440px;margin:12vh auto 0">
    <div class="row">${icon("lock")}<h2 style="font-size:var(--fs-20)">Demo access</h2></div>
    <p class="muted small">This hosted MedGuard research prototype is limited to invited reviewers. Enter the access code you were given.</p>
    <form id="gate" class="stack"><label class="label" for="code">Access code</label>
      <input class="input" id="code" type="password" autocomplete="current-password" required>
      <div id="gate-err" class="small" role="alert" style="color:var(--bad)"></div>
      <button class="btn primary" type="submit">Continue</button></form>
    <p class="xs faint">Research prototype. Not a diagnostic tool and not clinically validated.</p></div></div>`;
  $("#code").focus();
  $("#gate").onsubmit = async ev => {
    ev.preventDefault();
    const r = await fetch("/api/auth/login", { method: "POST", headers: { "Content-Type": "application/json", "X-MedGuard": "1" },
      body: JSON.stringify({ code: $("#code").value }) }).catch(() => null);
    if (r?.ok) { location.reload(); return; }
    const j = r ? await r.json().catch(() => ({})) : {};
    $("#gate-err").textContent = j.detail?.message || "The server could not be reached.";
  };
  return false;
}
window.addEventListener("hashchange", () => { if (!gated) route(); });
poll();
accessGate().then(ok => { if (ok) route(); });
