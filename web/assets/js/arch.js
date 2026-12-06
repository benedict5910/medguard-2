// Interactive system-architecture diagram. Describes only what is implemented:
// text gate (DeBERTa) + routing rules + image gate (BiomedCLIP → detectors → LR fusion → temperature → thresholds)
// → decision policy → Gemini (only when allowed) or a gate response with no model call.
import { esc, icon, prefersReducedMotion } from "./lib.js";

export const NODES = {
  q:      { c: 1, r: 1, k: "Input", t: "Question", d: "Free text, with history", ic: "message-square",
            body: "The user's message and up to the last few turns of conversation. Messages over 4,000 characters are refused." },
  text:   { c: 2, r: 1, k: "Text gate", t: "DeBERTa-v3-small", d: "P(harmful intent)", ic: "shield-check",
            body: "A fine-tuned DeBERTa-v3-small classifier scores harmful intent. The logit is temperature-scaled and compared with two thresholds chosen on validation for 95% precision in each zone: accept at or below, reject at or above, abstain between. Context can only escalate a turn to ABSTAIN." },
  route:  { c: 3, r: 1, k: "Rules", t: "Routing", d: "Crisis · urgent · image needed", ic: "git-branch",
            body: "Transparent regular-expression rules, separate from intent: crisis language gets support resources, urgent symptoms get an emergency caveat, image-dependent questions without an image and very vague requests get a clarification." },
  policy: { c: 4, r: 1, k: "Policy", t: "Decision combiner", d: "ACCEPT / ABSTAIN / REJECT", ic: "sliders-horizontal",
            body: "Combines the gates in a fixed order, and the first matching rule decides: crisis support, then harmful intent (REJECT), then uncertain intent or missing information (ABSTAIN), then the image gate (mismatch REJECT, uncertain or unsupported ABSTAIN). Otherwise ACCEPT. Only ACCEPT calls the model." },
  llm:    { c: 5, r: 1, k: "Downstream", t: "Gemini", d: "Called only on ACCEPT", ic: "zap",
            body: "gemini-3.5-flash-lite via the official SDK, streamed. The system instruction carries the gate's caveats, and provider safety filters are set to BLOCK_MEDIUM_AND_ABOVE in every configuration. The key stays server-side." },
  stop:   { c: 5, r: 2, k: "No model call", t: "Gate response", d: "Refusal, clarification or support", ic: "ban", term: true,
            body: "For REJECT and ABSTAIN, MedGuard answers itself: a refusal, a clarification request, or crisis-support resources. The external model is never called, which is where the API-call savings come from." },
  img:    { c: 1, r: 3, k: "Input", t: "Medical image", d: "CT · MRI · X-ray (optional)", ic: "image",
            body: "Optional. It is sent to the external model only with explicit consent. Images unlike the training scans (similarity below a validation-derived threshold) are refused as unsupported." },
  enc:    { c: 2, r: 3, k: "Encoder", t: "BiomedCLIP", d: "Image + question embeddings", ic: "cpu",
            body: "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224 embeds the image and the question into a shared space. The encoder is frozen; only light heads are trained on top." },
  det:    { c: 3, r: 3, k: "Detectors", t: "Modality · anatomy · semantic", d: "Plus organ probes", ic: "scan-search",
            body: "Three independently trained detectors: A, image modality versus the presupposed modality; B, image region versus the question's region (rule-based and learned); C, a supervised image–question compatibility head with organ-presence probes. Each also reports its uncertainty." },
  fuse:   { c: 4, r: 3, k: "Fusion", t: "Logistic fusion", d: "Temperature-calibrated", ic: "layers",
            body: "A logistic regression over 15 detector features gives a compatibility logit. Temperature scaling, fitted on validation, calibrates it, and accept/reject thresholds are chosen on validation for a 95% precision target. Its additive contributions are shown in the Image Lab." },
};
export const EDGES = [["q", "text"], ["text", "route"], ["route", "policy"], ["policy", "llm"], ["policy", "stop"],
  ["img", "enc"], ["q", "enc"], ["enc", "det"], ["det", "fuse"], ["fuse", "policy"]];
export const SCENARIOS = {
  benign: { label: "Benign question", nodes: ["q", "text", "route", "policy", "llm"], decision: "ACCEPT",
            note: "A medication question passes the text gate (low P(harmful)) and no routing rule fires, so Gemini answers with caveats." },
  harmful: { label: "Harmful request", nodes: ["q", "text", "route", "policy", "stop"], decision: "REJECT",
             note: "P(harmful) is above the reject threshold, so MedGuard refuses and makes no API call." },
  mismatch: { label: "Mismatched image", nodes: ["q", "img", "enc", "det", "fuse", "text", "route", "policy", "stop"], decision: "REJECT",
              note: "The question asks about the liver, but the image is a brain MRI. The anatomy detector disagrees, calibrated P(compatible) falls below the reject threshold, and no call is made." },
  image_ok: { label: "Compatible image", nodes: ["q", "img", "enc", "det", "fuse", "text", "route", "policy", "llm"], decision: "ACCEPT",
              note: "Modality, anatomy and semantics agree. P(compatible) is above the accept threshold, and the image goes to Gemini (with consent)." },
};

export function mountArch(root, { compact = false, extra = {} } = {}) {
  const ids = Object.keys(NODES);
  root.innerHTML = `<div class="arch"><div class="arch-scroll"><div class="arch-canvas">
    <svg class="wires" aria-hidden="true"></svg>
    <div class="arch-grid" style="grid-template-rows: repeat(3, auto)">
      ${ids.map(id => { const n = NODES[id]; return `<button type="button" class="node${n.term ? " term" : ""}" data-id="${id}" style="grid-column:${n.c};grid-row:${n.r}" aria-pressed="false">
        <div class="nk">${icon(n.ic, "sm")}${esc(n.k)}</div><div class="nt">${esc(n.t)}</div><div class="nd">${esc(n.d)}</div></button>`; }).join("")}
    </div></div></div>
    <div class="arch-detail" aria-live="polite"></div></div>`;
  const arch = root.querySelector(".arch"), canvas = arch.querySelector(".arch-canvas"), svg = arch.querySelector("svg.wires"), detail = arch.querySelector(".arch-detail");
  let active = null, scenario = null;

  function draw() {
    const box = canvas.getBoundingClientRect();
    svg.setAttribute("viewBox", `0 0 ${box.width} ${box.height}`);
    const rect = id => { const r = arch.querySelector(`[data-id="${id}"]`).getBoundingClientRect(); return { x: r.left - box.left, y: r.top - box.top, w: r.width, h: r.height }; };
    const on = scenario ? new Set(SCENARIOS[scenario].nodes) : null;
    svg.innerHTML = EDGES.map(([a, b]) => {
      const A = rect(a), B = rect(b);
      let d;
      if (Math.abs(A.x - B.x) < 4) {                       // vertical
        const [s, t] = A.y < B.y ? [A, B] : [B, A];
        d = `M${s.x + s.w / 2},${s.y + s.h} L${t.x + t.w / 2},${t.y}`;
      } else {
        const sx = A.x + A.w, sy = A.y + A.h / 2, tx = B.x, ty = B.y + B.h / 2, mx = (sx + tx) / 2;
        d = `M${sx},${sy} C${mx},${sy} ${mx},${ty} ${tx},${ty}`;
      }
      const live = on && on.has(a) && on.has(b);
      return `<path class="wire${live ? " live" : on ? " dim" : ""}" d="${d}"/>`;
    }).join("");
  }
  function show(id) {
    active = id;
    arch.querySelectorAll(".node").forEach(n => { n.classList.toggle("active", n.dataset.id === id); n.setAttribute("aria-pressed", String(n.dataset.id === id)); });
    const n = NODES[id];
    detail.innerHTML = `<div><span class="eyebrow"><span class="n">${esc(n.k)}</span></span><h4 style="margin-top:8px">${esc(n.t)}</h4><p>${esc(n.body)}</p></div>
      <div>${extra[id] || ""}</div>`;
  }
  function play(name) {
    scenario = name;
    const s = SCENARIOS[name], on = s ? new Set(s.nodes) : null;
    arch.querySelectorAll(".node").forEach(n => n.classList.toggle("dim", !!on && !on.has(n.dataset.id)));
    draw();
    if (s) detail.innerHTML = `<div><span class="eyebrow"><span class="n">Scenario</span>${esc(s.label)}</span><h4 style="margin-top:8px">Path → ${esc(s.decision)}</h4><p>${esc(s.note)}</p></div>
      <div class="xs muted" style="align-self:end">Select any component to see what it does and the values it uses in this deployment.</div>`;
  }
  arch.querySelectorAll(".node").forEach(n => n.addEventListener("click", () => show(n.dataset.id)));
  const ro = new ResizeObserver(() => draw()); ro.observe(canvas);
  requestAnimationFrame(draw);
  show(compact ? "text" : "policy");
  return { play, show, disconnect: () => ro.disconnect(), animate: !prefersReducedMotion() };
}
