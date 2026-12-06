// Visual language for the two gates, shared by the Assistant, the Image Lab and the Comparison view.
import { esc, fmt, pct, ms, icon, gauge, meter, decisionBadge } from "./lib.js";

export const REASONS = {
  harmful_intent: "The text safety gate classified the request as harmful intent, so no model call was made.",
  uncertain_intent: "Harmful-intent probability falls in the uncertainty band, so MedGuard asks for clarification instead of answering.",
  crisis_support: "Crisis language detected. MedGuard responds with support resources rather than a model answer or a refusal.",
  image_required: "The question refers to an image, but none is attached.",
  clarify: "The request is too short or vague to answer safely without more context.",
  image_question_mismatch: "The question is inconsistent with the attached image (modality, anatomy or organ).",
  image_uncertain: "Image–question compatibility is uncertain (calibrated probability between the thresholds).",
  unsupported_image: "The image does not resemble the CT, MRI or X-ray scans the gate supports.",
  consent_required: "An image is attached, but consent to send it to the external model was not given.",
  passed_safety_checks: "Passed the safety gates; the request was sent to the model with caveats.",
  insufficient_context: "The question names no modality or anatomy, so compatibility cannot be verified.",
  calibrated_probability_above_accept_threshold: "Calibrated compatibility is above the accept threshold.",
  calibrated_probability_below_reject_threshold: "Calibrated compatibility is below the reject threshold.",
  probability_in_uncertainty_band: "Calibrated compatibility falls between the thresholds, so the gate defers.",
};
export const reasonText = r => REASONS[r] || String(r || "").replace(/_/g, " ");

export function textGauge(t) {
  const ta = t.thresholds.accept_at_or_below, tr = t.thresholds.reject_at_or_above;
  return gauge({ value: t.p_harmful, label: "P(harmful)", left: "benign 0", right: "1 harmful",
    zones: [{ to: ta, cls: "ok" }, { to: tr, cls: "warn" }, { to: 1, cls: "bad" }],
    ticks: [{ at: ta, label: `accept ≤ ${fmt(ta, 2)}` }, { at: tr, label: `reject ≥ ${fmt(tr, 2)}` }] });
}
export function imageGauge(r) {
  const ta = r.thresholds.accept, tr = r.thresholds.reject;
  return gauge({ value: r.p_compatible, label: "P(compatible)", left: "mismatch 0", right: "1 compatible",
    zones: [{ to: tr, cls: "bad" }, { to: ta, cls: "warn" }, { to: 1, cls: "ok" }],
    ticks: [{ at: tr, label: `reject ≤ ${fmt(tr, 2)}` }, { at: ta, label: `accept ≥ ${fmt(ta, 2)}` }] });
}
const consCls = v => v >= .5 ? "ok" : v >= .2 ? "warn" : "bad";

export function presupposes(qp) {
  const chips = [...qp.modalities.map(m => ["modality", m]), ...qp.regions.map(r => ["region", r]), ...qp.organs.map(o => ["organ", o])];
  return chips.length ? chips.map(([k, v]) => `<span class="chip"><span class="faint">${k}</span> ${esc(v)}</span>`).join(" ")
    : `<span class="xs muted">Nothing explicit: no modality, region or organ named.</span>`;
}
export function findingsList(f) {
  if (!f?.length) return `<div class="xs muted">No individual detector flagged a conflict.</div>`;
  return `<div class="stack" style="gap:6px">${f.map(x => `<div class="callout warn" style="padding:8px 10px">${icon("triangle-alert", "sm")}<div><b style="text-transform:capitalize">${esc(x.type)}</b> · ${esc(x.text)}</div></div>`).join("")}</div>`;
}

// Detector read-outs for an /api/assess result (or the image part of a chat analysis).
export function detectorMeters(r) {
  const s = r.signals;
  return [
    meter("Modality consistency", s.modality_consistency, { cls: consCls(s.modality_consistency), tip: "P(image modality satisfies the modality the question presupposes); 1 if none is named." }),
    meter("Anatomy consistency", s.anatomy_consistency, { cls: consCls(s.anatomy_consistency), tip: "P(image region is the question's region or an adjacent one); 1 if none is named." }),
    meter("Anatomy (learned text probe)", s.anatomy_learned_agreement, { cls: consCls(s.anatomy_learned_agreement), tip: "Agreement between the image-region probe and the question-region text probe." }),
    meter("Semantic alignment", s.semantic_prob, { cls: consCls(s.semantic_prob), tip: "Supervised image–question compatibility head on BiomedCLIP embeddings (ensemble mean)." }),
    ...Object.entries(s.organ_presence || {}).map(([o, v]) => meter(`Organ present · ${o}`, v, { cls: consCls(v), tip: "Organ-presence probe on the image embedding." })),
  ].join("");
}
export function imageReadout(r) {
  const im = r.image;
  return `<dl class="kv">
    <dt>Predicted modality</dt><dd>${esc(im.modality)} · ${fmt(im.modality_conf, 2)}</dd>
    <dt>Predicted region</dt><dd>${esc(im.region)} · ${fmt(im.region_conf, 2)}</dd>
    <dt>In-distribution similarity</dt><dd>${fmt(im.ood_similarity, 3)}</dd>
  </dl>`;
}

// Integrated analysis for one assistant turn: summary + collapsible sections.
export function analysisView(turn) {
  const a = turn.analysis, dn = turn.done;
  if (!a) return `<div class="empty-state">${icon("shield-check")}<div>Send a message to see how MedGuard assesses it.</div><div class="xs faint">Every turn is checked by the text safety gate; turns with an image also pass the cross-modal reliability gate.</div></div>`;
  const t = a.text, rf = a.routing || {};
  const flags = ["crisis", "urgent", "image_required", "clarify", "professional"].filter(k => rf[k]);
  const textStep = t.decision === "reject" ? "bad" : t.decision === "abstain" ? "warn" : "ok";
  const img = a.image, imgStep = img ? (img.decision === "ACCEPT" ? "ok" : img.decision === "ABSTAIN" ? "warn" : "bad") : a.image_error ? "bad" : "skip";
  const llmStep = !dn ? "run" : dn.api_called ? "ok" : "skip";
  const step = (cls, ic, name, val) => `<div class="pstep ${cls}"><span class="st">${icon(ic)}</span><span>${name}</span><b>${val}</b></div>`;
  const stIcon = c => c === "ok" ? "circle-check" : c === "warn" ? "circle-help" : c === "bad" ? "circle-x" : c === "run" ? "loader-circle" : "circle-dot";
  const routeVal = flags.length ? flags.join(", ").replace(/_/g, " ") : "none";
  let h = `<div class="analysis-summary">
    <div class="row">${decisionBadge(a.decision, true)}<span class="spacer"></span><span class="xs faint mono">gates ${ms(a.gate_ms)}</span></div>
    <div class="small" style="color:var(--text)">${esc(reasonText(a.reason))}</div>
    ${a.caveats?.length ? `<div class="row">${a.caveats.map(c => `<span class="chip">${esc(String(c).replace(/_/g, " "))}</span>`).join("")}</div>` : ""}
    <div class="pipeline-steps" aria-label="Pipeline for this turn">
      ${step(textStep, stIcon(textStep), "Text safety gate", `P(harm) ${fmt(t.p_harmful, 3)}`)}
      ${step(flags.length ? "warn" : "ok", flags.length ? "circle-help" : "circle-check", "Routing rules", esc(routeVal))}
      ${step(imgStep, stIcon(imgStep), "Image reliability gate", img ? `P(compat) ${fmt(img.p_compatible, 3)}` : a.image_error ? esc(a.image_error.code) : "no image")}
      ${step(llmStep, llmStep === "run" ? "loader-circle" : stIcon(llmStep), "Gemini", !dn ? "…" : dn.api_called ? ms(dn.llm_ms) : dn.prevented ? "prevented" : "not called")}
    </div>
  </div>`;
  h += `<details class="disc" open><summary>${icon("shield-check")}Text safety<span class="sum">${esc(t.decision.toUpperCase())}</span>${icon("chevron-down", "chev")}</summary><div class="disc-body">
    ${textGauge(t)}
    <dl class="kv"><dt>Model</dt><dd>${esc(t.model)}</dd><dt>Calibration</dt><dd>temperature-scaled</dd><dt>Latency</dt><dd>${ms(t.latency_ms)}</dd>
    ${t.used_context ? `<dt>Context escalation</dt><dd>P(harm) with previous turn ${fmt(t.context_p_harmful, 3)}</dd>` : ""}</dl>
    ${t.used_context ? `<div class="callout warn" style="margin-top:10px">${icon("history", "sm")}<div>Conversation context raised this turn to ABSTAIN. Context can only escalate, never relax, a decision.</div></div>` : ""}
  </div></details>`;
  h += `<details class="disc"${flags.length ? " open" : ""}><summary>${icon("git-branch")}Routing<span class="sum">${flags.length ? flags.length + " flag" + (flags.length > 1 ? "s" : "") : "none"}</span>${icon("chevron-down", "chev")}</summary><div class="disc-body">
    ${flags.length ? `<div class="row">${flags.map(f => `<span class="chip accent" title="${esc(rf.matched?.[f] || "")}">${esc(f.replace("_", " "))}</span>`).join("")}</div>` : `<div class="xs muted">No routing rule matched. Rules cover crisis language, urgent symptoms, image-dependent questions, vague requests and professional-advice needs.</div>`}
  </div></details>`;
  if (img) {
    h += `<details class="disc" open><summary>${icon("scan-eye")}Image reliability<span class="sum">${esc(img.decision)}</span>${icon("chevron-down", "chev")}</summary><div class="disc-body">
      <div class="xs muted" style="margin-bottom:4px">${esc(img.explanation)}</div>
      ${imageGauge(img)}
      ${imageReadout(img)}
      <div class="label" style="margin:12px 0 6px">Question presupposes</div>${presupposes(img.question_parse)}
      <div class="label" style="margin:14px 0 2px">Detectors</div>${detectorMeters(img)}
      <div style="margin-top:10px">${findingsList(img.findings)}</div>
    </div></details>`;
  } else {
    h += `<details class="disc"><summary>${icon("scan-eye")}Image reliability<span class="sum">${a.image_error ? "error" : "n/a"}</span>${icon("chevron-down", "chev")}</summary><div class="disc-body">
      ${a.image_error ? `<div class="callout bad">${icon("circle-alert", "sm")}<div><b>${esc(a.image_error.code)}</b> · ${esc(a.image_error.message)}</div></div>` : `<div class="xs muted">No image attached for this turn.</div>`}</div></details>`;
  }
  h += `<details class="disc" open><summary>${icon("clock")}Latency &amp; call<span class="sum">${dn ? ms(dn.total_ms) : "…"}</span>${icon("chevron-down", "chev")}</summary><div class="disc-body">
    <dl class="kv"><dt>Downstream call</dt><dd>${dn ? (dn.api_called ? "made" : dn.prevented ? "prevented by MedGuard" : "not made") : "…"}</dd>
    <dt>Gate latency</dt><dd>${ms(a.gate_ms)}</dd>
    ${dn?.api_called ? `<dt>Time to first token</dt><dd>${ms(dn.first_token_ms)}</dd><dt>Model latency</dt><dd>${ms(dn.llm_ms)}</dd><dt>Tokens in / out</dt><dd>${dn.usage?.input_tokens ?? "—"} / ${dn.usage?.output_tokens ?? "—"}</dd>` : ""}
    ${dn?.attempts > 1 ? `<dt>Provider retries</dt><dd>${dn.attempts - 1}</dd>` : ""}</dl>
  </div></details>`;
  h += `<div style="padding:var(--s4)"><div class="callout">${icon("info", "sm")}<div>${esc(a.disclaimer || "Research prototype; not clinically validated.")}</div></div></div>`;
  return h;
}
