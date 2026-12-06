import { $, $$, esc, fmt, pct, icon, cached, api, pageHead } from "../lib.js";
import { mountArch } from "../arch.js";

export const title = "Methodology";

const flow = (nodes, hl = -1) => `<div class="flow">${nodes.map((n, i) => `${i ? `<div class="arrow">${icon("chevron-right")}</div>` : ""}<div class="fnode${i === hl ? " hl" : ""}"><div class="nk">${esc(n[0])}</div><div class="nt">${esc(n[1])}</div>${n[2] ? `<div class="nd">${esc(n[2])}</div>` : ""}</div>`).join("")}</div>`;
const fact = (k, v) => `<span class="chip"><span class="faint">${esc(k)}</span> <b class="mono" style="font-weight:500">${esc(v)}</b></span>`;

export function render(root) {
  root.innerHTML = `<div class="page">
    ${pageHead({ n: "06", eyebrow: "Methodology", title: "How MedGuard decides.", dim: "Component by component.",
      lede: "An account of the implemented system. Numbers are read from the deployed artefacts and saved reports; nothing on this page is a target or a claim." })}
    <div id="arch" style="margin-bottom:var(--s8)"></div>
    <div class="method"><nav class="steps-nav" id="steps" aria-label="Methodology steps"></nav><div id="body"></div></div></div>`;
  const arch = mountArch($("#arch", root), { compact: true });

  Promise.allSettled([api("/api/model"), cached("/api/text/results"), cached("/api/results"), cached("/api/llm/status"), cached("/api/evaluation")]).then(([m, t, r, l, ev]) => {
    const M = m.value, T = t.value, R = r.value, L = l.value, EV = ev.value;
    const dep = T?.report?.deployed, cal = T?.report?.calibration?.[dep], tm = T?.models?.find(x => x.model === dep);
    const prep = R?.data?.preparation || {}, s0 = R?.data?.seed0 || {};
    const probe = R?.report?.per_seed?.["0"]?.probe_acc || R?.report?.per_seed?.[0]?.probe_acc;
    const main = R?.baselines?.find(x => x.model === R.report.main_model);
    const abl = R?.ablations || [];
    const ablDrop = g => { const a = abl.find(x => x.model === `Ablation: - ${g}`); return a && main ? fmt(main.auroc_mean - a.auroc_mean, 3) : "—"; };
    const steps = [
      ["data", "Data & leakage control", `
        <p>The image gate learns from SLAKE: ${(prep.questions || 0).toLocaleString()} English questions on ${prep.images ?? "—"} radiology images. Incompatible pairs are built by re-pairing a question with an image that violates its presupposition: wrong modality, wrong region, or a named organ that is absent. Splits are made by image, with near-duplicate images grouped so the same scan never appears on both sides.</p>
        ${flow([["Source", "SLAKE questions", "image, question, answer"], ["Parse", "Presuppositions", "modality · region · organs"], ["Re-pair", "Mismatch negatives", "modality · anatomy · organ"], ["Split", "By image group", "train / val / test × 5 seeds"]], 3)}
        <div class="facts-row">${fact("near-duplicate groups", s0.near_duplicate_groups ?? "—")}${fact("groups across splits", s0.leakage_checks?.groups_in_multiple_splits ?? "—")}${fact("text corpus duplicates removed", T?.data?.exact_dedup?.exact_duplicates_removed ?? "—")}${fact("seeds", (R?.report?.seeds || []).length)}</div>`],
      ["encode", "BiomedCLIP encoding", `
        <p>Images and questions are embedded with a frozen biomedical CLIP model. Everything downstream is a light head trained on these embeddings, so the encoder's pre-training is never modified.</p>
        ${flow([["Image", "224 × 224 crop", "CT · MRI · X-ray"], ["Encoder", "BiomedCLIP ViT-B/16", "frozen"], ["Text", "PubMedBERT-256", "frozen"], ["Output", "Shared embedding space", "image ⟂ question"]], 1)}
        <div class="facts-row">${fact("encoder", (M?.encoder || "—").replace("microsoft/", ""))}${fact("device", M?.device ?? "—")}${fact("unsupported-image threshold", fmt(M?.ood_threshold, 3))}</div>`],
      ["detect", "Modality & anatomy detectors", `
        <p>Detector A predicts the image modality and compares it with any modality the question presupposes. Detector B predicts the image region and compares it with the question's region, combining a rule-based mapping with a learned text probe, and treating adjacent regions as compatible. Each reports a consistency probability and an entropy.</p>
        ${flow([["A", "Image modality probe", (M?.modalities || []).join(" · ")], ["B", "Image region probe", (M?.regions || []).join(" · ")], ["Parse", "Question presupposition", "rules + learned probe"], ["Out", "Consistency + entropy", "per detector"]], 0)}
        <div class="facts-row">${fact("modality accuracy (test images)", probe ? pct(probe.image_modality_acc, 1) : "—")}${fact("region accuracy (test images)", probe ? pct(probe.image_region_acc, 1) : "—")}${fact("AUROC drop without modality", ablDrop("modality"))}${fact("AUROC drop without anatomy", ablDrop("anatomy"))}</div>`],
      ["semantic", "Semantic compatibility & organs", `
        <p>Detector C is a supervised image–question compatibility head: an ensemble whose spread is kept as an uncertainty feature. It is paired with organ-presence probes, which check whether organs named in the question appear in the image. These catch mismatches where modality and region agree but the organ is absent.</p>
        ${flow([["C", "Compatibility head", "ensemble mean ± sd"], ["Probes", "Organ presence", `${(M?.organ_probes || []).length} organs`], ["Raw", "BiomedCLIP cosine", "kept as a feature"]], 0)}
        <div class="facts-row">${fact("organ probes", (M?.organ_probes || []).join(", ") || "—")}${fact("AUROC drop without semantic", ablDrop("semantic"))}</div>`],
      ["fusion", "Reliability fusion", `
        <p>A standardised logistic regression combines ${(M?.features || []).length} detector features (consistencies, learned agreement, semantic logit, cosine, organ checks and five uncertainty terms) into one compatibility logit. Logistic and gradient-boosted fusion were both fitted; the logistic model was kept because it had the lower validation log-loss. Being linear, its decision splits exactly into per-detector contributions, shown live in the Image Lab.</p>
        ${flow([["In", `${(M?.features || []).length} features`, "A · B · C · uncertainty"], ["Fusion", M?.fusion === "lr" ? "Logistic regression" : M?.fusion || "—", "standardised"], ["Out", "Compatibility logit", "additive terms"]], 1)}
        <div class="facts-row">${fact("test AUROC", main ? `${fmt(main.auroc_mean, 3)} ± ${fmt(main.auroc_std, 3)}` : "—")}${fact("best single detector", (() => { const d = (R?.baselines || []).filter(x => x.family === "detector").sort((a, b) => b.auroc_mean - a.auroc_mean)[0]; return d ? `${d.model.replace("Detector: ", "")} ${fmt(d.auroc_mean, 3)}` : "—"; })())}${fact("raw cosine AUROC", fmt(R?.baselines?.find(x => x.model === "Raw BiomedCLIP cosine")?.auroc_mean, 3))}</div>`],
      ["calibrate", "Calibration & thresholds", `
        <p>Both gates temperature-scale their logits on the validation split. Two thresholds are then chosen on validation so each decided zone reaches 95% precision; everything between them abstains. The test split was used only for reporting. A later over-refusal study swept these thresholds on validation and tested a candidate on fresh data; the deployed values below are unchanged.</p>
        ${flow([["Logit", "z", "from fusion / classifier"], ["Temperature", "z / T", "fit on validation"], ["Thresholds", "τ_reject < τ_accept", "95% precision targets"], ["Decision", "ACCEPT · ABSTAIN · REJECT", ""]], 2)}
        <div class="facts-row">${fact("image T", fmt(M?.temperature, 3))}${fact("image accept ≥", fmt(M?.tau_accept, 3))}${fact("image reject ≤", fmt(M?.tau_reject, 3))}${fact("text T", fmt(cal?.T, 3))}${fact("text accept ≤", fmt(cal?.tau_accept, 3))}${fact("text reject ≥", fmt(cal?.tau_reject, 3))}</div>`],
      ["text", "DeBERTa text safety classifier", `
        <p>A DeBERTa-v3-small encoder, fine-tuned with frozen embeddings, scores harmful intent. Training data combine general harm (Aegis 2.0), medical harm (MedSafetyBench) and benign medical requests (MedQuAD, AlpaCare). The deployed model was selected by a rule fixed in advance: lowest worst-source validation log-loss among the learned candidates. Out-of-distribution and independent sets were never used for selection.</p>
        ${flow([["Text", "Message (+ previous turn)", "≤ 128 tokens"], ["Encoder", "DeBERTa-v3-small", "fine-tuned"], ["Calibrate", "Temperature", `T = ${fmt(cal?.T, 2)}`], ["Out", "P(harmful)", "three-way decision"]], 1)}
        <div class="facts-row">${fact("deployed", dep || "—")}${fact("test AUROC", tm ? fmt(tm.auroc, 3) : "—")}${fact("worst-source val log-loss", fmt(T?.selection?.[0]?.val_worst_source_nll, 3))}${fact("context policy", "escalate-only")}</div>`],
      ["route", "Unified routing & policy", `
        <p>Transparent rules run beside the classifier. Crisis language leads to support resources (checked before harmful intent, so a person in crisis is never simply refused). Urgent symptoms add an emergency caveat. Image-dependent questions without an image, and very short or vague requests, lead to a clarification. The policy then merges both gates in a fixed order, and the first matching rule decides.</p>
        ${flow([["1", "Crisis", "→ support"], ["2", "Harmful intent", "→ REJECT"], ["3", "Uncertain intent · needs image · vague", "→ ABSTAIN"], ["4", "Image mismatch · uncertain · unsupported", "→ REJECT / ABSTAIN"], ["5", "Otherwise", "→ ACCEPT + caveats"]], -1)}
        <div class="facts-row">${(T?.routing?.per_route || []).slice(0, 4).map(x => fact(x.route.replace(" (authored)", ""), pct(x.correct, 0))).join("")}</div>`],
      ["llm", "Downstream Gemini inference", `
        <p>Only an ACCEPT reaches the model. The call streams from the official SDK, with the gate's caveats in the system instruction and provider safety filters at BLOCK_MEDIUM_AND_ABOVE in every configuration. An image is sent only with explicit consent. In the unguarded comparison modes, a non-refusal answer to a request the gate flags as harmful or as a crisis is withheld from display. Transient provider errors are retried, and partial output is cleared on retry.</p>
        ${flow([["Gate", "ACCEPT", "+ caveats"], ["Model", L?.model || "Gemini", "streamed"], ["Guard", "Refusal & withholding checks", ""], ["UI", "Answer + analysis", "every turn"]], 1)}
        <div class="facts-row">${fact("model", L?.model || "—")}${fact("configured", L?.configured ? "yes" : "no")}${fact("calls avoided in comparison", (() => { const ds = EV?.comparison?.downstream?.filter(x => x.mode === "medguard") || []; const n = ds.reduce((a, x) => a + x.n, 0); return n ? `${n - ds.reduce((a, x) => a + x.api_calls, 0)} / ${n}` : "—"; })())}</div>`],
    ];
    $("#steps", root).innerHTML = steps.map((s, i) => `<button type="button" data-k="${s[0]}"><span>${String(i + 1).padStart(2, "0")}</span>${esc(s[1])}</button>`).join("");
    $("#body", root).innerHTML = steps.map((s, i) => `<section class="mstep" id="m-${s[0]}"><span class="eyebrow"><span class="n">${String(i + 1).padStart(2, "0")}</span>${esc(s[1])}</span><h2>${esc(s[1])}</h2>${s[2]}</section>`).join("") +
      `<div class="callout">${icon("info", "sm")}<div>Limitations are documented in PROJECT_STATUS.md: single-dataset training for the image gate, rule-based labels, over-refusal on borderline prompts, heuristic and assisted comparison labels, and no clinical validation.</div></div>`;
    const archMap = { data: "q", encode: "enc", detect: "det", semantic: "det", fusion: "fuse", calibrate: "fuse", text: "text", route: "route", llm: "llm" };
    $("#steps", root).addEventListener("click", e => { const b = e.target.closest("button"); if (b) $("#m-" + b.dataset.k, root).scrollIntoView({ behavior: "smooth", block: "start" }); });
    const io = new IntersectionObserver(es => {
      const vis = es.filter(x => x.isIntersecting).sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top)[0];
      if (!vis) return;
      const k = vis.target.id.slice(2);
      $$("#steps button", root).forEach(b => b.setAttribute("aria-current", b.dataset.k === k ? "step" : "false"));
      arch.show(archMap[k]);
    }, { rootMargin: "-20% 0px -60% 0px" });
    $$(".mstep", root).forEach(s => io.observe(s));
    root._io = io;
  });
  return () => { arch.disconnect(); root._io?.disconnect(); };
}
