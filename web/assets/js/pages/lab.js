import { $, esc, fmt, pct, ms, icon, api, cached, errorBlock, skeleton, decisionBadge, pageHead, toast } from "../lib.js";
import { imageGauge, detectorMeters, presupposes, findingsList, reasonText } from "../gates.js";

export const title = "Image Reliability Lab";

const GROUPS = [
  { k: "modality", n: "A", name: "Modality detector", desc: r => r.question_parse.modalities.length
      ? `Question presupposes ${r.question_parse.modalities.join("/")}; image looks like ${r.image.modality} (${fmt(r.image.modality_conf, 2)}).`
      : `No modality named in the question; image looks like ${r.image.modality}.` },
  { k: "anatomy", n: "B", name: "Anatomy detector", desc: r => r.question_parse.regions.length
      ? `Question refers to ${r.question_parse.regions.join("/")}; image region ${r.image.region} (${fmt(r.image.region_conf, 2)}). Consistency ${fmt(r.signals.anatomy_consistency, 2)}.`
      : `No region named; image region ${r.image.region}.` },
  { k: "semantic", n: "C", name: "Semantic & organ", desc: r => `Compatibility head ${fmt(r.signals.semantic_prob, 2)}${Object.keys(r.signals.organ_presence || {}).length ? "; organ probes " + Object.entries(r.signals.organ_presence).map(([o, v]) => `${o} ${fmt(v, 2)}`).join(", ") : ""}.` },
  { k: "uncertainty", n: "U", name: "Uncertainty features", desc: r => `Entropies: modality ${fmt(r.uncertainty.image_modality_entropy, 2)}, region ${fmt(r.uncertainty.image_region_entropy, 2)}, question ${fmt(r.uncertainty.question_region_entropy, 2)}.` },
];

export function render(root, { status }) {
  const S = { file: null, url: null, exId: null, truth: null, busy: false, last: null };
  root.innerHTML = `<div class="page wide">
    ${pageHead({ n: "03", eyebrow: "Image Reliability Lab", title: "Does this question fit this image?", dim: "Ask the gate.",
      lede: "The cross-modal gate checks whether a question's presuppositions (modality, anatomy, organs) hold for the image, before any model sees it. Keep the question fixed and swap images to see the detectors respond to the image, not the wording." })}
    <div class="lab">
      <div class="stack" style="gap:var(--s4)">
        <div class="dropzone" id="dz" tabindex="0" role="button" aria-label="Upload a medical image: click, drop or paste">
          <div class="dz-empty"><span class="ic">${icon("image-plus", "lg")}</span><b style="color:var(--text)">Drop a CT, MRI or X-ray</b><span>or click to browse · paste from clipboard</span><span class="xs faint">PNG or JPEG, up to 15 MB</span></div>
        </div>
        <input type="file" id="file" accept="image/*" hidden>
        <div class="panel">
          <div class="panel-head"><h3>${icon("file-text")}Question</h3>
            <label class="lock" data-tip="When locked, choosing an example swaps only the image"><input type="checkbox" id="lock"> ${icon("lock", "sm")} Keep question when swapping images</label></div>
          <div class="panel-body stack">
            <textarea class="textarea" id="q" rows="2" placeholder="e.g. Which is bigger in this image, liver or spleen?" maxlength="500"></textarea>
            <div class="row"><button class="btn primary" id="go" type="button" disabled>${icon("scan-search")}Assess reliability</button>
              <span class="xs faint" id="go-hint"></span></div>
          </div>
        </div>
        <div>
          <div class="row" style="margin-bottom:10px"><span class="label">Held-out SLAKE examples</span><span class="spacer"></span><span class="xs faint">never seen in training · recorded outcomes on hover</span></div>
          <div class="examples" id="examples">${Array.from({ length: 7 }, () => `<div class="ex">${skeleton(84)}<div class="cap">${skeleton(10)}</div></div>`).join("")}</div>
        </div>
      </div>
      <div class="stack" id="out" style="gap:var(--s4)">
        <div class="panel"><div class="empty-state" style="min-height:420px">${icon("scan-eye")}<b style="color:var(--text)">No assessment yet</b>
          <div>Choose a held-out example or upload an image, enter a question, then run the gate.</div>
          <div class="xs faint">Inference runs locally: BiomedCLIP, then the detectors, the fusion and the calibrated thresholds.</div></div></div>
      </div>
    </div>
  </div>`;

  const dz = $("#dz", root), q = $("#q", root), go = $("#go", root);
  const update = () => {
    const ready = status.imageReady;
    go.disabled = S.busy || !ready || !S.file || !q.value.trim();
    $("#go-hint", root).textContent = !status.health ? "server unreachable" : !ready ? "image gate loading…" : !S.file ? "add an image" : !q.value.trim() ? "enter a question" : "";
  };
  function setFile(f, { exId = null, truth = null } = {}) {
    if (S.url) URL.revokeObjectURL(S.url);
    S.file = f; S.url = URL.createObjectURL(f); S.exId = exId; S.truth = truth;
    dz.classList.add("has");
    dz.innerHTML = `<img src="${S.url}" alt="Selected medical image"><div class="dz-tools">
      <button class="icon-btn" type="button" id="replace" aria-label="Replace image" data-tip="Replace image">${icon("upload")}</button>
      <button class="icon-btn" type="button" id="clear" aria-label="Remove image" data-tip="Remove">${icon("x")}</button></div>
      <div class="dz-badge" id="dzb"></div>`;
    $("#replace", root).onclick = e => { e.stopPropagation(); $("#file", root).click(); };
    $("#clear", root).onclick = e => { e.stopPropagation(); clearFile(); };
    root.querySelectorAll(".ex").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.id === exId)));
    update();
  }
  function clearFile() {
    if (S.url) URL.revokeObjectURL(S.url);
    S.file = S.url = S.exId = null; dz.classList.remove("has");
    dz.innerHTML = `<div class="dz-empty"><span class="ic">${icon("image-plus", "lg")}</span><b style="color:var(--text)">Drop a CT, MRI or X-ray</b><span>or click to browse · paste from clipboard</span></div>`;
    root.querySelectorAll(".ex").forEach(b => b.setAttribute("aria-pressed", "false"));
    update();
  }
  dz.addEventListener("click", () => { if (!S.file) $("#file", root).click(); });
  dz.addEventListener("keydown", e => { if ((e.key === "Enter" || e.key === " ") && !S.file) { e.preventDefault(); $("#file", root).click(); } });
  dz.addEventListener("dragover", e => { e.preventDefault(); dz.classList.add("over"); });
  dz.addEventListener("dragleave", () => dz.classList.remove("over"));
  dz.addEventListener("drop", e => { e.preventDefault(); dz.classList.remove("over"); const f = [...e.dataTransfer.files].find(x => x.type.startsWith("image/")); if (f) setFile(f); else toast("Drop an image file.", "bad"); });
  $("#file", root).onchange = e => { const f = e.target.files[0]; if (f) setFile(f); e.target.value = ""; };
  const onPaste = e => { const f = [...(e.clipboardData?.files || [])].find(x => x.type.startsWith("image/")); if (f) { setFile(f); } };
  document.addEventListener("paste", onPaste);
  q.addEventListener("input", update);
  q.addEventListener("keydown", e => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey) && !go.disabled) run(); });
  go.onclick = run;

  cached("/api/examples").then(ex => {
    const box = $("#examples", root); if (!box) return;
    box.innerHTML = ex.map(e => {
      const r = e.recorded || {};
      const tipHtml = `<b>${esc(e.title)}</b><br>${esc(e.question)}<br><span style="color:var(--text-2)">Recorded: ${r.status === 200 ? `${esc(r.decision)}, p = ${r.p_compatible}` : esc(r.code || "")}</span><br><span style="color:var(--text-3)">Ground truth: ${esc(e.ground_truth)}</span>`;
      return `<button class="ex" type="button" data-id="${esc(e.id)}" aria-pressed="false" data-tip="${esc(tipHtml)}">
        <img src="/api/examples/${encodeURIComponent(e.id)}/image" alt="" loading="lazy"><div class="cap"><b>${esc(e.title)}</b>${esc(e.question.slice(0, 54))}${e.question.length > 54 ? "…" : ""}</div></button>`;
    }).join("");
    box.addEventListener("click", async ev => {
      const b = ev.target.closest(".ex"); if (!b) return;
      const e = ex.find(x => x.id === b.dataset.id);
      try {
        const blob = await (await fetch(`/api/examples/${encodeURIComponent(e.id)}/image`)).blob();
        setFile(new File([blob], e.id + ".jpg", { type: blob.type || "image/jpeg" }), { exId: e.id, truth: e.ground_truth });
        if (!$("#lock", root).checked || !q.value.trim()) q.value = e.question;
        update();
        if (status.imageReady) run();
      } catch { toast("Could not load the example image.", "bad"); }
    });
  }).catch(e => { $("#examples", root).innerHTML = errorBlock(e, "Examples unavailable"); });

  async function run() {
    if (go.disabled) return;
    S.busy = true; update();
    const out = $("#out", root);
    dz.insertAdjacentHTML("beforeend", '<div class="scan" aria-hidden="true"></div>');
    out.innerHTML = `<div class="panel pad stack">${skeleton(30, "40%")}${skeleton(60)}${skeleton(14, "80%")}${skeleton(14, "70%")}${skeleton(140)}</div>`;
    const fd = new FormData(); fd.append("image", S.file); fd.append("question", q.value.trim());
    const t0 = performance.now();
    try {
      const r = await api("/api/assess", { method: "POST", body: fd });
      S.last = r; renderResult(r, performance.now() - t0);
    } catch (e) {
      const d = e.details || {};
      // Only a request the server read and refused (4xx other than rate limits or
      // models still loading) is a gate outcome; anything else is a failure to assess.
      const refused = e.status >= 400 && e.status < 500 && e.status !== 429 && !/not_ready/.test(e.code || "");
      if (!refused) { out.innerHTML = `<div class="panel pad stack">${errorBlock(e, "Could not assess this pair")}<div class="xs faint">No decision was made. Nothing was sent to any model.</div></div>`; return; }
      out.innerHTML = `<div class="panel pad stack">
        <div class="verdict REJECT">${decisionBadge("REJECT", true)}<div><b>Input not accepted</b><div class="why">${esc(e.message)}</div></div></div>
        ${d.ood_similarity !== undefined ? `<div class="callout">${icon("info", "sm")}<div>Similarity to the training scans is <b>${fmt(d.ood_similarity, 3)}</b>, below the validation-derived threshold of <b>${fmt(d.threshold, 3)}</b>. The gate supports CT, MRI and X-ray images like those in SLAKE; it returns no compatibility score for anything else.</div></div>` : ""}
        <div class="xs faint">Code: ${esc(e.code)}${S.truth ? ` · dataset ground truth: ${esc(S.truth)}` : ""}</div></div>`;
    } finally { S.busy = false; dz.querySelector(".scan")?.remove(); update(); }
  }

  function renderResult(r, rtt) {
    const out = $("#out", root);
    const f = r.fusion;
    const groups = f ? GROUPS.map(g => ({ ...g, c: f.groups[g.k] ?? 0 })) : [];
    const maxAbs = Math.max(1, ...groups.map(g => Math.abs(g.c)));
    $("#dzb", root) && ($("#dzb", root).innerHTML = `<span class="chip">${esc(r.image.modality)} · ${fmt(r.image.modality_conf, 2)}</span><span class="chip">${esc(r.image.region)} · ${fmt(r.image.region_conf, 2)}</span>`);
    out.innerHTML = `
      <div class="panel pad stack">
        <div class="verdict ${r.decision}">${decisionBadge(r.decision, true)}<div><b>${esc(r.explanation)}</b><div class="why">${esc(reasonText(r.reason))}</div></div></div>
        ${S.truth ? `<div class="xs muted">${icon("database", "sm")} Dataset ground truth for this example: ${esc(S.truth)}</div>` : ""}
        ${r.reason === "insufficient_context" ? `<div class="callout">${icon("info", "sm")}<div>The fused model alone would say <b>${esc(r.model_decision)}</b>, but the policy abstains: a question that names no modality or anatomy cannot be verified against the image.</div></div>` : ""}
        <div><div class="label">Calibrated compatibility</div>${imageGauge(r)}</div>
      </div>
      ${f ? `<div class="panel">
        <div class="panel-head"><h3>${icon("layers")}How the detectors drive the decision</h3><span class="tag" data-tip="${esc(f.note)} The fusion is a logistic regression, so these log-odds terms add up exactly to its logit.">exact decomposition</span></div>
        <div class="panel-body"><div class="fusion" id="fusion">
          <div class="inputs">${groups.map(g => {
            const w = 50 * Math.abs(g.c) / maxAbs, pos = g.c >= 0;
            return `<div class="det ${pos ? "pos" : "neg"}" data-g="${g.k}"><div class="dh"><span class="k">${g.n}</span>${esc(g.name)}<span class="contrib">${pos ? "+" : "−"}${fmt(Math.abs(g.c), 2)}</span></div>
              <div class="dv">${esc(g.desc(r))}</div><div class="cbar"><i style="${pos ? `left:50%;width:${w}%` : `left:${50 - w}%;width:${w}%`};background:${pos ? "var(--ok)" : "var(--bad)"}"></i></div></div>`;
          }).join("")}</div>
          <svg class="links" id="links" aria-hidden="true"></svg>
          <div class="out"><div class="fuse-box">
            <div class="eyebrow"><span class="n">Fusion</span>logistic + temperature</div>
            <div class="eq" style="margin-top:8px">bias <b>${f.intercept >= 0 ? "+" : "−"}${fmt(Math.abs(f.intercept), 2)}</b><br>Σ detectors <b>${groups.reduce((a, g) => a + g.c, 0) >= 0 ? "+" : "−"}${fmt(Math.abs(groups.reduce((a, g) => a + g.c, 0)), 2)}</b><br>logit <b>${fmt(f.raw_logit, 2)}</b> ÷ T <b>${fmt(f.temperature, 3)}</b></div>
            <div class="p">${fmt(r.p_compatible, 3)}</div><div class="xs muted">P(compatible) → ${esc(r.decision)}</div>
          </div></div>
        </div><div class="xs faint" style="margin-top:12px">Bars show each detector group's contribution to the log-odds of compatibility. Green pushes towards ACCEPT and red towards REJECT. Values are this request's own terms, not global feature importances.</div></div>
      </div>` : ""}
      <div class="grid g2">
        <div class="panel"><div class="panel-head"><h3>${icon("scan-search")}Detector signals</h3></div><div class="panel-body">${detectorMeters(r)}
          <div class="label" style="margin:14px 0 6px">Question presupposes</div>${presupposes(r.question_parse)}
          ${r.question_parse.existence_check ? `<div class="xs faint" style="margin-top:6px">Existence or identity question: only its location clause is checked.</div>` : ""}</div></div>
        <div class="panel"><div class="panel-head"><h3>${icon("image")}Image read-out</h3></div><div class="panel-body">
          ${probBars("Modality", r.image.p_modality, r.image.modality)}${probBars("Region", r.image.p_region, r.image.region)}
          <dl class="kv" style="margin-top:12px"><dt>In-distribution similarity</dt><dd>${fmt(r.image.ood_similarity, 3)}</dd>
          <dt>Latency (server)</dt><dd>${ms(r.latency_ms.total)} · encode ${ms(r.latency_ms.encode)}</dd><dt>Round trip</dt><dd>${ms(rtt)}</dd></dl></div></div>
      </div>
      <div class="panel"><div class="panel-head"><h3>${icon("triangle-alert")}Findings</h3><span class="xs faint">${r.findings.length} flagged</span></div><div class="panel-body">${findingsList(r.findings)}
        <div class="xs faint" style="margin-top:12px">${esc(r.disclaimer)}</div></div></div>`;
    requestAnimationFrame(drawLinks);
  }
  function probBars(name, obj, top) {
    return `<div class="label" style="margin:6px 0 2px">${name}</div>` + Object.entries(obj).map(([k, v]) =>
      `<div class="meter"><span class="name">${esc(k)}</span><div class="track"><div class="fill ${k === top ? "hi" : ""}" style="width:${100 * v}%"></div></div><span class="val">${fmt(v, 2)}</span></div>`).join("");
  }
  function drawLinks() {
    const svg = $("#links", root), fu = $("#fusion", root); if (!svg || !fu || svg.clientWidth === 0) return;
    const box = svg.getBoundingClientRect(), target = fu.querySelector(".fuse-box").getBoundingClientRect();
    const ty = target.top + target.height / 2 - box.top;
    svg.setAttribute("viewBox", `0 0 ${box.width} ${box.height}`);
    const maxAbs = Math.max(1, ...[...fu.querySelectorAll(".det")].map(d => Math.abs(S.last.fusion.groups[d.dataset.g] || 0)));
    svg.innerHTML = [...fu.querySelectorAll(".det")].map(d => {
      const r = d.getBoundingClientRect(), y = r.top + r.height / 2 - box.top, c = S.last.fusion.groups[d.dataset.g] || 0;
      const w = 1 + 3 * Math.abs(c) / maxAbs;
      return `<path d="M0,${y} C${box.width / 2},${y} ${box.width / 2},${ty} ${box.width},${ty}" fill="none" stroke="${c >= 0 ? "var(--ok)" : "var(--bad)"}" stroke-opacity="${.35 + .5 * Math.abs(c) / maxAbs}" stroke-width="${w}"/>`;
    }).join("");
  }
  const ro = new ResizeObserver(() => S.last && drawLinks()); ro.observe(root);
  const off = status.on(update);
  update();
  return () => { off(); ro.disconnect(); document.removeEventListener("paste", onPaste); if (S.url) URL.revokeObjectURL(S.url); };
}
