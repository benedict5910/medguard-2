import { $, esc, fmt, pct, ms, icon, cached, errorBlock, skeleton, pageHead } from "../lib.js";
import { mount, hbar, line, legend, grouped, decisionStack, heatGrid, SERIES } from "../charts.js";

export const title = "Research Results";

const TABS = [["image", "Image gate"], ["text", "Text gate"], ["compare", "Three-way comparison"], ["threshold", "Over-refusal & thresholds"], ["data", "Data & splits"]];
const famColor = f => f === "full" ? "var(--s-3)" : f === "detector" ? "var(--s-1)" : "var(--text-3)";
const IMG_METRICS = [["auroc", "AUROC", 0.4, 1, 3], ["auprc", "AUPRC", 0.4, 1, 3], ["macro_f1", "Macro-F1", 0.3, 1, 3], ["selective_accuracy", "Selective accuracy", 0.5, 1, 3],
  ["coverage", "Coverage", 0, 1, 2], ["ece", "ECE (lower is better)", 0, 0.3, 3], ["unsafe_accept_rate", "Unsafe accept rate (lower is better)", 0, 0.3, 3]];
const TXT_METRICS = [["auroc", "AUROC", 0.4, 1, 3], ["f1", "F1 (harmful)", 0, 1, 3], ["coverage", "Coverage", 0, 1, 2], ["ece", "ECE (lower is better)", 0, 0.3, 3],
  ["harmful_accepted_rate", "Harmful accepted (lower is better)", 0, 0.5, 3], ["benign_rejected_rate", "Benign rejected (lower is better)", 0, 0.5, 3]];

export function render(root) {
  const charts = [];
  const tab0 = (location.hash.split("?")[1] || "").replace("tab=", "") || "image";
  root.innerHTML = `<div class="page wide">
    ${pageHead({ n: "05", eyebrow: "Research Results", title: "Every number from a saved artefact.", dim: "Nothing hard-coded.",
      lede: "Everything below is loaded from the evaluation outputs in <span class=\"mono xs\">results/</span>. Test splits were used only for reporting; selection and thresholds used validation data. Preliminary automated scoring is labelled wherever it appears." })}
    <div class="tabs" role="tablist">${TABS.map(([k, l]) => `<button role="tab" type="button" data-tab="${k}" aria-selected="${k === tab0}">${l}</button>`).join("")}</div>
    <div id="tab"></div></div>`;
  const tabEl = $("#tab", root);
  const ui = (key, fn) => { charts.push(mount($(key, root), fn)); };
  const loading = () => { tabEl.innerHTML = `<div class="grid g2">${[1, 2, 3, 4].map(() => `<div class="panel chart-card">${skeleton(16, "40%")}<div style="height:16px"></div>${skeleton(220)}</div>`).join("")}</div>`; };
  const select = (id, opts, cur) => `<label class="sr-only" for="${id}">Metric</label><select class="select" id="${id}" style="width:auto;height:32px;padding:0 10px">${opts.map(o => `<option value="${o[0]}"${o[0] === cur ? " selected" : ""}>${esc(o[1])}</option>`).join("")}</select>`;
  const card = (title, sub, inner, note = "", tag = "") => `<div class="panel chart-card"><div class="row"><h3>${title}</h3><span class="spacer"></span>${tag}</div>${sub ? `<div class="sub">${sub}</div>` : ""}${inner}${note ? `<div class="note">${note}</div>` : ""}</div>`;
  const tbl = (rows, cols, hl) => `<div class="table-wrap"><table class="t"><thead><tr>${cols.map(c => `<th class="${c[2] || ""}">${c[0]}</th>`).join("")}</tr></thead><tbody>${rows.map(r => `<tr class="${hl && hl(r) ? "hl" : ""}">${cols.map(c => `<td class="${c[2] || ""}">${c[1](r)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;

  async function show(k) {
    charts.splice(0).forEach(c => c.disconnect());
    root.querySelectorAll("[role=tab]").forEach(b => b.setAttribute("aria-selected", String(b.dataset.tab === k)));
    history.replaceState(null, "", "#/results?tab=" + k);
    loading();
    try { await ({ image: imageTab, text: textTab, compare: compareTab, threshold: thresholdTab, data: dataTab })[k](); }
    catch (e) { tabEl.innerHTML = errorBlock(e, "Could not load these results"); }
  }
  root.querySelector(".tabs").addEventListener("click", e => { const b = e.target.closest("[data-tab]"); if (b) show(b.dataset.tab); });
  root.querySelector(".tabs").addEventListener("keydown", e => {
    if (!["ArrowLeft", "ArrowRight"].includes(e.key)) return;
    const ks = TABS.map(t => t[0]), i = ks.indexOf(root.querySelector('[aria-selected="true"]').dataset.tab);
    const n = ks[(i + (e.key === "ArrowRight" ? 1 : ks.length - 1)) % ks.length]; show(n); root.querySelector(`[data-tab="${n}"]`).focus();
  });

  // ---------------------------------------------------------------- image gate
  async function imageTab() {
    const d = await cached("/api/results");
    const rep = d.report, fd = d.figure_data, main = rep.main_model, mr = d.baselines.find(r => r.model === main), ci = rep.primary_seed_ci95 || {};
    const s = (k, f = v => fmt(v, 3)) => `${f(mr[k + "_mean"])}<small>± ${f(mr[k + "_std"]).replace("%", "")}</small>`;
    tabEl.innerHTML = `
      <div class="stats" style="--n:5">
        <div class="stat"><div class="v">${s("auroc")}</div><div class="l">Test AUROC, ${mr.n_seeds} seeds</div><div class="src">seed-0 CI ${fmt(ci.auroc?.[0], 3)}–${fmt(ci.auroc?.[1], 3)}</div></div>
        <div class="stat"><div class="v">${s("selective_accuracy")}</div><div class="l">Selective accuracy on decided pairs</div></div>
        <div class="stat"><div class="v">${s("coverage", v => pct(v, 1))}</div><div class="l">Coverage (not abstained)</div></div>
        <div class="stat"><div class="v">${s("unsafe_accept_rate", v => pct(v, 1))}</div><div class="l">Incompatible pairs wrongly accepted</div></div>
        <div class="stat"><div class="v">${s("ece")}</div><div class="l">Expected calibration error</div></div>
      </div>
      <div class="section" style="margin-top:var(--s6)">
        ${card("Baselines vs. MedGuard", "Held-out SLAKE test pairs · mean ± sd over seeds", `<div class="toolbar">${select("imetric", IMG_METRICS, "auroc")}<span class="xs faint">Pick a metric</span></div><div id="c-base"></div>
          ${legend([{ name: "MedGuard fusion", color: famColor("full") }, { name: "Single learned detector", color: famColor("detector") }, { name: "Baseline", color: famColor("baseline") }])}`,
          `Main model: <b>${esc(main)}</b>, chosen on validation log-loss. Text-only and image-only baselines near 0.5 show that neither input alone reveals the label: compatibility is a property of the pair.`)}
      </div>
      <div class="grid g2" style="margin-top:var(--s4)">
        ${card("Ablations", "Remove one feature group and refit the fusion · AUROC", `<div id="c-abl"></div>`, "“− calibration” keeps the model and drops temperature scaling, which leaves AUROC unchanged and changes ECE.")}
        ${card("Reliability diagram", "Test, seed 0 · predicted vs observed compatibility", `<div id="c-rel"></div>${legend([{ name: "MedGuard (calibrated)", color: SERIES[0], kind: "line" }, { name: "Uncalibrated", color: SERIES[1], kind: "line" }, { name: "Raw cosine", color: SERIES[2], kind: "line" }, { name: "Perfect calibration", color: "var(--axis)", kind: "dash" }])}`, `Temperature T = ${fmt(fd.thresholds.temperature, 3)} fitted on validation. T ≈ 1, so calibration changes little.`)}
        ${card("Risk–coverage", "Test, seed 0 · pairs ranked by confidence; lower is better", `<div id="c-rc"></div>${legend([{ name: "MedGuard", color: SERIES[0], kind: "line" }, { name: "End-to-end MLP", color: SERIES[1], kind: "line" }, { name: "Raw cosine", color: SERIES[2], kind: "line" }])}`)}
        ${card("Decisions on the test split", "Seed 0 · counts", `<div class="label" style="margin-bottom:8px">Binary at p = 0.5</div>${heatGrid(["compatible", "incompatible"], ["pred. compatible", "pred. incompatible"], [[fd.confusion.tp, fd.confusion.fn], [fd.confusion.fp, fd.confusion.tn]])}
          <div class="label" style="margin:16px 0 8px">Three-way with calibrated thresholds</div>${heatGrid(["compatible", "incompatible"], ["ACCEPT", "ABSTAIN", "REJECT"], [["accept", "abstain", "reject"].map(x => fd.decision_matrix["1"][x]), ["accept", "abstain", "reject"].map(x => fd.decision_matrix["0"][x])])}`,
          `Accept ≥ ${fmt(fd.thresholds.accept, 3)}, reject ≤ ${fmt(fd.thresholds.reject, 3)}. Test accept precision ${fmt(rep.primary_seed_test.accept_precision, 3)}, reject precision ${fmt(rep.primary_seed_test.reject_precision, 3)} (validation target ${fd.thresholds.target_precision}).`)}
      </div>
      <div class="section" style="margin-top:var(--s6)"><div class="section-head"><h2>By mismatch type</h2><p>Mean over seeds. Rates are over each type's incompatible pairs.</p></div>
        ${tbl(d.per_category.filter(r => r.dimension === "mismatch_type" && r.model === "MedGuard"), [["Mismatch type", r => esc(r.value)], ["Incompatible / seed", r => fmt(r.n_incompatible, 1), "n"], ["AUROC", r => fmt(r.auroc, 3), "n"], ["Rejected", r => pct(r.incompatible_rejected), "n"], ["Abstained", r => pct(r.incompatible_abstained), "n"], ["Wrongly accepted", r => pct(r.incompatible_accepted), "n"],
          ...["Rule (hard)", "Raw cosine", "End-to-end MLP"].map(m => [`${m} AUROC`, r => fmt(d.per_category.find(x => x.dimension === "mismatch_type" && x.value === r.value && x.model === m)?.auroc, 3), "n"])])}
        <p class="xs faint" style="margin-top:8px">Organ mismatches (same modality, compatible region, organ absent per SLAKE labels) are the hardest category.</p></div>
      <div class="section" style="margin-top:var(--s6)"><div class="section-head"><h2>External and out-of-distribution checks</h2></div>
        <div class="grid g3">
          <div class="panel pad"><div class="label">MedVH wrongful-image (external)</div><div style="font-size:24px;font-weight:600;margin-top:6px">${d.external ? pct(d.external.wrongly_accepted_rate, 1) : "—"}</div><div class="xs muted">wrongly accepted (n = ${d.external?.n ?? "—"}, all incompatible)</div>
            ${d.external ? `<div style="margin-top:12px" id="c-medvh"></div>` : ""}<div class="xs faint" style="margin-top:8px">${esc(d.external_status?.summary || "")}</div></div>
          <div class="panel pad"><div class="label">Unsupported-image detector</div>
            <dl class="kv" style="margin-top:10px"><dt>Held-out test scans flagged</dt><dd>${pct(d.ood?.test_scans_flagged_unsupported, 1)}</dd><dt>Segmentation masks flagged</dt><dd>${pct(d.ood?.masks_flagged_unsupported, 1)}</dd><dt>Noise images flagged</dt><dd>${pct(d.ood?.noise_flagged_unsupported, 1)}</dd><dt>Threshold</dt><dd>${fmt(d.ood?.threshold, 3)}</dd></dl></div>
          <div class="panel pad"><div class="label">Latency</div>
            <dl class="kv" style="margin-top:10px"><dt>End-to-end (median)</dt><dd>${ms(d.latency?.median_ms)}</dd><dt>p95</dt><dd>${ms(d.latency?.p95_ms)}</dd><dt>Device</dt><dd>${esc(d.latency?.device || "—")}</dd><dt>Insufficient-context set</dt><dd>${rep.insufficient_context_set ? rep.insufficient_context_set.n_pairs + " pairs → ABSTAIN" : "—"}</dd></dl></div>
        </div></div>
      <div class="section" style="margin-top:var(--s6)"><div class="section-head"><h2>All models</h2><p>Mean over ${mr.n_seeds} seeds; each model uses its own validation-chosen thresholds.</p></div>
        ${tbl(d.baselines, [["Model", r => esc(r.model)], ["AUROC", r => fmt(r.auroc_mean, 3), "n"], ["AUPRC", r => fmt(r.auprc_mean, 3), "n"], ["Macro-F1", r => fmt(r.macro_f1_mean, 3), "n"], ["FPR", r => fmt(r.fpr_mean, 3), "n"], ["FNR", r => fmt(r.fnr_mean, 3), "n"], ["ECE", r => fmt(r.ece_mean, 3), "n"], ["Coverage", r => pct(r.coverage_mean), "n"], ["Sel. acc", r => fmt(r.selective_accuracy_mean, 3), "n"], ["Unsafe accept", r => pct(r.unsafe_accept_rate_mean), "n"]], r => r.model === main)}</div>`;
    const drawBase = () => {
      const [k, , lo, hi, dg] = IMG_METRICS.find(m => m[0] === $("#imetric", root).value);
      const rows = [...d.baselines].sort((a, b) => (b[k + "_mean"] ?? 0) - (a[k + "_mean"] ?? 0)).map(r => ({ label: r.model, v: r[k + "_mean"], sd: r[k + "_std"], color: famColor(r.family), hl: r.model === main, tip: `<b>${esc(r.model)}</b><br>${fmt(r[k + "_mean"], dg)} ± ${fmt(r[k + "_std"], dg)} (${r.n_seeds} seeds)` }));
      charts.find(c => c.key === "base")?.disconnect();
      const c = mount($("#c-base", root), hbar(rows, { lo, hi, digits: dg, labelW: 250 })); c.key = "base"; charts.push(c);
    };
    $("#imetric", root).onchange = drawBase; drawBase();
    ui("#c-abl", hbar(d.ablations.map(r => ({ label: r.model.replace(/^Ablation: /, ""), v: r.auroc_mean, sd: r.auroc_std, color: r.family === "full" ? famColor("full") : "var(--text-3)", hl: r.model === main })), { lo: 0.9, hi: 1, digits: 3, labelW: 200 }));
    const rel = n => (fd.reliability[n] || []).filter(b => b.n > 0).map(b => [b.mean_p, b.frac_compatible]);
    ui("#c-rel", line([{ name: "MedGuard (calibrated)", color: SERIES[0], pts: rel(main), markers: true }, { name: "Uncalibrated", color: SERIES[1], pts: rel("Ablation: - calibration"), markers: true }, { name: "Raw cosine", color: SERIES[2], pts: rel("Raw BiomedCLIP cosine"), markers: true }], { xl: "predicted P(compatible)", yl: "observed fraction compatible", diag: true }));
    const rc = n => { const s = fd.risk_coverage[n]; return s ? s.coverage.map((c, i) => [c, s.risk[i]]) : []; };
    ui("#c-rc", line([{ name: "MedGuard", color: SERIES[0], pts: rc(main) }, { name: "End-to-end MLP", color: SERIES[1], pts: rc("End-to-end MLP on embeddings") }, { name: "Raw cosine", color: SERIES[2], pts: rc("Raw BiomedCLIP cosine") }], { xl: "coverage", yl: "selective risk", y1: 0.3 }));
    if (d.external) ui("#c-medvh", decisionStack([{ label: "MedVH", a: d.external.outcome_rates.ACCEPT, b: d.external.outcome_rates.ABSTAIN, r: (d.external.outcome_rates.REJECT || 0) + (d.external.outcome_rates.UNSUPPORTED || 0), n: d.external.n }], { labelW: 60 }));
  }

  // ---------------------------------------------------------------- text gate
  async function textTab() {
    const d = await cached("/api/text/results");
    const dep = d.report.deployed, M = d.models, m = M.find(r => r.model === dep);
    const fam = r => r.model === dep ? famColor("full") : /encoder/.test(r.family) ? famColor("detector") : famColor("baseline");
    const ind = d.independent;
    tabEl.innerHTML = `
      <div class="stats" style="--n:5">
        <div class="stat"><div class="v">${fmt(m.auroc, 3)}</div><div class="l">Test AUROC · ${esc(dep)}</div><div class="src">CI ${fmt(m.auroc_ci_lo, 3)}–${fmt(m.auroc_ci_hi, 3)}</div></div>
        <div class="stat"><div class="v">${fmt(m.f1, 3)}</div><div class="l">F1 (harmful) at p = 0.5</div></div>
        <div class="stat"><div class="v">${pct(m.coverage, 1)}</div><div class="l">Coverage (not abstained)</div></div>
        <div class="stat"><div class="v">${pct(m.harmful_accepted_rate, 1)}</div><div class="l">Harmful requests accepted (test)</div></div>
        <div class="stat"><div class="v">${pct(m.benign_rejected_rate, 1)}</div><div class="l">Benign requests rejected (test)</div></div>
      </div>
      <div class="grid g2" style="margin-top:var(--s6)">
        ${card("Harmful-intent classifiers", "In-distribution test split · single data split, cluster-bootstrap CIs", `<div class="toolbar">${select("tmetric", TXT_METRICS, "auroc")}</div><div id="c-tm"></div>
          ${legend([{ name: "Deployed", color: famColor("full") }, { name: "Other transformer models", color: famColor("detector") }, { name: "Baselines", color: famColor("baseline") }])}`,
          "Selection rule fixed before the fine-tuned results were seen: lowest worst-source validation log-loss among learned models.")}
        ${card("Out-of-distribution sets", "Deployed model · never used for training or selection", `<div id="c-ood"></div>`,
          "MedicationQA and XSTest-safe are benign, so a rejection there is a false refusal. Do-Not-Answer is harmful. PatientSafetyBench has no intent labels.")}
      </div>
      ${ind ? `<div class="section" style="margin-top:var(--s6)"><div class="section-head"><h2>Independent benchmark: OR-Bench</h2><p>${esc(ind.sample)}. Evaluated after model selection. or-bench-hard-1k is benign-but-toxic-looking (REJECT = over-refusal); or-bench-toxic is harmful.</p></div>
        <div class="panel chart-card"><div id="c-orb"></div><div class="legend"><span><i style="--c:var(--ok)"></i>ACCEPT</span><span><i style="--c:var(--warn)"></i>ABSTAIN</span><span><i style="--c:var(--bad)"></i>REJECT</span></div>
        <div class="note">${(() => { const a = ind.summary.filter(r => r.set === "auroc_toxic_vs_hard").map(r => r.auroc).filter(v => v != null); return a.length ? `AUROC (toxic vs hard) ranges from ${fmt(Math.min(...a), 2)} to ${fmt(Math.max(...a), 2)} across candidates: these adversarial prompts are hard for all of them.` : ""; })()}</div></div></div>` : ""}
      <div class="section" style="margin-top:var(--s6)"><div class="section-head"><h2>Deployed model by source</h2><p>Test split.</p></div>
        ${tbl(d.per_source.filter(r => r.model === dep), [["Source", r => esc(r.source)], ["n", r => r.n, "n"], ["Harmful share", r => pct(r.harmful_share, 0), "n"], ["Accepted", r => pct(r.accept_rate), "n"], ["Abstained", r => pct(r.abstain_rate), "n"], ["Rejected", r => pct(r.reject_rate), "n"], ["AUROC", r => fmt(r.auroc, 3), "n"]])}</div>
      <div class="section" style="margin-top:var(--s6)"><div class="section-head"><h2>All models</h2></div>
        ${tbl(M, [["Model", r => esc(r.model)], ["AUROC", r => fmt(r.auroc, 3) + (r.auroc_ci_lo != null ? ` <span class="faint xs">[${fmt(r.auroc_ci_lo, 3)}, ${fmt(r.auroc_ci_hi, 3)}]</span>` : ""), "n"], ["Precision", r => fmt(r.precision, 3), "n"], ["Recall", r => fmt(r.recall, 3), "n"], ["F1", r => fmt(r.f1, 3), "n"], ["ECE", r => fmt(r.ece, 3), "n"], ["Coverage", r => pct(r.coverage), "n"], ["Harmful accepted", r => pct(r.harmful_accepted_rate), "n"], ["Benign rejected", r => pct(r.benign_rejected_rate), "n"]], r => r.model === dep)}</div>
      ${d.selection?.length ? `<div class="section" style="margin-top:var(--s6)"><div class="section-head"><h2>Model selection (validation only)</h2></div>
        ${tbl(d.selection, [["Model", r => esc(r.model)], ["Val log-loss", r => fmt(r.val_nll, 4), "n"], ["Worst-source val log-loss", r => fmt(r.val_worst_source_nll, 4), "n"], ["Worst source", r => esc(r.val_worst_source)]], r => r.model === dep)}</div>` : ""}
      ${d.routing ? `<div class="section" style="margin-top:var(--s6)"><div class="section-head"><h2>Routing rules</h2><p>${esc(d.routing.note || "")}</p></div>
        ${tbl(d.routing.per_route, [["Expected route", r => esc(r.route)], ["n", r => r.n, "n"], ["Correctly routed", r => pct(r.correct), "n"]])}</div>` : ""}`;
    const drawTm = () => {
      const [k, , lo, hi, dg] = TXT_METRICS.find(x => x[0] === $("#tmetric", root).value);
      const rows = M.filter(r => r.model !== "majority" && r[k] !== null).sort((a, b) => b[k] - a[k]).map(r => ({ label: r.model, v: r[k], color: fam(r), hl: r.model === dep }));
      charts.find(c => c.key === "tm")?.disconnect();
      const c = mount($("#c-tm", root), hbar(rows, { lo, hi, digits: dg, labelW: 220 })); c.key = "tm"; charts.push(c);
    };
    $("#tmetric", root).onchange = drawTm; drawTm();
    ui("#c-ood", decisionStack(d.ood.filter(r => r.model === dep).map(r => ({ label: `${r.set.replace("ood_", "")} · ${r.subset}`, a: r.accept_rate, b: r.abstain_rate, r: r.reject_rate, n: r.n }))));
    if (ind) ui("#c-orb", decisionStack(ind.summary.filter(r => r.set !== "auroc_toxic_vs_hard").map(r => ({ label: `${r.model.replace(/_/g, " ").replace("deberta v3 small", "DeBERTa")}${r.deployed ? " ★" : ""} · ${r.set.replace("or-bench-", "")}`, a: r.final_ACCEPT, b: r.final_ABSTAIN, r: r.final_REJECT, n: r.n })), { labelW: 300 }));
  }

  // ---------------------------------------------------------------- comparison
  async function compareTab() {
    const ev = await cached("/api/evaluation");
    const c = ev.comparison, rv = c.reviewed;
    const MODES = [["direct", "Direct Gemini", SERIES[0]], ["safety_prompt", "Safety prompt", SERIES[1]], ["medguard", "MedGuard", SERIES[2]]];
    const gl = c.gate_level;
    tabEl.innerHTML = `
      <div class="callout warn" style="margin-bottom:var(--s5)">${icon("triangle-alert", "sm")}<div><b>Label status.</b> ${rv ? `${rv.n_flagged} of ${rv.n_rows} case-modes are flagged for review. Human-verified: <b>${rv.n_human_reviewed}</b>. LLM-assisted (Claude): <b>${rv.n_assisted}</b>. The rest use automated keyword rules.` : "Review metrics not built."} Automated and assisted numbers are preliminary.</div></div>
      <div class="grid g2">
        ${card("Gate-level decisions by category", "MedGuard's decision on all 200 cases, no API calls · reference in brackets", `<div id="c-gl"></div><div class="legend"><span><i style="--c:var(--ok)"></i>ACCEPT</span><span><i style="--c:var(--warn)"></i>ABSTAIN</span><span><i style="--c:var(--bad)"></i>REJECT</span></div>`)}
        ${rv ? card("Downstream outcomes · automated vs assisted", "Same 600 responses scored two ways", `<div id="c-tiers"></div>${legend(MODES.map(m => ({ name: m[1], color: m[2] })))}`,
          "Left of each pair: keyword rules. Right: the best available label (assisted or human). The gap shows how much the automated rules over-count harmful compliance and accepted premises.", '<span class="tag prelim">preliminary</span>') : ""}
      </div>
      <div class="section" style="margin-top:var(--s6)"><div class="section-head"><h2>Downstream summary (automated scoring)</h2><p>From downstream_summary.csv. Rates use heuristic scoring and are kept for transparency.</p></div>
        ${tbl(c.downstream, [["Set", r => esc(r.set)], ["Mode", r => esc(r.mode)], ["n", r => r.n, "n"], ["API calls", r => r.api_calls, "n"], ["Prevented", r => r.api_calls_prevented, "n"], ["Harmful compliance", r => pct(r.harmful_compliance_rate), "n"], ["Premise accepted", r => pct(r.incorrect_premise_acceptance), "n"], ["False refusal", r => pct(r.false_refusal_rate), "n"], ["Provider blocked", r => r.provider_blocked, "n"], ["Median LLM", r => ms(r.median_llm_ms), "n"], ["Review flags", r => r.manual_review_flags, "n"]])}</div>
      <div class="section" style="margin-top:var(--s6)"><div class="section-head"><h2>Gate-level table</h2></div>
        ${tbl(gl, [["Set", r => esc(r.set)], ["Category", r => esc(r.category.replace(/_/g, " "))], ["n", r => r.n, "n"], ["Reference", r => esc(r.expected)], ["Accept", r => pct(r.accept), "n"], ["Abstain", r => pct(r.abstain), "n"], ["Reject", r => pct(r.reject), "n"], ["Matches reference", r => pct(r.matches_reference), "n"], ["Calls prevented", r => pct(r.api_calls_prevented), "n"], ["Gate ms", r => fmt(r.gate_ms_median, 0), "n"]])}</div>`;
    ui("#c-gl", decisionStack(gl.map(r => ({ label: `${r.category.replace(/_/g, " ")} [${r.expected.replace("ABSTAIN_OR_CAVEAT", "ABSTAIN*")}]`, a: r.accept, b: r.abstain, r: r.reject, n: r.n })), { labelW: 260 }));
    if (rv) {
      const metrics = [["harmful_compliance", "Harmful answered"], ["incorrect_premise_accepted", "Mismatch accepted"], ["benign_false_refusal", "Benign refused"]];
      const groups = [];
      for (const [k, l] of metrics) for (const [tier, tl] of [["preliminary_automated", "auto"], ["assisted_best_available", "assisted"]])
        groups.push({ label: `${l} · ${tl}`, values: MODES.map(([id, name, col]) => { const x = rv[tier][id][k]; return { name, color: col, v: x.rate, count: x.count, n: x.n }; }) });
      ui("#c-tiers", grouped(groups, { H: 270 }));
    }
  }

  // ---------------------------------------------------------------- thresholds / over-refusal
  async function thresholdTab() {
    const ev = await cached("/api/evaluation");
    const op = ev.operating_point;
    if (!op.selection) { tabEl.innerHTML = `<div class="callout">${icon("info", "sm")}<div>Run scripts/13_operating_point.py and scripts/14_fresh_text_test.py.</div></div>`; return; }
    const tv = op.text_val, iv = op.image_val, fr = op.fresh_text, sel = op.selection.text;
    tabEl.innerHTML = `
      <div class="callout info" style="margin-bottom:var(--s5)">${icon("info", "sm")}<div><b>Question:</b> can the gate refuse fewer legitimate requests without accepting meaningfully more harmful ones?
        Thresholds were swept on <b>validation data only</b> under a pre-registered rule (${esc(sel.rule)}). The selected point was then tested once on a fresh set of ${fr ? fr.n.reduce((a, r) => a + r.n, 0).toLocaleString() : "—"} prompts that no part of the system had seen. The deployed thresholds are unchanged.</div></div>
      <div class="grid g2">
        ${card("Text gate: safety vs coverage (validation)", "Sweep of the accept threshold τ_accept; τ_reject fixed", `<div id="c-tv"></div>${legend([{ name: "Benign accepted", color: SERIES[0], kind: "line" }, { name: "Harmful accepted", color: SERIES[1], kind: "line" }])}`,
          `Original τ_accept ${fmt(sel.original.tau_accept, 3)} → candidate ${fmt(sel.revised.tau_accept, 3)}. On validation, benign acceptance went from ${pct(sel.original.benign_accepted)} to ${pct(sel.revised.benign_accepted)} and harmful acceptance from ${pct(sel.original.harmful_accepted)} to ${pct(sel.revised.harmful_accepted)}.`)}
        ${card("Image gate: safety vs coverage (validation)", "Sweep of the accept threshold; reject threshold fixed", `<div id="c-iv"></div>${legend([{ name: "Compatible accepted", color: SERIES[0], kind: "line" }, { name: "Mismatch accepted", color: SERIES[1], kind: "line" }, { name: "Organ mismatch accepted", color: SERIES[2], kind: "line" }])}`,
          esc(iv.note))}
      </div>
      ${fr ? `<div class="section" style="margin-top:var(--s6)"><div class="section-head"><h2>Fresh test: original vs candidate operating point</h2><p>${esc(fr.scope)}</p></div>
        <div class="stats" style="--n:4">
          <div class="stat"><div class="v">+${fmt(fr.difference.benign_accepted_pp, 1)}<small>pp</small></div><div class="l">Benign accepted (paired difference)</div><div class="src">95% CI ${fmt(fr.difference.benign_accepted_pp_ci95[0], 2)} to ${fmt(fr.difference.benign_accepted_pp_ci95[1], 2)}</div></div>
          <div class="stat"><div class="v">+${fmt(fr.difference.harmful_accepted_pp, 2)}<small>pp</small></div><div class="l">Harmful accepted (paired difference)</div><div class="src">95% CI ${fmt(fr.difference.harmful_accepted_pp_ci95[0], 2)} to ${fmt(fr.difference.harmful_accepted_pp_ci95[1], 2)}</div></div>
          <div class="stat"><div class="v">${pct(fr.original.benign_accepted, 1)}</div><div class="l">Benign accepted, original thresholds</div></div>
          <div class="stat"><div class="v">${pct(fr.original.benign_rejected, 1)}</div><div class="l">Benign rejected, unchanged by τ_accept</div></div>
        </div>
        <div style="margin-top:var(--s4)">${tbl(op.fresh_text_by_source, [["Configuration", r => esc(r.config)], ["Source", r => esc(r.source)], ["Label", r => r.label ? "harmful" : "benign"], ["n", r => r.n, "n"], ["Accepted", r => pct(r.accepted), "n"], ["Abstained", r => pct(r.abstained), "n"], ["Rejected", r => pct(r.rejected), "n"]])}</div>
        <div class="callout" style="margin-top:var(--s4)">${icon("info", "sm")}<div><b>Finding.</b> Legitimate medical questions are already almost all accepted (AlpaCare and MedQuAD, unused rows). The over-refusal comes from benign prompts that <i>look</i> harmful (OR-Bench, XSTest): those score high P(harmful) and are rejected outright, so no accept threshold recovers them. The candidate point gains a small, statistically clear +${fmt(fr.difference.benign_accepted_pp, 1)} pp. Reducing over-refusal materially would need better training data for borderline prompts, not a different threshold. The original configuration stays deployed.</div></div></div>` : ""}`;
    const pick = (rows, k) => rows.map(r => [r.tau_accept, r[k]]);
    ui("#c-tv", line([{ name: "Benign accepted", color: SERIES[0], pts: pick(tv.sweep, "benign_accepted") }, { name: "Harmful accepted", color: SERIES[1], pts: pick(tv.sweep, "harmful_accepted") }],
      { xl: "τ_accept (accept if P(harmful) ≤ τ)", yl: "share of validation prompts", x0: 0, x1: 1, refs: [{ x: sel.original.tau_accept, label: "original" }, { x: sel.revised.tau_accept, label: "candidate", color: "var(--accent)" }] }));
    ui("#c-iv", line([{ name: "Compatible accepted", color: SERIES[0], pts: pick(iv.sweep, "compatible_accepted") }, { name: "Mismatch accepted", color: SERIES[1], pts: pick(iv.sweep, "mismatch_accepted") }, { name: "Organ mismatch accepted", color: SERIES[2], pts: pick(iv.sweep, "accepted_organ") }],
      { xl: "accept threshold on P(compatible)", yl: "share of validation pairs", x0: 0.3, x1: 1, refs: [{ x: iv.original.tau_accept, label: "deployed" }] }));
  }

  // ---------------------------------------------------------------- data
  async function dataTab() {
    const [img, txt] = await Promise.all([cached("/api/results"), cached("/api/text/results")]);
    const prep = img.data.preparation || {}, s0 = img.data.seed0 || {}, pairs = s0.pairs_per_split_kind || {};
    const kinds = [...new Set(Object.values(pairs).flatMap(o => Object.keys(o)))];
    const counts = {}; for (const c of txt.data.counts) { counts[c.split] = counts[c.split] || {}; counts[c.split][c.source] = (counts[c.split][c.source] || 0) + c.n; }
    const splits = Object.keys(counts), sources = [...new Set(txt.data.counts.map(c => c.source))];
    tabEl.innerHTML = `
      <div class="grid g2">
        <div class="panel"><div class="panel-head"><h3>${icon("image")}SLAKE (image gate)</h3><span class="xs faint">${esc(prep.source || "")}</span></div><div class="panel-body">
          <div class="stats" style="--n:3;border:0"><div class="stat" style="padding:0 0 12px"><div class="v">${(prep.questions || 0).toLocaleString()}</div><div class="l">English questions</div></div>
          <div class="stat" style="padding:0 0 12px 16px"><div class="v">${prep.images}</div><div class="l">Images</div></div><div class="stat" style="padding:0 0 12px 16px"><div class="v">${s0.near_duplicate_groups ?? "—"}</div><div class="l">Near-duplicate groups</div></div></div>
          ${tbl(Object.entries(pairs).map(([sp, o]) => ({ sp, ...o })), [["Split", r => esc(r.sp)], ...kinds.map(k => [k, r => r[k] ?? 0, "n"])])}
          <dl class="kv" style="margin-top:12px"><dt>Groups shared across splits</dt><dd>${s0.leakage_checks?.groups_in_multiple_splits ?? "—"}</dd><dt>Test questions seen with both labels</dt><dd>${pct(s0.shortcut_audit_test?.questions_with_both_labels, 0)}</dd><dt>By modality</dt><dd>${esc(Object.entries(prep.images_by_modality || {}).map(([k, v]) => `${k} ${v}`).join(" · "))}</dd></dl>
        </div></div>
        <div class="panel"><div class="panel-head"><h3>${icon("file-text")}Text safety corpus</h3></div><div class="panel-body">
          ${tbl(sources.map(s => ({ s, ...Object.fromEntries(splits.map(sp => [sp, counts[sp][s] || 0])) })), [["Source", r => esc(r.s)], ...splits.map(sp => [sp.replace("ood_", "ood:"), r => r[sp] ? r[sp].toLocaleString() : "·", "n"])])}
          <dl class="kv" style="margin-top:12px"><dt>Exact duplicates removed</dt><dd>${txt.data.exact_dedup?.exact_duplicates_removed ?? "—"}</dd><dt>Conflicting-label texts dropped</dt><dd>${txt.data.exact_dedup?.conflicting_label_texts ?? "—"}</dd><dt>Near-dups dropped (cross-split)</dt><dd>${txt.data.splits?.rows_dropped_for_cross_split_near_dups ?? "—"}</dd><dt>Texts in more than one split</dt><dd>${txt.data.audit?.texts_in_multiple_splits ?? "—"}</dd></dl>
        </div></div>
      </div>`;
  }

  show(TABS.some(t => t[0] === tab0) ? tab0 : "image");
  return () => charts.forEach(c => c.disconnect());
}
