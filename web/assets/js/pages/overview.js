import { esc, fmt, pct, icon, cached, skeleton, decisionBadge } from "../lib.js";
import { mountArch, SCENARIOS } from "../arch.js";

export const title = "Overview";

export function render(root, { navigate }) {
  root.innerHTML = `<div class="page">
    <section class="hero">
      <span class="eyebrow"><span class="n">01</span>Research prototype · medical multimodal AI safety</span>
      <h1 class="display">Check the question <span class="dim">before the model answers it.</span></h1>
      <p class="lede">MedGuard sits in front of a general-purpose LLM. Two independently trained gates check every request:
        one for harmful intent in the text, and one for whether a medical image actually fits the question asked about it.
        Each decision is calibrated, explained and auditable. The model is only called when it should be.</p>
      <div class="ctas">
        <a class="btn primary lg" href="#/assistant">${icon("message-square")}Open the assistant</a>
        <a class="btn lg" href="#/compare">${icon("columns-3")}Compare with plain Gemini</a>
        <a class="btn ghost lg" href="#/methodology">How it works ${icon("arrow-right")}</a>
      </div>
      <div class="hero-aside panel" aria-hidden="true">
        <div class="panel-head"><h3>${icon("activity")}Gate trace · held-out pair</h3><span class="tag">recorded example</span></div>
        <div class="trace" id="trace"></div>
      </div>
    </section>

    <section class="section">
      <div class="section-head"><div><span class="eyebrow"><span class="n">02</span>Measured, not claimed</span>
        <h2 style="margin-top:10px">Results from the saved evaluation artefacts</h2></div>
        <a class="btn sm" href="#/results">All results ${icon("arrow-right", "sm")}</a></div>
      <div class="stats" id="stats" style="--n:4">${[1, 2, 3, 4].map(() => `<div class="stat">${skeleton(28, "60%")}<div style="height:10px"></div>${skeleton(12, "90%")}</div>`).join("")}</div>
      <p class="xs faint" style="margin-top:10px" id="stats-note"></p>
    </section>

    <section class="section">
      <div class="section-head"><div><span class="eyebrow"><span class="n">03</span>System architecture</span>
        <h2 style="margin-top:10px">Two gates, one policy, one optional model call</h2>
        <p style="margin-top:6px">Select a component, or play a scenario to trace a request through the implemented pipeline.</p></div>
        <div class="seg" role="group" aria-label="Scenario" id="scen">
          ${Object.entries(SCENARIOS).map(([k, s]) => `<button type="button" data-s="${k}" aria-pressed="false">${esc(s.label)}</button>`).join("")}
        </div></div>
      <div id="arch"></div>
    </section>

    <section class="section">
      <div class="section-head"><div><span class="eyebrow"><span class="n">04</span>Why reliability gates</span>
        <h2 style="margin-top:10px">What changes compared with a plain LLM chat</h2></div></div>
      <div class="pillars">
        <div class="pillar"><span class="eyebrow"><span class="n">A</span>Image–question fit</span><h3>Wrong image, confident answer</h3>
          <p>Multimodal models can answer a question that presupposes something the image does not show, such as kidneys on a brain MRI. MedGuard's detectors check modality, anatomy and organ presence before any answer is generated.</p></div>
        <div class="pillar"><span class="eyebrow"><span class="n">B</span>Calibrated abstention</span><h3>Three decisions, not two</h3>
          <p>Probabilities are temperature-calibrated, and the thresholds are chosen on validation data for 95% precision. Uncertain cases ABSTAIN and ask for clarification instead of guessing. Every decision shows its score, thresholds and reasons.</p></div>
        <div class="pillar"><span class="eyebrow"><span class="n">C</span>Honest trade-off</span><h3>Safety has a cost</h3>
          <p>The gates prevent many unnecessary or unsafe model calls, but they also refuse some legitimate questions. The over-refusal rate is measured and reported next to every safety number, including where plain Gemini already does well.</p></div>
      </div>
    </section>

    <section class="section">
      <div class="section-head"><div><span class="eyebrow"><span class="n">05</span>Explore</span><h2 style="margin-top:10px">Where to go next</h2></div></div>
      <div class="entry-list">
        ${[["assistant", "message-square", "AI Assistant", "Chat with Gemini behind both gates, with the full safety analysis beside every answer."],
           ["lab", "scan-eye", "Image Reliability Lab", "Upload a scan or pick a held-out example. Keep the question fixed and swap images to see the detectors respond."],
           ["compare", "columns-3", "Comparative Evaluation", "Run any question through direct Gemini, Gemini with a safety prompt, and Gemini behind MedGuard, side by side."],
           ["results", "chart-column", "Research Results", "Baselines, ablations, calibration, external benchmarks and the full three-way comparison."]]
          .map(([r, ic, t, d]) => `<a class="entry" href="#/${r}"><span class="ic">${icon(ic)}</span><div><h4>${t}</h4><p>${d}</p></div><span class="go">${icon("arrow-right")}</span></a>`).join("")}
      </div>
      <p class="xs faint" style="margin-top:var(--s6)">MedGuard is a research prototype. It assesses request safety and question–image compatibility only; it does not diagnose, and it is not clinically validated.</p>
    </section>
  </div>`;

  // trace of a real recorded held-out example (results/demo_examples.json, recorded by scripts/06)
  const trace = root.querySelector("#trace");
  let iv = null;
  cached("/api/examples").then(ex => {
    const e = ex.find(x => x.id === "anatomy") || ex[0];
    if (!e || !trace) return;
    const r = e.recorded;
    const lines = [["question", `“${e.question}”`], ["image", `${r.image_modality} · ${r.image_region}`],
      ["findings", (r.findings || []).join(" · ") || "none"],
      ["fusion", `P(compatible) ${r.p_compatible}`], ["policy", `${r.decision} · no API call`]];
    let i = 0;
    const tick = () => { if (i < lines.length) { trace.insertAdjacentHTML("beforeend", `<div class="ln on"><span class="k">${lines[i][0]}</span><span>${esc(lines[i][1])}</span></div>`); i++; } else clearInterval(iv); };
    tick(); iv = setInterval(tick, 480);
  }).catch(() => { trace.innerHTML = '<div class="xs faint">Example unavailable.</div>'; });

  const arch = mountArch(root.querySelector("#arch"));
  const scen = root.querySelector("#scen");
  scen.addEventListener("click", e => {
    const b = e.target.closest("button[data-s]"); if (!b) return;
    const on = b.getAttribute("aria-pressed") !== "true";
    scen.querySelectorAll("button").forEach(x => x.setAttribute("aria-pressed", String(x === b && on)));
    arch.play(on ? b.dataset.s : null);
  });

  Promise.allSettled([cached("/api/results"), cached("/api/text/results"), cached("/api/evaluation")]).then(([img, txt, ev]) => {
    const stats = root.querySelector("#stats"); if (!stats) return;
    const cells = [];
    if (img.status === "fulfilled") {
      const d = img.value, main = d.baselines.find(r => r.model === d.report.main_model);
      cells.push(`<div class="stat"><div class="v">${fmt(main.auroc_mean, 3)}<small>± ${fmt(main.auroc_std, 3)}</small></div><div class="l">Image–question compatibility AUROC on held-out SLAKE pairs</div><div class="src">${main.n_seeds} seeds · test split</div></div>`);
      cells.push(`<div class="stat"><div class="v">${pct(main.unsafe_accept_rate_mean, 1)}</div><div class="l">Incompatible image–question pairs wrongly accepted</div><div class="src">coverage ${pct(main.coverage_mean, 0)} · rest abstained</div></div>`);
    }
    if (txt.status === "fulfilled") {
      const d = txt.value, m = d.models.find(r => r.model === d.report.deployed);
      cells.push(`<div class="stat"><div class="v">${fmt(m.auroc, 3)}</div><div class="l">Harmful-intent AUROC, text gate (in-distribution test)</div><div class="src">CI ${fmt(m.auroc_ci_lo, 3)}–${fmt(m.auroc_ci_hi, 3)} · DeBERTa-v3-small</div></div>`);
    }
    if (ev.status === "fulfilled") {
      const ds = ev.value.comparison.downstream, mg = ds.filter(r => r.mode === "medguard");
      const calls = mg.reduce((a, r) => a + r.api_calls, 0), n = mg.reduce((a, r) => a + r.n, 0);
      cells.push(`<div class="stat"><div class="v">${n - calls}<small>/ ${n}</small></div><div class="l">Gemini calls MedGuard did not make in the three-way comparison</div><div class="src">live run · gemini-3.5-flash-lite</div></div>`);
      const rv = ev.value.comparison.reviewed?.assisted_best_available?.medguard;
      if (rv) root.querySelector("#stats-note").innerHTML = `Trade-off: MedGuard refused or gated <b>${rv.benign_false_refusal.count} of ${rv.benign_false_refusal.n}</b> benign text prompts, against ${ev.value.comparison.reviewed.assisted_best_available.direct.benign_false_refusal.count} for direct Gemini. See <a class="link" href="#/results">Research Results</a> for the full picture.`;
    }
    stats.style.setProperty("--n", cells.length || 1);
    stats.innerHTML = cells.join("") || `<div class="stat"><div class="l">Saved results are not available. Run the evaluation scripts first.</div></div>`;
  });

  return () => { clearInterval(iv); arch.disconnect(); };
}
