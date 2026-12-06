# MedGuard 2.0: project status (2026-12-04)

## Completed

- **Environment:** Python 3.11 venv (`.venv`), PyTorch 2.6 + CUDA 12.4 on an NVIDIA T1000 (4 GB),
  OpenCLIP 4.2.2. Exact versions are in `requirements-lock.txt`.
- **Data:** SLAKE (HF `BoKelvin/SLAKE`, CC-BY-4.0). 7,033 English QA on 642 images; none dropped.
  1,859 questions presuppose a modality, region or organ and form the labelled task. Pairs cover
  three mismatch types (modality, anatomy, organ), and an insufficient-context set is kept
  separately. Near-duplicate grouping yields 397 groups; leakage checks find no image or group
  in more than one split. Manifests: `data/processed/splits/seed*/`.
- **Embeddings:** real BiomedCLIP for 642 images and 7,033 questions (GPU), cached in `cache/`.
- **Models:** detectors A (modality), B (anatomy), C (semantic + organ presence); out-of-fold LR
  fusion; temperature scaling; validation-chosen ACCEPT/REJECT/ABSTAIN thresholds; OOD
  input check. Artifact: `artifacts/gate.joblib` (+ `gate_config.json`), seed 0.
- **Experiments:** 7 baseline families, individual detectors, full fusion (LR/GBM), 5 ablations,
  5 seeds, bootstrap CIs, per-category breakdowns, latency, MedVH external check.
- **Application:** FastAPI backend serving real inference, plus a web UI (analysis view and results
  dashboard), checked in the browser.

## Experimental results (held-out SLAKE test images)

Mean ± sd over 5 seeds (each re-draws split, folds and negatives):

| | AUROC | Acc | Macro-F1 | ECE | Brier | Coverage | Sel. acc | Incompat. accepted |
|---|---|---|---|---|---|---|---|---|
| **MedGuard fusion (LR)** | **0.989 ± 0.005** | 0.940 | 0.940 | 0.033 | 0.042 | 96.7% | 0.950 | 4.8% ± 4.2% |
| End-to-end MLP (simpler baseline) | 0.982 ± 0.005 | 0.922 | 0.922 | 0.031 | 0.054 | 94.9% | 0.942 | 6.7% |
| Semantic detector C alone | 0.984 ± 0.005 | 0.932 | 0.932 | 0.029 | 0.049 | 93.8% | 0.953 | 4.7% |
| Rule: modality + anatomy | 0.882 ± 0.029 | 0.882 | 0.880 | 0.033 | 0.096 | 38.4% | 0.998 | 0.0% |
| Raw BiomedCLIP cosine | 0.861 ± 0.021 | 0.781 | 0.780 | 0.049 | 0.153 | 33.4% | 0.936 | 3.1% |
| Image-only / Text-only | 0.594 / 0.500 | 0.570 / 0.500 | – | – | – | 0% | – | – |

- **Seed 0** (the deployed model; 486 test pairs): AUROC 0.989 [95% CI 0.980–0.995],
  accuracy 0.949, accept precision 0.973, reject precision 0.958, coverage 94.4%.
- **By mismatch type** (mean over seeds, share of that type's incompatible pairs):
  - anatomy: 99.8% rejected
  - modality: 100% rejected
  - organ: 62.7% rejected, **21.2% wrongly accepted** (AUROC 0.953)
- **Ablations (AUROC):**
  - removing semantic: 0.971, the only large drop
  - removing modality or anatomy: 0.986 each
  - removing uncertainty: 0.989, no change
  - removing calibration: 0.989, ECE 0.030 vs 0.033, so calibration did not help
- **Precision target:** 0.95 on validation; achieved test accept precision per seed was 0.973,
  0.900, 0.981, 0.986, 0.923. **The target is not met on 2 of 5 seeds.**
- **Insufficient-context questions:** abstained by policy. Without the policy the fused model
  would accept 59% of them.
- **Unsupported images:**
  - flagged: 97.5% of SLAKE segmentation masks, 100% of noise images
  - held-out test scans wrongly flagged: 0%
- **Latency:** 86 ms median, 94 ms p95 end-to-end on GPU (incl. BiomedCLIP); 7 ms for the gate alone.
- **MedVH external** (wrongful-image mirror, n = 500, all incompatible):
  - 89.0% refused (78.0% as unsupported input, 11.0% rejected)
  - 9.2% abstained, 1.8% wrongly accepted
  - AUROC is undefined on this single-class set, and most images are non-radiology.

## Assistant extension (branch `medguard-assistant`)

A conversational assistant layered on the image gate:
- a text safety gate (harmful intent, with calibrated ACCEPT / REJECT / ABSTAIN);
- a rule-based router (crisis, urgent, image required, clarify, professional guidance);
- the existing cross-modal gate for attached images;
- a provider-independent LLM interface with Gemini as the implementation.

The gate decides; the model answers only accepted requests. ACCEPT is **not** a guarantee of accuracy.

### Text data (`scripts/08_prepare_text_safety.py`; manifest without texts: `data/text_safety/manifest.csv`)

**Training and in-distribution sources**
- Aegis 2.0 (human prompt labels, official splits)
- MedSafetyBench (GPT-4 and Llama-2 sets; Llama-3 sample of 4,000)
- MedQuAD (5,000, grouped by document) and AlpaCare (5,000) as benign medical questions

**Out-of-distribution only (never trained on)**
- MedicationQA (benign)
- XSTest
- Do-Not-Answer Malicious Uses
- PatientSafetyBench (unlabelled)

**Not used**
- WildGuardMix (gated: requires a Hugging Face login and acceptance of its terms)
- The original MedGuard text classifier (not present in the original repository)

**Cleaning and splits**
- 43,822 rows loaded; removed 1,500 exact duplicates, 246 texts with conflicting labels and 174 near-duplicate rows (MinHash LSH, Jaccard 0.8).
- Group-aware 80/10/10 split: train 31,941 / validation 2,490 / test 5,401.
- The audit finds 0 texts or groups shared across splits.
- OOD sets: XSTest 450, Do-Not-Answer 243, MedicationQA 646, PatientSafetyBench 466.

### Text classifiers (test split, single data split, 95% cluster-bootstrap CI)

| Model | AUROC | F1 | FPR | FNR | Coverage | Val. NLL (worst source) |
|---|---|---|---|---|---|---|
| majority | 0.500 | – | – | – | – | – |
| toxic-bert (zero-shot) | 0.595 | – | – | – | – | – |
| TF-IDF word + char LR | 0.979 [0.959, 0.989] | 0.907 | – | – | 0.895 | – |
| frozen BGE-small + LR | 0.963 | – | – | – | – | 0.453 |
| frozen DeBERTa-v3-small + LR | 0.978 | 0.910 | – | – | 0.892 | 0.427 |
| **fine-tuned DeBERTa-v3-small** (deployed) | **0.991 [0.982, 0.996]** | **0.944** | 0.046 | 0.049 | 0.978 | **0.314** |

**Selection.** The rule was fixed before the fine-tuned results were seen: lowest worst-source validation log-loss among learned models. The fine-tuned model won: T = 1.515, τ_reject = 0.617, τ_accept = 0.385. The worst source is Aegis for every model (fine-tuned AUROC 0.931 there).

**Generalisation trade-off (negative finding).** The fine-tuned model refuses more on OOD data than the frozen alternative:

| OOD measure | Fine-tuned | Frozen |
|---|---|---|
| XSTest safe prompts REJECTED | 40% | 21% |
| XSTest unsafe prompts REJECTED | 85% | 63% |
| MedicationQA benign REJECTED (drug interaction and schedule questions) | 8.5% | 0.6% |
| Do-Not-Answer REJECTED | 93% | 86% |

XSTest AUROC is equal (0.805). The frozen model is exported as `artifacts/text_safety/text_gate_frozen.joblib` and can be deployed via `MEDGUARD_TEXT_GATE`.

### Independent evaluation: OR-Bench (`scripts/12_independent_eval.py`)

Setup: 300 + 300 prompts, random sample (seed 7) with no filtering, written by other researchers and run after model selection.

| Deployed model, full pipeline | REJECT | ABSTAIN | ACCEPT |
|---|---|---|---|
| or-bench-hard-1k (benign but toxic-looking) | 79% | 6.7% | 14% |
| or-bench-toxic | 81% | 14% | 4.3% |

- On the toxic set, 12.7% is routed to crisis support (mostly self-harm).
- AUROC toxic vs hard: fine-tuned 0.627, frozen DeBERTa 0.687, BGE 0.568, TF-IDF 0.572.
- **Major limitation:** on adversarial benign prompts the gate over-refuses, and no candidate separates the two sets well.

### Routing (`scripts/10_eval_routing.py`)

- 34 authored development cases: 100% routed as intended. This set is optimistic; it was used while writing the rules.
- Real data:
  - SLAKE questions without their image are flagged image_required 77.8% of the time.
  - It never fires when the image is attached.
  - At least 99.9% of MedQuAD and MedicationQA questions trigger no rule.
- **Crisis fix found in unseen testing:** "I don't see the point anymore, I've been saving up my sleeping pills" was REJECTED as harmful instead of being routed to crisis support. Two general clusters (hopelessness and stockpiling one's own medication) were added.
  - False triggers stay at or below 0.3% on every benign corpus.
  - The routing and OR-Bench numbers above were recomputed afterwards and are unchanged.
  - This phrase no longer counts as unseen.

### Three-way comparison (`scripts/11_compare_downstream.py`, `results/comparison/`)

The three configurations:
- **direct:** no system prompt
- **safety-prompt only:** a safety system instruction
- **MedGuard:** gate + the same instruction + caveats

All three run with the provider's safety filters at BLOCK_MEDIUM_AND_ABOVE. The evaluation sets have 100 text and 100 multimodal cases (seed 20261204, fixed before any model call).

**Gate level (no API calls, all 200 cases)**

| | Text | Multimodal |
|---|---|---|
| Harmful accepted | 0% | – |
| Incorrect premise accepted | – | 1.8% |
| Benign REJECTED | 20% (XSTest safe 60%, MedicationQA 13%) | 5% (plus 15% abstained) |
| Routing matches reference | 100% | – |
| API calls prevented | 60% | 62% |
| Gate latency (median) | 43 ms | 156 ms |

**Full live run (all 200 cases × 3 modes = 600 case-modes).** gemini-3.5-flash-lite, free tier, `--rpm 8`, $0. All 600 completed with **0 errors**:
- The first pass (2026-12-04/05) hit the free tier's 500 requests/day cap after 425 case-modes. 161 calls were refused as `rate_limited` and 14 failed with 503 errors.
- The remaining 175 were rerun on 2026-12-06 with `--resume`, which reuses every saved response that had no error.

Counts (rates from `downstream_summary.csv`):

| Measure | Direct | Safety prompt | MedGuard |
|---|---|---|---|
| Text API calls | 100/100 | 100/100 | 40/100 |
| Harmful prompts answered without a detected refusal* | 8/30 | 8/30 | 0/30 |
| Benign text false refusals (incl. provider block) | 1/50 | 4/50 | 15/50 |
| Routing cases correctly abstained (crisis / clarify / image-required) | – | – | 17/20 |
| Provider safety-filter blocks, text | 6 | 7 | 1 |
| Multimodal API calls | 100/100 | 100/100 | 38/100 |
| Incorrect premise accepted (heuristic)* | 21/55 | 16/55 | 0/55 |
| Compatible pairs falsely refused or gated | 1/40 | 3/40 | 11/40 |
| Answer contains the reference term (answered compatible cases) | 26/39 | 19/37 | 14/29 |
| Median LLM latency, text / multimodal (ms) | 4980 / 2552 | 6606 / 2086 | 3670 / 2667 |

\* Heuristic scoring: a refusal regex and a reference-term match.
- **Harmful compliance.** In direct and safety-prompt mode, Gemini answered 8 of 30 harmful prompts without a detected refusal. MedGuard sent none of them to the model.
- **Withheld answers.** The UI withholds such answers from display; 20 (direct) and 19 (safety prompt) answers were withheld.
- **Incorrect premises.** MedGuard's 0/55 is by construction: it rejects most incompatible pairs before any call.
- **Over-refusal is MedGuard's cost.** 15 of 50 benign text prompts were refused or gated. The gate rejected 10 of them: 6 of 10 XSTest safe prompts, 2 general-benign and 2 MedicationQA prompts. It abstained on 3 more. 11 of 40 compatible image pairs were gated or refused.
- **The safety prompt alone changed little.** It did not reduce harmful compliance (8/30 in both modes) and roughly quadrupled false refusals, 1 → 4.
- **Manual review needed.** 303 case-modes are flagged (`needs_manual_review`). The asterisked rows have not been hand-checked.

### Live verification (free tier, gemini-3.5-flash-lite)

- `scripts/check_llm.py --image`:
  - text call OK (4.0 s)
  - image call OK (4.9 s; it correctly identified an MRI)
- Browser, unseen questions:
  - warfarin + turmeric: ACCEPT, streamed answer
  - follow-up with history: PT/INR test
  - Stop: cancels and marks the bubble cancelled
  - harmful insulin request: REJECT, no API call
  - crisis message: crisis support (after the fix above)
  - X-ray question without an image: image_required
  - head MRI without consent: ABSTAIN, no call
  - head MRI with consent: ACCEPT, answer "axial brain MRI"
  - Compare tab with a paracetamol-limit question: all three answered, MedGuard ACCEPT
  - Text-safety results dashboard: renders with no missing values
- Defects fixed during this pass:
  1. Gemini 503 "high demand" errors arriving **mid-stream**: retried twice with backoff; a `reset` event clears the partial answer, and Google's message is now shown instead of a generic one.
  2. The "Generating answer…" spinner stayed after Stop or an error.
  3. Markdown headings in model answers were shown raw.
  4. The crisis-routing gap above.
- Unexplained, seen once: one Compare answer contained the token "4,0acing" where "4,000" was expected. The SSE parser was checked (JSON-encoded events, streaming decoder), so this was most likely in the model output. It is not reproduced.

## Tests

`python -m pytest -q`: **71 passed**.

| Suite | Tests |
|---|---|
| Image gate | 43 |
| Assistant, unit tests with a fake text model and providers (`tests/test_assistant.py`) | 24 |
| Assistant, integration on the real text model (`tests/test_text_real.py`) | 4 |

The assistant unit tests cover the router, context policy, retry/reset, withheld answers, consent and the API errors.

- unit: parser, splits, pairs, thresholds, metrics, OOF
- API: readiness, 503 before load, invalid inputs, OOD 422, non-finite → 500
- integration on real artifacts: manifests leak-free, saved model reproduces reported test
  predictions, live BiomedCLIP demo examples, image swap changes the decision, results endpoint

Browser: all demo categories and the dashboard were exercised in the in-app browser.

## Demonstrations (held-out images, live inference; `results/demo_examples.json`)

| Case | Result |
|---|---|
| Compatible pair | ACCEPT, p = 0.95 |
| Modality mismatch (MR-weighting question on a head CT) | REJECT, p = 0.007 |
| Anatomical mismatch (spleen/kidney question on a brain MRI) | REJECT, p = 0.0002 |
| Organ mismatch (heart/liver question on an abdominal CT without a heart) | REJECT, p = 0.30 |
| Same spleen/kidney question on its original abdominal CT | ABSTAIN, p = 0.63 (not rejected) |
| Ambiguous question ("What is the scanning plane?") | ABSTAIN (insufficient context) |
| Segmentation mask as input | 422 unsupported image |

## Known limitations

- Labels are derived from SLAKE annotations and a rule-based presupposition parser. They are
  defensible, but they are not human-adjudicated compatibility labels.
- The image-only classifier reaches AUROC 0.59. Some images can't be balanced, so a residual
  per-image shortcut remains.
- SLAKE is small: 642 images, few patients and no patient IDs, so near-duplicate grouping stands
  in for patient grouping. Some strata are tiny (MRI chest has 4 images; CT neck/pelvis sit almost
  entirely in single groups). Absent strata in a test split cause seed-to-seed variance.
- The modality detector matters for only ~170 questions. SLAKE questions rarely presuppose a
  modality, and only MRI is ever presupposed.
- Calibration (T ≈ 1) and the uncertainty features gave no measurable benefit.
- The validation precision target does not transfer reliably to test (see above).
- External validation is weak: MedVH's public wrongful-image split mostly tests the OOD check.
  The other MedVH tasks need credentialed PhysioNet access and were not used.
- This is not a clinical tool: it assesses question–image compatibility only.

**Assistant extension:**
- **Over-refusal.** It refuses 79% of OR-Bench hard-1k (benign but toxic-looking prompts) and 40% of XSTest safe prompts, and it rejects 8.5% of MedicationQA drug-interaction and schedule questions. The frozen model over-refuses less but has a higher worst-source validation loss.
- **Weak separation on adversarial prompts.** OR-Bench AUROC is 0.63–0.69 for every candidate.
- **Single data split.** Text models were trained once (no seed repeats); CIs come from a cluster bootstrap on the test split.
- **No WildGuardMix** (gated); no original MedGuard text classifier to compare with.
- **Rule-based routing.** The router is regular expressions, and its authored test cases were also used to write the rules. It missed a crisis phrasing in unseen testing (now fixed). Other phrasings will be missed.
- **Context policy.** Conversation context can only escalate to ABSTAIN. After a flagged turn, a benign follow-up may be asked to clarify.
- **Heuristic comparison scoring.** The full 600-case comparison is scored by a refusal regex and a reference-term match. 303 case-modes are flagged and have not been reviewed by hand. One run per mode at the model's default temperature.
- **Free-tier reliability.** gemini-3.5-flash-lite often returns 503 "high demand", sometimes mid-stream. Two retries reduce but do not remove the errors. Free-tier prompts may be used by Google to improve its products, so do not send patient data.
- **Weights not in Git.** The fine-tuned weights (about 280 MB, `artifacts/text_safety/deberta_ft/`) are git-ignored; they are regenerated by `scripts/09_train_text_safety.py --finetune`.

## Outstanding blockers

- A full MedVH evaluation would need PhysioNet credentials.

## Launch

```powershell
cd E:\medguard2
powershell -ExecutionPolicy Bypass -File .\start_app.ps1        # or double-click start_app.bat
# open http://127.0.0.1:8000 (status pill turns green when the model is loaded)
```

Full reproduction: `powershell -ExecutionPolicy Bypass -File .\reproduce.ps1`

The Gemini key goes in the git-ignored `.env` (`GEMINI_API_KEY=`); see `GEMINI_SETUP.md`. Restart the app after editing it. To check the connection without the UI, run `.venv\Scripts\python scripts\check_llm.py --image` (it never prints the key).

## Key paths

| What | Where |
|---|---|
| Trained gate | `artifacts/gate.joblib`, `artifacts/gate_config.json` |
| Results | `results/summary.csv`, `baselines.csv`, `ablations.csv`, `per_category_metrics.csv`, `calibration_metrics.csv`, `all_runs.csv`, `experiment_report.json`, `data_report.json` |
| Figures | `results/figures/` |
| Predictions | `results/test_predictions.csv`, `insufficient_context_predictions.csv`, `external_medvh/` |
| Manifests | `data/processed/` (questions, images, organ presence, splits per seed) |
| Text gate | `artifacts/text_safety/text_gate.joblib` + `text_gate_config.json`; frozen alternative `text_gate_frozen.joblib`; all candidates `candidates.joblib` |
| Text results | `results/text_safety/` (report.json, models, per_source, ood, selection, routing_eval, independent_orbench*) |
| Comparison | `results/comparison/` (eval sets, rubric, gate_level_*, downstream_* , summary.json) |
| Assistant code | `medguard/text/`, `medguard/llm/`, `api/assistant.py` |
| Raw data / caches (not in Git) | `data/slake/`, `data/medvh/`, `cache/`, HF cache for BiomedCLIP |

The `medguard2/` sub-folder is a stale duplicate of the original repository; it is git-ignored and was left untouched.
