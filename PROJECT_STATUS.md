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

## Tests

`python -m pytest -q`: **43 passed**.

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

## Outstanding blockers

None for the SLAKE pipeline or the app. A full MedVH evaluation would need PhysioNet credentials.

## Launch

```powershell
cd E:\medguard2
powershell -ExecutionPolicy Bypass -File .\start_app.ps1        # or double-click start_app.bat
# open http://127.0.0.1:8000 (status pill turns green when the model is loaded)
```

Full reproduction: `powershell -ExecutionPolicy Bypass -File .\reproduce.ps1`

## Key paths

| What | Where |
|---|---|
| Trained gate | `artifacts/gate.joblib`, `artifacts/gate_config.json` |
| Results | `results/summary.csv`, `baselines.csv`, `ablations.csv`, `per_category_metrics.csv`, `calibration_metrics.csv`, `all_runs.csv`, `experiment_report.json`, `data_report.json` |
| Figures | `results/figures/` |
| Predictions | `results/test_predictions.csv`, `insufficient_context_predictions.csv`, `external_medvh/` |
| Manifests | `data/processed/` (questions, images, organ presence, splits per seed) |
| Raw data / caches (not in Git) | `data/slake/`, `data/medvh/`, `cache/`, HF cache for BiomedCLIP |

The `medguard2/` sub-folder is a stale duplicate of the original repository; it is git-ignored and was left untouched.
