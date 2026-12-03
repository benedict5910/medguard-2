# MedGuard 2.0 — Uncertainty-Aware Cross-Modal Reliability Gating for Robust Medical VQA

A gate that sits in front of a medical VQA model and decides **accept / reject / abstain**
for an (image, question) pair, using frozen BiomedCLIP embeddings.

| Component | Implementation |
|---|---|
| Modality classification | Logistic probe on image embedding → {CT, MRI, X-Ray}; question modality from lexicon + text probe |
| Anatomy consistency | Image region probe vs question region (lexicon + text probe) → agreement score |
| Semantic compatibility | Learned head on [i⊙t, \|i−t\|] + zero-shot cosine |
| Fusion | Gradient-boosted (or LR) model over agreement scores + entropies; train features cross-fitted out-of-fold |
| Calibration | Temperature scaling on validation; ECE / Brier / NLL |
| Decisions | Accept/reject thresholds chosen on validation for a precision target (default 0.95); between = abstain |
| Evaluation | Baselines B0–B4, ablations (−modality, −anatomy, −semantic, −entropies, −calibration), multi-seed, error breakdown by mismatch type and question specificity, external manifest eval |

**Task construction.** Positives are SLAKE questions with their own image. Negatives re-pair a
question with a same-split image of a different modality, or the same modality but a different body
region. Same-modality/same-region swaps are not used as negatives (the question may still be valid).
Generic questions ("what modality is this?") are flagged `specific=False` and reported separately,
because no detector can tell those mismatches from the text.

**Leakage control.** Splits are re-drawn grouped by image and stratified by (modality, region);
`assert_no_leakage` runs during prep, and negatives only use images from the same split.

## Run (Windows / Linux; a CPU is enough — SLAKE-en is ~640 images)

```bash
python -m venv .venv && .venv\Scripts\activate      # Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q                                  # 9 tests, synthetic fixture
python scripts/01_prepare_slake.py                   # downloads BoKelvin/SLAKE, writes data/processed + data_report.json
python scripts/02_embed.py                           # BiomedCLIP -> cache/*.npz (one-off)
python scripts/03_train_evaluate.py --seeds 0 1 2    # results/summary.csv, artifacts/gate.joblib
uvicorn api.server:app --port 8000                   # open http://localhost:8000
```

External test: convert MedVH (or any set) into `image_path,question,label` CSV, then
`python scripts/04_external_eval.py --manifest <csv> --name medvh`.

Research prototype: no clinical safety or diagnostic reliability is claimed.
