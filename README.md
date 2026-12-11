# MedGuard 2.0: Uncertainty-Aware Cross-Modal Reliability Gating for Robust Medical VQA

> **Branch `medguard-assistant`** adds a conversational medical AI safety assistant: a trained
> text harmful-intent gate, rule-based routing (crisis, urgent, missing image, clarification), the
> existing cross-modal gate for attached scans, and a Gemini downstream model with streaming chat
> and a direct / safety-prompt / MedGuard comparison view. Setup: [GEMINI_SETUP.md](GEMINI_SETUP.md).
> Results and limitations: [PROJECT_STATUS.md](PROJECT_STATUS.md). The original multimodal pipeline
> below is unchanged.
>
> The web app has six pages: Overview, AI Assistant, Image Reliability Lab, Comparative
> Evaluation, Research Results and Methodology. Every number on them is loaded from `results/`.
> Comparison outcomes are labelled *automated*, *LLM-assisted* or *human-verified*, and none is
> human-verified yet.

MedGuard sits in front of a medical VQA model. Given an image and a question, it asks whether
the question can sensibly be answered for that image (compatibility) and returns
**ACCEPT / REJECT / ABSTAIN**, a calibrated probability, the individual detector signals and
an explanation. It is a research prototype: it **does not diagnose and is not clinically validated**.

Everything runs locally on frozen BiomedCLIP embeddings
(`microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`) with SLAKE (English) as the dataset.

## Headline results (SLAKE, held-out test images, 5 seeds; full tables in `results/`)

| Model | AUROC | Acc | ECE | Coverage | Selective acc. | Incompatible accepted |
|---|---|---|---|---|---|---|
| Text-only classifier | 0.500 ± 0.000 | 0.500 | – | 0% | – | – |
| Image-only classifier | 0.594 ± 0.028 | 0.570 | – | 0% | – | – |
| Raw BiomedCLIP cosine | 0.861 ± 0.021 | 0.781 | 0.049 | 33% | 0.936 | 3.1% |
| Rule: modality + anatomy | 0.882 ± 0.029 | 0.882 | 0.033 | 38% | 0.998 | 0.0% |
| End-to-end MLP on embeddings | 0.982 ± 0.005 | 0.922 | 0.031 | 95% | 0.942 | 6.7% |
| **MedGuard fusion (LR)** | **0.989 ± 0.005** | **0.940** | 0.033 | 97% | 0.950 | 4.8% |

Text-only and image-only baselines near chance show that the dataset construction does not
leak the label through either input alone. The gain over a plain end-to-end MLP is small but
consistent across seeds. Calibration and the uncertainty features bring **no measurable gain**,
and organ-level mismatches stay hard: 21% of them are wrongly accepted. See
[PROJECT_STATUS.md](PROJECT_STATUS.md) for the honest summary and limitations.

## Quick start (Windows)

```powershell
powershell -ExecutionPolicy Bypass -File .\reproduce.ps1     # venv, data, embeddings, training, results, tests
powershell -ExecutionPolicy Bypass -File .\start_app.ps1     # http://127.0.0.1:8000
```

The trained gate (`artifacts/gate.joblib`), split manifests and results are committed, so after
`reproduce.ps1 -SetupOnly` the app starts without retraining. BiomedCLIP weights (~800 MB) are
downloaded on first use to the Hugging Face cache.

## Hosted demo

The complete app runs on Azure Container Apps at
<https://medguard.icypebble-815af206.uaenorth.azurecontainerapps.io>. It needs an access code, and it sleeps when
idle, so the first visit takes about 15 seconds. Deployment, costs, restart steps and ownership transfer:
[HANDOVER.md](HANDOVER.md).

## Pipeline (each step resumable)

```powershell
.venv\Scripts\python scripts/01_prepare_slake.py        # download SLAKE (HF BoKelvin/SLAKE), labels, question parsing, organ presence
.venv\Scripts\python scripts/02_embed.py                # BiomedCLIP image + question embeddings -> cache/
.venv\Scripts\python scripts/03_build_dataset.py        # near-duplicate groups, splits, labelled pairs (seeds 0-4) -> data/processed/splits
.venv\Scripts\python scripts/04_train_evaluate.py       # detectors, fusion, calibration, baselines, ablations -> results/, artifacts/
.venv\Scripts\python scripts/05_figures.py              # results/figures/*.png
.venv\Scripts\python scripts/06_demo_and_latency.py     # held-out demo examples, OOD check, latency
.venv\Scripts\python scripts/07_external_medvh.py       # MedVH wrongful-image external check
.venv\Scripts\python scripts/08_prepare_text_safety.py  # text-safety data: download, dedup, grouped splits
.venv\Scripts\python scripts/09_train_text_safety.py --finetune-only   # fine-tune DeBERTa-v3-small (~70 min on a T1000)
.venv\Scripts\python scripts/09_train_text_safety.py  # baselines, frozen encoders, evaluation, model selection
.venv\Scripts\python scripts/10_eval_routing.py       # router evaluation
.venv\Scripts\python scripts/11_compare_downstream.py # 100+100 case comparison (gate level; --execute calls Gemini)
.venv\Scripts\python scripts/12_independent_eval.py   # unselected OR-Bench prompts
.venv\Scripts\python scripts/13_operating_point.py    # validation-only threshold sweeps and candidate selection
.venv\Scripts\python scripts/14_fresh_text_test.py     # untouched text test of original vs candidate thresholds
.venv\Scripts\python scripts/15_annotation.py build    # review sheet for flagged comparison outcomes (then: score)
.venv\Scripts\python scripts/check_llm.py --image     # one tiny text + image call to verify the API key
.venv\Scripts\python -m pytest -q                       # unit + API + integration tests
```

## Layout

```
medguard/data/question_parse.py  presupposition parser (modality / region / organ)
medguard/data/slake.py           SLAKE loading, label normalisation, organ-presence evidence
medguard/data/splits.py          near-duplicate grouping, grouped stratified splits, folds
medguard/data/pairs.py           compatible / incompatible pair construction with shortcut controls
medguard/gate.py                 detectors A-C, OOF stacking, fusion, calibration, thresholds, OOD
medguard/experiments.py          baselines, ablations, per-category metrics (one protocol)
api/                             FastAPI service (real inference, readiness, error handling)
web/index.html, web/assets/      six-page app (vanilla ES modules, no build step, no third-party requests)
```

Architecture notes: [ARCHITECTURE.md](ARCHITECTURE.md). Data: SLAKE (CC-BY-4.0); MedVH wrongful-image mirror (CC-BY-4.0).
