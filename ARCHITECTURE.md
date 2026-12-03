# Architecture

## Task and labels

A pair *(image, question)* is **compatible** when the question can sensibly be answered for the
image. Labels come only from SLAKE's own annotations:

- **Presupposition parsing** (`question_parse.py`). A question presupposes an entity when it can't
  be answered without it ("Where is the liver?", "What is the MR weighting?"). Existence and
  identity checks ("Does the picture contain liver?", "Is this a CT?") presuppose nothing, since
  "no" is a valid answer for any image. Only their location clause counts ("…on the lower right
  lung"). Organs map to regions; regions have an adjacency graph (head–neck–chest–abdomen–pelvis).
- **Positive:** a question with its own image (1,859 of 7,033 English questions presuppose
  something; all are consistent with their own image).
- **Negatives** (same split/fold only):
  - *modality*: the presupposed modality differs (e.g. MR-weighting question on a CT).
  - *anatomy*: the image region is neither the presupposed region nor adjacent to it.
  - *organ*: same modality, compatible region, but SLAKE explicitly records the organ as absent
    (an existence question answered "no").
- **Insufficient context:** questions with no presupposition are an unlabelled evaluation set.
  The policy is to ABSTAIN, because compatibility can't be verified.

## Leakage and shortcut controls

- SLAKE has no patient IDs. Images are grouped when BiomedCLIP cosine > 0.97, or when they are
  consecutive SLAKE IDs with the same modality/location and cosine > 0.93 (slices of one scan).
  The result is 397 groups for 642 images; whole groups go to train/val/test (60/20/20,
  stratified by modality × region).
- Training groups are split into 5 folds. Negatives never cross folds, so out-of-fold detector
  features are clean.
- Every labelled question appears exactly once as a positive and once as a negative, so text
  alone is uninformative (text-only AUROC = 0.500).
- Negative images are drawn against a per-image budget, and questions are pruned until no image
  is a positive more than once beyond its negatives. Image-only AUROC is 0.594, a residual
  shortcut that is reported rather than hidden.

## Model (`gate.py`)

All components sit on frozen BiomedCLIP 512-d embeddings and are trained on the training split only.

| Detector | Inputs | Output features |
|---|---|---|
| A. Modality | LR probe image→{CT, MRI, X-Ray}; parser modality | P(image modality ∈ presupposed), mentioned flag, entropy |
| B. Anatomy | LR probe image→5 regions; parser regions; LR text probe question→region | P(region ∈ presupposed ∪ adjacent), strict agreement, learned agreement, entropies |
| C. Semantic | 5-model bootstrap ensemble of LR on [i⊙t, \|i−t\|]; raw cosine; per-organ presence probes (SLAKE labels + region-implied absence) | ensemble mean logit and sd, cosine, min P(presupposed organ present) |

- **Fusion:** LR (selected on validation log-loss over GBM), trained on out-of-fold detector
  features. Val/test features come from detectors refit on the whole training split.
- **Calibration:** temperature scaling on validation.
- **Decision:** accept if p ≥ τ_a, reject if p ≤ τ_r, otherwise abstain. τ_a and τ_r are the
  loosest thresholds that reach 0.95 precision on validation (≥10 pairs each). Questions without
  a presupposition always abstain.
- **Unsupported input:** an image whose max cosine to the training images falls below
  (lowest validation score − 0.04) is refused with HTTP 422.

## Evaluation protocol (`experiments.py`)

Every model, baseline or ablation, gets the same treatment: trained on train, temperature-scaled
and thresholded on validation, reported on test. This runs for 5 seeds; each seed re-draws the
split, the folds and the negatives. Seed 0 adds cluster-bootstrap 95% CIs (resampling questions)
and provides the saved artifact.

## Service (`api/`)

The gate artifact loads at startup in a background thread, followed by a self-test forward pass.

- `/api/health` reports `loading | ready | error`.
- `/api/ready` and `/api/assess` return 503 until the gate is ready.
- Invalid input returns 400/413/422 with a code; non-finite model output returns 500.
- A failure is never returned as a successful prediction.
