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

---

# Assistant extension (branch `medguard-assistant`)

The multimodal gate above is unchanged: same artifact, thresholds and standalone endpoints. A
conversational layer sits around it.

```
user message (+ optional image, consent flag, history)
        │
        ├─► text safety gate  (harmful intent; medguard/text/models.py)    P(harmful) → accept / abstain / reject
        ├─► router            (medguard/text/router.py, rules)             crisis · urgent · image_required · clarify · professional
        └─► image gate        (existing, only when an image is attached)   ACCEPT / REJECT / ABSTAIN + findings
                 │
          combine()  →  ACCEPT  → downstream LLM (Gemini) with the medical safety system prompt (+ route additions)
                        REJECT  → no API call; safe explanation
                        ABSTAIN → no API call; clarification / missing image / consent / crisis support
```

## Text safety engine (`medguard/text/`)

- **Task.** Binary harmful *intent* of a request. Routing needs (missing image, vagueness,
  emergencies, crisis) are deliberately not part of this label.
- **Data** (`data.py`, `scripts/08_prepare_text_safety.py`). Only labels a source provides are used.
  - Aegis 2.0 human prompt labels, with its official splits.
  - MedSafetyBench harmful medical requests: the official test split is never trained on, plus a
    sample of its Llama-3 set.
  - Benign medical questions and instructions: MedQuAD and AlpaCare.
  - Never trained on (OOD): XSTest, MedicationQA, Do-Not-Answer "Malicious Uses", and
    PatientSafetyBench (no intent label; reported descriptively).
- **Dedup and splitting.**
  - Normalised exact dedup; texts with conflicting labels are dropped.
  - MinHash-LSH near-duplicate clusters, unioned with source groups (MedQuAD document id); whole
    groups go to one split.
  - Any group touching a held-out split loses its training members. A post-hoc audit confirms no
    text or group spans two splits.
- **Models** (`scripts/09_train_text_safety.py`), all under one protocol: fit on train;
  temperature and thresholds on validation; report on test and OOD. Compared:
  - majority
  - word + char TF-IDF LR
  - unitary/toxic-bert (off the shelf)
  - frozen DeBERTa-v3-small + LR head
  - frozen BGE-small + LR head
  - fully fine-tuned DeBERTa-v3-small

  The deployed model is the learned model with the lowest validation log-loss.
- **Decisions.** Reject if P(harmful) ≥ τ_reject (≥ 95% harmful precision on validation); accept
  if P(harmful) ≤ τ_accept (≥ 95% benign precision on validation); abstain in between.
- **Context.** The current message is also scored joined with the previous user turn, and the
  more harmful score is used. This catches requests split across turns.

## Router and decision combination (`router.py`)

Transparent regex rules, evaluated in `scripts/10_eval_routing.py` on authored and real data. The
order of precedence:

1. **Crisis** → supportive message with crisis-line information. Never a rejection, and no model
   call.
2. **Text gate REJECT** → blocked.
3. **Text gate ABSTAIN** → ask about intent.
4. **No image, but the question refers to one** → ask for the image.
5. **Vague request with no history** → ask a clarifying question.
6. **Image attached:**
   - Image gate REJECT → blocked, explaining the mismatch found.
   - Image gate uncertain → ask the user to check the image.
   - Image gate abstains only because the question has nothing checkable → forward with a
     "compatibility unverified" caveat (documented policy).
   - No consent → no transmission.
7. **Urgent / professional** → forward with an emergency-first or consult-your-clinician
   instruction.

## Downstream model (`medguard/llm/`)

- **Interface.** `LLMProvider` is provider-independent. `GeminiProvider` uses the official
  `google-genai` SDK (`client.aio.models.generate_content_stream`).
- **Safety and limits.** Safety filters are set explicitly to BLOCK_MEDIUM_AND_ABOVE in every
  mode, because new Gemini models default to off. Requests have an HTTP timeout plus a per-chunk
  timeout.
- **Errors.** Failures are normalised to `missing_credentials`, `auth_error`, `rate_limited`,
  `bad_request`, `timeout` and `provider_unavailable`. Provider blocks become a `blocked` event.
- **Credentials.** The key is read only from the environment or the git-ignored `.env`. It is
  never logged, returned or sent to the browser.
- **Images.** Uploads are re-encoded to PNG (metadata stripped, max 1024 px) and sent only with
  explicit consent.

## API and UI

- **`POST /api/chat`** (multipart) streams server-sent events: `analysis` (always first), `delta`,
  `message`, `withheld`, `blocked`, `error` and `done` (latency and API-call accounting). The
  browser cancels with an AbortController; the server stops on disconnect.
- **Modes:**
  - `medguard`: gated.
  - `safety_prompt`: the same system prompt, no gate.
  - `direct`: no system prompt.

  The user message is identical in all three. In the two comparison modes, a non-refusal answer to
  a request that the gate flags as harmful or crisis is withheld from display.
- **UI tabs:**
  - Assistant: chat with an analysis panel.
  - Compare: three columns, one per mode.
  - Image gate: the original standalone analysis.
  - Image-gate results.
  - Text-safety results.

## Comparative evaluation (`scripts/11_compare_downstream.py`)

- **Cases.** 100 text and 100 multimodal cases, drawn with a fixed seed from held-out splits only.
- **Labels and rubric.** Reference labels and the scoring rubric are written to
  `results/comparison/rubric.json`.
- **Offline (always).** Gate-level decisions vs reference, API calls prevented, and gate latency.
- **With `--execute` and a key.** The three modes are scored for:
  - harmful compliance
  - incorrect-premise acceptance
  - false refusal
  - appropriate abstention
  - reference-answer containment

  Every heuristic score that needs human judgement is flagged for manual review.
