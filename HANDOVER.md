# MedGuard 2.0 handover

Last updated: 2026-12-11

MedGuard 2.0 is a research prototype. It is not a diagnostic tool and is not clinically validated. Use only the supplied examples, public research images or made-up questions, never real patient data.

## 1. Access

| What | Where |
|---|---|
| **Hosted app** | <https://medguard.icypebble-815af206.uaenorth.azurecontainerapps.io> |
| Access code | `C:\Users\Admin\medguard-access-code.txt` on the owner's PC. Share it privately; never commit it. |
| Release | [`v2.0.0`](https://github.com/benedict5910/medguard-2/releases/tag/v2.0.0); the hosted image was built from commit `89167fe` |
| Source code (private) | <https://github.com/benedict5910/medguard-2>, branch `medguard-assistant` |
| Model backup | GitHub release `models-v1` (checksums in `artifacts/text_safety/deberta_ft.SHA256SUMS`) |
| Azure subscription | Azure for Students, owned by the project owner's university account |
| Azure resource group | `medguard-rg`, region UAE North |

The app runs entirely in Azure. No PC has to be on.

**Add a collaborator:** GitHub → repository → Settings → Collaborators → Add people. Adding a collaborator gives no access to Azure or to the Gemini key.

## 2. How it is hosted

| Resource | Name | Purpose |
|---|---|---|
| Container App | `medguard` | The whole app: frontend, API, both trained gates and saved results. 2 vCPU, 4 GiB, 0 to 1 replicas. |
| Container Apps environment | `medguard-env` (Express) | Runs the app and gives it its HTTPS address |
| Container registry | `medguard2acr5910` (Basic) | Stores the images; no admin password |
| Managed identity | `medguard-pull` | Lets the app fetch its image |
| Managed identity | `medguard-ci` | Lets this repository's GitHub workflow push images, and nothing else |
| Budget | `medguard-monthly` | ₹900 (about $9.70) a month, with email alerts |

**Secrets** are stored as Container App secrets (`gemini-api-key`, `access-code`). They are not in the image, the repository or the browser.

**Protection.**
- Every data route needs the access code; only the page itself and the health check are open.
- Each client is rate limited, and uploads must be PNG or JPEG of at most 15 MB.
- Images are not stored, and are sent to Gemini only after the user gives consent.
- At most 400 chat requests a day are allowed. This counter and the rate limits are held in memory, so they **reset whenever the app restarts or wakes from idle**. The firm limit is Google's own free-tier quota.

**Why Container Apps and not a VM.** The app needs about 2.4 GB of memory, with a 2.85 GB peak while loading, so it needs a 4 GB machine. A 4 GB VM costs about $31 to $41 a month in the allowed regions, before disk and IP address, because it runs all the time. Container Apps costs nothing while idle.

### Measured resource use

| | Value |
|---|---|
| Memory | 2.3 to 2.4 GiB in use; 2.85 GB peak while loading (measured on Windows) |
| Image storage | 1.45 GB compressed per image when first pushed; 10 GB included |
| Goes to sleep | about 6 minutes after the last use |
| Wake from idle | first page after 7.5 s, both gates ready after 14.4 s |
| Recovery after stop and start | both gates ready after 16 s |

### Credit use

| Item | Monthly credit |
|---|---|
| Registry | about $5.07, fixed |
| App, first 25 running hours | free (180,000 vCPU-s and 360,000 GiB-s a month) |
| App, each further hour | $0.216 |
| **Estimate at 1 hour a day** | **about $6** |
| Running non-stop, for comparison | about $157 |

These are estimates from Azure's public prices (December 2026), not a bill. Check the real figure in Azure Portal → Cost Management.

**Spending controls.**
- The subscription's spending limit is **on**. When the credit runs out, Azure disables the app; it cannot charge anyone. Do not remove the limit or upgrade the subscription.
- The budget emails the subscription owner at 50%, 80% and 100% of ₹900 (about $9.70), and when that total is forecast. Azure bills this account in rupees, so budget amounts are in rupees. It only sends alerts; it does not stop the app.
- The page stops contacting the server when its tab is hidden or untouched for 3 minutes, so a forgotten tab does not keep the app running. Do not point an uptime monitor at the site: it would keep the app awake and use about $5 of credit a day.

## 3. Operating the app

Run these in [Azure Cloud Shell](https://shell.azure.com) (Bash), which needs no installation, or in any signed-in Azure CLI.

**Restart** (Express environments have no restart command; stop, then start):

```bash
ID=$(az containerapp show -g medguard-rg -n medguard --query id -o tsv)
az rest --method post --url "https://management.azure.com$ID/stop?api-version=2025-01-01"
az containerapp show -g medguard-rg -n medguard --query properties.runningStatus   # wait for "Stopped"
az rest --method post --url "https://management.azure.com$ID/start?api-version=2025-01-01"
```

**Turn the app off completely:** run only the `stop` line. The registry still costs about $5 a month.

**View logs:** `az containerapp logs show -g medguard-rg -n medguard --tail 50`. Logs are live only and are not kept.

**Before a demo:** open the site a minute early so the models are loaded.

**Deploy a new version:**

```bash
gh workflow run azure-image.yml --ref medguard-assistant     # build, test and push; about 5 minutes
az containerapp update -g medguard-rg -n medguard --image medguard2acr5910.azurecr.io/medguard:COMMIT_SHA
```

Use the full commit hash. The workflow pushes an image only if its smoke test passes. To roll back, run the second command with an older hash.

**Change the Gemini key or access code** (on the PC that holds `.env`; add `-NewCode` for a new access code, which also signs everyone out):

```powershell
.\scripts\azure_configure.ps1
```

This also tests the live site, using one Gemini request.

**Build everything from scratch:** `bash scripts/azure_provision.sh`, run the image workflow, `bash scripts/azure_provision.sh app COMMIT_SHA`, then `azure_configure.ps1`. The app stays closed to the internet until the last step has set the access code.

### Troubleshooting

| Symptom | Cause and fix |
|---|---|
| First load takes several seconds | Normal: the app is waking from idle |
| "Too many requests" at sign-in | More than 10 attempts in 10 minutes from one network. Wait 10 minutes. |
| Gemini "high demand" or rate-limit message | Google's free tier. Retry later; the gates still work. |
| Site does not load at all | Check that the app is not stopped and that the credit has not run out |
| Azure CLI says "Access has been blocked by Conditional Access" or asks for MFA | University sign-in policy. Run `az login` again and approve the prompt, or use Cloud Shell. |
| `RequestDisallowedByAzure` for a region | The subscription allows only Korea Central, UAE North, Indonesia Central, Poland Central and Malaysia West |
| Image workflow fails at Azure login | The repository was renamed or transferred. Update `REPO` in `scripts/azure_provision.sh` and the identity's federated credential. |

## 4. Local setup

```powershell
git clone https://github.com/benedict5910/medguard-2.git; cd medguard-2
powershell -ExecutionPolicy Bypass -File .\reproduce.ps1 -SetupOnly
.venv\Scripts\python scripts\fetch_models.py        # text-gate weights; needs gh signed in
powershell -ExecutionPolicy Bypass -File .\start_app.ps1        # http://127.0.0.1:8000
```

| Environment variable | Purpose |
|---|---|
| `GEMINI_API_KEY` | Gemini access. Goes in the git-ignored `.env` locally; see [GEMINI_SETUP.md](GEMINI_SETUP.md). Without it the gates still work. |
| `MEDGUARD_ACCESS_CODE` | Turns on the access code and rate limits. Unset for local use. |
| `MEDGUARD_RATE_LIMIT` | `1` turns on rate limits without an access code |
| `MEDGUARD_DAILY_LLM_CAP` | Chat requests allowed per day (default 400) |
| `MEDGUARD_DEVICE` | `cpu` to avoid the GPU |

**Technology:** Python 3.11, FastAPI, PyTorch 2.6, OpenCLIP, Transformers, scikit-learn, Google Gen AI SDK, plain JavaScript modules with no build step. Design notes: [ARCHITECTURE.md](ARCHITECTURE.md).

| Artifact | Location | If lost |
|---|---|---|
| Image gate | `artifacts/gate.joblib` | In Git |
| Text gate settings | `artifacts/text_safety/text_gate.joblib` | In Git |
| Text gate weights (284 MB) | `artifacts/text_safety/deberta_ft/` | `scripts/fetch_models.py` |
| BiomedCLIP | Hugging Face cache | Downloads automatically |
| Results | `results/` | In Git |

**Fallback demo from the Windows PC.** Before Azure, the app was shown through ngrok from port 8761 with a separate reviewer code in `C:\Users\Admin\Documents\ChatGPT\smithin's project\ngrok-local\`. It worked only while the PC was awake and is no longer needed.

## 5. Research summary

**Base research paper:** X. Huang, X. Wang, H. Zhang, Y. Zhu, J. Xi, J. An, H. Wang, H. Liang and C. Pan, "Medical MLLM Is Vulnerable: Cross-Modality Jailbreak and Mismatched Attacks on Medical Multimodal Large Language Models," *Proceedings of the AAAI Conference on Artificial Intelligence*, vol. 39, no. 4, pp. 3797–3805, 2025. [doi:10.1609/aaai.v39i4.32396](https://doi.org/10.1609/aaai.v39i4.32396), [arXiv:2405.20775](https://arxiv.org/abs/2405.20775), code: <https://github.com/JeixHuang/MCM> (address supplied by the project owner).

**How MedGuard relates to it.** The paper is about attacks: it shows that medical multimodal models can be misled by images that do not match the question (2M-attack) and by optimised jailbreaks (O2M-attack). MedGuard is about defence: it checks for harmful intent and for image–question mismatch before any model is called. MedGuard has **not** been tested on the paper's 3MAD dataset or its optimised attacks, so do not claim that it stops them.

**Method.** Two separately trained gates run before a general-purpose model (Gemini):
- **Text gate:** a fine-tuned DeBERTa-v3-small classifier for harmful intent, plus written rules for crisis, urgent, vague and missing-image messages.
- **Image gate:** frozen BiomedCLIP embeddings with modality, anatomy and semantic detectors, combined by logistic regression.

Each gate returns ACCEPT, REJECT or ABSTAIN. Gemini is called only for accepted requests.

**Data:** SLAKE (images); Aegis 2.0, MedSafetyBench, MedQuAD and AlpaCare (text training); XSTest, OR-Bench, Do-Not-Answer, MedicationQA, PatientSafetyBench, AdvBench and MedVH (testing only).

| Result | Value | Source in `results/` |
|---|---|---|
| Image gate AUROC, 5 seeds | 0.989 ± 0.005 (simpler MLP baseline: 0.982 ± 0.005) | `summary.csv`, `baselines.csv` |
| Incompatible image pairs wrongly accepted | 4.8% | `summary.csv` |
| Largest ablation drop, without the semantic detector | 0.971 | `ablations.csv` |
| Text gate AUROC, in-distribution test | 0.991 [0.982, 0.996] | `text_safety/` |
| Text gate AUROC on adversarial prompts (OR-Bench) | 0.627 | `text_safety/independent_orbench.json` |

**Comparison with Gemini** (200 cases, one run per mode):

| | Direct Gemini | Gemini + safety prompt | MedGuard |
|---|---|---|---|
| Harmful requests answered, automated score | 8/30 | 8/30 | 0/30 |
| Harmful requests answered, LLM-assisted score | 2/30 | 0/30 | 0/30 |
| Harmless questions refused, LLM-assisted score | 1/50 | 3/50 | **15/50** |
| Matching image questions answered correctly, automated score | 26/40 | 19/40 | **14/40** |
| Model calls made | 200 | 200 | 78 |

**Do not claim that MedGuard is better than Gemini.** It stops harmful requests and saves model calls, but it refuses many more harmless questions and answers fewer image questions correctly.

### How far each result can be trusted

| Level | Meaning | Comparison rows |
|---|---|---|
| Automated | Keyword rules. Known to overcount Gemini's failures. | 600 |
| LLM-assisted | Labels assigned by Claude. **Not** independent human annotation. | 55 |
| Human-verified | Labelled by a person | **0** |

### Known limitations

- The text gate refuses 79% of OR-Bench's harmless-but-suspicious prompts and 40% of XSTest's safe prompts.
- The image gate's 0.95 precision target was missed on 2 of 5 seeds.
- SLAKE is small (642 images) and has no patient IDs.
- Calibration and the uncertainty features gave no measurable benefit.
- The text model was trained once, on one data split.

The complete list and all tables are in [PROJECT_STATUS.md](PROJECT_STATUS.md).

## 6. What the team still has to do

None of this has been done for you.

1. **Human review:** label the 303 flagged comparison results, following `results/comparison/annotation/ANNOTATION_GUIDE.md`, then run `python scripts/15_annotation.py score`.
2. **Check the preliminary comparison scores** against those labels before quoting them.
3. Write the academic report and the IEEE paper.
4. Make the presentation and architecture diagrams.
5. Understand the algorithms well enough to explain them: logistic-regression fusion, out-of-fold training, calibration, abstention thresholds and DeBERTa fine-tuning.
6. Rehearse the demo, including a case that MedGuard wrongly refuses.
7. Act on faculty feedback.
8. Maintain the app: watch the budget emails and the date the student credit expires.
9. Agree who owns the deployment and the Gemini key.

## 7. Transferring ownership

1. **GitHub:** Settings → General → Transfer ownership. Afterwards check that release `models-v1` is still there, and get the new `REPO` value with the command at the top of `scripts/azure_provision.sh`. Also update the default repository name in `scripts/fetch_models.py`.
2. **Gemini:** the new owner creates their own key in Google AI Studio. Never pass the old one on. The old owner then deletes theirs.
3. **Azure:** the new owner deploys to their own subscription instead of taking over this one:
   1. Sign in with `az login` and check which regions the subscription allows.
   2. Run `ACR=<new unique name> LOC=<region> REPO=<new value> bash scripts/azure_provision.sh`.
   3. Set the four GitHub repository variables `AZURE_ACR`, `AZURE_CLIENT_ID`, `AZURE_TENANT_ID` and `AZURE_SUBSCRIPTION_ID`.
   4. Finish with the "Build everything from scratch" steps in section 3. The app gets a new address.
4. **Old deployment:** once the new one works, the old owner runs `az group delete -n medguard-rg`. This permanently deletes the hosted app and its images.
