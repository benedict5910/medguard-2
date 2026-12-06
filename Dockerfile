# syntax=docker/dockerfile:1.7
# MedGuard 2.0, CPU container: FastAPI backend + six-page frontend, real BiomedCLIP and DeBERTa inference.
# Works on Hugging Face Docker Spaces (port 7860, uid 1000) and Google Cloud Run (honours $PORT).
#
#   docker build --secret id=GITHUB_TOKEN,env=GITHUB_TOKEN -t medguard .
#   docker run -p 7860:7860 -e GEMINI_API_KEY -e MEDGUARD_ACCESS_CODE medguard
#
# The fine-tuned text-gate weights come from the build context if present (artifacts/text_safety/deberta_ft/),
# otherwise from the private GitHub release via a build secret. No credential is stored in any layer.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/opt/hf HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false \
    MEDGUARD_DEVICE=cpu OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PORT=7860

RUN useradd -m -u 1000 app
WORKDIR /app

# 1. Dependencies (cached layer): CPU-only torch, then the pinned runtime set.
COPY requirements-deploy.txt .
RUN pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements-deploy.txt

# 2. Bake BiomedCLIP (public, ~750 MB) into the image so cold starts never download it.
RUN python -c "import open_clip as oc; m='hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'; oc.create_model_from_pretrained(m); oc.get_tokenizer(m)" \
 && chmod -R a+rX /opt/hf
ENV HF_HUB_OFFLINE=1

# 3. Application code, trained gate artefacts, saved results and the 7 demo images.
COPY --chown=app:app . .

# 4. Fine-tuned text-gate weights: verified against artifacts/text_safety/deberta_ft.SHA256SUMS.
RUN --mount=type=secret,id=GITHUB_TOKEN,required=false \
    if [ -f /run/secrets/GITHUB_TOKEN ]; then export GITHUB_TOKEN="$(cat /run/secrets/GITHUB_TOKEN)"; fi; \
    python scripts/fetch_models.py && chown -R app:app artifacts

USER app
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
  CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"7860\")}/api/health', timeout=4)"
CMD ["sh", "-c", "exec uvicorn api.server:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips='*' --timeout-keep-alive 75"]
