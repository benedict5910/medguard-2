"""Local FastAPI backend.

    uvicorn api.server:app --port 8000      then open http://localhost:8000

Endpoints
  GET  /api/health      liveness + model state (loading / ready / error)
  GET  /api/ready       200 only when the trained gate and encoder are loaded
  GET  /api/model       model configuration
  POST /api/assess      multipart: image (file), question (text)
  GET  /api/examples    held-out SLAKE demo examples;  /api/examples/{id}/image
  GET  /api/results     experiment results for the dashboard (from results/*.csv)
"""
from __future__ import annotations

import io
import json
import math
import os
import sys
import threading
import traceback
from contextlib import asynccontextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
from fastapi import FastAPI, File, Form, HTTPException, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from PIL import Image, UnidentifiedImageError  # noqa: E402

from api.service import GateService, InferenceError, InputError  # noqa: E402

GATE_PATH = Path(os.environ.get("MEDGUARD_GATE", ROOT / "artifacts" / "gate.joblib"))
RESULTS = Path(os.environ.get("MEDGUARD_RESULTS", ROOT / "results"))
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 50_000_000


class State:
    service: GateService | None = None
    status: str = "not_started"
    error: str | None = None


STATE = State()


def load_service(encoder=None):
    STATE.status = "loading"
    try:
        if not GATE_PATH.exists():
            raise FileNotFoundError(f"No trained gate at {GATE_PATH}. Run scripts/04_train_evaluate.py first.")
        STATE.service = GateService(str(GATE_PATH), encoder=encoder)
        STATE.status, STATE.error = "ready", None
    except Exception as e:  # surfaced through /api/health and 503s, never silently ignored
        STATE.service, STATE.status, STATE.error = None, "error", f"{type(e).__name__}: {e}"
        traceback.print_exc()


@asynccontextmanager
async def lifespan(app):
    if os.environ.get("MEDGUARD_NO_AUTOLOAD") != "1":
        threading.Thread(target=load_service, daemon=True).start()
    yield


app = FastAPI(title="MedGuard 2.0", version="2.0", lifespan=lifespan)


def require_service() -> GateService:
    if STATE.service is None:
        raise HTTPException(503, {"code": "model_not_ready", "status": STATE.status, "error": STATE.error})
    return STATE.service


@app.get("/api/health")
def health():
    return {"status": "ok", "model_status": STATE.status, "error": STATE.error}


@app.get("/api/ready")
def ready():
    svc = require_service()
    return {"ready": True, "device": svc.info()["device"]}


@app.get("/api/model")
def model_info():
    return require_service().info()


@app.post("/api/assess")
async def assess(image: UploadFile = File(...), question: str = Form(...)):
    svc = require_service()
    data = await image.read()
    if not data:
        raise HTTPException(400, {"code": "empty_image", "message": "The uploaded image is empty."})
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, {"code": "image_too_large", "message": "Image larger than 15 MB."})
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(400, {"code": "unreadable_image", "message": "The file could not be read as an image."})
    try:
        return svc.assess(img, question)
    except InputError as e:
        raise HTTPException(422, {"code": e.code, "message": e.message, **e.details})
    except InferenceError as e:
        raise HTTPException(500, {"code": "inference_failed", "message": str(e)})


# ---------------------------------------------------------------- examples & results
def _examples():
    p = RESULTS / "demo_examples.json"
    return json.loads(p.read_text()) if p.exists() else []


@app.get("/api/examples")
def examples():
    return [{k: v for k, v in e.items() if k not in ("image_path",)} for e in _examples()]


@app.get("/api/examples/{ex_id}/image")
def example_image(ex_id: str):
    for e in _examples():
        if e["id"] == ex_id:
            return FileResponse(ROOT / e["image_path"])
    raise HTTPException(404, "unknown example")


def _clean(o):
    """Replace NaN / inf (undefined metrics, e.g. selective accuracy at zero coverage) with null."""
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_clean(v) for v in o]
    return o


def _csv(name):
    p = RESULTS / name
    return json.loads(pd.read_csv(p).to_json(orient="records")) if p.exists() else []


@app.get("/api/results")
def results():
    rep = RESULTS / "experiment_report.json"
    fig = RESULTS / "figure_data.json"
    data = RESULTS / "data_report.json"
    if not rep.exists():
        raise HTTPException(404, {"code": "no_results", "message": "Run scripts/04_train_evaluate.py first."})
    d = json.loads(data.read_text()) if data.exists() else {}
    return JSONResponse(_clean({
        "report": json.loads(rep.read_text()), "figure_data": json.loads(fig.read_text()) if fig.exists() else {},
        "baselines": _csv("baselines.csv"), "ablations": _csv("ablations.csv"), "summary": _csv("summary.csv"),
        "per_category": _csv("per_category_metrics.csv"), "calibration": _csv("calibration_metrics.csv"),
        "data": {"preparation": d.get("preparation"), "seed0": (d.get("seeds") or {}).get("0")},
        "ood": json.loads((RESULTS / "ood_metrics.json").read_text()) if (RESULTS / "ood_metrics.json").exists() else None,
        "latency": json.loads((RESULTS / "latency.json").read_text()) if (RESULTS / "latency.json").exists() else None,
        "external_status": json.loads((RESULTS / "external_status.json").read_text())
        if (RESULTS / "external_status.json").exists() else None,
        "external": json.loads((RESULTS / "external_medvh" / "metrics.json").read_text())
        if (RESULTS / "external_medvh" / "metrics.json").exists() else None,
    }))


if (RESULTS / "figures").exists():
    app.mount("/figures", StaticFiles(directory=RESULTS / "figures"), name="figures")


@app.get("/")
def index():
    return FileResponse(ROOT / "web" / "index.html")
