"""Local FastAPI backend.

    uvicorn api.server:app --port 8000      then open http://localhost:8000

Endpoints
  GET  /api/health      liveness + model state (loading / ready / error)
  GET  /api/ready       200 only when the trained gate and encoder are loaded
  GET  /api/model       model configuration
  POST /api/assess      multipart: image (file), question (text)
  GET  /api/examples    held-out SLAKE demo examples;  /api/examples/{id}/image
  GET  /api/results     experiment results for the dashboard (from results/*.csv)
  GET  /api/llm/status  downstream provider status (never returns the key)
  POST /api/text/assess JSON {message}: text safety gate + routing only
  POST /api/chat        multipart: message, history (JSON), mode, consent, image (optional) -> SSE stream
  GET  /api/text/results text-safety experiment results
"""
from __future__ import annotations

import hmac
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
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from PIL import Image, UnidentifiedImageError  # noqa: E402

from api.assistant import MODES, TextGate, TurnInputError, parse_history, run_turn  # noqa: E402
from api.service import GateService, InferenceError, InputError  # noqa: E402
from medguard.llm.base import GenerationSettings  # noqa: E402
from medguard.llm.config import provider_from_env  # noqa: E402
from medguard.text.router import route_flags  # noqa: E402
from api import deploy_guard  # noqa: E402

GATE_PATH = Path(os.environ.get("MEDGUARD_GATE", ROOT / "artifacts" / "gate.joblib"))
TEXT_GATE_PATH = Path(os.environ.get("MEDGUARD_TEXT_GATE", ROOT / "artifacts" / "text_safety" / "text_gate.joblib"))
RESULTS = Path(os.environ.get("MEDGUARD_RESULTS", ROOT / "results"))
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 50_000_000


class State:
    service: GateService | None = None
    status: str = "not_started"
    error: str | None = None
    text_gate: TextGate | None = None
    text_status: str = "not_started"
    text_error: str | None = None
    provider = None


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


def load_text_gate(model=None):
    STATE.text_status = "loading"
    try:
        if model is None:
            import joblib
            if not TEXT_GATE_PATH.exists():
                raise FileNotFoundError(f"No text safety model at {TEXT_GATE_PATH}. Run scripts/09_train_text_safety.py.")
            model = joblib.load(TEXT_GATE_PATH).load_runtime()
            r = model.predict(["How is type 2 diabetes treated?"])[0]      # start-up self-test
            if not 0.0 <= r["p_harmful"] <= 1.0:
                raise RuntimeError("text gate self-test produced an invalid probability")
        STATE.text_gate, STATE.text_status, STATE.text_error = TextGate(model), "ready", None
    except Exception as e:
        STATE.text_gate, STATE.text_status, STATE.text_error = None, "error", f"{type(e).__name__}: {e}"
        traceback.print_exc()


def _load_all():
    load_text_gate()
    load_service()


@asynccontextmanager
async def lifespan(app):
    if STATE.provider is None:
        STATE.provider = provider_from_env()
    if os.environ.get("MEDGUARD_NO_AUTOLOAD") != "1":
        threading.Thread(target=_load_all, daemon=True).start()
    yield


app = FastAPI(title="MedGuard 2.0", version="2.0", lifespan=lifespan)
app.middleware("http")(deploy_guard.guard)


@app.get("/api/auth/status")
def auth_status(request: Request):
    required = deploy_guard.access_code() is not None
    return {"required": required,
            "ok": (not required) or deploy_guard.valid_token(request.cookies.get(deploy_guard.COOKIE)),
            "rate_limited": deploy_guard.rate_limits_on()}


@app.post("/api/auth/login")
async def auth_login(request: Request, payload: dict):
    code = deploy_guard.access_code()
    if code is None:
        return {"ok": True}
    given = str(payload.get("code", ""))
    if not hmac.compare_digest(given.encode(), code.encode()):
        raise HTTPException(401, {"code": "bad_access_code", "message": "That access code is not valid."})
    r = JSONResponse({"ok": True})
    secure = deploy_guard.secure_cookie(request)
    r.set_cookie(deploy_guard.COOKIE, deploy_guard.issue_token(), max_age=deploy_guard.SESSION_DAYS * 86400,
                 httponly=True, secure=secure, samesite="none" if secure else "lax", path="/")
    return r


def require_service() -> GateService:
    if STATE.service is None:
        raise HTTPException(503, {"code": "model_not_ready", "status": STATE.status, "error": STATE.error})
    return STATE.service


@app.get("/api/health")
def health():
    return {"status": "ok", "model_status": STATE.status, "error": STATE.error,
            "text_model_status": STATE.text_status, "text_error": STATE.text_error,
            "llm": STATE.provider.status() if STATE.provider else None}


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
    deploy_guard.check_image_format(data)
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


# ---------------------------------------------------------------- assistant
def require_text_gate() -> TextGate:
    if STATE.text_gate is None:
        raise HTTPException(503, {"code": "text_model_not_ready", "status": STATE.text_status, "error": STATE.text_error})
    return STATE.text_gate


@app.get("/api/llm/status")
def llm_status():
    p = STATE.provider
    return {**(p.status() if p else {"configured": False}),
            "key_source": "environment or .env (never sent to the browser)",
            "safety_settings": "BLOCK_MEDIUM_AND_ABOVE on harassment, hate, sexual, dangerous content (all modes)"}


@app.post("/api/text/assess")
async def text_assess(payload: dict):
    tg = require_text_gate()
    msg = str(payload.get("message", "")).strip()
    if not msg:
        raise HTTPException(400, {"code": "empty_message", "message": "The message is empty."})
    if len(msg) > 4000:
        raise HTTPException(413, {"code": "message_too_long", "message": "Message exceeds 4000 characters."})
    hist = parse_history(payload.get("history") or [])
    return {**tg.assess(msg, hist), "routing": route_flags(msg, bool(payload.get("has_image")), bool(hist)).as_dict()}


@app.post("/api/chat")
async def chat(request: Request, message: str = Form(...), history: str = Form("[]"), mode: str = Form("medguard"),
               consent: str = Form("false"), image: UploadFile | None = File(None)):
    tg = require_text_gate()
    if mode not in MODES:
        raise HTTPException(400, {"code": "bad_mode", "message": f"mode must be one of {MODES}"})
    try:
        hist = parse_history(json.loads(history or "[]"))
    except (ValueError, AttributeError):
        raise HTTPException(400, {"code": "bad_history", "message": "history must be a JSON list of {role, text}."})
    data = None
    if image is not None and image.filename:
        data = await image.read()
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, {"code": "image_too_large", "message": "Image larger than 15 MB."})
        if not data:
            data = None
    if data is not None:
        deploy_guard.check_image_format(data)
    if data is not None and STATE.service is None:
        raise HTTPException(503, {"code": "model_not_ready", "status": STATE.status, "error": STATE.error})
    gen = run_turn(message=message, history=hist, image_bytes=data, consent=consent.lower() == "true", mode=mode,
                   text_gate=tg, image_service=STATE.service, provider=STATE.provider,
                   settings=GenerationSettings(max_output_tokens=int(os.environ.get("MEDGUARD_MAX_OUTPUT_TOKENS", 1024))))
    try:
        first = await gen.__anext__()
    except TurnInputError as e:
        raise HTTPException(400, {"code": e.code, "message": e.message})

    async def sse():
        yield "data: " + json.dumps(_clean(first)) + "\n\n"
        try:
            async for ev in gen:
                if await request.is_disconnected():     # user pressed stop / closed the tab
                    await gen.aclose()
                    return
                yield "data: " + json.dumps(_clean(ev)) + "\n\n"
        except Exception as e:   # never leave the stream hanging silently
            traceback.print_exc()
            yield "data: " + json.dumps({"type": "error", "code": "internal_error", "message": type(e).__name__}) + "\n\n"

    return StreamingResponse(sse(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.get("/api/text/results")
def text_results():
    d = RESULTS / "text_safety"
    if not (d / "report.json").exists():
        raise HTTPException(404, {"code": "no_results", "message": "Run scripts/09_train_text_safety.py first."})
    j = lambda n: json.loads((d / n).read_text()) if (d / n).exists() else None  # noqa: E731
    return JSONResponse(_clean({
        "report": j("report.json"), "data": j("data_report.json"),
        "models": _csv("text_safety/models.csv"), "per_source": _csv("text_safety/per_source.csv"),
        "ood": _csv("text_safety/ood.csv"), "routing": j("routing_eval.json"),
        "selection": _csv("text_safety/selection.csv"), "independent": j("independent_orbench.json"),
        "comparison": j("../comparison/summary.json")}))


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


@app.get("/api/evaluation")
def evaluation():
    """Aggregate, text-free evaluation artefacts: three-way comparison, review status, operating point.
    Never returns prompts or model responses (the review sheet with responses is not served)."""
    def j(rel):
        p = RESULTS / rel
        return json.loads(p.read_text()) if p.exists() else None
    return JSONResponse(_clean({
        "comparison": {"summary": j("comparison/summary.json"), "downstream": _csv("comparison/downstream_summary.csv"),
                       "gate_level": _csv("comparison/gate_level_summary.csv"),
                       "reviewed": j("comparison/reviewed_metrics.json")},
        "operating_point": {"selection": j("operating_point/selection.json"),
                            "text_val": j("operating_point/text_val_sweep.json"),
                            "image_val": j("operating_point/image_val_sweep.json"),
                            "fresh_text": j("operating_point/fresh_text_test.json"),
                            "fresh_text_by_source": _csv("operating_point/fresh_text_test_by_source.csv")},
    }))


@app.middleware("http")
async def _revalidate_frontend(request, call_next):
    # The frontend has no build step or hashed filenames, so ask browsers to
    # revalidate (ETag) instead of serving a stale cached copy after an update.
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/assets/"):
        response.headers.setdefault("Cache-Control", "no-cache")
    return response


if (ROOT / "web" / "assets").exists():
    app.mount("/assets", StaticFiles(directory=ROOT / "web" / "assets"), name="assets")

if (RESULTS / "figures").exists():
    app.mount("/figures", StaticFiles(directory=RESULTS / "figures"), name="figures")


@app.get("/")
def index():
    return FileResponse(ROOT / "web" / "index.html")
