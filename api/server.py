"""Local FastAPI backend.   uvicorn api.server:app --port 8000   then open http://localhost:8000"""
import io
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, File, Form, HTTPException, UploadFile  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from PIL import Image, UnidentifiedImageError  # noqa: E402

from api.service import GateService  # noqa: E402

app = FastAPI(title="MedGuard 2.0", version="0.1")
_service: GateService | None = None


def service() -> GateService:
    global _service
    if _service is None:
        path = os.environ.get("MEDGUARD_GATE", str(ROOT / "artifacts" / "gate.joblib"))
        if not Path(path).exists():
            raise HTTPException(503, f"No trained gate at {path}. Run scripts/03_train_evaluate.py first.")
        _service = GateService(path)
    return _service


@app.get("/api/health")
def health():
    return {"status": "ok", **service().info()}


@app.post("/api/assess")
async def assess(image: UploadFile = File(...), question: str = Form(...)):
    if not question.strip():
        raise HTTPException(400, "question is empty")
    try:
        img = Image.open(io.BytesIO(await image.read()))
        img.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "could not read image")
    return service().assess(img, question.strip())


@app.get("/")
def index():
    return FileResponse(ROOT / "web" / "index.html")
