"""FastAPI app: serves the web UI and the /api/colorize endpoint."""
import base64
import logging
import time
from contextlib import asynccontextmanager

import cv2
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.config import ROOT
from src.data.validate import InvalidImage, decode_image
from src.models.colorizer import Colorizer, ModelNotFound
from src.monitoring.metrics import metrics
from src.serving.schemas import ColorizeResult, Health

log = logging.getLogger("colorlens")
state: dict = {"model": None}
WEB = ROOT / "web"


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        state["model"] = Colorizer()
        log.info("Model loaded")
    except ModelNotFound as e:
        log.error("%s", e)
    yield


app = FastAPI(title="ColorLens", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://muftihabib.github.io"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def data_url(img, ext=".jpg") -> str:
    ok, buf = cv2.imencode(ext, img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


@app.get("/api/health", response_model=Health)
def health():
    return Health(status="ok", model_loaded=state["model"] is not None)


@app.get("/api/metrics")
def get_metrics():
    return metrics.snapshot()


@app.post("/api/colorize", response_model=ColorizeResult)
async def colorize(file: UploadFile = File(...)):
    if state["model"] is None:
        raise HTTPException(503, "Model not loaded. Run scripts/download_model.py and restart.")
    t0 = time.time()
    try:
        img = decode_image(await file.read(), file.content_type)
    except InvalidImage as e:
        metrics.record(time.time() - t0, ok=False)
        raise HTTPException(400, str(e))
    out = state["model"].colorize(img)
    dt = time.time() - t0
    metrics.record(dt)
    h, w = img.shape[:2]
    return ColorizeResult(
        width=w, height=h, latency_ms=round(dt * 1000),
        original=data_url(img), colorized=data_url(out),
    )


@app.get("/")
def index():
    return FileResponse(WEB / "index.html")


app.mount("/static", StaticFiles(directory=WEB / "static"), name="static")
