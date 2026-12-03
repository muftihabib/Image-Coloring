import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.models.colorizer import Colorizer
from src.serving.app import app
from src.config import path

pytestmark = pytest.mark.skipif(
    not path("weights").exists(), reason="model weights not downloaded"
)


def png_bytes(h=120, w=200):
    img = np.tile(np.linspace(0, 255, w, dtype=np.uint8), (h, 1))
    return cv2.imencode(".png", img)[1].tobytes()


def test_colorizer_preserves_shape():
    bgr = cv2.cvtColor(np.zeros((90, 140), np.uint8) + 128, cv2.COLOR_GRAY2BGR)
    out = Colorizer().colorize(bgr)
    assert out.shape == bgr.shape and out.dtype == np.uint8


def test_health_and_colorize():
    with TestClient(app) as c:
        assert c.get("/api/health").json()["model_loaded"] is True
        r = c.post("/api/colorize", files={"file": ("x.png", png_bytes(), "image/png")})
        assert r.status_code == 200
        body = r.json()
        assert (body["width"], body["height"]) == (200, 120)
        assert body["colorized"].startswith("data:image/jpeg;base64,")


def test_rejects_bad_type_and_garbage():
    with TestClient(app) as c:
        assert c.post("/api/colorize", files={"file": ("x.txt", b"hi", "text/plain")}).status_code == 400
        assert c.post("/api/colorize", files={"file": ("x.png", b"junk", "image/png")}).status_code == 400
