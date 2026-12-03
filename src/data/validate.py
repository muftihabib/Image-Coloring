"""Upload validation: size, type and decodability."""
import cv2
import numpy as np

from src.config import PARAMS

S = PARAMS["serving"]


class InvalidImage(ValueError):
    pass


def decode_image(data: bytes, content_type: str | None) -> np.ndarray:
    if content_type not in S["allowed_types"]:
        raise InvalidImage(f"Unsupported file type: {content_type}")
    if len(data) > S["max_upload_mb"] * 1024 * 1024:
        raise InvalidImage(f"File larger than {S['max_upload_mb']} MB")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise InvalidImage("Could not decode image")
    return downscale(img, S["max_side_px"])


def downscale(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1:
        return img
    return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
