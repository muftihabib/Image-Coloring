"""Zhang et al. (2016) colorization via OpenCV DNN.

Unlike the original script, the lightness channel is kept at the image's
native resolution and only the predicted ab channels are upsampled, so the
output stays sharp at any size and preserves the aspect ratio.
"""
import threading

import cv2
import numpy as np

from src.config import PARAMS, path


class ModelNotFound(FileNotFoundError):
    pass


class Colorizer:
    def __init__(self):
        for key in ("prototxt", "weights", "cluster_centers"):
            if not path(key).exists():
                raise ModelNotFound(
                    f"Missing {path(key)}. Run: python scripts/download_model.py"
                )
        self.size = PARAMS["model"]["input_size"]
        self.net = cv2.dnn.readNetFromCaffe(str(path("prototxt")), str(path("weights")))
        centers = np.load(path("cluster_centers")).transpose().reshape(2, 313, 1, 1)
        self.net.getLayer(self.net.getLayerId("class8_ab")).blobs = [centers.astype(np.float32)]
        self.net.getLayer(self.net.getLayerId("conv8_313_rh")).blobs = [
            np.full([1, 313], 2.606, np.float32)
        ]
        self._lock = threading.Lock()  # cv2.dnn nets are not thread-safe

    def colorize(self, bgr: np.ndarray) -> np.ndarray:
        """Takes a BGR uint8 image, returns a colorized BGR uint8 image."""
        h, w = bgr.shape[:2]
        rgb = (bgr[:, :, ::-1] / 255.0).astype(np.float32)
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2Lab)
        l_full = lab[:, :, 0]

        l_small = cv2.resize(l_full, (self.size, self.size)) - 50
        with self._lock:
            self.net.setInput(cv2.dnn.blobFromImage(l_small))
            ab = self.net.forward()[0].transpose(1, 2, 0)
        ab = cv2.resize(ab, (w, h))

        out = cv2.cvtColor(np.concatenate([l_full[:, :, None], ab], axis=2), cv2.COLOR_LAB2BGR)
        return (np.clip(out, 0, 1) * 255).astype(np.uint8)
