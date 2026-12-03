"""Command-line use: python -m src.models.cli input.jpg [output.jpg]"""
import sys

import cv2

from src.models.colorizer import Colorizer

src, dst = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "output/result.jpg"
img = cv2.imread(src)
if img is None:
    sys.exit(f"Cannot read {src}")
cv2.imwrite(dst, Colorizer().colorize(img))
print("Saved", dst)
