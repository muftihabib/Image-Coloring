"""Download the pre-trained colorization weights (~129 MB) into model/.

The original Berkeley URLs are offline, so a community mirror is used.
"""
import sys
import urllib.request
from pathlib import Path

URLS = [
    "https://huggingface.co/spaces/BilalSardar/Black-N-White-To-Color/resolve/main/colorization_release_v2.caffemodel",
]
EXPECTED_SIZE = 128_946_764
DEST = Path(__file__).resolve().parent.parent / "model" / "colorization_release_v2.caffemodel"

if DEST.exists() and DEST.stat().st_size == EXPECTED_SIZE:
    sys.exit(f"Already present: {DEST}")
DEST.parent.mkdir(exist_ok=True)
for url in URLS:
    try:
        print(f"Downloading {url} ...")
        urllib.request.urlretrieve(url, DEST)
        break
    except Exception as e:
        print("failed:", e)
else:
    sys.exit("Could not download the model; place the .caffemodel in model/ manually.")
if DEST.stat().st_size != EXPECTED_SIZE:
    DEST.unlink()
    sys.exit("Downloaded file has unexpected size; deleted.")
print("Done:", DEST)
