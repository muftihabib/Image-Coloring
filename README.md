# ColorLens — AI Image Colorization

Drop in a black-and-white photo and get it back in color, with a before/after
slider and one-click download.

The pre-trained Zhang et al. colorization network runs **entirely in your
browser** (ONNX Runtime Web), so there is no server and your images never leave
your device.

**Live demo:** https://muftihabib.github.io/Image-Coloring/

## Run it locally

You need Python 3.10+ and the model weights (one time):

```bash
pip install -r requirements.txt
python scripts/download_model.py        # downloads the ~129 MB Caffe weights
python scripts/convert_to_onnx.py       # builds web/static/model/colorizer.onnx (~64 MB)
```

Then start a tiny local web server:

```bash
python -m http.server 8123 --bind 127.0.0.1 --directory web
```

Open **http://localhost:8123** (type it in the browser's address bar), wait for
**"model ready"** in the top-right corner, then drop an image.
Stop the server with `Ctrl+C`.

> If the terminal shows `http://[::]:8123` and the link fails with
> `ERR_ADDRESS_INVALID`, that address is not browsable. Use `localhost` instead.
> If port 8123 is busy, pick another number (e.g. 8124) and use it in the URL.

### Optional: Python server and CLI

```bash
uvicorn src.serving.app:app --port 8765     # API + UI at http://localhost:8765
python -m src.models.cli data/samples/OIP.jpeg output/out.jpg
```

| Endpoint | Purpose |
|---|---|
| `POST /api/colorize` | multipart `file` → original + colorized (data URLs) |
| `GET /api/health` | liveness + model-loaded flag |
| `GET /api/metrics` | uptime, requests, errors, avg latency |

Tests: `pytest -q` · Docker: `docker build -f docker/Dockerfile.api -t colorlens .`

## Deploy to GitHub Pages

1. Push to `main`.
2. Repo **Settings → Pages → Source: GitHub Actions** (one time).
3. The `deploy-pages` workflow downloads the weights, converts them to ONNX and
   publishes `web/`. Every push to `main` redeploys.

## Structure

```
.
├── .github/workflows/
│   ├── ci.yml                 # lint + tests
│   └── pages.yml              # build ONNX model + deploy to GitHub Pages
├── web/                       # the website (index.html, static/app.js, style.css)
│   └── static/model/          # colorizer.onnx (generated, not in git)
├── scripts/
│   ├── download_model.py      # fetch Caffe weights
│   ├── convert_to_onnx.py     # Caffe -> ONNX for the browser
│   └── browser_smoke.py       # headless-browser end-to-end check
├── src/                       # optional Python server / CLI
│   ├── models/colorizer.py    # OpenCV DNN wrapper
│   ├── serving/               # FastAPI app + schemas
│   ├── data/validate.py       # upload validation
│   └── monitoring/metrics.py
├── model/                     # prototxt, pts_in_hull.npy, .caffemodel (not in git)
├── data/samples/              # sample images
├── tests/  docker/  params.yaml  Makefile  requirements.txt
```

## Notes

- Both the `.caffemodel` and the `.onnx` are git-ignored (too large for git);
  they are produced by the scripts above and by the Pages workflow.
- The original Berkeley download URLs are offline, so `download_model.py`
  uses a community mirror.
- OpenCV is pinned to `<5` because OpenCV 5 removed Caffe model support.
- Images larger than 1600 px on the long side are downscaled before processing.

## Credits

Zhang, Isola, Efros — *Colorful Image Colorization*, ECCV 2016.
